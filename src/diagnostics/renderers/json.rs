//! JSON renderer — streams a JSON array instead of buffering items.

use crate::diagnostics::Diagnostic;
use crate::diagnostics::render::{RenderCtx, Renderer};
use crate::diagnostics::sink::DiagnosticSink;
use std::fmt::Write;
use std::io;

/// JSON renderer — outputs diagnostics as a JSON array.
/// Format inspired by Austral's `render_error_to_json`.
///
/// # Contract
///
/// The bytes are assembled by hand into one streaming buffer (no intermediate
/// document tree).
///
/// (This paragraph used to claim "`memchr` is the **only** external dependency, used solely by
/// the long-string escape scanner".  Both halves were false: `source_map::content` uses
/// `memchr_iter` for line iteration and `renderers::html` uses `memchr2`/`memchr3` for its tag
/// and quote scanners.  What *is* true now is that this module no longer uses `memchr` at all —
/// the escape scanner is pure SWAR for every length, and the long-string fork that needed
/// `memchr2` is gone.)
///
/// * **`code` is absent, not `null`, when a diagnostic has no code at all.**
///   `null` is reserved for a *present* code that the registry does not know
///   (`title`/`category` become `null`), so the two states stay distinguishable
///   without a sentinel.  Neither state requires a second consumer code path:
///   both "absent" and "not a string" are handled by the same optional lookup.
/// * **`line`/`column` are 1-based and derived from `LineIndex::linecol_display`,
///   i.e. `column` counts *display* columns** (tab expansion and wide-character
///   width are already applied), **not bytes, code points or UTF-16 units.**
///   A consumer that needs LSP/UTF-16 offsets must convert from the byte
///   `start` offset.  Every section resolves coordinates through
///   `anchor_linecol`, so the policy (and the EOF clamping) is uniform.
/// * **`additionalSpans`, `labels`, `suggestions[].span`, `children.span`,
///   `children.labels` and `callChain` all carry the same field names** for
///   offsets and coordinates; `file` is a resolved name and `fileId` a numeric
///   fallback for a file the diagnostic cannot name.
///
/// # Deferred, each with the condition that reopens it
///
/// * **Wider escape scanning** (`u128` SWAR, `core::simd`, AVX2/AVX-512).  The lane proofs are done
///   and `escape_masks_are_exact_per_lane` pins them, so width scaling is mechanical; what is missing
///   is the measurement matrix, not the design.  A `u128` step is portable and needs no new
///   dependency, but `escaped_extra` and `EscapeIter` are two passes over the same bytes, so a width
///   change moves **both** and a one-sided benchmark would hide a regression in the other — the
///   honest gate is the same `--baseline` A/B the ascii dispatch uses.  Reopen with that matrix;
///   `push_json_str_matches_serde_json_across_the_dispatch_boundary` is already shaped to cover the
///   new boundary bands.
/// * **Batch-level capacity planning.**  `estimate_cap` is per diagnostic, so `reserve` can still
///   grow the sink buffer across a batch.  Summing the per-diagnostic estimates into one reserve
///   belongs in the stitcher's allocation, **not** in `begin`: the chunk path is documented as
///   independent, so a `begin`-time reserve would multiply per worker.  Needs a sink-API change plus
///   a measurement of the per-batch growth; nothing conceptual blocks it.
/// * **Batched coordinate resolution.**  `anchor_linecol` binary-searches per span; a merging cursor
///   over spans sorted by offset turns a label-heavy diagnostic's O(spans · log lines) into
///   O(spans + lines).  Gated on a profile of pathologically label-heavy output — the `LineIndex` API
///   churn is the real cost, and the per-diagnostic span counts seen in this codebase are
///   single-digit.
///
/// The two accessors that can **materialize**, bound once per diagnostic.
///
/// `display_message()` may hand back an owned `Cow` (it derives the plain form when only a styled
/// message exists) and `primary_ref()` may sort a copy.  `human.rs` states the rule for exactly this
/// hazard — "two calls were two probes for one answer" — and this module called each of them from
/// both the estimator and the writer, so the estimate pass could pay a second materialization that
/// the write pass then discarded.  Everything else the estimator reads (`labels()`,
/// `suggestions()`, `children()`, `code()`, `help()`, `file_name()`) is a plain field read, so it is
/// not worth threading.
#[derive(Debug)]
struct Prefetch<'a> {
    message: std::borrow::Cow<'a, str>,
    /// `escaped_extra(message)`, computed once.
    ///
    /// The **file name**'s extra is deliberately not memoized per diagnostic.  A full memo would
    /// save one `esc(anchor)` per anchor-file object; the ordinary diagnostic has ~4 such objects
    /// (file + primary span + two labels) over a ~60-byte clean name, i.e. roughly 4 × 5 ns
    /// against a µs-scale render — below this module's own harness noise floor.  The former
    /// "wins at ≥3 objects" rule is met by the common shape, so it no longer decides; this is a
    /// recorded decline, not an unconsidered one.  `estimate_cap` *does* hoist the one escape it
    /// can (`anchor_esc`), which is free.  Revisit only if a profile shows long or escape-dense
    /// paths dominating.
    ///
    /// The message itself is the largest string in the record and appears once, which is where
    /// the duplicate scan actually cost: `estimate_cap` must scan it to reserve the buffer, and
    /// `push_json_str` would scan it again to escape.
    message_esc: usize,
    primary: std::borrow::Cow<'a, [crate::ast::Span]>,
    /// The anchor file (first primary span's file) and its resolved display name, resolved once.
    anchor_file: Option<crate::ast::FileId>,
    anchor_name: Option<&'a str>,
    /// Escaped length of the anchor's display name (`20` = the `fileId` fallback literal).
    anchor_esc: usize,
    /// The diagnostic's **own** display name and its escaped length, resolved once.
    ///
    /// The estimator booked `esc(diag.file_name())` while the writer emitted
    /// `diag.file_name()` and re-escaped it — two independent resolutions of
    /// the same string, so the two passes could disagree about a name that
    /// changed between them, and the escape scan ran twice per render.  One
    /// resolved value closes both.
    ///
    /// This is **not** `anchor_esc`: the anchor's name comes from
    /// `file_name_for(anchor_file)` (a *foreign* source's name, or no name at
    /// all), while this is the diagnostic's own name.  The two coincide only
    /// in the common case — a diagnostic with the constructor's default
    /// `<input>` name has `anchor_esc == 20` (the `fileId` fallback) and a
    /// top-level name of 7 bytes — so booking one for the other would
    /// under-reserve.
    file_name: &'a str,
    file_name_esc: usize,
    /// Every **foreign** file this diagnostic names, resolved once: `(file, name, escaped_len)`.
    ///
    /// The writer and the estimator both resolved `file_name_for(sp.file)` per span-shaped object
    /// — a spans-first check plus a `foreign_sources` linear scan, run once per object in **each**
    /// pass.  Resolving the foreign set here (a diagnostic names 1–2 foreign files at most) turns
    /// both closures into a short scan over an already-resolved table **and** guarantees the two
    /// passes agree on every name, removing the booking-drift class A1 describes.  Only files with
    /// a display name are stored; an absent file keeps the `20`-byte `fileId` fallback in
    /// `esc_for`.
    /// `SmallVec`, not `Vec`: the no-foreign case was already allocation-free, but the moment one
    /// diagnostic names a foreign file (the multi-file compile shape) a `Vec` paid one heap
    /// allocation per render for 1–2 entries.  Two inline slots cover that shape with the same
    /// `iter().find(..)` API, matching the file's existing inline-capacity discipline.
    foreign_names: smallvec::SmallVec<[(crate::ast::FileId, &'a str, usize); 2]>,
    /// Resolved **top-level** labels: `(file, resolved text, escaped extra)`.
    ///
    /// The third element is the escape **extra** — the delta the writer reserves against (it hands
    /// it straight to `push_json_str_with_extra`) — **not** the escaped length; the estimator adds
    /// the text length to it.  Reading it as a length is exactly the booking drift `estimate_cap`
    /// shipped: `esc(s)` is `len + extra`, and the extra alone omits every message byte.
    ///
    /// `LabelText::resolve` is a materializing accessor (a Fluent render for a
    /// `Slug`), and both the estimator and the writer called it, so a slug label
    /// was rendered and esc-scanned twice per render.  Child labels stay
    /// un-hoisted: a styled child's labels are rare, and hoisting them would
    /// need a per-child table; the decline is recorded here rather than paid
    /// silently.
    labels: smallvec::SmallVec<[(crate::ast::FileId, std::borrow::Cow<'a, str>, usize); 4]>,
}

impl<'a> Prefetch<'a> {
    fn of(diag: &'a Diagnostic<'_>) -> Self {
        let message = diag.display_message();
        let message_esc = escaped_extra(message.as_bytes());
        let primary = diag.spans.primary_ref();
        let anchor_file = primary.first().map(|s| s.file);
        let anchor_name = anchor_file.and_then(|f| diag.file_name_for(f));
        let anchor_esc = anchor_name.map_or(20, esc);
        let file_name = diag.file_name();
        let file_name_esc = esc(file_name);
        let foreign_names: smallvec::SmallVec<[(crate::ast::FileId, &'a str, usize); 2]> = diag
            .foreign_sources()
            .iter()
            .map(|(file, name, _)| (*file, name.as_ref(), esc(name.as_ref())))
            .collect();
        let labels: smallvec::SmallVec<
            [(crate::ast::FileId, std::borrow::Cow<'a, str>, usize); 4],
        > = diag
            .labels()
            .iter()
            .map(|l| {
                let m = l.message.resolve();
                let extra = escaped_extra(m.as_bytes());
                (l.span.file, m, extra)
            })
            .collect();
        debug_assert_eq!(labels.len(), diag.labels().len());
        Self {
            message,
            message_esc,
            primary,
            anchor_file,
            anchor_name,
            anchor_esc,
            file_name,
            file_name_esc,
            foreign_names,
            labels,
        }
    }

    /// Resolved display name for `file` (anchor or foreign), matching `Diagnostic::file_name_for`.
    #[inline]
    fn name_for(&self, file: crate::ast::FileId) -> Option<&'a str> {
        if Some(file) == self.anchor_file {
            return self.anchor_name;
        }
        self.foreign_names
            .iter()
            .find(|(f, _, _)| *f == file)
            .map(|(_, name, _)| *name)
    }

    /// Escaped length the estimate must book for a span-shaped object in `file`.
    ///
    /// `20` is the `"fileId": <u32>` fallback literal's length (largest id is `4294967295`).
    #[inline]
    fn esc_for(&self, file: crate::ast::FileId) -> usize {
        if Some(file) == self.anchor_file {
            return self.anchor_esc;
        }
        self.foreign_names
            .iter()
            .find(|(f, _, _)| *f == file)
            .map_or(20, |(_, _, extra)| *extra)
    }
}

#[cfg(test)]
fn prefetch_for_test<'a>(diag: &'a Diagnostic<'_>) -> Prefetch<'a> {
    Prefetch::of(diag)
}

pub struct JsonRenderer {
    pretty: bool,
}

impl JsonRenderer {
    #[must_use]
    pub fn new(pretty: bool) -> Self {
        JsonRenderer { pretty }
    }

    #[must_use]
    pub fn new_pretty() -> Self {
        JsonRenderer::new(true)
    }

    #[must_use]
    pub fn new_compact() -> Self {
        JsonRenderer::new(false)
    }
}

impl Default for JsonRenderer {
    fn default() -> Self {
        Self::new_compact()
    }
}

impl Renderer for JsonRenderer {
    fn begin(&self, out: &mut dyn DiagnosticSink) -> io::Result<()> {
        out.write_str(if self.pretty { "[\n" } else { "[" })
    }

    fn render_into(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>, out: &mut String) {
        crate::diagnostics::check_source_pairing(diag);
        // Same buffer contract as `render_internal_error`: `out` must be empty.
        // Every emitter call site clears its per-diagnostic buffer first, and a
        // non-empty one would concatenate two objects into the batch array — the
        // exact corruption the placeholder path guards against.  This is a release
        // `assert!`: a spliced batch is *unparseable*, strictly worse than the
        // greppable row-splice `short.rs` panics on, so the machine format is where
        // the codebase chooses the panic over the plausible output.
        assert!(
            out.is_empty(),
            "render_into expects an empty buffer; got {} bytes",
            out.len()
        );
        // Batch output is a JSON array; indent the object one level under `[`
        // (fields one level deeper still), which is what every pretty-printer
        // and `jq` produce.  `BATCH_LEVEL` is shared with `render_internal_error`
        // so a change here cannot misalign the panic placeholder.
        self.write_diagnostic::<BATCH_LEVEL>(diag, cx, out);
    }

    /// The one deliberate `render` override: a standalone object is laid out at
    /// nesting level 1 (brace at column 0), whereas a batch element sits inside
    /// `[ … ]` at level 2.  That is a different layout, not a copy of the batch
    /// path, so it cannot be expressed by the default `render_into` delegate.
    fn render(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>) -> String {
        // Same release-enforced pairing audit as every other renderer entry point.
        // This path writes one object directly (no array, no batch prep), so it was
        // the one public render surface a producer bug could reach un-audited.
        crate::diagnostics::check_source_pairing(diag);
        // `write_diagnostic` owns the sizing (`reserve(estimate_cap)`), so this
        // start empty: a `with_capacity(estimate_cap(..))` here evaluated the
        // same O(fields) estimator a second time and then made the inner
        // `reserve` a no-op.  `String::new()` + one `reserve` is still exactly
        // one allocation.
        let mut out = String::new();
        // Single-object output is not inside an array, so keep the brace at
        // column 0 (fields still one level in).
        self.write_diagnostic::<1>(diag, cx, &mut out);
        out
    }

    fn render_separator(&self) -> &str {
        if self.pretty { ",\n" } else { "," }
    }

    /// JSON is machine-parsed, so the flat-text placeholder must never appear in
    /// its output (see the override below, and `Renderer::is_structured`).
    fn is_structured(&self) -> bool {
        true
    }

    fn render_internal_error(&self, out: &mut String) {
        // A *structured* placeholder.  Splitting one item's render panic must
        // not break the array: the flat-text marker would make the whole batch
        // unparseable, turning "one diagnostic failed" into "the consumer sees
        // nothing".  Emitting a normal object keeps the stream valid and names
        // the failure where a machine consumer can see it.
        // Lay the placeholder out exactly like a normal batch element, which
        // `render_into` writes at `indent_lvl = 2`: the `{` sits at
        // `indent(1)` under `[` and its fields at `indent(2)`.  The old form
        // opened at column 0 with 2-space fields, visually breaking the array.
        //
        // **Buffer contract:** `out` must be empty.  The emitter's
        // `fill_internal_error` clears it before calling, precisely because a
        // panicking `render_into` leaves a syntactically-closed but semantically
        // garbage object behind (`JsonContainer::drop` auto-closes) and
        // appending to it would make the array unparseable — reintroducing the
        // failure this method exists to prevent.  Release-enforced: an invalid
        // machine stream is the failure class this module treats as worst.
        assert!(
            out.is_empty(),
            "render_internal_error expects an empty buffer; got {} bytes",
            out.len()
        );
        // `BATCH_LEVEL` is the level `render_into` writes a batch element at, so
        // the placeholder lines up with its neighbours instead of relying on the
        // two sites agreeing by maintenance.
        let mut obj = JsonContainer::object(
            out,
            INDENTS[BATCH_LEVEL - 1],
            INDENTS[BATCH_LEVEL],
            self.pretty,
        );
        // The same *shapes* and relative order as a normal element, **not** the same field set:
        // `id` is always present and hex-shaped (a consumer that reads it unconditionally must not
        // meet an element without one — the placeholder is exactly the element it most wants to
        // identify), `level`/`message` are spelled exactly as a real element spells them, and
        // everything else is omitted per the absent-optional contract.  The old wording claimed
        // "same field set", which is false (a real element emits ~14 fields) and would invite a
        // reader to add fields that do not belong here.
        obj.key("id");
        obj.u64_hex(INTERNAL_ERROR_ID);
        obj.key("level");
        obj.string_static("error");
        obj.key("message");
        obj.string_static("internal: diagnostic rendering panicked");
        obj.close();
    }

    fn render_summary(&self, _errors: usize, _warnings: usize) -> String {
        String::new()
    }

    /// Explicit rather than relying on the default's delegation: a trailer after
    /// the closing `]` makes the whole document unparseable, so the guarantee
    /// should not depend on the trait default staying a delegation.
    fn render_summary_full(&self, _errors: usize, _warnings: usize, _files: usize) -> String {
        String::new()
    }

    /// Machine-consumed formats emit no trailer: a `= note:` line (or any markup) would corrupt
    /// the document.  Overrides `_into`, the single hook the default `render_suppressed_note`
    /// routes through — overriding only the `String` form left the emitter's buffer-reusing call
    /// writing the terminal note into a JSON/LSP payload.
    fn render_suppressed_note_into(&self, _count: usize, _out: &mut String) {}

    fn end(&self, out: &mut dyn DiagnosticSink) -> io::Result<()> {
        out.write_str(if self.pretty { "\n]\n" } else { "]\n" })
    }
}

impl JsonRenderer {
    /// Append `s` to `out` as a JSON string literal (quotes included).
    ///
    /// The destination buffer is the only allocation involved: the common
    /// clean case is a single `push_str`, and the escaping path writes
    /// straight into `out` rather than building a temporary. That matters
    /// because a diagnostic's whole JSON is now assembled in one buffer, so
    /// values that exceed the 24-byte `CompactString` inline limit touch the
    /// heap exactly once instead of twice.
    ///
    /// U+2028/U+2029 are valid JSON string characters and are intentionally
    /// emitted raw; this renderer's output is not safe to embed verbatim in an
    /// HTML `<script>` context (escape them at that boundary if needed).
    /// `&mut String`, not `impl fmt::Write`: the whole document is assembled in
    /// one `String` (`JsonContainer.out`), and the generic bound advertised a
    /// fallible writer whose every error the old code discarded with `let _ =`.
    /// Narrowing removes the `Result` plumbing, the capacity check per call, and
    /// the one way this module could have produced silently truncated JSON.
    fn push_json_str(out: &mut String, s: &str) {
        // Escaping is decided and applied by [`push_json_escaped_str`]: a single
        // SWAR scan per 8-byte chunk finds each escape site, and the runs between
        // them are bulk-copied.  The clean case (no control byte, `"`, or `\\`) is
        // one scan that finds nothing plus one `push_str(s)`.
        // Exact for the **whole quoted scalar**, not just the body.  The old shape reserved
        // `len + 2` here and let the body reserve `len + extra` *at length 1*, so whenever the
        // growth landed on its bound — control-dense strings, where `extra > len` — the
        // **closing quote** was the one byte past the guarantee.  The body was exact; the
        // composition was off by one.  `extra` is computed once and passed down, so neither path
        // re-scans.  Pinned by
        // `a_quoted_scalar_needs_no_reallocation_when_reserved_exactly`.
        //
        // One reserve/framing implementation: this delegates to `push_json_str_with_extra` so the
        // `saturating_add(extra).saturating_add(2)` arithmetic and the quote framing cannot drift
        // between two copies (the off-by-one class above is exactly what a second copy invites).
        Self::push_json_str_with_extra(out, s, escaped_extra(s.as_bytes()));
    }

    /// [`push_json_str`](Self::push_json_str) for a value known clean by
    /// construction (a fixed vocabulary word such as a level, annotation kind,
    /// applicability or chain-entry kind).
    ///
    /// Those strings are ASCII with no `"`, `\\` or control byte, so the SWAR
    /// scan every general string pays can only find nothing.  The debug assert
    /// keeps the precondition honest for a future vocabulary entry; the reserve
    /// is exact (`"` + body + `"`), so this is two pushes and one capacity check
    /// per field instead of a whole scan.
    /// [`Self::push_json_str`] when the caller already knows `escaped_extra(s)`.
    fn push_json_str_with_extra(out: &mut String, s: &str, extra: usize) {
        out.reserve(s.len().saturating_add(extra).saturating_add(2));
        out.push('"');
        push_json_escaped_body(out, s, extra);
        out.push('"');
    }

    fn push_json_str_static(out: &mut String, s: &str) {
        debug_assert!(
            s.bytes()
                .all(|b| (0x20..0x7F).contains(&b) && b != b'"' && b != b'\\'),
            "push_json_str_static called with a value outside the printable-ASCII vocabulary \
             (0x20..0x7F): a runtime spelling must go through push_json_str instead of being \
             assumed escape-free"
        );
        out.reserve(s.len() + 2);
        out.push('"');
        out.push_str(s);
        out.push('"');
    }

    /// Indentation for `level` nesting steps, saturated at the table's depth.
    ///
    /// `&'static str`, not `Cow<'static, str>`: the `Owned` arm only existed for
    /// levels past the table, which no caller reaches (production uses 0/1/2,
    /// the tests 0–2), and it made every field pay a discriminant check before
    /// its `push_str`.  Saturation keeps the type total without allocating.
    fn indent(level: usize) -> &'static str {
        INDENTS
            .get(level)
            .copied()
            .unwrap_or(INDENTS[INDENTS.len() - 1])
    }

    /// Length-bounded capacity estimate for one diagnostic's JSON object.
    ///
    /// Sizing from collection *lengths* avoids a full traversal whose only
    /// purpose would be to feed `reserve`, while still getting the common case
    /// down to one allocation.  Every term is an average, so under-reserving
    /// only costs normal amortized growth.
    ///
    /// `children`, `help` and `additionalSpans` used to be missing — and they
    /// are exactly the sections that made label/child-heavy diagnostics
    /// reallocate: `children` entries carry a message, styled parts, a span and
    /// a full label array each.
    /// Bytes this diagnostic needs in the single output buffer, computed **exactly**.
    ///
    /// Every string term is `len + escaped_extra(..)` — the same measurement the writer's own
    /// scanner makes, taken one pass earlier instead of guessed.  The former `len * 2` placeholders
    /// were exact for quotes/backslashes but *half* the real cost for a C0 control (`\u00XX` is +5),
    /// so a control-dense message/help/label/suggestion reallocated mid-render: the "may still grow
    /// once" caveat, i.e. the single-allocation property only held for well-behaved inputs.  The
    /// per-object file-name terms were the same defect twice over — they booked the raw length once
    /// while the writer escapes it per span-shaped object, so a quote/C0-bearing 200-byte path
    /// under-reserved by ~`fname` per label, related error, child span and additional span.
    ///
    /// Every term saturates: the result feeds `reserve`, so the correct semantic for an absurd
    /// diagnostic is "huge", not a debug-build overflow panic.
    ///
    /// `capacity_is_exact_for_dirty_inputs` is the oracle — a random dirty corpus asserting
    /// `len <= estimate && capacity == estimate` — so drift between this function and the writer
    /// fails CI instead of silently reallocating.
    ///
    /// **Reopening condition for the structural alternative.**  Every drift class fixed here was
    /// repaired by re-deriving one hand-written constant, and the history shows how many turns that
    /// takes (~9 under-reservations, each found by the oracle rather than by a reader).  The
    /// structural answer is to run the writer once into a counting sink and reserve that count: the
    /// writer cannot disagree with itself, so there is no constant to drift.  This repository
    /// already has that shape — `short.rs`'s `FlattenSink` trait with its `FlatLen` sizing twin
    /// renders the same machine once into a counter and once into the buffer, byte-exactly.  It was
    /// not taken here because it doubles the write path: every `push_str`, escape scan and container
    /// write happens twice per diagnostic, which is a real cost against the current single pass.
    /// Reopen if a drift class ever escapes the corpus — i.e. a render reallocates without the dirty
    /// corpus going red — because at that point the hand-edited constants are no longer proven.
    /// The extra bytes `pretty` adds to the compact estimate.
    ///
    /// Per-element chrome: an indented key with its colon and space, an indented array element, and an
    /// indented closing brace.  Counting the elements the diagnostic actually carries keeps this
    /// proportional instead of a blanket multiplier, and it can only over-book (which costs bytes, not
    /// correctness) because pretty output is allowed to be larger than the compact estimate.
    fn pretty_overhead(diag: &Diagnostic<'_>, pf: &Prefetch<'_>) -> usize {
        // Count the top-level keys explicitly instead of folding them into a base constant.  The
        // former base of 8 had only ~2 keys of headroom under the `24·elements + 64` absorber, so
        // adding one top-level section silently broke the "can only over-book" claim — and pretty
        // mode is the one mode with no exactness oracle to catch it.  This is now a derived bound,
        // not an accidental one.
        let top_level_keys = 4usize // id, level, message, file
            + if diag.code().is_some() { 3 } else { 0 } // code, title, category
            + usize::from(!pf.primary.is_empty()) // span
            + usize::from(pf.primary.len() > 1) // additionalSpans
            + usize::from(!diag.labels().is_empty())
            + usize::from(!diag.related_errors.is_empty())
            + usize::from(!diag.suggestions().is_empty())
            + usize::from(!diag.children().is_empty())
            + usize::from(diag.help().is_some())
            + usize::from(diag.call_chain.as_ref().is_some_and(|c| !c.is_empty()));
        let elements = top_level_keys
            .saturating_add(diag.labels().len())
            .saturating_add(diag.suggestions().len())
            .saturating_add(diag.related_errors.len())
            .saturating_add(diag.children().len())
            // `additionalSpans` is one indented element per extra primary span; the old count
            // omitted it, so a diagnostic with enough extra spans reallocated in pretty mode (the
            // only mode with no exactness oracle).
            .saturating_add(pf.primary.len().saturating_sub(1))
            .saturating_add(diag.call_chain.as_ref().map_or(0, |c| c.entries().len()));
        24usize.saturating_mul(elements).saturating_add(64)
    }

    fn estimate_cap(diag: &Diagnostic<'_>, pf: &Prefetch<'_>) -> usize {
        // Digit margins (derived, not assumed): `label_element`'s fixed part is `101 + 2·d`
        // against a booked 130, so it holds through d ≤ 14; `span_object` is `60 + 2·d` against
        // 104 (d ≤ 22); the chain terms are similarly safe.  Display columns ≤ ~8× source bytes
        // and offsets are `u32`, so the first failing input is a ≥1.25 TB single-line source.
        // Escaped length of the file name: the writer emits it once at top level and once per
        // span-shaped object, so it is escaped once here and reused.
        let fname = pf.file_name_esc;
        // The writer resolves every span-shaped object's name through `Prefetch::name_for`, and
        // this mirrors it through `Prefetch::esc_for` — one resolved table shared by both passes,
        // so a foreign-span name can never be booked from one resolution and written from another.
        let anchor_file = pf.anchor_file;
        let anchor_name = pf.anchor_name;
        //   * a span-shaped object: `{start,end,line,column,file}` at 10-digit coordinates;
        //   * a label element: that plus `message` and `kind`.
        // The top-level `span` object is `{start,end,line,column}` and carries no file; the section
        // span objects add `file`.  Split so neither over-books the other.
        let span_object_core = 104usize;
        let span_object =
            |file: crate::ast::FileId| span_object_core.saturating_add(pf.esc_for(file));
        // One formula for both label paths: `130 + esc_for(file) + esc(message)`, where
        // `esc(message)` is `message.len() + escaped_extra(message)`.  The text length is the term
        // the top-level path used to drop — it booked `Prefetch`'s escape *delta* as if it were the
        // escaped length, so a label-heavy diagnostic under-reserved by the sum of its message
        // lengths and reallocated once or twice instead of landing in one allocation, while the
        // child path (which recomputed `esc`) was already right.  One closure, so there is no
        // second expression to forget.  The paths differ only in where the delta comes from: a
        // top-level label's was already scanned by `Prefetch::of` for the writer's
        // `push_json_str_with_extra`, a child label's is scanned here.  Hence `extra` is a
        // parameter and `len + extra` lives in exactly one place.
        let label_element = |file: crate::ast::FileId, message: &str, extra: usize| {
            130usize
                .saturating_add(pf.esc_for(file))
                .saturating_add(message.len())
                .saturating_add(extra)
        };
        // The message's escaped extra was already computed by `Prefetch::of` for the writer;
        // rescanning it here was the duplicate O(n) pass that field exists to prevent.
        let mut cap = 192usize
            .saturating_add(pf.message.len())
            .saturating_add(pf.message_esc)
            .saturating_add(fname)
            .saturating_add(64);
        // The top-level `span` object (`{start, end, line, column}`) had no term of its own until
        // the capacity pin caught it leaning on the 64-byte slack.  It carries **no `file` field**
        // (the file lives in the top-level `file` key and in the section span objects), so booking
        // `span_object` here over-reserved `esc_for(anchor)` on every spanned diagnostic.  `104` is
        // the file-free worst case (`{"start": <10>, "end": <10>, "line": <20>, "column": <20>}` =
        // 102), so the "computed exactly" claim holds without the inflation.
        if !pf.primary.is_empty() {
            cap = cap.saturating_add(span_object_core);
        }
        // The fixed part of a label element is ~94 bytes at 1-digit coordinates — the width the
        // original 96 was calibrated at — and ~130 at 10-digit offsets/coordinates, which a
        // minified-bundle-scale source reaches (8 digits covers 100 MB).  Booking the wide case costs
        // ~36 bytes per label and removes the reallocation the headline "one allocation" claim
        // promised.  `wide` is deliberately the *upper* bound, not a digit computation: the estimator
        // runs before the line index exists, so it cannot resolve line/column.
        // Resolved once by `Prefetch::of`; `resolve()` is a Fluent render for a
        // slug label, and the writer used to call it a second time.  The text and its escape delta
        // are the two halves of `esc(message)`, so the gesture is now a sum through the shared
        // `label_element` rather than a hand-written `130 + esc_for + extra` that read `extra` as
        // the whole escaped length.
        let label_bytes: usize = pf
            .labels
            .iter()
            .map(|(file, message, extra)| label_element(*file, message.as_ref(), *extra))
            .fold(0usize, |a, b| a.saturating_add(b));
        cap = cap.saturating_add(label_bytes);
        // The writer emits **nothing** for an empty code (`if let Some(code) && !code.code().is_empty()`,
        // matching `relatedErrors` and `short.rs`), so an empty code books zero here too.  Booking
        // the `+12` key term and the `+34` null term for `unknown("")` over-reserved 46 bytes and
        // falsified the "computed exactly" claim — in the harmless direction, which is why the
        // `capacity == estimate` oracle (it pins reserve, not inflation) could not see it.
        let code = diag.code().filter(|c| !c.code().is_empty());
        cap = cap.saturating_add(code.map_or(0, |c| esc(c.code()).saturating_add(12)));
        cap = cap.saturating_add(code.and_then(|c| c.entry()).map_or(0, |e| {
            esc(e.title)
                .saturating_add(32)
                // `"category": "…"` is emitted unconditionally for a registered code; it used
                // to ride on the title term's slack.  The key is fixed ASCII vocabulary, so its
                // byte length is its escaped length.
                .saturating_add(e.category.key().len())
                .saturating_add(14)
        }));
        // An unregistered non-empty code still writes `"title": null` and `"category": null`
        // (15 + 18 bytes); booking it explicitly keeps the base constant's slack from silently
        // becoming load-bearing in the `capacity == estimate` oracle.
        if code.is_some_and(|c| c.entry().is_none()) {
            cap = cap.saturating_add(34);
        }
        let suggestion_bytes: usize = diag
            .suggestions()
            .iter()
            .map(|s| {
                // Shape-independent: a single-part suggestion emits `span` + `replacement`, a grouped
                // one emits one object per part — either way the bytes are the fixed per-suggestion
                // overhead, the message, and one `span`+`replacement` pair per part.  Summing over
                // `parts()` keeps the `capacity == estimate` oracle from silently degrading to an
                // under-reservation for grouped suggestions.
                let mut bytes = 96usize.saturating_add(esc(&s.message));
                for part in s.parts() {
                    bytes = bytes
                        .saturating_add(span_object(part.span.file))
                        .saturating_add(esc(&part.replacement));
                }
                bytes
            })
            .fold(0usize, |a, b| a.saturating_add(b));
        cap = cap.saturating_add(suggestion_bytes);
        let related_bytes: usize = diag
            .related_errors
            .iter()
            .map(|r| {
                let mut bytes = 96usize.saturating_add(esc(&r.message));
                // `code` is a `{code, title?}` object: spelling escaped, registry title prose.
                if let Some(code) = r.code.as_ref().filter(|c| !c.code().is_empty()) {
                    bytes = bytes.saturating_add(esc(code.code())).saturating_add(16);
                }
                // A `label` is its own `{message, kind}` object.
                if let Some(label) = r.label.as_deref() {
                    bytes = bytes.saturating_add(esc(label)).saturating_add(24);
                }
                if let Some(sp) = r.span {
                    bytes = bytes.saturating_add(span_object(sp.file));
                }
                bytes
            })
            .fold(0usize, |a, b| a.saturating_add(b));
        cap = cap.saturating_add(related_bytes);
        cap = cap.saturating_add(diag.help().map_or(0, |h| esc(h).saturating_add(16)));
        // **One** traversal of `children()` with three accumulators.  The per-child section
        // constant, the `styledMessage` pieces and the children's own labels were three separate
        // passes over the same vector: nothing about the three terms interleaves, so the fold is one
        // loop instead of three (this module's own rule — the estimate must not be the only place
        // that does redundant work on the path it is sizing).
        let (children_extra, child_styled, child_labels) =
            diag.children()
                .iter()
                .fold((0usize, 0usize, 0usize), |(base, styled, labels), c| {
                    // The writer emits `"message"` for **every** child.  For a styled-only child
                    // (`message == None`) `plain_message()` derives it by concatenating the part
                    // contents, and `escaped_extra` is additive over concatenation — so the exact
                    // escaped length of the derived payload is the sum of the parts' escaped
                    // lengths, which the styled arm already computes.  The old `map_or(0, esc)`
                    // booked **zero** for that shape; the deficit was silently absorbed by the
                    // base-96 slack.
                    let (styled, plain_esc) = match c.styled_message.as_ref() {
                        None => (styled, 0usize),
                        // `{"text": "…", "highlighted": true}` is `len + extra + 34` per part,
                        // plus a `,` between parts and ~20 bytes of `"styledMessage": [`/`]`
                        // chrome once.
                        Some(parts) => {
                            let mut acc = styled.saturating_add(20);
                            let mut plain = 0usize;
                            for p in &parts.0 {
                                let extra = esc(&p.content);
                                acc = acc.saturating_add(extra).saturating_add(34);
                                plain = plain.saturating_add(extra);
                            }
                            (acc, plain)
                        }
                    };
                    let mut base = base
                        .saturating_add(96)
                        .saturating_add(c.message.as_deref().map_or(0, esc));
                    if c.message.is_none() {
                        base = base.saturating_add(plain_esc);
                    }
                    // A child with a span emits a span-shaped object (file + four offsets).
                    if let Some(sp) = c.span {
                        base = base.saturating_add(span_object(sp.file));
                    }
                    let labels = c.labels.iter().fold(labels, |acc, l| {
                        // Child labels are not hoisted in `Prefetch` (see `Prefetch::labels`), so
                        // this is the one label path that pays for its own escape scan.  Handing
                        // the delta to `label_element` — rather than the pre-escaped length — keeps
                        // the `len + extra` rule out of the call sites.
                        let message = l.message.resolve();
                        acc.saturating_add(label_element(
                            l.span.file,
                            &message,
                            escaped_extra(message.as_bytes()),
                        ))
                    });
                    (base, styled, labels)
                });
        cap = cap
            .saturating_add(children_extra)
            .saturating_add(child_styled)
            .saturating_add(child_labels);
        // `additionalSpans`: one span-shaped object per extra primary span.
        cap = pf
            .primary
            .iter()
            .skip(1)
            .fold(cap, |acc, sp| acc.saturating_add(span_object(sp.file)));
        // A spanned chain entry emits a `file`/`fileId` field **and** (when its coordinates
        // resolve) a `location` object carrying the escaped name again.  `flat_location` uses
        // `entry_file.unwrap_or(file_name)` — and `entry_file` is `None` exactly when the entry's
        // file is the anchor but the anchor has no resolvable display name.  Booking
        // `fname_for * 2` for that corner under-reserved by `esc(diag.file_name()) - 20`, i.e. it
        // broke the single-allocation guarantee for a ≥64-byte clean fallback name (or a short
        // C0-dense one).  Book the name the writer actually emits:
        cap.saturating_add(diag.call_chain.as_ref().map_or(0, |c| {
            c.entries()
                .iter()
                .map(|e| {
                    let mut bytes = 96usize.saturating_add(esc(&e.message));
                    if let Some(sp) = e.span {
                        // `file`/`fileId` books the resolved name (or the fileId literal).
                        let field_esc = pf.esc_for(sp.file);
                        // `location` repeats the name only when `anchor_linecol` succeeds; when it
                        // does, the emitted spelling is the entry's name, except in the unresolved
                        // anchor corner where the writer falls back to the top-level `file_name`.
                        let loc_esc = if Some(sp.file) == anchor_file && anchor_name.is_none() {
                            fname
                        } else {
                            field_esc
                        };
                        bytes = bytes
                            .saturating_add(field_esc)
                            .saturating_add(loc_esc)
                            .saturating_add(44);
                    }
                    bytes
                })
                .fold(0usize, |a, b| a.saturating_add(b))
        }))
    }

    /// Stream one diagnostic object into `out`.
    ///
    /// Fields are appended straight into the single output buffer in
    /// declaration order. The separator is written *before* each field, so a
    /// trailing comma is structurally impossible — no intermediate field
    /// list is needed to guarantee it.
    /// Render one diagnostic object at nesting level `LVL`.
    ///
    /// `LVL` is a const generic rather than a parameter because every caller
    /// uses a literal (2 for the batch array, 1 for a single object, 0 for the
    /// test fixture): as a const, `INDENTS[LVL]` is folded to the literal, so the
    /// per-field `push_str` sees a constant slice instead of a bounds-checked
    /// load.  It is a private inherent method, so this introduces no lifetime or
    /// trait parameter — nothing outside this module can observe the change.
    fn write_diagnostic<const LVL: usize>(
        &self,
        diag: &Diagnostic<'_>,
        cx: &RenderCtx<'_>,
        out: &mut String,
    ) {
        // Evaluated per monomorphization, i.e. **before** the index below can panic
        // and in release too.  The previous `debug_assert!` sat *after*
        // `INDENTS[LVL]`, so it could never fire: `LVL ≥ 6` died on the direct index
        // with a message naming no caller, and `LVL = 5` silently saturated
        // `indent(LVL + 1)` into a visually wrong (but valid) layout.
        const {
            assert!(
                LVL < INDENTS.len(),
                "write_diagnostic's LVL exceeds the nesting table"
            );
        }
        let ind = INDENTS[LVL];
        let ind1 = Self::indent(LVL + 1);
        // `{` sits at the *outer* indentation, so `}` aligns with it; the
        // fields sit one level deeper.
        let ind0 = INDENTS[LVL.saturating_sub(1)];
        // One binding for the two materializing accessors, shared by the estimate below and the
        // writer's own uses of them (message field, additional spans, the anchor assertion).
        let pf = Prefetch::of(diag);
        // Pretty mode indents every key and array element on top of a **compact-only** estimate
        // (~7 B per key, ~6 B per element, ~5 B per close), so a label-heavy diagnostic grew past the
        // reserve on every render.  The term is added here rather than inside `estimate_cap` because
        // the compact oracles assert `capacity == estimate`; over-booking only costs bytes.
        let mut cap = Self::estimate_cap(diag, &pf);
        if self.pretty {
            cap = cap.saturating_add(Self::pretty_overhead(diag, &pf));
        }
        out.reserve(cap);
        let mut obj = JsonContainer::object(out, &ind0, &ind, self.pretty);

        // Resolve the anchor source's line index once per diagnostic: the
        // span, additional-span, related-error and call-chain paths all need
        // it, and each `cx.line_index` call is an LRU probe (or, past the
        // cache capacity, a full rescan).  `anchor_file` is the file those
        // line/column values are resolved against — a span from any *other*
        // file must not be mapped through this index.
        // The anchor is the diagnostic's **first primary span**; `MultiSpan`
        // holds only primary spans (secondaries live in `labels`), so `first()`
        // is a primary by construction, and the top-level `file` field is
        // derived from the same span below — the coordinates and the file name
        // can therefore never name different files.
        // Two accessors for "the first span" meet here: the top-level `span` field and
        // the anchor file read `spans.first()`, while `additionalSpans` reads
        // `primary_ref()` and skips one — so the schema depends on the two agreeing.
        // `short.rs` pins the equivalence for its own use; this is the JSON side of the
        // same contract, and it is what keeps "`span` == `primary_ref()[0]`" true.
        debug_assert_eq!(
            diag.spans.first().as_ref(),
            pf.primary.first(),
            "spans.first() and primary_ref().first() are different spans — the JSON \
             section layout assumes one sorted view"
        );
        let anchor_file = pf.anchor_file;
        // One resolved table shared with `estimate_cap` (see `Prefetch::foreign_names`): the
        // estimator booked every span-shaped object's name from exactly this table, so a foreign
        // name can never be sized from one resolution and written from another — the drift class
        // the exactness oracle exists to catch is removed by construction, not by discipline.
        // Every span-shaped object below resolves through `pf.name_for` directly; a local
        // `let name_for = |file| pf.name_for(file)` forwarding closure only shadowed the method
        // name and cost a second thing to keep in sync with it.
        // Every coordinate consumer — the primary span, additional spans, related
        // errors, the call chain, *and* labels/suggestions/children — resolves its
        // `line`/`column` through `anchor_linecol`, which returns `None` unless
        // the span's file is the anchor file.  So `anchor_file.is_some()` is the
        // complete gate: no index is needed (or usable) without an anchor.  The
        // old four extra disjuncts only forced an O(n) line-index build for
        // diagnostics that could not consume it.
        //
        // Deliberate policy this implies: a diagnostic with labels but no primary
        // span gets **no coordinates anywhere**, even with a source attached,
        // because coordinates are anchored to the first primary span's file.
        let needs_index = anchor_file.is_some();
        // One `source()` call per diagnostic: every `anchor_linecol` site below
        // (primary span, additional spans, labels, relatedErrors, children,
        // children labels, suggestions, call chain) used to re-enter the
        // accessor, whose `debug_assert!`s are the natural place for caching or
        // metrics later.  `human.rs`/`short.rs` pin the same one-call contract.
        let src = diag.source();
        let idx = if needs_index {
            src.map(|s| cx.line_index(s))
        } else {
            None
        };

        // Stable identifier: computed from `(code, primary span, message)`
        // via FNV-1a so tools can dedupe/suppress across runs. Emitted
        // first so tools that read only the head of the object get it
        // without scanning the whole diagnostic.
        obj.key("id");
        obj.u64_hex(diag.stable_id());

        obj.key("level");
        obj.string_static(diag.level.as_str());

        obj.key("message");
        // Accessors, not field access: `message()`/`labels()`/… carry
        // `debug_assert!(kind.is_none() || humanized)` — a caller that
        // renders a kind-built diagnostic without humanizing it must fail
        // loudly in debug builds (with `""` message in release), not
        // silently emit a JSON document missing its data.  `spans` has no
        // assert and keeps direct access.
        obj.string_with_extra(&pf.message, pf.message_esc);

        // An empty code counts as absent, matching `relatedErrors` below (and `short.rs`): emitting
        // `"code": ""` would contradict the header contract "code is absent, not null, when a
        // diagnostic has no code at all".  `unknown("")` is the reachable shape.
        if let Some(code) = &diag.code
            && !code.code().is_empty()
        {
            obj.key("code");
            obj.string(code.code());
            if let Some(entry) = code.entry() {
                obj.key("title");
                obj.string(entry.title);
                obj.key("category");
                // Fixed ASCII vocabulary, reachable only for *registered* codes — unlike the `code`
                // field itself, which must stay scanned because unknown codes are untrusted.
                obj.string_static(entry.category.key());
            } else {
                // Stable schema: `title`/`category` are always present for a
                // coded diagnostic; an unregistered code yields `null` rather
                // than key absence, so consumers do not need two code paths.
                obj.key("title");
                obj.raw("null");
                obj.key("category");
                obj.raw("null");
            }
        }

        // file (stable machine-readable id; the human header shows it too).  Bound once and
        // reused by the `callChain` block below: every other flat-field renderer here pins the
        // "one accessor call per field" contract, and this one called `file_name()` twice.
        //
        // The name and its escape delta come from the shared `Prefetch` table, so the writer
        // does not re-scan the string the estimator already scanned — and the two passes
        // cannot disagree about which name is being written.
        let file_name = pf.file_name;
        obj.key("file");
        obj.string_with_extra(file_name, pf.file_name_esc.saturating_sub(file_name.len()));

        // span (+ 1-based line/column when the source is attached)
        if let Some(span) = diag.spans.first() {
            obj.key("span");
            {
                let mut sp = JsonContainer::compact_object(&mut *obj.out);
                sp.key("start");
                sp.u32(span.start);
                sp.key("end");
                sp.u32(span.end);
                if let Some((line, col)) = anchor_linecol(idx.as_ref(), src, anchor_file, span) {
                    sp.key("line");
                    sp.u64(line);
                    sp.key("column");
                    sp.u64(col);
                }
                sp.close();
            }
        }

        // Additional primary spans beyond the first are currently dropped by
        // the singular `span` above; surface them so multi-location
        // diagnostics are not silently truncated in the machine format.
        // Borrowed view — one pointer, no per-diagnostic `Vec` clone (mirrors
        // the HTML renderer).
        let all_spans = &pf.primary;
        if all_spans.len() > 1 {
            obj.key("additionalSpans");
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for sp in all_spans.iter().skip(1) {
                arr.element();
                let o = &mut *arr.out;
                o.push('{');
                // `start` is the first field of this object, so it takes the **no-separator**
                // form `flat_key0`; reordering the block (file moved to last, matching the five
                // sibling sections) left the first-field helper on a later field and the
                // first field on the separator form — invalid JSON, caught by the kitchen-sink
                // snapshot's validity assert rather than by a bytes diff.
                flat_key0(o, "start");
                super::fmt::push_u32(o, sp.start);
                flat_key(o, "end");
                super::fmt::push_u32(o, sp.end);
                if let Some((line, col)) = anchor_linecol(idx.as_ref(), src, anchor_file, *sp) {
                    flat_key(o, "line");
                    super::fmt::push_uint(o, line);
                    flat_key(o, "column");
                    super::fmt::push_uint(o, col);
                }
                // Every additional span carries its owning file, mirroring
                // `labels`/`relatedErrors`; a bare {start,end} cannot be placed by a machine
                // consumer.  Emitted **last**, like those five siblings: JSON objects are
                // unordered semantically, but the header contract promises these sections share
                // one shape, and a consumer with a single `parse_span_object` should not meet two
                // orderings.
                match pf.name_for(sp.file) {
                    Some(name) => {
                        flat_key(o, "file");
                        Self::push_json_str(o, name);
                    }
                    None => {
                        flat_key(o, "fileId");
                        super::fmt::push_u32(o, sp.file.as_u32());
                    }
                }
                o.push('}');
            }
            arr.close();
        }

        // labels
        if !diag.labels().is_empty() {
            obj.key("labels");
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for (lbl, (_, msg, msg_esc)) in diag.labels().iter().zip(pf.labels.iter()) {
                arr.element();
                // Flat `{"k": v, …}` element: bytes pushed directly, no
                // per-element `JsonContainer` frame (see `flat_key0`).
                let o = &mut *arr.out;
                o.push('{');
                flat_key0(o, "start");
                super::fmt::push_u32(o, lbl.span.start);
                flat_key(o, "end");
                super::fmt::push_u32(o, lbl.span.end);
                // Resolved coordinates, same policy as every other section
                // (`anchor_linecol`): a consumer must not have to reimplement
                // offset → line mapping per section, and it must not have to
                // handle "absent" and "clamped" as separate cases.
                if let Some((line, col)) = anchor_linecol(idx.as_ref(), src, anchor_file, lbl.span)
                {
                    flat_key(o, "line");
                    super::fmt::push_uint(o, line);
                    flat_key(o, "column");
                    super::fmt::push_uint(o, col);
                }
                // Resolve the label's `FileId` to the same file-name string the
                // top-level `file` field uses; the numeric `FileId` is
                // process-local and must not leak into stable output.  Only an
                // unresolvable foreign file falls back to the id, under a
                // distinctly-named key.
                match pf.name_for(lbl.span.file) {
                    Some(name) => {
                        flat_key(o, "file");
                        Self::push_json_str(o, name);
                    }
                    None => {
                        flat_key(o, "fileId");
                        super::fmt::push_u32(o, lbl.span.file.as_u32());
                    }
                }
                flat_key(o, "message");
                Self::push_json_str_with_extra(o, msg.as_ref(), *msg_esc);
                flat_key(o, "kind");
                Self::push_json_str_static(o, crate::diagnostics::annotation_kind_name(lbl.kind));
                o.push('}');
            }
            arr.close();
        }

        // related errors (code, message, span) — one entry per `RelatedError`.
        if !diag.related_errors.is_empty() {
            obj.key("relatedErrors");
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for rel in &diag.related_errors {
                arr.element();
                let o = &mut *arr.out;
                o.push('{');
                // `first` must be tracked *around* the label block.  The label is
                // the first field whenever present, and emitting it with
                // `flat_key` wrote a leading `, ` while leaving `first` stale, so
                // the following field omitted its comma:
                // `{, "label": …"file": …}` — invalid JSON for every related
                // error carrying a label.
                let mut first = true;
                // `RelatedError::label` is retained precisely for backends like
                // this one (the human renderer shows only message/code).
                //
                // Shape: `{"message": …}`, **not** a `labels[]` element — the
                // field carries no span, so there are no `start`/`end`/`line`/
                // `column`/`kind` to reuse, and the old comment's "a consumer
                // reuses one parser" was simply wrong.  The object (rather than a
                // bare string) keeps room for a future `code`/`kind` without a
                // wire break; `suggestions[].message` stays a bare string for the
                // same reason it always was (there is nothing to nest under it).
                // Absent optionals stay omitted.
                if let Some(lbl) = rel.label.as_ref() {
                    flat_key_dyn(o, &mut first, "label");
                    o.push('{');
                    flat_key0(o, "message");
                    Self::push_json_str(o, lbl);
                    o.push('}');
                }
                // Whether the two sibling arrays are concerned, a related
                // error can point into a *different* file; name it (matching
                // `labels`/`callChain`) instead of emitting a bare span the
                // consumer cannot place.
                // Absent optionals are *omitted*, never `null`.  That is the
                // convention every other nested optional field already uses
                // (`suggestions[].span`/`replacement`, `children[].span`,
                // `callChain[].span`) and what the header contract states, so a
                // consumer needs exactly one "missing" test per section.  An
                // empty code counts as absent, matching `short.rs`, which drops
                // it rather than rendering `error[]`.
                // No element-level `file`/`fileId`: the identity belongs **only**
                // inside the span object below, as it already does for `labels`,
                // `additionalSpans`, `suggestions[].span` and `children[].labels`.
                // The element-level copy existed only when a span existed (so it never
                // named a file the span did not), cost ~`file.len()+10` bytes per
                // related error, and was one more divergence for a consumer with one
                // generic `parse_span_object` to special-case.
                if let Some(c) = rel.code.as_ref().filter(|c| !c.code().is_empty()) {
                    flat_key_dyn(o, &mut first, "code");
                    Self::push_json_str(o, c.code());
                }
                flat_key_dyn(o, &mut first, "message");
                Self::push_json_str(o, &rel.message);
                match rel.span.as_ref() {
                    Some(sp) => {
                        flat_key(o, "span");
                        o.push('{');
                        flat_key0(o, "start");
                        super::fmt::push_u32(o, sp.start);
                        flat_key(o, "end");
                        super::fmt::push_u32(o, sp.end);
                        // Free when the anchor's source is attached *and*
                        // the span belongs to that same file (the common
                        // same-file case); a foreign span's offsets would
                        // otherwise be mapped through the wrong buffer.
                        if let Some((line, col)) =
                            anchor_linecol(idx.as_ref(), src, anchor_file, *sp)
                        {
                            flat_key(o, "line");
                            super::fmt::push_uint(o, line);
                            flat_key(o, "column");
                            super::fmt::push_uint(o, col);
                        }
                        // The file identity belongs *inside* the span object, as
                        // it already does for `labels`, `additionalSpans`,
                        // `suggestions[].span` and `children[].labels`.  It used
                        // to sit only at the element level, so a consumer with one
                        // generic `parse_span_object` had to special-case this one
                        // section — the redundancy costs ~20 bytes per related
                        // error and buys one parse path for every `*.span`.
                        match pf.name_for(sp.file) {
                            Some(name) => {
                                flat_key(o, "file");
                                Self::push_json_str(o, name);
                            }
                            None => {
                                flat_key(o, "fileId");
                                super::fmt::push_u32(o, sp.file.as_u32());
                            }
                        }
                        o.push('}');
                    }
                    None => {}
                }
                o.push('}');
            }
            arr.close();
        }

        // Child diagnostics carry user-visible notes/help (including styled
        // type/name highlights); machine consumers must see them too.
        if !diag.children().is_empty() {
            obj.key("children");
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for child in diag.children() {
                arr.element();
                let o = &mut *arr.out;
                o.push('{');
                flat_key0(o, "level");
                Self::push_json_str_static(o, child.level.as_str());
                flat_key(o, "message");
                let plain = child.plain_message();
                Self::push_json_str(o, plain.as_ref());
                if let Some(styled) = &child.styled_message {
                    flat_key(o, "styledMessage");
                    o.push('[');
                    for (i, part) in styled.0.iter().enumerate() {
                        if i > 0 {
                            o.push(',');
                        }
                        o.push('{');
                        flat_key0(o, "text");
                        Self::push_json_str(o, part.content.as_ref());
                        flat_key(o, "highlighted");
                        o.push_str(
                            if matches!(
                                part.style,
                                crate::diagnostics::StringPartStyle::Highlighted
                            ) {
                                "true"
                            } else {
                                "false"
                            },
                        );
                        o.push('}');
                    }
                    o.push(']');
                }
                if let Some(sp) = child.span {
                    flat_key(o, "span");
                    o.push('{');
                    flat_key0(o, "start");
                    super::fmt::push_u32(o, sp.start);
                    flat_key(o, "end");
                    super::fmt::push_u32(o, sp.end);
                    if let Some((line, col)) = anchor_linecol(idx.as_ref(), src, anchor_file, sp) {
                        flat_key(o, "line");
                        super::fmt::push_uint(o, line);
                        flat_key(o, "column");
                        super::fmt::push_uint(o, col);
                    }
                    match pf.name_for(sp.file) {
                        Some(name) => {
                            flat_key(o, "file");
                            Self::push_json_str(o, name);
                        }
                        None => {
                            flat_key(o, "fileId");
                            super::fmt::push_u32(o, sp.file.as_u32());
                        }
                    }
                    o.push('}');
                }
                if !child.labels.is_empty() {
                    flat_key(o, "labels");
                    o.push('[');
                    for (i, lbl) in child.labels.iter().enumerate() {
                        if i > 0 {
                            o.push(',');
                        }
                        o.push('{');
                        flat_key0(o, "start");
                        super::fmt::push_u32(o, lbl.span.start);
                        flat_key(o, "end");
                        super::fmt::push_u32(o, lbl.span.end);
                        if let Some((line, col)) =
                            anchor_linecol(idx.as_ref(), src, anchor_file, lbl.span)
                        {
                            flat_key(o, "line");
                            super::fmt::push_uint(o, line);
                            flat_key(o, "column");
                            super::fmt::push_uint(o, col);
                        }
                        match pf.name_for(lbl.span.file) {
                            Some(name) => {
                                flat_key(o, "file");
                                Self::push_json_str(o, name);
                            }
                            None => {
                                flat_key(o, "fileId");
                                super::fmt::push_u32(o, lbl.span.file.as_u32());
                            }
                        }
                        flat_key(o, "message");
                        Self::push_json_str(o, &lbl.message.resolve());
                        flat_key(o, "kind");
                        Self::push_json_str_static(
                            o,
                            crate::diagnostics::annotation_kind_name(lbl.kind),
                        );
                        o.push('}');
                    }
                    o.push(']');
                }
                o.push('}');
            }
            arr.close();
        }

        // help
        if let Some(help) = diag.help() {
            obj.key("help");
            obj.string(help);
        }

        // suggestions
        if !diag.suggestions().is_empty() {
            obj.key("suggestions");
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for sug in diag.suggestions() {
                arr.element();
                let o = &mut *arr.out;
                o.push('{');
                flat_key0(o, "message");
                Self::push_json_str(o, &sug.message);
                flat_key(o, "applicability");
                Self::push_json_str_static(
                    o,
                    crate::diagnostics::applicability_name(sug.applicability),
                );
                flat_key(o, "style");
                Self::push_json_str_static(o, crate::diagnostics::suggestion_style_name(sug.style));
                // A machine consumer that wants to apply the fix needs the
                // edit itself, which the model already carries.  Emit the span
                // (using the same file/fileId convention as labels) and the
                // replacement text; both are optional by design.
                // A **grouped** suggestion (several parts, applied atomically) emits one object per
                // part under `parts`; that is rustc's JSON shape and what a `rustfix`-style consumer
                // reconstructs atomic groups from.  A single-part suggestion keeps emitting exactly
                // the bytes it always did (`span` … `replacement`), so no existing consumer changes.
                // (`research/suggestion-parts/DESIGN.md` §6.)
                let parts = sug.parts();
                if parts.len() > 1 {
                    flat_key(o, "parts");
                    o.push('[');
                    for (k, part) in parts.iter().enumerate() {
                        if k > 0 {
                            o.push(',');
                        }
                        o.push('{');
                        flat_key0(o, "start");
                        super::fmt::push_u32(o, part.span.start);
                        flat_key(o, "end");
                        super::fmt::push_u32(o, part.span.end);
                        if let Some((line, col)) =
                            anchor_linecol(idx.as_ref(), src, anchor_file, part.span)
                        {
                            flat_key(o, "line");
                            super::fmt::push_uint(o, line);
                            flat_key(o, "column");
                            super::fmt::push_uint(o, col);
                        }
                        match pf.name_for(part.span.file) {
                            Some(name) => {
                                flat_key(o, "file");
                                Self::push_json_str(o, name);
                            }
                            None => {
                                flat_key(o, "fileId");
                                super::fmt::push_u32(o, part.span.file.as_u32());
                            }
                        }
                        flat_key(o, "replacement");
                        Self::push_json_str(o, &part.replacement);
                        o.push('}');
                    }
                    o.push(']');
                } else {
                    if let Some(sp) = sug.span() {
                        flat_key(o, "span");
                        o.push('{');
                        flat_key0(o, "start");
                        super::fmt::push_u32(o, sp.start);
                        flat_key(o, "end");
                        super::fmt::push_u32(o, sp.end);
                        if let Some((line, col)) =
                            anchor_linecol(idx.as_ref(), src, anchor_file, sp)
                        {
                            flat_key(o, "line");
                            super::fmt::push_uint(o, line);
                            flat_key(o, "column");
                            super::fmt::push_uint(o, col);
                        }
                        match pf.name_for(sp.file) {
                            Some(name) => {
                                flat_key(o, "file");
                                Self::push_json_str(o, name);
                            }
                            None => {
                                flat_key(o, "fileId");
                                super::fmt::push_u32(o, sp.file.as_u32());
                            }
                        }
                        o.push('}');
                    }
                    if let Some(replacement) = sug.replacement() {
                        flat_key(o, "replacement");
                        Self::push_json_str(o, replacement);
                    }
                }
                o.push('}');
            }
            arr.close();
        }

        // call chain — each entry carries its kind, the user message, and
        // (when a source is available and the entry has a span) its
        // file:line:col location, matching the terminal renderer.
        if let Some(chain) = &diag.call_chain
            && !chain.is_empty()
        {
            obj.key("callChain");
            // The hoisted anchor index (resolved once above) serves every
            // entry: a batch of M diagnostics with a call chain over one
            // n-byte source would otherwise pay O(M·n).
            let mut arr = JsonContainer::array(&mut *obj.out, &ind1, &ind, self.pretty);
            for entry in chain.entries() {
                arr.element();
                // At most three parts (label, kind, location), streamed
                // straight into the output buffer.
                let o = &mut *arr.out;
                o.push('{');
                flat_key0(o, "label");
                Self::push_json_str(o, &entry.message);
                flat_key(o, "kind");
                Self::push_json_str_static(
                    o,
                    crate::diagnostics::chain_entry_kind_name(entry.kind),
                );
                // a chain entry pointing into a foreign file must carry
                // that file's identity; otherwise its location is silently
                // dropped and a JSON consumer cannot place it.
                if let Some(span) = entry.span {
                    // Resolve the entry's owning file name *once* and use it for
                    // both the `file`/`fileId` field and `location`.  In the
                    // common case that keeps a single object from naming two
                    // different files; the one exception is "the entry is in the
                    // anchor file but the anchor has no resolvable display name",
                    // where `file` degrades to `fileId` while `location` uses the
                    // hoisted fallback name — the coordinates are still right,
                    // and `call_chain_location_falls_back_when_anchor_is_unresolvable`
                    // pins that branch rather than letting the claim stand as an
                    // absolute.
                    let entry_file = pf.name_for(span.file);
                    match entry_file {
                        Some(name) => {
                            flat_key(o, "file");
                            Self::push_json_str(o, name);
                        }
                        None => {
                            flat_key(o, "fileId");
                            super::fmt::push_u32(o, span.file.as_u32());
                        }
                    }
                    if let Some((line, col)) = anchor_linecol(idx.as_ref(), src, anchor_file, span)
                    {
                        // Numeric fields a consumer can parse without splitting
                        // a composite string: file names may contain `:`
                        // (Windows drives, `ns::item`), which made `location`
                        // ambiguous.
                        flat_key(o, "line");
                        super::fmt::push_uint(o, line);
                        flat_key(o, "column");
                        super::fmt::push_uint(o, col);
                        flat_key(o, "location");
                        flat_location(o, entry_file.unwrap_or(file_name), line, col);
                    }
                }
                o.push('}');
            }
            arr.close();
        }

        obj.close();
    }
}

/// Inline flat-object emission for compact array elements.
///
/// The `labels` / `relatedErrors` / `suggestions` / `callChain` elements are
/// flat `{"k": v, …}` objects; pushing their bytes directly into the output
/// buffer (instead of constructing a [`JsonContainer::compact_object`] frame
/// per element) drops the per-element `sep`/`first`/`pretty` bookkeeping from
/// exactly the loops that scale with label/related/suggestion count.  The
/// byte shapes are pinned identical to `compact_object` (`"` + key +
/// `": "`, `", "` separators) — the JSON snapshots hold this.
#[inline]
fn flat_key(out: &mut String, key: &str) {
    // One reserve for `key` plus the punctuation, so the pushes below do not
    // each re-check capacity; this runs once per field of every related error,
    // label and suggestion.  `", \"" (3) + key + "\": " (3)` is `key.len() + 6`:
    // the old `+ 5` under-reserved by one byte, so the final `push_str` still
    // re-checked capacity — exactly the invariant this reserve exists to hold.
    out.reserve(key.len() + 6);
    // One `push_str` for `, "` instead of two: these run ~8x per label /
    // related error / suggestion, so the saved capacity check is not noise.
    out.push_str(", \"");
    out.push_str(key);
    out.push_str("\": ");
}

/// Like [`flat_key`] / [`flat_key0`], choosing the separator from a running
/// `first` flag.
///
/// The manual `if first { flat_key0 } else { flat_key }` pattern had to be
/// threaded through every optional field of the related-error object, and it
/// already produced invalid JSON once (`{, "label": …}`): the flag update and
/// the key emission were two edits at each site.  One call site per field makes
/// that impossible; `flat_key`/`flat_key0` remain for the fields whose position
/// is statically known.
#[inline]
fn flat_key_dyn(out: &mut String, first: &mut bool, key: &str) {
    if *first {
        *first = false;
        flat_key0(out, key);
    } else {
        flat_key(out, key);
    }
}

/// First field of a flat object: no separator (the `{` was just pushed).
#[inline]
fn flat_key0(out: &mut String, key: &str) {
    // One reserve for `key` plus the punctuation, so the pushes below do not
    // each re-check capacity; this runs once per field of every related error,
    // label and suggestion.
    // `"` (1) + key + `": "` (3) == key.len() + 4 for the
    // leading-quote form; the `, "` variant needs one more.
    out.reserve(key.len() + 4);
    out.push_str("\"");
    out.push_str(key);
    out.push_str("\": ");
}

/// `push_json_str`-shaped helper for the inline flat-object path.
fn flat_location(out: &mut String, file: &str, line: u64, col: u64) {
    // One reserve for `"file:line:col"`.  The fixed part is `"` + `:` + up to 20 digits + `:` +
    // up to 20 digits + `"` = 44 for u64-scale values.  `file.len() + 44` is **exact** for a
    // clean name; a dirty name's growth belongs to `push_json_escaped_str`, which reserves its
    // own escaped length exactly.  The old `2 * len` was neither an exact reserve nor a bound (a
    // C0-dense path escapes up to 6 bytes per input byte) — it did no work in either direction.
    out.reserve(file.len().saturating_add(44));
    out.push('"');
    // An **empty** file omits the colon entirely (`"3:5"`), never `":3:5"`: a consumer
    // splitting this field on ':' must not meet an empty leading component.  The `is_empty`
    // guard below is what keeps that true, and this note pins the shape as deliberate rather
    // than incidental.
    if !file.is_empty() {
        push_json_escaped_str(out, file);
        out.push(':');
    }
    super::fmt::push_uint(out, line);
    out.push(':');
    super::fmt::push_uint(out, col);
    out.push('"');
}

/// Streams one JSON container (object or array) into a single buffer.
///
/// Structural characters — separators, newlines, indentation, the closing
/// bracket — are written as elements are appended, so serializing a
/// diagnostic costs exactly one allocation (the output `String`) regardless
/// of how many fields, labels or suggestions it carries: nothing is
/// collected into a `Vec`, and no value is ever formatted twice.
struct JsonContainer<'a> {
    out: &'a mut String,
    /// Separator written before every element but the first.
    ///
    /// The rule is **per container kind**, not per mode: `object`/`array` always use `","`
    /// (the pretty newline carries the spacing, and a bare `,` matches serde's compact
    /// convention), while the `", "` spelling is owned by `compact_object`/`flat_key*` for the
    /// single-line `{"k": v, …}` helpers.  So the two spellings coexist by design; this field
    /// documents which container is which.
    sep: &'static str,
    /// Indentation written before each element in pretty mode.
    elem_ind: &'a str,
    /// Indentation written before the closing bracket in pretty mode.
    close_ind: &'a str,
    pretty: bool,
    first: bool,
    close: char,
    /// Set by [`Self::close`]; the `Drop` tripwire fires if a container is
    /// dropped without closing, so an early `return` cannot silently emit
    /// invalid JSON (the "bracket always closed" invariant, mirroring the
    /// separator-before-field invariant that is structural).
    closed: bool,
    /// Buffer length right after the last [`Self::key`] was written: the position
    /// a value must appear at.  `Drop` compares against `out.len()`, so a key left
    /// without a value auto-closes as `"x": null` instead of the invalid `"x": }`.
    ///
    /// A position marker rather than a `pending: bool` so no value method has to
    /// cooperate: any value write appends bytes, so equality alone answers it and a
    /// missed method cannot desynchronise the flag.
    ///
    /// **Soundness condition:** every value method appends at least one byte (`u64` ≥ 1
    /// digit, `string` ≥ 2 quotes, `raw("")` degrades to `null`; `u64`/`u32`/`u64_hex`
    /// deliberately never clear the marker).  A new value method that can write zero
    /// bytes must clear this marker itself, or `"key": }` corruption returns.
    pending_value_at: Option<usize>,
    /// `(slot_start, truncate_to, was_first)` for the most recent [`Self::element`].
    ///
    /// `slot_start` is the buffer length immediately after the separator/indent of that
    /// element; `truncate_to` is the length before the separator (the position to restore if
    /// the element never received content); `was_first` restores [`Self::first`] so a later
    /// element/close still lays out correctly.  A container dropped or closed with
    /// `out.len() == slot_start` has an empty trailing element; truncating it removes the
    /// dangling separator that used to leave `[…,]` / `{…,}` on the wire.  Any real element
    /// content appends bytes, invalidating the mark exactly.
    element_mark: Option<(usize, usize, bool)>,
}

impl<'a> JsonContainer<'a> {
    /// `{` … `}` whose fields sit at `field_ind` and whose `}` aligns with
    /// the `{` at `open_ind` — standard pretty-printer layout (`{` at column
    /// 0, fields at column 2, `}` at column 0), instead of the old shape
    /// where `}` sat at the fields' indentation, two columns right of `{`.
    /// Valid JSON either way; this matches every other pretty-printer.
    fn object(out: &'a mut String, open_ind: &'a str, field_ind: &'a str, pretty: bool) -> Self {
        // The brace sits at `open_ind` so a diagnostic inside an array is
        // indented (standard pretty layout); compact mode writes no indent.
        if pretty {
            out.push_str(open_ind);
        }
        out.push('{');
        Self {
            out,
            sep: ",",
            elem_ind: field_ind,
            close_ind: open_ind,
            pretty,
            first: true,
            close: '}',
            closed: false,
            pending_value_at: None,
            element_mark: None,
        }
    }

    /// `[` … `]` whose elements sit at `elem_ind` and whose bracket closes at
    /// `close_ind`.
    ///
    /// **No `open_ind` before `[` (unlike [`Self::object`]), and that asymmetry is deliberate.**
    /// `object`'s leading `open_ind` is for containers that *are* array elements (the batch
    /// array's diagnostic objects), whose brace must sit on its own indented line.  Every `array`
    /// caller opens immediately after an `obj.key("…")` write, which already emitted the newline
    /// plus the element indent — pushing `open_ind` here would double it.  A future "symmetrize
    /// the constructors" cleanup would only break pretty layout (validity oracles still pass), so
    /// the reason is recorded rather than left to be rediscovered.
    fn array(out: &'a mut String, elem_ind: &'a str, close_ind: &'a str, pretty: bool) -> Self {
        out.push('[');
        Self {
            out,
            sep: ",",
            elem_ind,
            close_ind,
            pretty,
            first: true,
            close: ']',
            closed: false,
            pending_value_at: None,
            element_mark: None,
        }
    }

    /// `{"k": v, "k": v}` — always compact: array elements render as one
    /// line each regardless of the pretty setting (matching the previous
    /// per-item output exactly).
    #[must_use]
    fn compact_object(out: &'a mut String) -> Self {
        out.push('{');
        Self {
            out,
            sep: ", ",
            elem_ind: "",
            close_ind: "",
            pretty: false,
            first: true,
            close: '}',
            closed: false,
            pending_value_at: None,
            element_mark: None,
        }
    }

    /// Roll back a trailing element that received no content.
    ///
    /// [`Self::element`] writes its separator (and pretty indent) before the value arrives, so
    /// a container closed or dropped right after `element()` used to ship `[…,]` / `{…,}` — the
    /// last documented route to invalid JSON.  The mark records the slot start, so
    /// `out.len() == slot_start` proves no value was written; truncating to `truncate_to`
    /// removes exactly that separator/indent, and `was_first` restores the layout state.
    fn truncate_empty_element(&mut self) {
        if let Some((slot_start, truncate_to, was_first)) = self.element_mark.take()
            && self.out.len() == slot_start
        {
            self.out.truncate(truncate_to);
            self.first = was_first;
        }
    }

    /// Emit `null` for a key written without a value.
    ///
    /// Called from both `close()` and `Drop`: repairing only in `Drop` meant
    /// `close()` (which sets `closed = true` and so silences the tripwire) was the
    /// one exit path where a dangling key shipped as `"x": }`.
    fn repair_pending(&mut self) {
        if self.has_dangling_key() {
            self.out.push_str("null");
            self.pending_value_at = None;
        }
    }

    /// Whether a key was written **without a value**.
    ///
    /// A key's value mark is the buffer length right after the key, and every
    /// value write appends bytes — so "the buffer is still at the mark" *is*
    /// "the value never arrived".  One predicate for the three sites that ask:
    /// the byte booking in [`Self::key`], the repair in [`Self::element`] and
    /// the repair in [`Self::repair_pending`].  They used to each re-derive
    /// the comparison from the mark, so a change to the mark's meaning would
    /// have to land in three places.
    #[inline]
    fn has_dangling_key(&self) -> bool {
        self.pending_value_at.is_some_and(|mark| self.out.len() == mark)
    }

    /// Consume the value mark, reporting whether it was **dangling**.
    ///
    /// The mark is consumed either way: a value that arrived leaves the mark
    /// stale-but-false, and clearing it is what keeps the next [`Self::key`]
    /// from booking a repair it does not need.
    fn take_dangling(&mut self) -> bool {
        match self.pending_value_at.take() {
            Some(mark) => self.out.len() == mark,
            None => false,
        }
    }

    /// Begin the next element: separator first, then (in pretty mode) the
    /// newline and indentation.
    fn element(&mut self) {
        // Roll back a *preceding* element that never received content: two `element()` calls in a
        // row would otherwise overwrite `element_mark`, leave the first separator in place, and
        // emit `[…,x]`.  Unreachable today (every call site writes content immediately), but this
        // makes the invariant structural instead of call-site-maintained.
        self.truncate_empty_element();
        // Repair first: `key("x")` followed by another `key(..)`/`element()` would
        // otherwise write the separator and make `out.len() > mark`, after which no
        // repair path can fire and the stream is invalid.  One well-predicted
        // branch on a path that already does several `push_str`s.
        if self.take_dangling() {
            // Only a *dangling* key is repaired: the flat helpers write their
            // value straight into `out` without clearing the marker, so any bytes
            // after the mark mean the value did arrive.
            self.out.push_str("null");
        }
        let truncate_to = self.out.len();
        let was_first = self.first;
        if self.first {
            self.first = false;
        } else {
            self.out.push_str(self.sep);
        }
        if self.pretty {
            self.out.push('\n');
            self.out.push_str(self.elem_ind);
        }
        // Recorded *after* the separator/indent, so `out.len() == slot_start` at close/drop
        // proves the element never received content — see `truncate_empty_element`.
        self.element_mark = Some((self.out.len(), truncate_to, was_first));
    }

    /// Begin an object field: [`element`](Self::element) plus `"key": `.
    fn key(&mut self, key: &str) {
        // A key is an **object** field by construction: the array containers
        // (`JsonContainer::array`) never call this, so a `key` on an array
        // would emit `"k": ` inside a `[…]` — invalid JSON.  The check is
        // structural (the container's own close bracket), so it cannot drift
        // from the container's shape.
        debug_assert_eq!(
            self.close, '}',
            "JsonContainer::key was called on an array container — a key is an object field"
        );
        // One reserve covering **everything this call pushes**: `element()`'s separator, newline and
        // element indent plus this field's `"key": `.  The old shape reserved only the field's bytes
        // *after* `element()` had already pushed its own, so those pushes each re-checked capacity —
        // and its comment rationalized the gap instead of closing it.  `key()` runs ~15 times per
        // diagnostic, which is exactly why the arithmetic belongs here.
        let prefix = if self.first { 0 } else { self.sep.len() }
            + if self.pretty {
                1 + self.elem_ind.len()
            } else {
                0
            };
        // `element()` also repairs a *dangling* previous key by writing `null` (4 bytes) before its
        // own separator, and it decides that from the position marker — so the same test here is
        // the exact byte count, not an over-booking.  Without it that repair was the one push on
        // this path outside the reserve, i.e. the one way `key()` could still reallocate after its
        // own "everything this call pushes" rule.
        let repair = if self.has_dangling_key() { 4 } else { 0 };
        self.out.reserve(prefix + key.len() + 4 + repair);
        self.element();
        self.out.push('"');
        self.out.push_str(key);
        self.out.push_str("\": ");
        self.pending_value_at = Some(self.out.len());
    }

    /// Value: a JSON string literal.
    fn string(&mut self, s: &str) {
        JsonRenderer::push_json_str(self.out, s);
    }

    /// Value: a JSON string literal whose escaped extra the caller already computed.
    fn string_with_extra(&mut self, s: &str, extra: usize) {
        JsonRenderer::push_json_str_with_extra(self.out, s, extra);
    }

    /// Value: a JSON string literal from a fixed vocabulary word (see
    /// [`JsonRenderer::push_json_str_static`]) — no escape scan.
    fn string_static(&mut self, s: &str) {
        JsonRenderer::push_json_str_static(self.out, s);
    }

    /// Value: pre-rendered JSON (`null`, a small inline object, …).
    fn raw(&mut self, s: &str) {
        // A zero-byte payload would leave `"key": }` on the wire because the
        // position marker assumes every value write appends bytes (`string`
        // writes ≥ 2, `u64` ≥ 1, `u64_hex` ≥ 18).  Degrade to `null` — the same
        // repair the `Drop` tripwire applies — and keep it loud in debug.
        if s.is_empty() {
            debug_assert!(false, "raw(\"\") would emit `\"key\": }}`; emitting null");
            // `null` is four bytes; a degraded path should not force a reallocation either.
            self.out.reserve(4);
            self.out.push_str("null");
        } else {
            self.out.push_str(s);
        }
        self.pending_value_at = None;
    }

    /// Value: a bare `u64` (JSON number) — no quoting, no `core::fmt`.
    fn u64(&mut self, n: u64) {
        super::fmt::push_uint(self.out, n);
    }

    /// Value: a bare `u32` (JSON number) — itoa's dedicated `u32` path.
    ///
    /// Span offsets are `u32`; widening them to `u64` first forced the `u64` formatter for a
    /// value that can never need its range.
    fn u32(&mut self, n: u32) {
        super::fmt::push_u32(self.out, n);
    }

    /// Value: a JSON string literal `"0x{:016x}"` — the stable diagnostic id.
    fn u64_hex(&mut self, n: u64) {
        // `"0x` (3 bytes) + 16 hex digits + `"` (1) is exactly **20** bytes.  This said 18 —
        // `"` and `0`/`x` counted as two — so after the prefix only 15 bytes of headroom
        // remained and `push_hex64`'s own `reserve(16)` forced an amortized growth: the exact
        // reserve this line exists for was defeated.  `estimate_cap`'s >=256-byte headroom
        // masks it on the main path, but not on the panic-containment path
        // (`render_internal_error` clears `out` and renders without that headroom), where every
        // placeholder id paid the growth.  Pinned by
        // `hex_id_write_does_not_reallocate_when_reserved_exactly`.
        self.out.reserve(20);
        self.out.push_str("\"0x");
        super::fmt::push_hex64(self.out, n);
        self.out.push('"');
    }

    /// Close the container, indenting the bracket in pretty mode.
    fn close(mut self) {
        // Repair *before* the newline and the closing bracket: a dangling key
        // must get its value on the key's own line, and `"x": }` is invalid JSON
        // either way.  The doc above `repair_pending` claimed this call existed;
        // it did not, and `Drop`'s tripwire is silenced by `closed = true`, so
        // `key("x")` followed by `close()` had no repair path at all in release.
        self.repair_pending();
        self.truncate_empty_element();
        if self.pretty && !self.first {
            self.out.push('\n');
            self.out.push_str(self.close_ind);
        }
        self.out.push(self.close);
        self.closed = true;
        // `Drop` runs at the end of this scope; `closed` is already true, so
        // the tripwire stays silent.
    }
}

impl Drop for JsonContainer<'_> {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        if std::thread::panicking() {
            // A render panic is contained by `render_internal_error`, which **discards** this
            // buffer, so repairing it here would only risk a reallocation during unwinding —
            // allocation failure while panicking aborts the process, defeating the containment
            // the panic path exists for.  (The repair pushes cannot allocate today only because
            // `write_diagnostic` reserved the full estimate up front; the placeholder path does
            // not, so that argument is not universal.  Not relying on it makes the safety
            // structural instead of contingent.)  The tripwire is suppressed for the same reason.
            return;
        }
        // A forgotten `close()` (an early `return`/`?` between `open` and
        // `close`) used to emit an unclosed bracket — invalid JSON on the wire.
        // Auto-close instead: the degradation becomes *valid* (empty) JSON, and
        // the debug assert still makes the bug loud in development.
        debug_assert!(
            false,
            "JsonContainer dropped without close() — auto-closing to keep the stream valid"
        );
        // A key whose value never arrived would auto-close as `"x": }`, which does
        // not parse; `null` keeps the degradation valid.  A trailing *element* with no
        // content is rolled back the same way (its separator/indent is removed), so the
        // former `[…,]` route to invalid JSON is closed too.
        self.repair_pending();
        self.truncate_empty_element();
        if self.pretty && !self.first {
            self.out.push('\n');
            self.out.push_str(self.close_ind);
        }
        self.out.push(self.close);
        self.closed = true;
    }
}

/// Resolve a span anchor to 1-based `(line, column)` in the anchor file.
///
/// This is the **single** policy for every JSON section that emits coordinates:
///
/// * `None` when no index was built, when the anchor file has no attached
///   source, or when the span belongs to a *foreign* file (the line index is the
///   anchor's, so mapping a foreign offset through it would emit coordinates in
///   the wrong file);
/// * offsets past EOF are **clamped**, never omitted.  An EOF-crossing span is
///   corrupt, but a clamped position is still placeable, and a machine consumer
///   must not need two code paths ("absent" versus "clamped") for one corruption
///   class.  The primary-span path used to omit, `additionalSpans`/
///   `relatedErrors` clamped, and `callChain.location` did neither — with a
///   comment claiming they agreed.
fn anchor_linecol(
    idx: Option<&crate::diagnostics::LineIndex<'_>>,
    source: Option<&str>,
    anchor: Option<crate::ast::FileId>,
    span: crate::ast::Span,
) -> Option<(u64, u64)> {
    let idx = idx?;
    let source = source?;
    if anchor != Some(span.file) {
        return None;
    }
    let (line, col) = idx.linecol_display(span.start_as_usize().min(source.len()));
    Some(((line + 1) as u64, (col + 1) as u64))
}

/// First byte JSON must escape — a control byte (`< 0x20`), `"` or `\` — or
/// `None` if none qualifies.
///
/// **Test-only.**  Production dispatch is [`push_json_escaped_str`]'s single [`EscapeIter`]
/// drain; this entry point exists so the differential test can pin the *positional* contract
/// of the same predicate.
///
/// It used to fork on `SHORT_FUSED_MAX` into `memchr2` + a bounded control scan, mirroring the
/// production fork.  Both forks are gone: one scanner serves every length, so the oracle is now
/// the production scanner rather than a second implementation of it.
#[cfg(test)]
#[inline]
fn next_json_escape_byte(b: &[u8]) -> Option<usize> {
    next_escape_swar(b)
}

/// First escape candidate in `b` via one fused SWAR pass.
///
/// Three predicates per 8-byte chunk — `b < 0x20` (Mycroft `hasless`),
/// `b == '"'` and `b == '\\'` (both `has_zero` on an XOR broadcast) — OR'd into
/// one mask.  The tail pads with `0xFF` lanes: they cannot flag (their `hasless`
/// and `has_zero` masks are all zero, and the high-bit test clears them even
/// when a borrow propagates out of a real lane).
/// Lane mask for the three JSON escape classes in one 8-byte word.
///
/// `hasless` for the control range (`< 0x20`; the lowest flagged lane is always
/// a true hit — a borrow can only flag a byte that is itself `>= 0x20` *after* a
/// real `< 0x20` lane) plus Mycroft `has_zero` for `"` and `\\`.
#[inline]
fn escape_mask(x: u64) -> u64 {
    lt_20(x) | structural_mask(x)
}

/// The **structural** escape lanes alone — `"` and `\\`, the only class that costs +1 rather
/// than +5.
///
/// A named helper because `escaped_extra` needs this sub-mask on its own to split the combined mask
/// into weight classes, while `escape_mask` ORs it in for the scanner.  Spelled out twice, the two
/// would be two definitions of "structural", and the counter could charge a byte differently from
/// the way the writer emits it.  Per-lane exactness is inherited from `eq_zero`: bit 7 of a lane is
/// set iff that lane is `0x22`/`0x5C`.
#[inline]
fn structural_mask(x: u64) -> u64 {
    eq_zero(x ^ QUOTE) | eq_zero(x ^ BACKSLASH)
}

/// Exact per-lane "byte `< 0x20`" mask — **no inter-lane borrow**.
///
/// The classic `hasless` trick (`(x - 0x2020…) & !x & HI`) is only
/// *existentially* exact: a real hit borrows into the lane above it, so a
/// `0x20` sitting right after a control byte is flagged too.  That was harmless
/// while every caller read only the **lowest** flagged lane (a borrow can only
/// flag a lane *above* a true hit).  Draining the whole chunk — which is what
/// makes `EscapeIter`/`CtrlIter` single-pass — turns the false positives into
/// real ones, and `push_json_escaped` then indexes `C0_ESCAPED[0x20]` out of
/// bounds: a lost diagnostic, not a cosmetic bug.
///
/// Fix: compute the comparison without subtraction.  `(b & 0x7F) + (0x80 - 0x20)`
/// has bit 7 set iff `(b & 0x7F) >= 0x20`, and the largest lane sum is
/// `0x7F + 0x60 = 0xDF < 0x100`, so no lane can carry into its neighbour.  The
/// `!x` term drops bytes `>= 0x80` (whose low seven bits may look small).
#[inline]
fn lt_20(x: u64) -> u64 {
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const ADD20: u64 = 0x6060_6060_6060_6060;
    const HI: u64 = 0x8080_8080_8080_8080;
    !x & !((x & LO7).wrapping_add(ADD20)) & HI
}

/// Exact per-lane "byte `== 0`" mask — **no inter-lane borrow**.
///
/// Mycroft `has_zero` (`(v - LO) & !v & HI`) is likewise only existentially
/// exact: after a true zero lane, the lane above it is flagged whatever its
/// value (a `'#'` after a `'"'`, a `']'` after a `'\\'`).  `(v & 0x7F) + 0x7F`
/// has bit 7 set for every non-zero low seven bits, and tops out at
/// `0x7F + 0x7F = 0xFE`, so no lane carries.
#[inline]
fn eq_zero(v: u64) -> u64 {
    const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const HI: u64 = 0x8080_8080_8080_8080;
    !v & !((v & LO7).wrapping_add(LO7)) & HI
}

/// `0x22` broadcast — `'"'`.
const QUOTE: u64 = 0x2222_2222_2222_2222;
/// `0x5C` broadcast — `'\\'`.
const BACKSLASH: u64 = 0x5C5C_5C5C_5C5C_5C5C;

/// One pass over `b`, yielding the position of every escape byte in ascending
/// order.
///
/// The previous shape re-entered the scanner at `hit + 1`, so an escape-dense
/// string (a message full of `\\n`, or a binary snippet) re-scanned the same
/// 8-byte chunk up to eight times: linear, but with an 8× constant on exactly the
/// inputs that are already slow.  Draining the whole chunk mask before advancing
/// makes each chunk cost one SWAR step.
///
/// Tail handling pads with `0xFF`, whose lanes cannot flag: `(0xFF - 0x20) & !0xFF`
/// is 0 and `has_zero(0xFF ^ c)` is 0 for every `c` the masks use.
struct EscapeIter<'a> {
    b: &'a [u8],
    /// Start of the next chunk to scan.
    pos: usize,
    /// Start of the chunk `mask` describes.
    chunk: usize,
    mask: u64,
}

impl<'a> EscapeIter<'a> {
    #[inline]
    fn new(b: &'a [u8]) -> Self {
        EscapeIter {
            b,
            pos: 0,
            chunk: 0,
            mask: 0,
        }
    }
}

impl Iterator for EscapeIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.mask != 0 {
                let lane = (self.mask.trailing_zeros() / 8) as usize;
                // Clear this lane; every lane keeps its flag in bit 7 of its byte.
                self.mask &= !(0x80u64 << (lane * 8));
                return Some(self.chunk + lane);
            }
            let remaining = self.b.len() - self.pos;
            if remaining >= 8 {
                let x = u64::from_le_bytes(
                    self.b[self.pos..self.pos + 8]
                        .try_into()
                        .expect("8-byte chunk"),
                );
                self.mask = escape_mask(x);
                self.chunk = self.pos;
                self.pos += 8;
                continue;
            }
            if remaining == 0 {
                return None;
            }
            let mut buf = [0xFFu8; 8];
            buf[..remaining].copy_from_slice(&self.b[self.pos..]);
            self.mask = escape_mask(u64::from_le_bytes(buf));
            self.chunk = self.pos;
            self.pos += remaining;
        }
    }
}

/// First escape byte in `b`, or `None`.  Thin wrapper over [`EscapeIter`] so the
/// positional contract and the production drain share one implementation.
#[inline]
fn next_escape_swar(b: &[u8]) -> Option<usize> {
    EscapeIter::new(b).next()
}

/// First byte `< 0x20` in `b` (JSON control range), or `None`.
///
/// Does `s` contain a byte that JSON must escape?  Test-only scalar-shaped
/// view of [`next_json_escape_byte`] so the positional and predicate SWAR
/// scans cannot drift apart.
#[cfg(test)]
#[inline]
fn needs_json_escape(s: &str) -> bool {
    next_json_escape_byte(s.as_bytes()).is_some()
}

/// Bytes [`push_json_escaped_str`] adds on top of `bytes.len()`.
///
/// Walks 8 bytes at a time with the same mask [`escape_mask`] builds — it composes the two pieces
/// (`lt_20 | structural_mask`) locally rather than calling `escape_mask`, because the structural
/// lanes are also the weight split below — so the count cannot drift from the bytes actually
/// written *and* mirrors the writer's three weight
/// classes: structural (`"`, `\` → 2 bytes, +1), the named C0 escapes (`\n`, `\r`, `\t`
/// → 2 bytes, +1, the one class the first sketch of this helper got wrong by charging
/// the full `\u00XX` width), and every other C0 byte (`\u00XX` → 6 bytes, +5).
/// Exact JSON body size of `s` once escaped.
///
/// `escaped_extra` is the writer's own scanner (same function, same pinned per-lane masks), so this
/// is the measurement the write pass will make — taken one pass earlier so `estimate_cap` can be
/// exact instead of multiplying by a constant.  Quotes/backslashes cost +1, a C0 control +5, which
/// is why a `len * 2` placeholder under-reserved every control-dense string.
#[inline]
fn esc(s: &str) -> usize {
    s.len().saturating_add(escaped_extra(s.as_bytes()))
}

#[inline]
fn escaped_extra(bytes: &[u8]) -> usize {
    const NEWLINE: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const CR: u64 = 0x0D0D_0D0D_0D0D_0D0D;
    const TAB: u64 = 0x0909_0909_0909_0909;
    let mut extra = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        // `try_into` cannot fail: the window is exactly 8 bytes.
        let x = u64::from_le_bytes(
            bytes[i..i + 8]
                .try_into()
                .expect("eight-byte window for the escape mask"),
        );
        // The structural lanes are built **once** and OR'd into the combined mask.  Calling
        // `escape_mask(x)` and then recomputing `eq_zero(x ^ QUOTE) | eq_zero(x ^ BACKSLASH)` for the
        // weight split ran the same two XOR/has-zero pairs twice per 8 bytes, on the estimator's
        // path — the one that scans every string before the writer does.  The composition below is
        // the definition `escape_mask` itself is written as (`lt_20 | structural_mask`), so the mask
        // stays identical to the scanner's, and the three classes remain a partition of it: each
        // flagged lane is structural, named, or the `wide` remainder charged +5.
        let structural_lanes = structural_mask(x);
        let mask = lt_20(x) | structural_lanes;
        if mask != 0 {
            let structural = (structural_lanes & mask).count_ones() as usize;
            let named = ((eq_zero(x ^ NEWLINE) | eq_zero(x ^ CR) | eq_zero(x ^ TAB)) & mask)
                .count_ones() as usize;
            let wide = mask.count_ones() as usize - structural - named;
            extra += structural + named + wide * 5;
        }
        i += 8;
    }
    for &b in &bytes[i..] {
        extra += match b {
            b'"' | b'\\' | b'\n' | b'\r' | b'\t' => 1,
            _ if b < 0x20 => 5,
            // Not flagged by the scanner, so it is copied verbatim.
            _ => 0,
        };
    }
    extra
}

/// Append `s` to `out` with JSON string escaping (no surrounding quotes).
///
/// Bulk-copies the runs between escape sites instead of a per-byte branch loop; the clean case
/// (no escapes) is a single `write_str`.  Exact reservation is the caller's business only when it
/// composes (see `push_json_str`, which adds the quotes to the same reservation).
fn push_json_escaped_str(out: &mut String, s: &str) {
    let extra = escaped_extra(s.as_bytes());
    // Size here so the body is a pure write: all three entry points now reserve exactly before
    // delegating, which lets `push_json_escaped_body` drop its capacity branch (see its doc).
    out.reserve(s.len().saturating_add(extra));
    push_json_escaped_body(out, s, extra);
}

/// [`push_json_escaped_str`] with the escape cost already known.
///
/// **Contract:** the caller has already reserved `s.len() + extra` bytes of spare capacity (the
/// quoted callers reserve `len + extra + 2` so the surrounding quotes fit too).  Every existing
/// caller — `push_json_str`, `push_json_str_with_extra`, `push_json_escaped_str` — does, so the
/// body no longer re-checks capacity on the dirty path (the branch was paid once per escaped
/// string on the hottest text path).
#[inline]
fn push_json_escaped_body(out: &mut String, s: &str, extra: usize) {
    let bytes = s.as_bytes();
    debug_assert!(
        out.capacity() - out.len() >= bytes.len().saturating_add(extra),
        "push_json_escaped_body callers must reserve s.len() + extra"
    );
    // One scanner, one pass.  This used to fork: the fused SWAR scan at `<= SHORT_FUSED_MAX`
    // and, above it, a **merged** `memchr2` + `CtrlIter` loop.  The merge never shortened
    // either scan — both iterators walked all `n` bytes — so every long string paid
    // `T_memchr(n) + T_swar(n)` for one result.  `EscapeIter` already finds all three escape
    // classes (quote, backslash, C0) with the per-lane masks `escape_masks_are_exact_per_lane`
    // pins, and resuming it after each escape keeps the total linear, so the merged path was
    // pure redundancy: strictly less byte-work, one fewer iterator, one code path.
    //
    // Exact capacity in **both** regimes, which the forked version could not claim: the escape
    // mask has one bit per hit lane, so `count_ones()` *is* the hit count once the structural
    // class (`"`/`\\`, +1 each) is subtracted from the C0 class (`\\u00XX`, +5 each).  The long
    // path previously relied on `push_json_str`'s `len + 2` and reallocated mid-copy on every
    // escaped long string.
    // `extra == 0` is proof, not a hint: every escape class contributes a strictly positive
    // allowance (`"`/`\\` +1, C0 +5), so a zero sum means `escaped_extra` found no candidate at all
    // — and the iterator below could only re-derive that.  The dominant case (clean ASCII message,
    // file name, label) therefore drops from "scan, then scan again with an iterator" to "scan, then
    // one `push_str` memcpy".  The two-pass structure itself stays: fusing the phases would need an
    // O(n/8) mask buffer to carry the masks across, i.e. an allocation to avoid a scan.
    if extra == 0 {
        out.reserve(bytes.len());
        out.push_str(s);
        return;
    }
    out.reserve(bytes.len().saturating_add(extra));
    let mut start = 0usize;
    for at in EscapeIter::new(bytes) {
        if start < at {
            out.push_str(&s[start..at]);
        }
        // Every escape candidate is ASCII, so `bytes[at]` is a char boundary.
        push_json_escaped(out, bytes[at]);
        start = at + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}
/// The 32 C0 controls as JSON escapes, indexed by code point.
///
/// A closed table replaces building a six-byte `\uXXXX` array and *validating*
/// it (`simdutf8::basic::from_utf8(..).unwrap()`) on every control escape — which
/// also made `simdutf8` a runtime dependency the module's header contract does
/// not mention.  The named escapes (`\"`, `\\`, `\n`, `\r`, `\t`) are matched
/// before this table is consulted, so their slots are unreachable.
/// Pretty-print indentation, two spaces per level.
///
/// One indentation step per nesting level.
///
/// At module scope (not inside `indent`) so `write_diagnostic::<LVL>` can index it with a
/// compile-time constant, which folds the bounds check and the load away entirely; the runtime
/// accessor is the fallback for callers that cannot name a level.
///
/// An array, not a slice: the length is part of the type, and — the point of the
/// change — the `LVL` bound can then be asserted in a `const` block inside the
/// const-generic writer, which is evaluated **per monomorphization**.  An
/// out-of-range `write_diagnostic::<6>` becomes a build error naming the
/// instantiation instead of a bare index panic (or, at `LVL = 5`, a *silent*
/// saturation: `indent(LVL + 1)` saturates, so the layout was merely wrong).
const INDENTS: [&str; 6] = ["", "  ", "    ", "      ", "        ", "          "];

/// Nesting level of one batch element: `[` at 0, the object's `{` at this level,
/// its fields one deeper.  Named because two sites must agree — `render_into`
/// writes real elements here, and `render_internal_error` must lay its
/// placeholder out identically or the array visually breaks on a panic.
const BATCH_LEVEL: usize = 2;

/// `id` reported by the panic placeholder.
///
/// Every real element carries `"id": "0x<stable_id>"`; a consumer that reads
/// `id` unconditionally must not meet an element without one.  This is a fixed
/// sentinel (not a hash of anything the failing diagnostic might have produced),
/// so a panic is identifiable and does not move between runs.
///
/// `pub(crate)` because `Diagnostic::compute_stable_id` steers a colliding hash
/// away from it: the sentinel only identifies a panic if no real diagnostic can
/// wear the same id.
pub(crate) const INTERNAL_ERROR_ID: u64 = 0x1DEA_D1ED_1DEA_D1ED;

// Indent widths are not pinned
// by a test (pinning a guessed layout is how such a test rots), so a corrupted
// table must fail the build instead of shipping valid-but-misaligned output.  (An
// earlier version of this comment cited a `fmt.rs` machine-check on a `SPACES`
// const; no such const exists, so the reference is gone.)
const _: () = {
    let mut i = 0;
    let mut ok = true;
    while i < INDENTS.len() {
        let b = INDENTS[i].as_bytes();
        if b.len() != i * 2 {
            ok = false;
        }
        let mut j = 0;
        while j < b.len() {
            if b[j] != b' ' {
                ok = false;
            }
            j += 1;
        }
        i += 1;
    }
    assert!(ok, "INDENTS[i] must be exactly 2*i spaces (two per level)");
};

/// Machine-checked: every entry is exactly `\uXXXX` (6 ASCII bytes), the shape
/// the six-byte fast path and the `\u` decode both assume.  A stray edit to a
/// literal is a compile error instead of a wrong escape on the wire.
const _: () = {
    let mut i = 0;
    while i < 32 {
        // Content, not shape: entry *i* must encode byte *i* exactly.  Checking only
        // `len() == 6` and a leading backslash let a typo (`"\u000c"` pasted at index 8), a
        // reorder, or an editor auto-fix pass the assert and silently emit the wrong escape
        // on the wire — while the doc above claimed "a stray edit is a compile error".
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let entry = C0_ESCAPED[i].as_bytes();
        assert!(entry.len() == 6, "C0 escape entries are 6 bytes");
        assert!(
            entry[0] == b'\\' && entry[1] == b'u' && entry[2] == b'0' && entry[3] == b'0',
            "C0 entries are spelled \\u00XX"
        );
        assert!(
            entry[4] == HEX[i >> 4] && entry[5] == HEX[i & 0xF],
            "C0_ESCAPED[i] must be the exact escape for i"
        );
        i += 1;
    }
};
const C0_ESCAPED: [&str; 32] = [
    "\\u0000", "\\u0001", "\\u0002", "\\u0003", "\\u0004", "\\u0005", "\\u0006", "\\u0007",
    "\\u0008", "\\u0009", "\\u000a", "\\u000b", "\\u000c", "\\u000d", "\\u000e", "\\u000f",
    "\\u0010", "\\u0011", "\\u0012", "\\u0013", "\\u0014", "\\u0015", "\\u0016", "\\u0017",
    "\\u0018", "\\u0019", "\\u001a", "\\u001b", "\\u001c", "\\u001d", "\\u001e", "\\u001f",
];

/// Append the escaped form of one byte that [`next_json_escape_byte`] selected.
///
/// Used by [`JsonRenderer::push_json_str`] so escaping goes straight into the caller's buffer
/// without an intermediate copy.
///
/// # Contract
///
/// `b` is `"`, `\`, or a byte `< 0x20` — the set the scanner selects.  An out-of-contract byte is
/// a **scanner bug**, and the failure mode is deliberately loud: `C0_ESCAPED[b as usize]` is an
/// index-out-of-bounds panic in *release* too (the `debug_assert` merely fires first in dev).
///
/// (This doc used to promise graceful degradation — "`0x7F` becomes `\u007f`" — which the
/// char-typed implementation did and the byte-typed one does not.  The emitter's placeholder path
/// contains the panic, so a mask edit that started selecting `0x7F` would turn a rendered
/// diagnostic into an internal-error placeholder rather than into odd output.
/// `scanners_never_select_0x7f` pins the invariant over every byte value in every lane, and no
/// catch-all arm is added: an unpredictable branch on the hottest escape path buys nothing when
/// the set is pinned by construction.  The doc had also drifted to the wrong item — it was left
/// stacked above the `C0_ESCAPED` table it describes the consumer of, so a reader auditing the
/// escape path never saw it.)
#[inline]
fn push_json_escaped(out: &mut String, b: u8) {
    // The scanner (`EscapeIter`) only ever *selects bytes*: `"`, `\`, or a byte < 0x20.  (The
    // old text named `next_escape_swar` and the long path's `memchr2` fork; both are gone, and a
    // safety argument that names a deleted implementation cannot be checked.)  Taking
    // `char` forced two arms the scanner can never reach — hex-building for C1
    // controls and a `write_char` fallback — into the hottest escape path, and
    // made the match non-total over the real domain.  The doc used to promise
    // `\u007f` output that was unreachable by construction.
    debug_assert!(
        b < 0x20 || b == b'"' || b == b'\\',
        "push_json_escaped called with a byte the scanner would not select: {b:#04x}"
    );
    out.push_str(match b {
        b'"' => "\\\"",
        b'\\' => "\\\\",
        b'\n' => "\\n",
        b'\r' => "\\r",
        b'\t' => "\\t",
        // `0x00..=0x1f` other than the named escapes above: one table load.
        b => C0_ESCAPED[b as usize],
    });
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::ast::{FileId, Span};
    use crate::diagnostics::ErrCode;
    use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
    use compact_str::CompactString;

    /// Absent optionals inside `relatedErrors` are **omitted**, matching every
    /// other nested optional field (`suggestions[].span/replacement`,
    /// `children[].span`, `callChain[].span`) and the header contract's "absent,
    /// not null".  An empty code counts as absent, like `short.rs`.
    ///
    /// The label is the first field of the related-error object whenever it is
    /// present, which is exactly where a `flat_key` (comma-prefixed) write and a
    /// Pretty-mode diagnostics with many additional primary spans must not reallocate: the old
    /// `pretty_overhead` omitted that section's element indents.
    #[test]
    fn pretty_mode_with_many_additional_spans_does_not_reallocate() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "a\nb\nc\n";
        let mut diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("f.ps")
            .with_span(Span::new(FileId::DUMMY, 0, 1));
        // `with_span` *replaces* the span list; the extras must go through `with_additional_span`.
        for i in 1..24u32 {
            diag = diag.with_additional_span(Span::new(FileId::DUMMY, i % 3, i % 3 + 1));
        }
        let estimate = {
            let pf = super::prefetch_for_test(&diag);
            super::JsonRenderer::estimate_cap(&diag, &pf)
                .saturating_add(super::JsonRenderer::pretty_overhead(&diag, &pf))
        };
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        super::JsonRenderer::new(true).write_diagnostic::<0>(&diag, &cx, &mut out);
        assert!(
            out.len() <= estimate,
            "pretty render wrote {} bytes past the {estimate}-byte estimate",
            out.len()
        );
        assert_eq!(
            out.capacity(),
            estimate,
            "pretty mode reallocated ({} bytes into {estimate})",
            out.len()
        );
    }

    /// Consecutive `element()` calls with no content between them must not leave a dangling
    /// separator (`[,1]`); `element()` now rolls the preceding empty element back.
    #[test]
    fn consecutive_empty_elements_do_not_leave_a_dangling_separator() {
        let mut out = String::new();
        let mut arr = super::JsonContainer::array(&mut out, "", "", false);
        arr.element();
        arr.element();
        arr.out.push('1');
        arr.close();
        assert_eq!(out, "[1]");
    }

    /// stale `first` both produced invalid JSON.  Pin the whole shape through a
    /// real parser, not a substring check.
    #[test]
    fn related_errors_with_a_label_round_trip() {
        use crate::diagnostics::RelatedError;
        let span = Span::new(FileId::DUMMY, 3, 9);
        for (label, code) in [
            (Some("L"), None),
            (Some("L"), Some(crate::diagnostics::ErrCode::new("E030"))),
            (None, Some(crate::diagnostics::ErrCode::new("E030"))),
            // A present-but-empty label must behave like any other present
            // label: emitted as `""`, and the following field still gets its
            // comma.  (`Some("")` is reachable from a backend that sanitized the
            // label to nothing.)
            (Some(""), Some(crate::diagnostics::ErrCode::new("E030"))),
        ] {
            let diag = Diagnostic::error("outer").with_related(RelatedError {
                code,
                message: "inner".into(),
                span: Some(span),
                label: label.map(std::borrow::Cow::Borrowed),
            });
            for pretty in [false, true] {
                let out = json_of(&diag, pretty);
                let v: serde_json::Value =
                    serde_json::from_str(&out).expect("relatedErrors must stay valid JSON");
                let rel = &v["relatedErrors"][0];
                assert_eq!(rel["message"], "inner");
                assert_eq!(rel["span"]["start"], 3);
                match label {
                    Some(l) => assert_eq!(rel["label"]["message"], l),
                    None => assert!(rel.get("label").is_none(), "absent label must be omitted"),
                }
                // A leading comma (or a missing one after the label) is exactly
                // what the broken `first` tracking produced; the parser above
                // already rejects both, this only names the failure.
                assert!(
                    !out.contains("{,") && !out.contains("{ ,"),
                    "leading comma in relatedErrors: {out}"
                );
            }
        }
    }

    #[test]
    fn related_errors_omit_absent_code_and_span() {
        use crate::diagnostics::RelatedError;
        let diag = Diagnostic::error("outer").with_related(RelatedError {
            code: None,
            message: "plain".into(),
            span: None,
            label: None,
        });
        let out = json_of(&diag, false);
        let section = out
            .split_once("\"relatedErrors\"")
            .map(|(_, rest)| rest)
            .expect("relatedErrors section present");
        // `flat_key` writes `"key": ` (with a space) even in compact mode.
        assert!(section.contains("\"message\""), "{section}");
        assert!(section.contains("plain"), "{section}");
        assert!(
            !section.contains("\"code\""),
            "absent code must be omitted, not null: {section}"
        );
        assert!(
            !section.contains("\"span\""),
            "absent span must be omitted, not null: {section}"
        );
    }

    /// Pretty mode is one field per line; compact mode is exactly one line — the
    /// property a consumer of the machine format relies on.  (Neither mode's
    /// indent widths are asserted as a literal here: pinning a guessed layout is
    /// how such a test rots.)
    #[test]
    fn pretty_is_multiline_and_compact_is_single_line() {
        let span = Span::new(FileId::DUMMY, 12, 13);
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(span)
            .with_label(span, "not found");
        let pretty = json_of(&diag, true);
        assert!(pretty.starts_with('{'), "{pretty}");
        assert!(pretty.ends_with("\n}"), "{pretty}");
        assert!(pretty.lines().count() > 2, "{pretty}");
        let compact = json_of(&diag, false);
        assert!(
            !compact.trim_end_matches('\n').contains('\n'),
            "compact must be one line: {compact}"
        );
    }

    /// A grouped suggestion emits **one object per part** under `parts`; a single-part suggestion
    /// keeps the legacy `span`/`replacement` shape, so no existing consumer sees a different document.
    #[test]
    fn a_grouped_suggestion_emits_one_object_per_part() {
        let f = FileId::DUMMY;
        let grouped =
            Diagnostic::error("m").with_suggestions(vec![crate::diagnostics::Suggestion::grouped(
                "rename both",
                crate::diagnostics::Applicability::MachineApplicable,
                crate::diagnostics::SuggestionStyle::ShowAlways,
                [
                    crate::diagnostics::SuggestionPart {
                        span: Span::new(f, 0, 3),
                        replacement: "a".into(),
                    },
                    crate::diagnostics::SuggestionPart {
                        span: Span::new(f, 4, 7),
                        replacement: "b".into(),
                    },
                ],
            )]);
        let out = json_of(&grouped, false);
        assert!(out.contains("\"parts\":"), "{out}");
        assert!(out.contains("["), "{out}");
        assert_eq!(
            out.matches("\"replacement\"").count(),
            2,
            "one replacement per part: {out}"
        );
        assert!(
            !out.contains("\"span\":"),
            "a grouped suggestion must not emit a single span: {out}"
        );

        let single =
            Diagnostic::error("m").with_suggestions(vec![crate::diagnostics::Suggestion {
                message: "one".into(),
                applicability: crate::diagnostics::Applicability::MachineApplicable,
                style: crate::diagnostics::SuggestionStyle::ShowAlways,
                parts: vec![crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 3),
                    replacement: "a".into(),
                }]
                .into_boxed_slice(),
            }]);
        let out = json_of(&single, false);
        assert!(out.contains("\"span\":"), "{out}");
        assert!(
            !out.contains("\"parts\""),
            "the single-part shape is unchanged: {out}"
        );
    }

    fn json_of(diag: &Diagnostic<'_>, pretty: bool) -> String {
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        let mut out = String::new();
        JsonRenderer::new(pretty).write_diagnostic::<0>(diag, &cx, &mut out);
        out
    }

    /// The **whole** diagnostic must render inside the single allocation `estimate_cap` reserved.
    ///
    /// Per-helper capacity pins existed (`a_quoted_scalar_needs_no_reallocation_when_reserved_exactly`,
    /// the `push_hex64` one) — and they are exactly why four span-shaped sections could under-reserve
    /// for as long as they did: nothing observed `out.capacity()` after a *composed* render.  This is
    /// that pin, over a diagnostic that populates every section the estimator sizes: a long file
    /// name, a registered code (so its title is emitted), two labels, help, a suggestion with span +
    /// replacement, a related error with code/label/span, and a spanned call chain, plus a child
    /// carrying both a span and its own label.
    #[test]
    fn a_maximal_diagnostic_needs_no_reallocation() {
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        let span = Span::new(FileId::DUMMY, 4, 8);
        let fname = "some/deeply/nested/directory/structure/with/a/fairly/long/module_file_name.ps";
        let long = "a message long enough that the estimate's x2 escaping term matters \" \\";
        let mut chain = CallChain::new();
        for _ in 0..6 {
            chain.push(ChainEntry::new(ChainEntryKind::Call, Some(span), long));
        }
        let mut diag = Diagnostic::error(long)
            .with_code_str(ErrCode::E030)
            .with_file_name(fname)
            .with_source("fn main() { let x = 1; }\n")
            .with_span(span)
            .with_label(span, long)
            .with_label(span, "second label")
            .with_help(long)
            .with_suggestions(vec![crate::diagnostics::Suggestion {
                message: long.into(),
                applicability: crate::diagnostics::Applicability::MachineApplicable,
                style: crate::diagnostics::SuggestionStyle::ShowCode,
                parts: vec![crate::diagnostics::SuggestionPart {
                    span,
                    replacement: long.into(),
                }]
                .into_boxed_slice(),
            }])
            .with_related(crate::diagnostics::RelatedError {
                code: Some(ErrCode::new("E030")),
                message: long.into(),
                span: Some(span),
                label: Some(long.into()),
            })
            .with_call_chain(chain);
        diag.children_mut().push(
            crate::diagnostics::Subdiag::new(crate::diagnostics::DiagnosticLevel::Note, long)
                .with_label(span, long),
        );
        // A child span is emitted as its own object; set it directly (the builder leaves it `None`).
        diag.children_mut()[0].span = Some(span);
        // A *second* instance with maximal-magnitude span offsets: the estimator's span terms are
        // constants plus the file name, so the numeric fields are the one part a small-span fixture
        // cannot exercise (10-digit `start`/`end` plus a 10-digit line and column is ~90 bytes).
        let mut huge = diag.clone();
        let huge_span = Span::new(FileId::DUMMY, 4_000_000_000, 4_000_000_001);
        huge.spans = crate::diagnostics::MultiSpan::new(huge_span);
        huge.labels.clear();
        huge.children_mut().clear();
        huge.related_errors.clear();
        huge.call_chain = None;
        huge.suggestions = Default::default();
        // The `huge` fixture clears labels/related/chain/suggestions, so it only ever validated the
        // *top-level* span object at large magnitudes: the per-element constants were calibrated at
        // 1-digit coordinates and structurally avoided the shapes that overflow.  This case keeps
        // labels, a span-shaped suggestion and a long **unregistered** code at 10-digit offsets —
        // exactly the three under-booked shapes (wide coordinates, untrusted code spelling, and the
        // 94→130-byte label element they inflate).
        let mut wide = diag.clone();
        let wide_start = 4_000_000_000u32;
        let wide_span = Span::new(FileId::DUMMY, wide_start, wide_start + 2);
        wide.spans = crate::diagnostics::MultiSpan::new(wide_span);
        wide.labels.clear();
        wide.labels
            .push(crate::diagnostics::Label::new(wide_span, long));
        wide.labels
            .push(crate::diagnostics::Label::new(wide_span, "second"));
        wide.labels
            .push(crate::diagnostics::Label::new(wide_span, "third"));
        // The child shape the oracle was structurally blind to: the estimator's child span
        // and label terms stayed at 1-digit widths while only the top-level terms moved to
        // the wide calibration.
        wide.children_mut()[0].span = Some(wide_span);
        wide.children_mut()[0]
            .labels
            .push(crate::diagnostics::Label::new(wide_span, long));
        // Unregistered: `with_code_str` accepts arbitrary untrusted strings by design, and the
        // estimator used to book only the registry `title`.
        wide.code = Some(ErrCode::unknown(
            "Xjunk_code_long_enough_that_the_booking_matters_0123456789",
        ));
        // A **foreign** file: every span-shaped object emits `Prefetch::name_for(span.file)`, and that name is
        // longer than the anchor's — the shape `human.rs` tests and this oracle had no fixture for.
        let foreign_id = FileId::from_raw(9);
        let foreign_name = "vendor/generated/deeply/nested/some_very_long_generated_module_name.ps";
        let foreign_span = Span::new(foreign_id, 3, 4);
        let mut foreign =
            diag.clone()
                .with_foreign_source(foreign_id, foreign_name, "fn gen() { let x = 1; }\n");
        foreign.labels.clear();
        foreign
            .labels
            .push(crate::diagnostics::Label::new(foreign_span, long));
        foreign
            .labels
            .push(crate::diagnostics::Label::new(foreign_span, "second"));
        // A styled child message: its parts are `esc + 34` each plus array/key chrome, and the old
        // booking gave it `esc + 24` with no chrome.
        // Ten parts: the per-part booking was `esc + 24` against a writer that emits
        // `esc + 34` plus ~20 bytes of array/key chrome, and the two-part fixture survived
        // only on the child base's slack — a many-part message erodes it linearly.
        let styled = crate::diagnostics::StyledString::new(
            (0..10)
                .map(|i| crate::diagnostics::StringPart {
                    content: format!("styled part {i} ").into(),
                    style: if i % 2 == 0 {
                        crate::diagnostics::StringPartStyle::Normal
                    } else {
                        crate::diagnostics::StringPartStyle::Highlighted
                    },
                })
                .collect(),
        );
        let mut foreign = foreign.with_highlighted_note(styled);
        // Compact output only: the indentation `pretty` adds is not part of the estimate, so a pretty
        // render legitimately grows once (and asserting equality there would pin the wrong thing).
        for diag in [&diag, &huge, &wide, &foreign] {
            let estimate = {
                let pf = super::prefetch_for_test(diag);
                super::JsonRenderer::estimate_cap(diag, &pf)
            };
            let opts = crate::diagnostics::DiagOpts::default();
            let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
            let mut lvl0 = String::new();
            super::JsonRenderer::new(false).write_diagnostic::<0>(diag, &cx, &mut lvl0);
            assert!(
                lvl0.len() <= estimate,
                "level 0 overflowed the estimate: {} > {estimate}",
                lvl0.len()
            );
            assert_eq!(
                lvl0.capacity(),
                estimate,
                "level 0 reallocated: rendered {} of {estimate} reserved bytes",
                lvl0.len()
            );
            let mut lvl2 = String::new();
            super::JsonRenderer::new(false).write_diagnostic::<2>(diag, &cx, &mut lvl2);
            assert!(
                lvl2.len() <= estimate,
                "level 2 overflowed the estimate: {} > {estimate}",
                lvl2.len()
            );
            assert_eq!(
                lvl2.capacity(),
                estimate,
                "level 2 reallocated: rendered {} of {estimate} reserved bytes",
                lvl2.len()
            );
        }
    }

    /// The single-allocation guarantee must hold for **dirty** input, not just a clean fixture.
    ///
    /// Every earlier capacity pin used clean ASCII, so the estimator's former `len * 2` placeholders
    /// looked exact: a C0 control expands sixfold (`\u00XX`) and an escaped path is booked once per
    /// span-shaped object, and neither class appears without escapes.  This is the oracle the exact
    /// estimator was built against — a deterministic random corpus over every escaped field,
    /// asserting the composed render both stays inside the estimate and never grows it.  A future
    /// writer/estimate drift fails here instead of silently reallocating.
    #[test]
    fn capacity_is_exact_for_dirty_inputs() {
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        // Reaches every escape class (quote, backslash, C0, DEL) plus the multi-byte separators and
        // the `:`/`/` that make a path look like a location string.
        const ALPHABET: &[char] = &[
            'a', 'Z', '"', '\\', '\n', '\r', '\t', '\u{1}', '\u{1f}', '\u{7f}', ':', '/',
            '\u{2028}', '\u{00e9}', '\u{4e16}',
        ];
        fn dirty(state: &mut u64, max: usize) -> String {
            let mut next = || {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            let len = (next() as usize) % (max + 1);
            let mut out = String::with_capacity(len * 2);
            for _ in 0..len {
                out.push(ALPHABET[(next() as usize) % ALPHABET.len()]);
            }
            out
        }
        // `dirty` returns *up to* `max` chars, so a fixture that needs a floor cannot use it.
        // Repeating draws from the same alphabet until `min` is reached gives that floor; the C0
        // byte pushed per draw keeps the padded message escape-dense, so the long-label fixture
        // exercises the text term and the escape delta together rather than long-but-clean text.
        fn dirty_at_least(state: &mut u64, min: usize) -> String {
            let mut out = String::new();
            while out.len() < min {
                out.push_str(&dirty(state, 16));
                out.push('\u{1}');
            }
            out
        }
        // Every byte escapes: C0 controls (the named `\n`/`\r`/`\t` class, the remaining
        // `\u00XX` class, and the `\b`/`\f` pair the writer spells long), plus the two structural
        // characters.  Ten chars × 10 = 100, which is the length scale the label term needs.
        const CONTROL_DENSE: &str = "\u{1}\u{1f}\u{7}\n\r\t\u{8}\u{c}\"\\";
        fn assert_exact<const LVL: usize>(
            diag: &Diagnostic<'_>,
            cx: &crate::diagnostics::render::RenderCtx<'_>,
            round: usize,
            pretty: bool,
        ) {
            let estimate = {
                let pf = super::prefetch_for_test(diag);
                let base = super::JsonRenderer::estimate_cap(diag, &pf);
                if pretty {
                    base.saturating_add(super::JsonRenderer::pretty_overhead(diag, &pf))
                } else {
                    base
                }
            };
            let mut out = String::new();
            super::JsonRenderer::new(pretty).write_diagnostic::<LVL>(diag, cx, &mut out);
            assert!(
                out.len() <= estimate,
                "round {round}: level {LVL} (pretty {pretty}) rendered {} bytes past the {estimate}-byte estimate",
                out.len()
            );
            assert_eq!(
                out.capacity(),
                estimate,
                "round {round}: level {LVL} (pretty {pretty}) reallocated ({} bytes into {estimate})",
                out.len()
            );
            assert!(
                serde_json::from_str::<serde_json::Value>(&out).is_ok(),
                "{out}"
            );
        }

        let span = Span::new(FileId::DUMMY, 1, 3);
        // A **foreign** file with a dirty name.  The corpus used to put every span on the anchor,
        // so `fname_for`'s foreign branch (and now `Prefetch`'s shared name table) was exercised
        // essentially never; a dirty foreign name is also the shape where an estimate/write
        // disagreement on the resolved name actually changes the byte count.
        let foreign = FileId::from_raw(7);
        let foreign_span = Span::new(foreign, 1, 3);
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..200usize {
            let mut chain = CallChain::new();
            for i in 0..(round % 4) {
                // Alternate anchor and foreign spans so both name resolutions are booked and
                // written on every chain length.
                let entry_span = if i % 2 == 0 { span } else { foreign_span };
                chain.push(ChainEntry::new(
                    ChainEntryKind::Call,
                    Some(entry_span),
                    dirty(&mut state, 24),
                ));
            }
            // Grouped suggestions: `parts: [p]` only proves the *single-part* booking.  A
            // multi-part suggestion adds per-part framing (`,"replacement": `, braces, comma)
            // that the estimate's suggestion term does not book explicitly, so sweep 1..=4
            // parts and let the exactness oracle say whether the base slack absorbs it.
            let part_count = 1 + round % 4;
            let mut suggestion_parts = Vec::with_capacity(part_count);
            for i in 0..part_count {
                let part_span = if i % 2 == 0 { span } else { foreign_span };
                suggestion_parts.push(crate::diagnostics::SuggestionPart {
                    span: part_span,
                    replacement: dirty(&mut state, 24).into(),
                });
            }
            let suggestions = vec![crate::diagnostics::Suggestion {
                message: dirty(&mut state, 16).into(),
                applicability: crate::diagnostics::Applicability::MachineApplicable,
                style: crate::diagnostics::SuggestionStyle::ShowCode,
                parts: suggestion_parts.into_boxed_slice(),
            }];
            let mut diag = Diagnostic::error(dirty(&mut state, 40))
                .with_code_str(ErrCode::E030)
                .with_file_name(dirty(&mut state, 40))
                .with_source("fn main() {}\n")
                // Foreign source name is dirty: `Prefetch::name_for`/`esc_for` must resolve it to
                // the same escaped length in the estimate and the write pass.
                .with_foreign_source(foreign, dirty(&mut state, 40), "fn g() {}\n")
                .with_span(span)
                .with_additional_span(foreign_span)
                .with_label(span, dirty(&mut state, 24))
                .with_help(dirty(&mut state, 24))
                .with_suggestions(suggestions)
                .with_related(crate::diagnostics::RelatedError {
                    code: Some(ErrCode::new("E030")),
                    message: dirty(&mut state, 24).into(),
                    span: Some(foreign_span),
                    label: Some(dirty(&mut state, 16).into()),
                })
                .with_call_chain(chain);
            diag.children_mut().push(
                crate::diagnostics::Subdiag::new(
                    crate::diagnostics::DiagnosticLevel::Note,
                    dirty(&mut state, 24),
                )
                .with_label(span, dirty(&mut state, 16)),
            );
            diag.children_mut()[0].span = Some(span);
            // A styled-only child (`message == None`): the writer derives `"message"` from the
            // parts, and dirty parts exercise the additive-escaped booking of that derived
            // payload.  Appended after the plain child so the `[0].span` above keeps its target.
            let mut parts = Vec::new();
            for _ in 0..(1 + round % 12) {
                parts.push(crate::diagnostics::StringPart {
                    content: dirty(&mut state, 24).into(),
                    style: if round % 2 == 0 {
                        crate::diagnostics::StringPartStyle::Normal
                    } else {
                        crate::diagnostics::StringPartStyle::Highlighted
                    },
                });
            }
            diag = diag.with_highlighted_note(crate::diagnostics::StyledString::new(parts));
            // Several **long** label messages (100+ chars each).  Every other message in this
            // corpus is ≤ 24 chars, i.e. smaller than the constant slack the estimate carries
            // (base 192 + 64, plus the over-booked per-object constants), so the label term's text
            // length was invisible here: a booking that dropped `message.len()` outright still
            // rendered inside the estimate and still satisfied `capacity == estimate`, which is
            // exactly how that term could be wrong while this oracle stayed green.  Two to five
            // 100+-char labels outrun the slack by an order of magnitude, so the term has to be
            // right — and the spans alternate anchor/foreign so both `esc_for` arms are booked
            // alongside the length.
            for i in 0..(2 + round % 4) {
                let label_span = if i % 2 == 0 { span } else { foreign_span };
                diag = diag.with_label(label_span, dirty_at_least(&mut state, 100));
            }
            // And one label whose message is **nothing but** escapes: the random alphabet is 15
            // chars wide, so even a dense draw scatters its escape bytes singly between clean runs,
            // and a run of `\u00XX` hits whose expansion dominates the message is a rare corner of
            // that distribution.  This is 100 chars of nothing else — the named C0 class, the wide
            // class, the `\b`/`\f` pair the writer spells long, and the two structural characters —
            // so the escape *delta*, the other half of `esc(message)`, is the whole cost here.
            diag = diag.with_label(span, CONTROL_DENSE.repeat(10));
            assert_exact::<0>(&diag, &cx, round, false);
            assert_exact::<2>(&diag, &cx, round, false);
            // Pretty mode had exactly one fixture shape; run the full dirty corpus through it so
            // `pretty_overhead`'s heuristic is verified (or names the under-counted class) against
            // C0-dense strings, dirty names, styled-only children and wide coordinates.
            assert_exact::<0>(&diag, &cx, round, true);
            assert_exact::<2>(&diag, &cx, round, true);
        }
    }

    /// Escaping must keep short values inline (no heap) on **both** paths —
    /// the clean fast path and the escaping slow path. This pins the inline
    /// guarantee that the single-buffer assembly relies on: a diagnostic's
    /// JSON is now built in one `String`, and short literals never push it
    /// through an intermediate `CompactString` on the heap.
    #[test]
    fn push_json_str_inlines_short_values() {
        // The writer is `&mut String` (the production buffer), so the inline
        // property is measured on the conversion: a short escaped result still
        // fits `CompactString`'s 24-byte inline limit, a long one does not.
        fn render(s: &str) -> CompactString {
            let mut out = String::with_capacity(s.len() + 2);
            JsonRenderer::push_json_str(&mut out, s);
            CompactString::from(out)
        }

        // Fast path: no characters need escaping.
        let clean = render("error");
        assert!(!clean.is_heap_allocated(), "clean short value on heap");
        assert_eq!(clean.as_str(), "\"error\"");

        // Slow path: contains a character that must be escaped, but the
        // escaped result is still ≤ 24 bytes.
        let escaped = render("say \"hi\"");
        assert!(
            !escaped.is_heap_allocated(),
            "escaped short value on heap: {escaped:?}"
        );
        let v: serde_json::Value = serde_json::from_str(&escaped).expect("valid JSON");
        assert_eq!(v, serde_json::Value::String("say \"hi\"".to_string()));

        // A value too long to inline still round-trips (and is heap-backed).
        let long = render(&"a\n".repeat(40));
        assert!(long.is_heap_allocated(), "long value should be heap-backed");
        serde_json::from_str::<serde_json::Value>(&long).expect("valid JSON");
    }

    /// Control characters beyond the first byte must be escaped. The fast
    /// path's guard must detect a control char at *any* position, not only
    /// byte 0 — otherwise `\x07` (or any non-`\n`/`\r`/`\t` control) past the
    /// start is emitted raw and produces invalid JSON.
    #[test]
    fn push_json_str_escapes_non_first_control_char() {
        for ctrl in ['\u{0}', '\u{7}', '\u{1f}'] {
            let input = format!("a{ctrl}b");
            let mut escaped = String::new();
            JsonRenderer::push_json_str(&mut escaped, &input);
            let v: serde_json::Value = serde_json::from_str(&escaped)
                .unwrap_or_else(|e| panic!("invalid JSON for U+{:04X}: {e}", ctrl as u32));
            assert_eq!(v, serde_json::Value::String(input), "U+{:04X}", ctrl as u32);
            let needle = format!("\\u{:04x}", ctrl as u32);
            assert!(
                escaped.contains(&needle),
                "U+{:04X} not escaped as {needle}: {escaped}",
                ctrl as u32
            );
        }
    }

    #[test]
    fn push_json_str_escapes_backspace_and_formfeed() {
        for (raw, expect) in [("\x08", "\\u0008"), ("\x0C", "\\u000c")] {
            let input = format!("a{raw}b");
            let mut out = String::new();
            JsonRenderer::push_json_str(&mut out, &input);
            assert!(out.contains(expect), "{raw:?} → {out}");
            let v: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
            assert_eq!(v, serde_json::Value::String(input));
        }
    }

    #[test]
    fn push_json_str_resyncs_at_control_structural_boundaries() {
        for ctrl in ['\n', '\r', '\t', '\u{0}', '\u{1f}'] {
            for structural in ['"', '\\'] {
                for pad in 0..16 {
                    let input = format!("{}{ctrl}{structural}{}", "a".repeat(pad), "b".repeat(8));
                    let mut escaped = String::new();
                    JsonRenderer::push_json_str(&mut escaped, &input);
                    let v: serde_json::Value = serde_json::from_str(&escaped).unwrap_or_else(|e| {
                        panic!("invalid JSON ({ctrl:?} {structural:?} {pad}): {e}")
                    });
                    assert_eq!(v, serde_json::Value::String(input));

                    let input = format!("{}{structural}{ctrl}{}", "a".repeat(pad), "b".repeat(8));
                    let mut escaped = String::new();
                    JsonRenderer::push_json_str(&mut escaped, &input);
                    let v: serde_json::Value = serde_json::from_str(&escaped).unwrap_or_else(|e| {
                        panic!("invalid JSON ({structural:?} {ctrl:?} {pad}): {e}")
                    });
                    assert_eq!(v, serde_json::Value::String(input));
                }
            }
        }
    }

    #[test]
    fn json_round_trips_message_with_control_char() {
        let diag = Diagnostic::error("a\x07b").with_span(Span::new(FileId::DUMMY, 0, 1));
        let json = json_of(&diag, false);
        let v: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(v["message"], "a\u{7}b");
    }

    #[test]
    fn test_json_is_valid_with_no_trailing_comma() {
        let diag = Diagnostic::error("cannot find value `x` here")
            .with_code_str(ErrCode::E012)
            .with_span(Span::new(FileId::DUMMY, 12, 13))
            .with_label(Span::new(FileId::DUMMY, 12, 13), "not found");
        let json = json_of(&diag, false);
        let v: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(v["labels"][0]["kind"], "Primary");
        assert!(!json.contains(",}"), "trailing comma: {json}");
    }

    #[test]
    fn test_json_pretty_vs_compact() {
        let diag = Diagnostic::error("x").with_span(Span::new(FileId::DUMMY, 0, 1));
        let compact = json_of(&diag, false);
        let pretty = json_of(&diag, true);
        assert!(!compact.contains('\n'), "compact had newlines: {compact}");
        assert!(pretty.contains('\n'), "pretty had no newlines: {pretty}");
        serde_json::from_str::<serde_json::Value>(&compact).expect("compact valid");
        serde_json::from_str::<serde_json::Value>(&pretty).expect("pretty valid");
    }

    #[test]
    fn test_json_call_chain_kind_is_quoted() {
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(FileId::DUMMY, 0, 1)),
            "main",
        ));
        let diag = Diagnostic::error("x").with_call_chain(chain);
        let json = json_of(&diag, false);
        let v: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(v["callChain"][0]["kind"], "Call");
    }

    /// A chain entry outside the anchor file can be *named* but not *located*:
    /// `anchor_linecol` only computes coordinates for anchor-file spans, so the
    /// entry must carry `file` and no `line`/`column`/`location` — never a
    /// half-filled location and never the anchor's name in place of the real one.
    #[test]
    fn call_chain_foreign_entry_names_file_and_omits_coordinates() {
        let foreign = FileId::from_raw(2);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(foreign, 5, 9)),
            "from real.rs",
        ));
        let diag = Diagnostic::error("x")
            .with_source("a\nb\n")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_foreign_source(foreign, "real.rs", "a\nb\n")
            .with_call_chain(chain);
        let v: serde_json::Value =
            serde_json::from_str(&json_of(&diag, false)).expect("valid JSON");
        let entry = &v["callChain"][0];
        assert_eq!(entry["file"], "real.rs", "{entry}");
        for absent in ["line", "column", "location", "fileId"] {
            assert!(
                entry.get(absent).is_none(),
                "{absent} must be absent: {entry}"
            );
        }
    }

    #[test]
    fn call_chain_file_and_location_agree_under_file_name_override() {
        // Anchor span in the diagnostic's own file, whose display name is
        // overridden; the chain entry points into a foreign file.
        let foreign = FileId::from_raw(2);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(foreign, 0, 1)),
            "from real.rs",
        ));
        let diag = Diagnostic::error("x")
            .with_file_name("custom.ps")
            .with_source("a\nb\n")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_foreign_source(foreign, "real.rs", "a\nb\n")
            .with_call_chain(chain);
        let v: serde_json::Value =
            serde_json::from_str(&json_of(&diag, false)).expect("valid JSON");
        let entry = &v["callChain"][0];
        assert_eq!(entry["file"], "real.rs", "{entry}");
        // Coordinates are only emitted for spans in the anchor file (the line
        // index is the anchor's), but if they were emitted they must describe
        // the same file as `file` — both now come from one resolution.
        if let Some(loc) = entry["location"].as_str() {
            assert!(
                loc.starts_with("real.rs:"),
                "file/location disagree: {entry}"
            );
        }

        // An entry in the anchor file takes the overridden name in both
        // places.
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(FileId::DUMMY, 0, 1)),
            "top",
        ));
        let diag = Diagnostic::error("x")
            .with_file_name("custom.ps")
            .with_source("a\nb\n")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_call_chain(chain);
        let v: serde_json::Value =
            serde_json::from_str(&json_of(&diag, false)).expect("valid JSON");
        let entry = &v["callChain"][0];
        assert_eq!(entry["file"], "custom.ps", "{entry}");
        assert_eq!(entry["location"], "custom.ps:1:1", "{entry}");
    }

    #[test]
    fn stable_id_is_deterministic_and_covers_code_span_message() {
        let a = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 10, 15));
        let b = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 10, 15));
        let different_code = Diagnostic::error("boom")
            .with_code_str(ErrCode::E031)
            .with_span(Span::new(FileId::DUMMY, 10, 15));
        let different_message = Diagnostic::error("bang")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 10, 15));
        assert_eq!(a.stable_id(), b.stable_id(), "identical inputs must agree");
        assert_ne!(a.stable_id(), different_code.stable_id());
        assert_ne!(a.stable_id(), different_message.stable_id());
        // Present in JSON output.
        let json = json_of(&a, false);
        assert!(json.contains("\"id\": \"0x"), "missing id field: {json}");
    }

    #[test]
    fn streams_valid_array_of_multiple_items() {
        use crate::diagnostics::DiagOpts;
        use crate::diagnostics::emitter::Emitter;
        use crate::diagnostics::sink::{StringSink, string};

        let mut diags = vec![
            Diagnostic::error("one").with_code_str(ErrCode::E030),
            Diagnostic::warning("two"),
        ];
        for pretty in [false, true] {
            let mut emitter =
                Emitter::new(JsonRenderer::new(pretty), string(), DiagOpts::default());
            let mut sink = StringSink::new();
            emitter.emit_all_to(&mut diags, &mut sink).unwrap();
            let out = sink.into_string();
            let v: serde_json::Value = serde_json::from_str(&out)
                .unwrap_or_else(|e| panic!("invalid JSON ({pretty}): {e}\n{out}"));
            assert_eq!(v.as_array().unwrap().len(), 2, "out: {out}");
        }
    }

    /// A diagnostic whose message and file name carry every JSON escape
    /// candidate (`"`, `\`, control bytes) must still serialise to valid JSON
    /// that round-trips through `serde_json`.  Exercises the bulk-copy dirty
    /// path of `push_json_escaped_str` end-to-end through the renderer.
    #[test]
    fn json_dirty_message_round_trips() {
        let msg = "a\"b\\c\nd\re\tf\x07g\x1fh";
        let diag = crate::diagnostics::Diagnostic::error(msg)
            .with_span(crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1))
            .with_source("x")
            .with_file_name("weird\"\\file\n.rs");
        for pretty in [false, true] {
            let out = json_of(&diag, pretty);
            let v: serde_json::Value = serde_json::from_str(&out)
                .unwrap_or_else(|e| panic!("invalid JSON ({pretty}): {e}\n{out}"));
            let obj = v.as_object().expect("diagnostic is an object");
            assert_eq!(
                obj.get("message").and_then(|m| m.as_str()),
                Some(msg),
                "message round-trip ({pretty})"
            );
        }
    }

    /// The SWAR `needs_json_escape` must agree with the scalar predicate it
    /// replaces for every byte value and at every 8-byte chunk boundary — the
    /// `hasless`/`has_zero` tricks carry cross-byte borrows that are only
    /// sound for the "any byte" predicate, so this pins them exhaustively.
    /// A corrupt span may start *inside* a multi-byte codepoint — the same
    /// corruption class as an EOF-crossing offset.  `anchor_linecol` clamps to
    /// `source.len()`; the char-boundary floor lives one level down in
    /// `LineIndex::to_linecol`, so the whole class is total (`floor_char_boundary`)
    /// rather than slicing a `&str` mid-codepoint.  Pin it here so a future
    /// "optimisation" that indexes the source directly cannot regress it.
    #[test]
    fn span_start_inside_a_multibyte_char_lands_on_the_boundary() {
        // (source, span.start, expected 1-based column after the floor)
        for (src, inside, want_col) in [
            ("éa\n", 1u32, 1u64),
            ("雪a\n", 1, 1),
            ("雪a\n", 2, 1),
            // Inside 雪 (bytes 1..4) floors to byte 1 — the start of 雪 — which is
            // character 1, i.e. column 2.  The point is that it is a *boundary*,
            // not that the column is 1.
            ("a雪b\n", 2, 2),
        ] {
            let diag = Diagnostic::error("x").with_source(src).with_span(Span::new(
                FileId::DUMMY,
                inside,
                inside + 1,
            ));
            let v: serde_json::Value =
                serde_json::from_str(&json_of(&diag, false)).expect("valid JSON");
            // The floor puts every one of these on the first character of line 1.
            assert_eq!(v["span"]["line"], 1, "{src:?} start {inside}");
            assert_eq!(v["span"]["column"], want_col, "{src:?} start {inside}");
        }
    }

    /// `needs_index` gates every coordinate on the diagnostic having a first
    /// span.  A diagnostic with labels but *no* primary span must emit the labels
    /// without coordinates — never line/column against a source its spans were
    /// not resolved against.
    #[test]
    fn labels_without_a_primary_span_carry_no_coordinates() {
        let diag = Diagnostic::error("x")
            .with_source("a\nb\n")
            .with_label(Span::new(FileId::DUMMY, 2, 3), "here");
        let v: serde_json::Value =
            serde_json::from_str(&json_of(&diag, false)).expect("valid JSON");
        let label = &v["labels"][0];
        assert_eq!(label["message"], "here");
        for absent in ["line", "column", "location"] {
            assert!(
                label.get(absent).is_none(),
                "{absent} must be absent without a primary span: {label}"
            );
        }
    }

    /// Adjacency matrix for the SWAR escape masks.
    ///
    /// `hasless`/`has_zero` propagate borrows across byte lanes, so a whole-chunk
    /// mask flags *false positives* above a true hit: a space right after a
    /// control byte, `'#'` right after `'"'`, `']'` right after `'\'`.  The old
    /// per-chunk "lowest lane wins" reading was safe; the drain-all-lanes
    /// iterators are only safe with masks that are exact **per lane**, so any
    /// regression here turns ordinary indented text into a `C0_ESCAPED` index
    /// panic (and, through the panic handler, a lost diagnostic).
    #[test]
    fn escape_masks_are_exact_per_lane() {
        // Alphabet deliberately excludes `\b`/`\f`: this writer spells C0 as `\u0008`/`\u000c`,
        // serde_json uses `\b`/`\f`.  Extend only with a normalizing comparator.
        let needles = [b'"', b'\\', b'\n', b'\t', 0x00u8, 0x01, 0x1f];
        let neighbours = [0x20u8, b'#', b']', b'a', 0x7f, 0x80, 0xff, b'\n', b'\t'];
        for n in needles {
            for m in neighbours {
                for len in 1..=8usize {
                    let mut bytes = vec![0x41u8; len];
                    bytes[len - 1] = n;
                    let mut s = String::from_utf8(bytes).expect("ASCII");
                    if len < 8 {
                        s.push(m as char);
                    }
                    let mut out = String::new();
                    JsonRenderer::push_json_str(&mut out, &s);
                    assert_eq!(
                        out,
                        serde_json::to_string(&s).expect("serde escapes"),
                        "needle {n:#04x} neighbour {m:#04x} len {len}: {s:?}"
                    );
                }
            }
        }
    }

    /// End-to-end differential against `serde_json`'s escaper, driven through the
    /// **production** entry point rather than the test-only predicate view:
    /// `next_json_escape_byte` mirrors the dispatch policy, so a change to
    /// `SHORT_FUSED_MAX` or to the long path's stream merge could drift while that
    /// test kept passing.  Also pins lengths 63/64/65 (the short/long boundary)
    /// with an escape as the final byte, and a control-dense 4 KiB string, where
    /// the old restart-per-hit scanner did ~8× redundant work.
    /// Every C0 byte must escape to `\u00XX` with **its own index**, and
    /// The escape scanners must never select a byte outside `{ <0x20, '"', '\\' }`.
    ///
    /// `push_json_escaped` indexes `C0_ESCAPED` for the C0 class, so a scanner that yielded
    /// `0x7F` (or any other out-of-set byte) is an index-out-of-bounds panic in **release**, not
    /// "odd output".  The check covers every byte value in every lane of a chunk, and the
    /// positive control keeps it from being vacuously true.
    #[test]
    fn scanners_never_select_0x7f() {
        for lane in 0..8usize {
            for probe in [0x7Fu8, 0x20, 0x7E, 0x80, 0xC2, 0xE2, 0xA0] {
                let mut v = [b'a'; 16];
                v[lane] = probe;
                assert_eq!(
                    super::next_json_escape_byte(&v),
                    None,
                    "probe {probe:#04x} in lane {lane} must not be selected"
                );
                for at in super::EscapeIter::new(&v) {
                    let b = v[at];
                    assert!(
                        b < 0x20 || b == b'"' || b == b'\\',
                        "selected {b:#04x} at {at} (lane {lane})"
                    );
                }
            }
        }
        // Positive control: the three classes really are selected.
        for probe in [0x00u8, 0x1F, b'"', b'\\'] {
            let v = [probe; 8];
            assert_eq!(
                super::next_json_escape_byte(&v),
                Some(0),
                "probe {probe:#04x} must be selected"
            );
        }
    }

    /// A quoted, control-dense scalar reserved exactly must not reallocate.
    ///
    /// `push_json_str` reserved `len + 2` and let the body reserve `len + extra` at length 1, so the
    /// closing quote was one byte past the guarantee exactly when `extra > len` — the case this
    /// corpus builds.  The body's own capacity-identity pin could not see it; only the composed
    /// write can.
    #[test]
    fn a_quoted_scalar_needs_no_reallocation_when_reserved_exactly() {
        let s = "\u{1}\u{1}\u{1}a\u{2}"; // 4 C0 bytes (5 extra each) + 1 byte
        let extra = super::escaped_extra(s.as_bytes());
        assert!(
            extra > s.len(),
            "the corpus must out-grow its input: {extra}"
        );
        let mut out = String::with_capacity(s.len() + extra + 2);
        super::JsonRenderer::push_json_str(&mut out, s);
        assert_eq!(
            out.capacity(),
            s.len() + extra + 2,
            "the quoted scalar grew"
        );
        assert_eq!(
            out.len(),
            s.len() + extra + 2,
            "length must match the reserve"
        );
        // `\u0001` here is six ASCII bytes; the Rust-escaped form is `"\\u0001"`.
        assert_eq!(out, "\"\\u0001\\u0001\\u0001a\\u0002\"");
    }

    /// An exactly-reserved hex id write must not reallocate.
    ///
    /// The reserve said 18 for a 20-byte write (`"0x` is 3 bytes, not 2), so `push_hex64`'s own
    /// `reserve(16)` forced an amortized growth.  The waste is invisible in the output — both
    /// the text and the byte count were correct — and `estimate_cap`'s >=256-byte headroom hides
    /// it on the main path, so a capacity assertion is the only witness.
    #[test]
    fn hex_id_write_does_not_reallocate_when_reserved_exactly() {
        let mut out = String::with_capacity(20);
        out.push_str("\"0x");
        super::super::fmt::push_hex64(&mut out, u64::MAX);
        out.push('"');
        assert_eq!(out, "\"0xffffffffffffffff\"");
        assert_eq!(out.len(), 20);
        assert_eq!(
            out.capacity(),
            20,
            "an exactly-reserved hex write grew the buffer"
        );
    }

    /// [`escaped_extra`] must predict the added bytes exactly.
    ///
    /// The table is const-asserted entry by entry now, but the *writer* and the
    /// *reservation* are two code paths: a drift in either still yields a legal escape of
    /// the wrong byte, or an under-count that silently grows a second allocation.  The
    /// mixed corpus runs past the old `SmallVec<[usize; 8]>` inline buffer — the case that
    /// used to heap-allocate in the middle of the "one allocation" claim.
    #[test]
    fn every_c0_byte_escapes_to_its_own_index() {
        for b in 0u8..0x20 {
            let input = String::from_utf8(vec![b]).expect("C0 bytes are single-byte UTF-8");
            let mut out = String::new();
            push_json_escaped_str(&mut out, &input);
            // `serde_json` is *not* a spelling oracle here: it emits `\b`/`\f` where this
            // writer uses the (equally legal) `\u00XX`, so comparing bytes would pin one
            // arbitrary choice.  What matters is that the escape decodes back to the same
            // byte — checked by a round-trip through the reference parser — and that its
            // *shape* matches the writer's three weight classes, which is what
            // `escaped_extra` reserves for.
            let decoded: String = serde_json::from_str(&format!("\"{out}\"")).expect("valid JSON");
            assert_eq!(decoded, input, "byte {b:#04x} did not round-trip");
            let named = matches!(b, b'\n' | b'\r' | b'\t');
            assert_eq!(
                out.len(),
                if named { 2 } else { 6 },
                "byte {b:#04x} has the wrong escape width: {out:?}"
            );
            assert_eq!(
                escaped_extra(input.as_bytes()),
                out.len() - input.len(),
                "escaped_extra must match the bytes written for {b:#04x}"
            );
        }
        // Mixed corpus past the old `SmallVec<[usize; 8]>` inline buffer, so all three
        // weight classes (structural, named, wide C0) are present in one chunk stream.
        let mixed = "\"a\u{1}b\\c\u{2}\u{3}\u{4}\u{5}\t\n\r\u{6}\u{7}\"";
        let mut out = String::new();
        push_json_escaped_str(&mut out, mixed);
        assert_eq!(
            escaped_extra(mixed.as_bytes()),
            out.len() - mixed.len(),
            "escaped_extra must stay exact past the ninth escape"
        );

        // Mechanical one-allocation pin: `push_json_escaped_str` reserves
        // `len + escaped_extra`, so a buffer pre-sized to exactly that must never
        // reallocate.  This is the property the old collect-into-`SmallVec` shape had only
        // on strings with fewer than nine escapes.  (`push_json_str` adds the two quotes
        // on top with its own reserve; that outer layer is unchanged and is not what this
        // pins.)
        let mut pre = String::with_capacity(mixed.len() + escaped_extra(mixed.as_bytes()));
        let capacity = pre.capacity();
        push_json_escaped_str(&mut pre, mixed);
        assert_eq!(
            pre.capacity(),
            capacity,
            "an exact reserve must make the append allocation-free"
        );
    }

    #[test]
    fn push_json_str_matches_serde_json_across_the_dispatch_boundary() {
        // Same caveat as `escape_masks_are_exact_per_lane`: no `\b`/`\f` in the alphabet, because
        // this writer emits `\u0008`/`\u000c` where serde emits `\b`/`\f`.
        fn check(s: &str, ctx: &str) {
            let mut out = String::new();
            JsonRenderer::push_json_str(&mut out, s);
            let want = serde_json::to_string(s).expect("serde_json escapes any &str");
            assert_eq!(out, want, "{ctx} (len {}): {s:?}", s.len());
        }

        // Boundary band: an escape as the last byte of a 63/64/65/66-byte value,
        // plus the same with a control and with a quote.
        for len in [0usize, 1, 7, 8, 9, 62, 63, 64, 65, 66, 127, 128, 129] {
            for esc in ['\n', '"', '\\', '\u{7}'] {
                let mut s = "a".repeat(len.saturating_sub(1));
                if len > 0 {
                    s.push(esc);
                }
                check(&s, "boundary");
            }
        }
        // Control-dense long value: every byte an escape, past the fused threshold.
        check(&"\n".repeat(4096), "dense-newline");
        // Structural-dense long value (exercises the memchr2 stream).
        check(&"\"".repeat(4096), "dense-quote");
        // Mixed, including a multi-byte codepoint adjacent to escapes, so the
        // byte-level scanner and the char-boundary slice agree.
        check(&"é\n雪\"\\\u{1}".repeat(200), "mixed");
    }

    /// Every variant of the five tables `push_json_str_static` trusts must be escape-free ASCII.
    /// A hostile new name would otherwise ship invalid JSON in release; extend these arrays with
    /// any added variant (the tables live outside this module).
    #[test]
    fn static_vocabulary_is_escape_free() {
        use crate::diagnostics::chain::ChainEntryKind;
        use crate::diagnostics::label::AnnotationKind;
        use crate::diagnostics::level::DiagnosticLevel;
        use crate::diagnostics::{
            Applicability, SuggestionStyle, annotation_kind_name, applicability_name,
            chain_entry_kind_name, suggestion_style_name,
        };

        let mut names: Vec<&'static str> = Vec::new();
        for lvl in [
            DiagnosticLevel::Info,
            DiagnosticLevel::Note,
            DiagnosticLevel::Help,
            DiagnosticLevel::Warning,
            DiagnosticLevel::Error,
            DiagnosticLevel::Fatal,
        ] {
            names.push(lvl.as_str());
        }
        for k in [
            AnnotationKind::Primary,
            AnnotationKind::Secondary,
            AnnotationKind::Note,
            AnnotationKind::Help,
        ] {
            names.push(annotation_kind_name(k));
        }
        for a in [
            Applicability::MachineApplicable,
            Applicability::MaybeIncorrect,
            Applicability::HasPlaceholders,
            Applicability::Unspecified,
        ] {
            names.push(applicability_name(a));
        }
        for s in [
            SuggestionStyle::ShowAlways,
            SuggestionStyle::ShowCode,
            SuggestionStyle::HideCodeInline,
            SuggestionStyle::HideCodeAlways,
            SuggestionStyle::CompletelyHidden,
        ] {
            names.push(suggestion_style_name(s));
        }
        for k in [
            ChainEntryKind::Call,
            ChainEntryKind::Inlined,
            ChainEntryKind::Reference,
            ChainEntryKind::Defines,
        ] {
            names.push(chain_entry_kind_name(k));
        }
        for name in names {
            assert!(
                !super::needs_json_escape(name),
                "static vocabulary needs escaping: {name:?}"
            );
            assert!(name.is_ascii(), "vocabulary must stay ASCII: {name:?}");
        }
    }

    /// Compact top-level keys use a bare `,`; the flat `{"k": v, …}` helpers own `", "`.
    #[test]
    fn compact_top_level_separator_is_bare_and_flat_keys_keep_the_space() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let diag = Diagnostic::error("boom")
            .with_source("x\n")
            .with_file_name("a.ps")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_label(Span::new(FileId::DUMMY, 0, 1), "here");
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        super::JsonRenderer::new(false).write_diagnostic::<0>(&diag, &cx, &mut out);
        assert!(
            out.contains(",\"message\":"),
            "top-level keys use a bare comma: {out}"
        );
        assert!(
            out.contains(", \"end\":"),
            "flat keys keep the \", \" spelling: {out}"
        );
    }

    #[test]
    fn needs_json_escape_matches_scalar() {
        fn scalar(s: &str) -> bool {
            s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\')
        }
        // `needs_json_escape` and `next_json_escape_byte` are two views of the
        // same SWAR predicate — pin both against the scalar reference and, when
        // a candidate exists, confirm the position actually names one.
        // The first-hit position is what the bulk copy in
        // `push_json_escaped_str` slices on; asserting only that *some* escape
        // byte was found let a regression that returns a later hit pass while
        // silently copying an escape verbatim.
        fn scalar_first(s: &str) -> Option<usize> {
            s.bytes().position(|b| b < 0x20 || b == b'"' || b == b'\\')
        }
        fn check(s: &str, ctx: &str) {
            let want = scalar(s);
            assert_eq!(needs_json_escape(s), want, "{ctx}: needs_json_escape");
            let pos = next_json_escape_byte(s.as_bytes());
            assert_eq!(pos.is_some(), want, "{ctx}: next_json_escape_byte");
            assert_eq!(
                pos,
                scalar_first(s),
                "{ctx}: next_json_escape_byte must name the first escape, not any"
            );
            if let Some(i) = pos {
                let b = s.as_bytes()[i];
                assert!(
                    b < 0x20 || b == b'"' || b == b'\\',
                    "{ctx}: pos {i} = {b:#04x} is not an escape byte"
                );
            }
        }
        // Every ASCII single byte (0x00..=0x7F) as a 1-byte string — all are
        // valid UTF-8.  Multi-byte continuations can't be a single-byte `&str`.
        for byte in 0u8..0x80 {
            let buf = [byte];
            let s = simdutf8::basic::from_utf8(&buf).unwrap();
            check(s, &format!("single byte {byte:#04x}"));
        }
        // Escape candidate at each position 0..=16, padded clean on both sides
        // — hits every offset within and across 8-byte chunks.
        let clean = "aaaaaaaaaaaaaaaaa"; // 17 clean bytes
        for pos in 0..=16usize {
            for cand in [b'\n', b'\r', b'\t', b'"', b'\\', 0x00u8, 0x1f, 0x20, 0x7f] {
                let mut bytes = clean.as_bytes().to_vec();
                bytes[pos] = cand;
                let s = String::from_utf8(bytes).unwrap();
                check(&s, &format!("cand {cand:#04x} at pos {pos}"));
            }
        }
        // Lengths straddling the 8-byte chunk boundary with clean content.
        for len in 0..=17 {
            let s = &"abcdefghijklmnopqrstuvwxyz"[..len];
            check(s, &format!("clean len {len}"));
        }
        // A long clean string (multiple full chunks) and one dirty at the end.
        let long_clean = &"a".repeat(200);
        check(long_clean, "long clean");
        let long_dirty = format!("{}{}", "a".repeat(200), "\\");
        check(&long_dirty, "long dirty");
    }

    #[test]
    fn child_diagnostics_are_serialized() {
        let diag = Diagnostic::error("parent").with_highlighted_note(
            crate::diagnostics::StyledString::new(vec![crate::diagnostics::StringPart {
                content: "child".into(),
                style: crate::diagnostics::StringPartStyle::Highlighted,
            }]),
        );
        let out = json_of(&diag, false);
        assert!(out.contains("\"children\""), "children missing: {out}");
        assert!(out.contains("\"styledMessage\""), "styled missing: {out}");
        assert!(
            out.contains("\"highlighted\": true"),
            "highlight missing: {out}"
        );
        assert!(out.contains("child"), "child text missing: {out}");
    }

    #[test]
    fn empty_pretty_batch_is_valid_empty_array() {
        let opts = crate::diagnostics::DiagOpts::default();
        let mut emitter = crate::diagnostics::emitter::Emitter::new(
            JsonRenderer::new(true),
            crate::diagnostics::sink::string(),
            opts,
        );
        let mut diags: Vec<Diagnostic<'static>> = Vec::new();
        let mut sink = crate::diagnostics::sink::StringSink::new();
        emitter.emit_all_to(&mut diags, &mut sink).unwrap();
        let out = sink.into_string();
        let v: serde_json::Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(v, serde_json::Value::Array(Vec::new()));
    }

    /// An empty pretty batch closes as `[\n\n]\n`, **not** `[]`.
    ///
    /// Recorded decision, not an oversight: `begin` cannot know the element
    /// count (the `Renderer` trait's batch hooks take no count and are called
    /// unconditionally), and the leading `\n` has to be emitted before any
    /// element — the parallel path stitches per-worker chunks by index, so no
    /// single `render_into` may own the array prefix.  The alternatives were a
    /// batch pre-scan (costs a full pass to save one newline on an empty batch)
    /// or moving the prefix into the stitcher (breaks chunk independence).
    /// `[\n]\n` is valid JSON and parses to the same empty array.
    #[test]
    fn empty_pretty_batch_is_valid_and_pinned() {
        let mut sink = crate::diagnostics::sink::StringSink::new();
        let r = JsonRenderer::new(true);
        r.begin(&mut sink).unwrap();
        r.end(&mut sink).unwrap();
        let out = sink.into_string();
        assert_eq!(out, "[\n\n]\n");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&out).expect("valid JSON"),
            serde_json::Value::Array(Vec::new())
        );

        // Non-empty keeps the jq-style layout: `[\n` … `\n]\n`.
        let mut sink = crate::diagnostics::sink::StringSink::new();
        r.begin(&mut sink).unwrap();
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let diag = Diagnostic::error("boom").with_code_str(ErrCode::E030);
        let mut body = String::new();
        r.render_into(&diag, &cx, &mut body);
        sink.write_str(&body).unwrap();
        r.end(&mut sink).unwrap();
        let out = sink.into_string();
        assert!(out.starts_with("[\n"), "{out:?}");
        assert!(out.ends_with("\n]\n"), "{out:?}");
        serde_json::from_str::<serde_json::Value>(&out).expect("valid JSON");
    }

    /// A render panic must not break the batch.  `Renderer::render_internal_error`
    /// exists for exactly this: the flat-text marker the other formats use would
    /// splice prose into the array and make the *whole* batch unparseable, so
    /// JSON overrides it with a real object.
    #[test]
    fn internal_error_placeholder_stays_valid_json() {
        for pretty in [true, false] {
            let r = JsonRenderer::new(pretty);
            let mut body = String::new();
            r.render_internal_error(&mut body);
            let value: serde_json::Value =
                serde_json::from_str(&body).expect("the placeholder must parse as JSON");
            assert_eq!(
                value["level"], "error",
                "the placeholder must name its severity: {body:?}"
            );
            assert!(
                value["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("panicked")),
                "the placeholder must name the failure: {body:?}"
            );
            // Schema uniformity: a consumer that reads `id` unconditionally must
            // not meet an element without one — and the placeholder is exactly
            // the element it most needs to identify.
            let id = value["id"].as_str().expect("placeholder must carry an id");
            assert!(
                id.starts_with("0x") && id.len() > 2,
                "placeholder id must be hex-shaped like a real one: {id:?}"
            );
            assert_eq!(value["id"], format!("0x{INTERNAL_ERROR_ID:016x}"));

            // …and inside a batch the array still parses end to end.
            let mut sink = crate::diagnostics::sink::StringSink::new();
            r.begin(&mut sink).unwrap();
            body.clear();
            r.render_internal_error(&mut body);
            sink.write_str(&body).unwrap();
            r.end(&mut sink).unwrap();
            let batch = sink.into_string();
            serde_json::from_str::<serde_json::Value>(&batch).unwrap_or_else(|e| {
                panic!("a panicking diagnostic must not corrupt the batch: {e}\n{batch:?}")
            });
        }
    }
}
