//! Short single-line renderer — one greppable line per diagnostic.
//!
//! Mirrors the `gcc` / `rustc --error-format=short` shape that editor
//! error-list parsers, `:make` integrations, and CI log summarisers
//! consume:
//!
//! ```text
//! src/main.ps:12:5: error[E030]: type mismatch
//! ```
//!
//! Every component already exists in the diagnostic core (`DiagMessage`,
//! `LineIndex::linecol_display`, `ErrCode::code()`); this renderer is the
//! small adapter that serialises them onto one line.  No box drawing, no
//! source context, no suggestions, no summary — those belong to the
//! human renderer.

use super::fmt;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::render::{RenderCtx, Renderer};
use std::borrow::Cow;

/// One-line `file:line:col: level[code]: message` renderer.
///
/// A diagnostic with no resolvable location falls back to
/// `file:start..end: …` (byte range) or `level[code]: …` (no source at all),
/// so the shape stays greppable even for malformed input.
///
/// # Sanitizer scope, stated (invisible characters are deliberately kept)
///
/// U+200B (ZWSP), U+200C (ZWNJ), U+200D (ZWJ), U+2060 (word joiner) and U+FEFF (BOM/ZWNBSP) pass
/// through unchanged.  They are neither line breaks, C0/C1 controls, nor bidi overrides, so the
/// documented scope of this sanitizer does not cover them.  **The gate split matters:** U+200B/C/D
/// and U+2060 are `0xE2`-lead and *are* routed to the state machine; U+FEFF is `0xEF 0xBB 0xBF`,
/// and `0xEF` is not in the gate's byte set, so a U+FEFF-bearing message takes the **fast path**
/// and is copied verbatim.  Dropping U+FEFF is therefore *not* free: it would need `0xEF` in the
/// gate, which routes every variation-selector/fullwidth char to the slow path — and, worse, adding
/// it to the drop set without touching the gate would drop it only when some *other* special byte
/// routes the message, i.e. a fast/slow-path divergence.
///
/// Not adopted, because it is a product decision rather than a correctness fix: the risk is that
/// zero-width characters can spoof a `file:line:col` stream in CI logs.  Trigger for reopening: a
/// product call to make the one-line format "greppable and unspoofable"; the edit is one line in
/// the drop set plus per-codepoint pins for both the file-name and message paths.
///
/// Colour, when enabled, is applied only to the `level[code]` tag — the
/// location and message stay uncoloured so a pipeline that strips ANSI
/// still sees a clean `file:line:col: message` line.
pub struct ShortRenderer {
    use_color: bool,
}

impl ShortRenderer {
    /// Plain text (no ANSI colour).  The `--error-format=short` default.
    #[must_use]
    pub fn new() -> Self {
        ShortRenderer { use_color: false }
    }

    /// Coloured `level[code]` tag (interactive terminals only).
    #[must_use]
    pub fn colored() -> Self {
        ShortRenderer { use_color: true }
    }
}

impl Default for ShortRenderer {
    fn default() -> Self {
        Self::new()
    }
}

/// Byte offset of the first break character the flattening rule recognises.
///
/// **Test-only.**  The oracle used `memchr3` on the original byte set, which
/// cannot express U+2028/U+2029 (multi-byte), so it silently stopped being an
/// oracle for the whole rule the moment those were added.
#[cfg(test)]
fn first_break_byte(s: &str) -> Option<usize> {
    s.char_indices()
        .find(|&(_, c)| matches!(c, '\n' | '\r' | '\t' | '\u{2028}' | '\u{2029}'))
        .map(|(i, _)| i)
}

/// Reference implementation of the flattening rule — **test-only**.
///
/// Production goes through [`push_sanitized_flattened`], which fuses sanitizing
/// and flattening into one character pass; this two-stage form exists so the
/// differential test has an independent oracle.  It used to be the production
/// path, and its offset contract (a break offset into the *original* bytes) is a
/// panic-on-misuse footgun if anyone revives that architecture, hence the
/// assertion below.
#[cfg(test)]
#[inline]
fn push_flattened(out: &mut String, msg: &str, first: Option<usize>) {
    debug_assert!(
        first.is_none_or(|o| o < msg.len() && msg.is_char_boundary(o)),
        "push_flattened offset {first:?} is not a char boundary of a {} byte message",
        msg.len()
    );
    // Fast path: no break byte — straight copy.  The caller already scanned
    // for the first break while sanitizing, so this needs no second memchr3.
    let Some(_first) = first else {
        out.push_str(msg);
        return;
    };

    // Empty segments are exactly the interior/edges of a break run, so
    // skipping them *is* the run-collapsing rule — no second buffer needed.
    // `first` is used only by the assert above: the split below deliberately
    // walks from byte 0.  (An earlier comment claimed this seeded the loop with
    // the fast path's offset; it never did, and recreating the trim rule at a
    // shifted segment boundary is exactly the divergence this oracle exists to
    // catch.)
    // Segment edges abut a break, so a space there is part of the run: trim the
    // trailing spaces of every segment that a break follows and the leading
    // spaces of every segment that a break precedes, drop what is left empty,
    // and join with exactly one space.  This is the rule the fused path above
    // implements in one pass; the differential test pins them together.
    let mut segs = msg
        .split(['\n', '\r', '\t', '\u{2028}', '\u{2029}'])
        .peekable();
    let mut first_seg = true;
    let mut index = 0usize;
    while let Some(raw) = segs.next() {
        // `peek` is the last-segment test, so no collection is needed.
        let is_last = segs.peek().is_none();
        let mut seg = raw;
        if index > 0 {
            seg = seg.trim_start_matches(' ');
        }
        if !is_last {
            seg = seg.trim_end_matches(' ');
        }
        if !seg.is_empty() {
            if !first_seg {
                out.push(' ');
            }
            out.push_str(seg);
            first_seg = false;
        }
        index += 1;
    }
}

/// Could these bytes require a sanitize/flatten change at all?
///
/// The shipped predicate is **sequence-precise**, not the coarse four-byte-presence mask an
/// earlier version of this doc described.  It is `ascii::special_at`, byte for byte:
///
/// * `0x00..=0x1F` — the C0 controls, which includes the three breaks (`\n`, `\r`, `\t`);
/// * `0x7F` — DEL;
/// * `0xC2` **followed by `0x80..=0x9F`** — a C1 control (`U+0080..=U+009F`), the only
///   controls outside C0/DEL.  A bare `0xC2` is *not* an event (NBSP is `C2 A0` and must stay
///   on the borrowed fast path);
/// * `0xD8` **followed by `0x9C`** — U+061C ARABIC LETTER MARK.  Ordinary Arabic letters share
///   the `0xD8` lead but not the continuation byte, so they stay clean; the old
///   lead-only over-stop is recorded as a known tradeoff in the gate's history, not as the
///   shipped rule;
/// * `0xE2` followed by the exact second/third-byte sets for `U+200E`/`U+200F`,
///   `U+2028`/`U+2029`, the `U+202A..=U+202E` overrides and the `U+2066..=U+2069` isolates —
///   every non-ASCII break or direction character this renderer touches.
///
/// **The coarse form (`< 0x20 || 0x7F || 0xC2 || 0xD8 || 0xE2` with no continuation check) is
/// not what ships**, and must not be substituted for this one: it would take NBSP and ordinary
/// Arabic down the slow path (harmless), but a maintainer "simplifying" in the other direction —
/// loosening `special_at` while keeping a coarse mask — would create a false *negative* (a C1
/// control riding the borrowed "clean" path), which is a sanitizer bypass.  The mask has one
/// home (`ascii::first_special`), and its candidates are resolved through `special_at`.
///
/// Deferred (measurement-gated): vectorizing this **sequence-precise** predicate.  The 8-byte
/// SWAR form has a straight SSE2/AVX2 port for the candidate mask — unsigned `min_epu8(v, 0x1F)
/// == v` plus `cmpeq` for `0x7F`/`0xC2`/`0xD8`/`0xE2` (the unsigned compare avoids
/// mis-flagging `0x80..0x9F` the way a signed `cmpgt` would) — followed by a scalar resolve of
/// each candidate through `special_at`, exactly as the shipped scan does.  The predicate is
/// sub-ns today, so it needs a `short/clean_message` A/B before landing.
#[inline]
fn needs_flatten_or_sanitize(s: &[u8]) -> bool {
    // The mask has **one home**: `ascii::first_special` (per-lane-exact SWAR candidate scan,
    // with `below_20` masked by `!x` so continuation bytes are not misread as controls), whose
    // candidates are resolved by `special_at`.  This predicate is its dirty-gate form — space is
    // not an event for the gate, because a space run is emitted byte-identically and need not pay
    // the machine.
    //
    // A false positive would only be slower; a false negative would leak a break/control/bidi
    // character into the "one physical line" output, which is why
    // `every_special_char_trips_the_gate` pins the set exhaustively over `char::MAX` and
    // `scan_line_starts_and_ascii_capped`'s differential corpus pins the SWAR against the scalar
    // predicate.
    crate::diagnostics::ascii::first_special(s) != usize::MAX
}

#[cfg(test)]
fn push_sanitized_flattened(out: &mut String, msg: &str) {
    // Clean fast path.  Without a break, control or bidi byte, `pending_break` can
    // never be set, so no space run is truncated, no joiner is emitted and no char is
    // replaced: the output is byte-identical to the input.  The dominant case *is* a
    // clean ASCII sentence.
    if !needs_flatten_or_sanitize(msg.as_bytes()) {
        out.push_str(msg);
        return;
    }
    push_sanitized_flattened_unchecked(out, msg);
}

/// The writes the flatten machine needs, so it can run once into a counter (sizing) and once
/// into the real buffer (write) with **no intermediate `String`**.
trait FlattenSink {
    fn len(&self) -> usize;
    fn push_str(&mut self, s: &str);
    fn push(&mut self, c: char);
    fn truncate(&mut self, n: usize);
}

impl FlattenSink for String {
    #[inline]
    fn len(&self) -> usize {
        String::len(self)
    }
    #[inline]
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s);
    }
    #[inline]
    fn push(&mut self, c: char) {
        String::push(self, c);
    }
    #[inline]
    fn truncate(&mut self, n: usize) {
        String::truncate(self, n);
    }
}

/// Sizing twin: same machine, byte arithmetic only.
#[derive(Default)]
struct FlatLen(usize);

impl FlattenSink for FlatLen {
    #[inline]
    fn len(&self) -> usize {
        self.0
    }
    #[inline]
    fn push_str(&mut self, s: &str) {
        self.0 += s.len();
    }
    #[inline]
    fn push(&mut self, c: char) {
        self.0 += c.len_utf8();
    }
    #[inline]
    fn truncate(&mut self, n: usize) {
        debug_assert!(n <= self.0, "truncate past the written prefix");
        // Clamp rather than assign: a mark larger than what was written is a
        // state-machine/sink disagreement.  Clamping can only over-reserve
        // (safe); assigning would silently *grow* the recorded length and mask
        // the bug while corrupting the reservation.
        self.0 = self.0.min(n);
    }
}

/// Emit the pending plain run, bridging a preceding break with the joiner rule.
fn flush_run<S: FlattenSink>(
    out: &mut S,
    msg: &str,
    upto: usize,
    run_start: &mut Option<usize>,
    pending_break: &mut bool,
    space_run: &mut Option<usize>,
    emitted: &mut bool,
) {
    let Some(start) = run_start.take() else {
        return;
    };
    if *pending_break {
        if *emitted {
            out.push(' ');
        }
        *pending_break = false;
    }
    out.push_str(&msg[start..upto]);
    *space_run = None;
    *emitted = true;
}

/// The sanitize/flatten state machine alone: the caller has already proven the bytes are dirty.
fn push_sanitized_flattened_unchecked<S: FlattenSink>(out: &mut S, msg: &str) {
    // Sanitize and flatten in one pass, byte-identical to `push_flattened`'s
    // split/trim/join rule: segment edges abut a break, so a space there belongs
    // to the run — the *trailing* spaces of a segment a break follows are
    // retracted (`out.truncate`, the mark is the start of the current space run),
    // the *leading* ones after a break are absorbed, and segments join with
    // exactly one space.
    //
    // Suppressing the joiner alone is not enough: spaces pushed before the break
    // are already in the buffer.  `"a  \tb"` used to emit `"a  b"` where the
    // reference emits `"a b"`, and `" \ta"` emitted `" a"` vs. `"a"`.
    let mut emitted = false; // a non-space char survives the truncation
    let mut pending_break = false;
    let mut space_run: Option<usize> = None; // where the trailing space run began
    // Bulk path.  A run of *plain* chars — not a break, not a space, not a
    // control, not a bidi override — is copied with one `push_str` instead of one
    // `push` per char.  It cannot interact with the space/break state machine
    // (a run contains neither), so the rules above stay in force; only the store
    // changes.  Messages are the hot component of this format, and the dominant
    // case is a long ASCII sentence.
    let mut run_start: Option<usize> = None;
    // A **byte cursor**, not a `Peekable<char_indices>`: the ASCII-run scan below finds the run end
    // in 8-byte SWAR steps, and the old loop then walked back over that run one `peek()` + one
    // `next()` per byte — the exact bytes the scan had just touched, now re-decoded singly.  With a
    // cursor the run is `pos = end` (a store), and a `char` is decoded only at an *event*: a
    // non-graphic byte, a break, a control, a bidi override, or a space run.  The state machine and
    // the emitted bytes are unchanged — `merged_render_matches_three_walk_pipeline` and
    // `fused_sanitize_flatten_matches_reference_bytes` pin them byte for byte.
    //
    // Invariant: `pos` is always a char boundary.  Every advance is either a whole `char_len_utf8`
    // or a byte the SWAR scan certified as ASCII-graphic (`0x21..=0x7E`, single-byte by
    // construction), and a space run is a run of `0x20` bytes.
    let bytes = msg.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        // State space (the four latches): `run_start` marks a plain run being
        // accumulated; `pending_break` means a break is waiting to emit its
        // joiner; `space_run` is the mark of a retractable trailing space run;
        // `emitted` is whether anything has been written (it suppresses the
        // leading joiner).  A break *takes* the space run (truncating it), so
        // `pending_break && space_run.is_some()` is unreachable — pin it.
        debug_assert!(
            !(pending_break && space_run.is_some()),
            "a break retracts the pending space run; both cannot be armed"
        );
        // One scan covers the whole plain run: ASCII graphics plus any multi-byte char whose
        // lead is not `0xC2`/`0xE2` (the only leads a break/control/bidi char can use).  A run
        // contains neither a space nor an event byte, so it cannot interact with the space/break
        // state machine; it is flushed by byte range.  This replaced the old ASCII-only
        // `is_ascii_graphic` + `first_byte_outside_range` block and the per-char decode for
        // non-ASCII plain text, which made CJK/Cyrillic prose pay one decode per character.
        //
        // The mask is exactly the set of bytes that can *begin* an event
        // (`ascii::first_special_or_space`); continuation bytes (`0x80..=0xBF`) are never in it,
        // so a flagged position is always a char boundary.
        let end = crate::diagnostics::ascii::first_special_or_space(&bytes[pos..]);
        if end != 0 {
            if run_start.is_none() {
                run_start = Some(pos);
            }
            pos = if end == usize::MAX {
                bytes.len()
            } else {
                pos + end
            };
            continue;
        }
        // `pos` is at a space or an event byte, hence a char boundary.
        let c = msg[pos..]
            .chars()
            .next()
            .expect("pos is a char boundary and < len");
        let next = pos + c.len_utf8();
        flush_run(
            out,
            msg,
            pos,
            &mut run_start,
            &mut pending_break,
            &mut space_run,
            &mut emitted,
        );
        // A space cannot be a control or a bidi override, so it takes its own path before either
        // predicate is evaluated: on space-heavy prose (the common case) that saves two calls per
        // word.  The `pending_break` sub-case moves with it unchanged — a space after a break is
        // absorbed and the loop stays pending, so a whole run collapses.
        if c == ' ' {
            if pending_break {
                let mut end = next;
                while end < bytes.len() && bytes[end] == b' ' {
                    end += 1;
                }
                pos = end;
                continue;
            }
            if space_run.is_none() {
                // Char-boundary by construction: recorded right after a non-space char or at the
                // start of the buffer.
                space_run = Some(out.len());
            }
            // Consume the whole run and store it with one `push_str`.  A space is one byte, so the
            // run is a byte scan — no decode, no capacity check per space.
            let mut end = next;
            while end < bytes.len() && bytes[end] == b' ' {
                end += 1;
            }
            out.push_str(&msg[pos..end]);
            pos = end;
            continue;
        }
        // Break first: it is the dominant "special" char on real messages, and
        // U+2028 LINE SEPARATOR / U+2029 PARAGRAPH SEPARATOR are Zl/Zp, so
        // `char::is_control` (Cc only) misses them — they used to reach the
        // output raw and split the "exactly one physical line" contract in
        // editors and JS consumers.  U+0085 (NEL) *is* Cc, so it becomes U+FFFD
        // below; treating the two separators as breaks is the consistent choice
        // for a format whose contract is one row.  No break char is a bidi
        // override, so checking breaks first preserves the drop rule.
        if matches!(c, '\n' | '\r' | '\t' | '\u{2028}' | '\u{2029}') {
            pending_break = true;
            if let Some(mark) = space_run.take() {
                out.truncate(mark);
            }
            pos = next;
            continue;
        }
        // A bidi override is dropped entirely; any other control becomes U+FFFD.
        if crate::diagnostics::is_bidi_override(c) {
            pos = next;
            continue;
        }
        let c = if c.is_control() { '\u{FFFD}' } else { c };
        if pending_break {
            if emitted {
                out.push(' ');
            }
            pending_break = false;
        }
        space_run = None;
        emitted = true;
        out.push(c);
        pos = next;
    }
    flush_run(
        out,
        msg,
        msg.len(),
        &mut run_start,
        &mut pending_break,
        &mut space_run,
        &mut emitted,
    );
}

/// Flatten one untrusted single-line component (the file name and an unknown code),
/// borrowing when it is already clean.
///
/// The **message** does not go through this function: `render_into` runs the same state machine
/// once into a [`FlatLen`] counter to size the reservation and once directly into `out`, so a dirty
/// message pays neither an intermediate `String` nor a second copy.  Components that must return a
/// value (the file name, an unknown code) still materialize here, because their `Cow` is the thing
/// the reservation and the writer consume.  Clean input remains borrowed and allocation-free, and
/// the break-collapsing rules live in exactly one function
/// (`push_sanitized_flattened_unchecked`, the production state machine;
/// `push_sanitized_flattened` is its gate-wrapped test twin) instead of being implied by the
/// sanitizer's break semantics.
fn flatten_component(s: &str) -> Cow<'_, str> {
    // The same byte predicate the message fast path uses, instead of a char-decode
    // pass: `needs_flatten_or_sanitize` is a superset of the old conditions (C0/DEL,
    // C1 via `0xC2`, U+2028/U+2029 and the bidi block via `0xE2`), so borrowing on
    // "no such byte" stays sound and the scan becomes SWAR-vectorizable.
    if !needs_flatten_or_sanitize(s.as_bytes()) {
        return Cow::Borrowed(s);
    }
    // `s.len()` is a **lower** bound: each flattened control becomes a 3-byte U+FFFD, so a
    // control-dense message grows once (amortized, never per character).  Same statement the
    // message path makes; documented here so the asymmetry with the exact reservations in
    // `json.rs` reads as contract rather than oversight.
    let mut out = String::with_capacity(s.len());
    push_sanitized_flattened_unchecked(&mut out, s);
    Cow::Owned(out)
}

impl Renderer for ShortRenderer {
    fn render_into(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>, out: &mut String) {
        crate::diagnostics::check_source_pairing(diag);
        // Hard assert, in every profile: the emitters guarantee an empty buffer, and a violation
        // splices two "greppable one-liners" into one row.  A release splice is silent cross-line
        // corruption in exactly the format whose contract is one row per diagnostic, so this is
        // one of the cases where the codebase chooses the panic over the plausible output.
        assert!(
            out.is_empty(),
            "short renderer expects an empty buffer, got {} bytes",
            out.len()
        );
        // **Model this renderer relies on:** the diagnostic's attached `source` is the buffer its
        // *first primary span* points into (the same pairing `json.rs::anchor_linecol` makes, and the
        // reason that function takes `(anchor_file, src)` as a tuple).  If a primary span ever named a
        // foreign file, the coordinates below would be mapped through the wrong buffer and printed
        // under this file's name — the silent-cross-file failure `human.rs`'s foreign-span test
        // describes, in the one renderer with no `span.file == anchor` gate.
        //
        // The pairing is machine-checked: when the producer records a source file
        // (`with_source_for`/`set_source_for`), the assert below proves the span names
        // it.  Legacy producers record nothing and pass through.
        let file_raw = diag.file_name();
        // The machine vocabulary follows rustc: fatal errors are spelled
        // `error` so CI summarisers gating on the `error` token do not
        // silently ignore them.  The human/JSON renderers keep the `fatal`
        // distinction.
        let level_enum = diag.level();
        let level = if matches!(level_enum, crate::diagnostics::DiagnosticLevel::Fatal) {
            "error"
        } else {
            level_enum.as_str()
        };
        // Borrow the code string directly; the `[E030]` framing and the
        // coloured tag are written straight into the output below, so no
        // intermediate `CompactString` is built.
        //
        // A code that *flattens* to empty (e.g. `with_code_str("\n")`) counts as absent: emitting
        // `error[]:` would be the degenerate tag a CI summariser's `error\[[^\]]*\]` matches as an
        // empty code.  Raw emptiness is checked first so a known/unknown code keeps its `Cow`
        // borrow, then the flattened form is re-checked.
        let code_display: Option<Cow<'_, str>> = diag.code().and_then(|c| {
            let s = c.code();
            if s.is_empty() {
                None
            } else if c.is_known() {
                // Registry codes are validated ^[EW]\d{3}$ printable ASCII.
                Some(Cow::Borrowed(s))
            } else {
                let flat = flatten_component(s);
                if flat.is_empty() { None } else { Some(flat) }
            }
        });

        // Resolve the location *before* allocating: the 1-based line/col
        // digit widths feed the capacity computation, and every accessor
        // (`spans()`, `source()`, `message()`) is called once.
        // `primary_ref()`, like `json.rs` and the emitter's batch path: `spans()`
        // is the full collection in insertion order, so a secondary registered first
        // would print *its* coordinates as THE location while the machine JSON
        // printed the primary's.  The `Cow` is bound first: `.first()` on a
        // temporary does not outlive the statement.
        let primaries = diag.spans.primary_ref();
        let span = primaries.first();
        // Hoisted: the renderer's contract is one accessor call each, and the
        // comment claimed that while calling `source()` three times.
        let src = diag.source();
        let linecol: Option<(usize, usize)> = match (span, src) {
            (Some(span), Some(source)) => {
                // The one renderer with no anchor file gate: a primary span mapped through another
                // file's buffer prints plausible-looking coordinates under this file's name.  A
                // *recorded* pairing that mismatches is an unambiguous producer bug (legacy
                // producers record nothing and pass `is_none_or`), and the emitter's
                // humanize-derived spans match by construction.  Release-enforced: plausible
                // foreign coordinates under this file's name is the last silent wrong-output path
                // in the renderer set.
                assert!(
                    diag.source_file().is_none_or(|file| file == span.file),
                    "short renderer: primary span names {:?} but the attached source belongs to {:?} — \
                     coordinates would be mapped through the wrong buffer",
                    span.file,
                    diag.source_file(),
                );
                let start = span.start_as_usize();
                // The clamp keeps release resilient, but a start past the end is a producer bug:
                // without this it silently renders a plausible EOF coordinate.  `start == len` is
                // legitimate (an EOF span), so the bound is `<=`.
                debug_assert!(
                    start <= source.len(),
                    "span start {start} is past the attached source (len {})",
                    source.len()
                );
                let (line, col) = cx
                    .line_index(source)
                    .linecol_display(start.min(source.len()));
                Some((line + 1, col + 1))
            }
            _ => None,
        };

        // File names are untrusted (`set_file_name` / `with_file_name` are public) and so are
        // unknown codes, so both go through the same sanitize+flatten pass as the message:
        // sanitizing alone would leave a `\n`/`\r`/`\t` in a component the one-line contract
        // covers, and a `\r` in a file name would make a terminal redraw the row.  Computed only
        // when something will print it.  `span.is_some()` — NOT `linecol.is_some()` — is the gate:
        // the byte-range fallback (`span` with no source) prints `file:start..end` too, so gating
        // on coordinates let a dirty name through on exactly the no-source shape.
        let file_owned = if span.is_some() || src.is_some() {
            flatten_component(file_raw)
        } else {
            Cow::Borrowed(file_raw)
        };
        let file = file_owned.as_ref();

        // One fused pass handles bidi removal, control replacement and break
        // collapsing.  `raw_msg.len()` is only a lower bound: U+FFFD growth is
        // rare, and `String` grows amortized rather than paying a pre-scan.
        let raw_msg = diag.display_message();

        // ---- Size the reservation exactly, and reuse that pass for the write ----
        //   location + tag + ": " + message + "\n"
        // Every term saturates so the *arithmetic* cannot overflow in a debug build; that does not
        // promise `String::reserve` succeeds — an absurd total is still an impossible allocation
        // and `reserve` rejects it.  Realistic diagnostics are bounded by `input.len() + O(1)`,
        // so the theoretical shape is not a reachable panic (`json.rs::estimate_cap` applies the
        // same rule).
        // `flatten_component` is used only for the file name and an unknown code; the *message*
        // never takes it.  Its flattened form is consumed as the appended payload, so a dirty
        // component costs one machine pass and one allocation (a clean one borrows).
        //
        // The message takes the same machine **twice**: one size pass into `FlatLen` (no
        // allocation, no memcpy) and one write pass straight into `out`.  That is the deliberate
        // price of the exact reservation `reservation_is_exact_and_never_reallocates` pins — a
        // lower-bound reserve (`raw_msg.len()`) plus a single write pass is *cheaper per byte* but
        // forfeits the exactness claim, because a control-dense message expands past the bound.
        // The counter implements `FlattenSink`, so sizing and writing cannot disagree about the
        // state machine; the differential corpus pins the machine independently.
        let dirty_msg = needs_flatten_or_sanitize(raw_msg.as_bytes());
        let msg_len = if dirty_msg {
            let mut count = FlatLen::default();
            push_sanitized_flattened_unchecked(&mut count, &raw_msg);
            count.0
        } else {
            raw_msg.len()
        };
        let mut len = msg_len
            .saturating_add(2 /* ": " */)
            .saturating_add(1 /* "\n" */);
        match (linecol, span) {
            (Some((line, col)), _) => {
                if !file.is_empty() {
                    len = len.saturating_add(file.len()).saturating_add(1); // "file:"
                }
                len = len
                    .saturating_add(fmt::dec_digits(line as u64))
                    .saturating_add(1)
                    .saturating_add(fmt::dec_digits(col as u64))
                    .saturating_add(2); // "line:col: "
                // `dec_digits` sizes the reservation here (it must run before `reserve`);
                // the write pass below calls the width-returning `fmt::write_uint` and pins
                // the two derivations together with a `debug_assert_eq!`.  Measuring once
                // for the reserve and once for the write is the price of the exact-
                // reservation claim, not deferred work.
            }
            // Byte-range fallback: `push_uint(start) + ".." + push_uint(end) + ": "`.  Both
            // offsets are `u32`-sized (`json.rs` pins that), so each is ≤ 10 digits — an exact
            // bound, not the old 44-byte u64 assumption.  With this arm exact, every reservation
            // arm is, so the lockstep assert below upgrades to `==`.
            (None, Some(span)) => {
                // A corrupt span with `start > end` is printed in the order given.  This branch
                // is a backstop for malformed input, and echoing the values unchanged is the
                // honest diagnostic (normalising would hide a producer bug behind plausible
                // output); the greppable shape is preserved either way.
                if !file.is_empty() {
                    len = len.saturating_add(file.len()).saturating_add(1);
                }
                len = len
                    .saturating_add(fmt::dec_digits(span.start_as_usize() as u64))
                    .saturating_add(fmt::dec_digits(span.end_as_usize() as u64))
                    .saturating_add(4); // ".." + ": "
            }
            (None, None) => {
                if src.is_some() && !file.is_empty() {
                    len = len.saturating_add(file.len()).saturating_add(2); // "file: "
                }
            }
        }
        if self.use_color {
            len = len.saturating_add(4 + level.len() + 4); // "\x1b[1m" level "\x1b[0m"
            if let Some(code) = code_display.as_deref() {
                len = len.saturating_add(5 + code.len() + 5); // "\x1b[2m[" code "]\x1b[0m"
            }
        } else {
            len = len.saturating_add(level.len());
            if let Some(code) = code_display.as_deref() {
                len = len.saturating_add(code.len()).saturating_add(2); // "[code]"
            }
        }
        out.reserve(len);

        // ---- Location ----------------------------------------------------
        // Kept in lockstep with the reservation `match` above: every arm here must mirror the
        // term it sized, or the "exact reserve" claim silently becomes a lower bound.
        match (linecol, span) {
            (Some((line, col)), _) => {
                if !file.is_empty() {
                    out.push_str(file);
                    out.push(':');
                }
                let w = fmt::write_uint(out, line as u64);
                out.push(':');
                let w2 = fmt::write_uint(out, col as u64);
                debug_assert_eq!(
                    (w, w2),
                    (fmt::dec_digits(line as u64), fmt::dec_digits(col as u64)),
                    "reservation measured a different digit width than it wrote"
                );
                out.push_str(": ");
            }
            // No source: a byte range is the best we can print.
            (None, Some(span)) => {
                if !file.is_empty() {
                    out.push_str(file);
                    out.push(':');
                }
                // `push_uint(.. as u64)`, not `push_u32(.. as u32)`: the
                // `usize → u32` cast silently truncates if an offset ever
                // exceeds 4 GiB, and this renderer's whole purpose is printing
                // the range faithfully.
                let w = fmt::write_uint(out, span.start_as_usize() as u64);
                out.push_str("..");
                let w2 = fmt::write_uint(out, span.end_as_usize() as u64);
                debug_assert_eq!(
                    (w, w2),
                    (
                        fmt::dec_digits(span.start_as_usize() as u64),
                        fmt::dec_digits(span.end_as_usize() as u64)
                    ),
                    "reservation measured a different digit width than it wrote"
                );
                out.push_str(": ");
            }
            // No span at all: the file name is printed only when a source is
            // attached, i.e. when it *places* the message.  This is a decision,
            // not an oversight: a bare `src/lib.ps:` with neither coordinates nor
            // an excerpt is noise in the grep-style output this renderer exists
            // for (and it would print the `<input>` default for every
            // source-less diagnostic).  Pinned by
            // `no_source_no_span_omits_the_file_name`.
            (None, None) => {
                if src.is_some() && !file.is_empty() {
                    out.push_str(file);
                    out.push_str(": ");
                }
            }
        }

        // ---- level[code] tag ---------------------------------------------
        // When colour is on but the diagnostic has no code, skip the
        // `\x1b[2m…\x1b[0m` pair entirely — an empty `\x1b[2m\x1b[0m` is a
        // no-op for the terminal and just noise for anything that counts
        // escapes.
        if self.use_color {
            out.push_str("\x1b[1m");
            out.push_str(level);
            out.push_str("\x1b[0m");
            if let Some(code) = code_display.as_deref() {
                out.push_str("\x1b[2m[");
                out.push_str(code);
                out.push_str("]\x1b[0m");
            }
        } else {
            out.push_str(level);
            if let Some(code) = code_display.as_deref() {
                out.push('[');
                out.push_str(code);
                out.push(']');
            }
        }
        out.push_str(": ");

        // ---- Message, sanitized and flattened in a single pass ----------
        // A multi-line message would break the one-line format, and a stray
        // `\r` would make a terminal redraw the line.
        if dirty_msg {
            push_sanitized_flattened_unchecked(out, &raw_msg);
        } else {
            out.push_str(raw_msg.as_ref());
        }
        out.push('\n');
        // Pin the reservation/write lockstep.  Every arm above computes its exact width, so this is
        // `==`: a drift on either side becomes a debug failure, and — because `reserve` from an
        // empty buffer allocates exactly the requested capacity — the test
        // `reservation_is_exact_and_never_reallocates` can also pin `capacity == len`.
        debug_assert_eq!(
            out.len(),
            len,
            "short reservation drifted: reserved {len}, wrote {}",
            out.len()
        );
    }

    // Machine formats do not carry a summary trailer — a parser reading
    // `:make` output would treat it as a bogus diagnostic.
    fn render_summary(&self, _errors: usize, _warnings: usize) -> String {
        String::new()
    }

    /// Every short render already ends in `'\n'`, so the batch separator is
    /// the empty string — otherwise a batch of short diagnostics would be
    /// double-spaced and the "one greppable line each" contract would break.
    fn render_separator(&self) -> &str {
        ""
    }

    /// `render_summary_full` defaults to `render_summary`, and this format
    /// overrides that to `""` — pin it, because a batch rendered with
    /// `--summary-full` must not gain a prose trailer in a machine format.
    fn render_summary_full(&self, _errors: usize, _warnings: usize, _files: usize) -> String {
        String::new()
    }

    /// The default marker has no trailing newline and no `level[code]:` prefix,
    /// so in this format it concatenated onto the next row
    /// (`...panickedsrc/main.ps:2:2: error…`) and carried no token a CI
    /// summariser can grep.  Every other row ends in `\n`, so this one does too.
    fn render_internal_error(&self, out: &mut String) {
        // Same contract `json.rs` states and asserts: `fill_internal_error` clears the buffer
        // first, and appending to a partial row would splice the marker onto it.  This is the
        // identical cross-line corruption `render_into` hard-asserts, so it gets the same
        // release-profile posture; every in-tree caller clears first.
        assert!(
            out.is_empty(),
            "short renderer expects an empty buffer for the placeholder, got {} bytes",
            out.len()
        );
        out.push_str("error[internal]: diagnostic rendering panicked\n");
    }

    /// Machine-consumed formats emit no trailer: a `= note:` line (or any markup) would corrupt
    /// the document.  Overrides `_into`, the single hook the default `render_suppressed_note`
    /// routes through — overriding only the `String` form left the emitter's buffer-reusing call
    /// writing the terminal note into a JSON/LSP payload.
    fn render_suppressed_note_into(&self, _count: usize, _out: &mut String) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{FileId, Span};
    use crate::diagnostics::DiagOpts;
    use crate::diagnostics::ErrCode;
    use crate::diagnostics::render::RenderCtx;

    fn ctx(opts: &DiagOpts) -> RenderCtx<'_> {
        RenderCtx::new(opts, None)
    }

    /// The reservation is `flat_msg.len()`, **exact** for both clean and dirty messages:
    /// `render_into` measures the flattened form before reserving.  What this test pins is
    /// the other half — that the flatten state machine never grows its input — over a
    /// random corpus in both sanitizer modes, so a future "improvement" cannot make the
    /// exact reserve under-book.
    #[test]
    fn fused_sanitize_flatten_matches_reference_bytes() {
        for raw in [
            "",
            "plain",
            "a\nb",
            "a\r\n\tb",
            "\ta\t",
            "a\t\tb",
            "a\x01\nb",
            "a\u{202E}b",
            "a\u{0085}b",
            "e\u{0301}\u{FFFD}中",
            "x\x7f\ny",
            // Space runs on the *before* side of a break.  These were the
            // divergence class: suppressing only the post-break joiner left the
            // pre-break spaces in the buffer ("a  \tb" -> "a  b" vs. "a b").
            "a  \tb",
            "a \t",
            " \ta",
            "  \tb",
            "a  \t  b",
            "a\t ",
            "a \t ",
            // Bidi × break × space interleavings: the machine drops a bidi override **without**
            // resetting `space_run` and relies on the next break's `truncate(mark)` to retract
            // the trailing space run.  That is the subtlest part of the state machine, and the
            // fixed corpus previously had only `a\u{202E}b` — no break or space adjacent to the
            // bidi char — so a regression that reset `space_run` (or mishandled `pending_break`
            // after a drop) passed the suite.
            "a \u{202E}\tb",
            "a  \u{202E}\tb",
            "a \u{202E} \tb",
            "\t\u{202E} a",
            "a\u{202E}  ",
            "a\u{202E}\u{2028}b",
            "\u{202E} \tb",
            "a \u{202E}\r\nb",
            "a\u{200E} \r\nb",
            "a \u{2066}\tb\u{2069}",
            // Bidi/continuation adjacency: `ĉ` is U+0109 (C4 89), so the continuation byte sits
            // immediately before the first `\t`.  Pins that the flatten scanner's `special_at`
            // scan does not treat a continuation byte as a break start (the standalone `breaks`
            // mask this rationale used to cite no longer exists; the property is the same).
            "ĉ\ta",
            "\u{0109}\tb",
            "aĉ\tb",
            "  \t  ",
            "\t a",
            "a\t\t  b",
        ] {
            let sanitized = crate::diagnostics::sanitize_for_terminal_flatten(raw);
            let break_at = first_break_byte(&sanitized);
            let mut want = String::new();
            push_flattened(&mut want, &sanitized, break_at);
            let mut got = String::new();
            push_sanitized_flattened(&mut got, raw);
            assert_eq!(got, want, "fused mismatch for {raw:?}");
        }
    }

    /// Every char the state machine treats as an event must trip the gate.  A gate false
    /// negative would let a break/control/bidi char ride a *borrowed* "clean" component — the
    /// sanitizer-bypass class.  U+061C (ALM) is now in `is_bidi_override` (it is the same
    /// invisible-directional-mark class as LRM/RLM), and `ascii::first_special` flags its `0xD8`
    /// lead; the loop pins the shipped set exhaustively over `char::MAX`.
    #[test]
    fn every_special_char_trips_the_gate() {
        for c in '\0'..=char::MAX {
            let special = c.is_control()
                || crate::diagnostics::is_bidi_override(c)
                || matches!(c, '\n' | '\r' | '\t' | '\u{2028}' | '\u{2029}');
            if !special {
                continue;
            }
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            assert!(
                needs_flatten_or_sanitize(s.as_bytes()),
                "gate missed special U+{:04X}",
                c as u32
            );
        }
    }

    /// The reverse direction, exhaustively: a char that is **not** control/bidi/break must not trip
    /// the gate.
    ///
    /// This is only a performance property while the gate is coarse — but with the sequence-precise
    /// predicate it becomes the soundness condition that makes the borrowed fast path legal: if the
    /// gate stayed quiet for something the state machine would change, the sanitizer would be
    /// bypassed.  It is also what catches over-narrowing (`C2 A0`/`D8 9C` confusion, a dropped
    /// `E2 81` isolate range) the moment the predicate is edited.
    #[test]
    fn non_special_chars_do_not_trip_the_gate() {
        for c in '\0'..=char::MAX {
            let special = c.is_control()
                || crate::diagnostics::is_bidi_override(c)
                || matches!(c, '\n' | '\r' | '\t' | '\u{2028}' | '\u{2029}');
            if special {
                continue;
            }
            let mut buf = [0u8; 4];
            let rendered: &str = c.encode_utf8(&mut buf);
            assert!(
                !needs_flatten_or_sanitize(rendered.as_bytes()),
                "gate over-tripped on non-special U+{:04X}",
                c as u32
            );
            // And the machine really is identity on it (the property the gate relies on).
            let mut out = String::new();
            push_sanitized_flattened(&mut out, rendered);
            assert_eq!(
                out, rendered,
                "machine changed non-special U+{:04X}",
                c as u32
            );
        }
    }

    /// The plain-run scanner is the byte-level definition of "event or space": pin it against the
    /// scalar predicate for every byte value and over lengths that exercise the SWAR prefix and
    /// its scalar tail.
    #[test]
    fn plain_run_scan_matches_the_scalar_predicate() {
        // One event-set definition, shared with the scanner via `ascii::special_at`: a restated
        // oracle is exactly the drift this predicate's precision depends on not having.
        let first = |bytes: &[u8], space: bool| {
            (0..bytes.len())
                .find(|&i| crate::diagnostics::ascii::special_at(bytes, i, space))
                .unwrap_or(usize::MAX)
        };
        for b in 0..=255u8 {
            let want = first(&[b], true);
            assert_eq!(
                crate::diagnostics::ascii::first_special_or_space(&[b]),
                want,
                "single byte {b:#04X}"
            );
        }
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for _ in 0..20_000 {
            let len = (next() % 64) as usize;
            let bytes: Vec<u8> = (0..len).map(|_| (next() % 256) as u8).collect();
            let want = first(&bytes, true);
            assert_eq!(
                crate::diagnostics::ascii::first_special_or_space(&bytes),
                want,
                "space scan mismatch on {bytes:?}"
            );
            let want_gate = first(&bytes, false);
            assert_eq!(
                crate::diagnostics::ascii::first_special(&bytes),
                want_gate,
                "gate scan mismatch on {bytes:?}"
            );
        }
    }

    #[test]
    fn flattening_never_grows() {
        // xorshift64*, deterministic across runs and platforms.
        let mut x: u64 = 0x243F_6A88_85A3_08D3;
        let mut next = move || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for _ in 0..20_000 {
            let len = (next() % 24) as usize;
            let mut bytes = Vec::with_capacity(len);
            for _ in 0..len {
                // Bias toward the dirty ranges: C0, DEL, C1 lead/continuation,
                // tab/newline/CR, plain ASCII, non-ASCII lead.
                let c = match next() % 10 {
                    0 => (next() % 0x20) as u8,
                    1 => 0x7F,
                    2 => 0xC2,
                    3 => 0x80 + (next() % 0x20) as u8,
                    4 => [b'\t', b'\n', b'\r'][(next() % 3) as usize],
                    5..=6 => 0x20 + (next() % 0x5F) as u8,
                    7 => 0xC0 + (next() % 0x20) as u8,
                    // `0xE2` leads U+200E/U+200F, U+2028/U+2029, the overrides and the
                    // isolates.  Without this branch those chars are unreachable, so the
                    // bidi/break machine had no random coverage at all.  Bias the second
                    // byte toward the event window (`0x80`, then `0x8E/0x8F/0xA8..=0xAE` /
                    // `0xA6..=0xA9`) and occasionally emit a plain `0x2xxx` char instead.
                    8 => 0xE2,
                    _ => {
                        if next() % 3 == 0 {
                            // Force the ALM pair (`D8 9C`) rather than waiting for the
                            // astronomically unlikely accidental pair.
                            bytes.push(0xD8);
                            0x9C
                        } else {
                            0xD8
                        }
                    }
                };
                bytes.push(c);
            }
            let Ok(s) = simdutf8::basic::from_utf8(&bytes) else {
                continue;
            };
            for keep_breaks in [true, false] {
                let sanitized = if keep_breaks {
                    crate::diagnostics::sanitize_for_terminal_flatten(s)
                } else {
                    crate::diagnostics::sanitize_for_terminal(s)
                };
                let mut want = String::new();
                push_flattened(&mut want, &sanitized, first_break_byte(&sanitized));
                assert!(
                    want.len() <= sanitized.len(),
                    "push_flattened grew {s:?} (keep_breaks={keep_breaks}): \
                     {} > {}",
                    want.len(),
                    sanitized.len()
                );
                // Equality against the oracle, not just non-growth: the size
                // check alone could not see the two implementations disagree.
                //
                // Only under `keep_breaks`: the fused path *is* the flattening
                // sanitizer's one-pass form, while `sanitize_for_terminal` (the
                // non-flatten one) maps a break to U+FFFD, so under
                // `keep_breaks == false` the two are fed legitimately different
                // inputs and only the size bound is meaningful.
                // The bound is the *flatten-sanitized* width: a 1-byte control
                // becomes a 3-byte U+FFFD, so comparing against the raw input
                // length would flag legitimate expansion.
                let flatten_sanitized = crate::diagnostics::sanitize_for_terminal_flatten(s);
                let mut got = String::new();
                push_sanitized_flattened(&mut got, s);
                assert!(
                    got.len() <= flatten_sanitized.len(),
                    "fused flattener grew {s:?} (keep_breaks={keep_breaks}): \
                     {} > {}",
                    got.len(),
                    flatten_sanitized.len()
                );
                if keep_breaks {
                    assert_eq!(
                        got, want,
                        "fused flatten diverged from the reference for {s:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fatal_is_spelled_error_for_ci_token_compatibility() {
        let src = "x\n";
        let diag = Diagnostic::fatal("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source(src);
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert!(out.contains(": error[E030]: "), "{out:?}");
        assert!(!out.contains("fatal"), "{out:?}");
    }

    #[test]
    fn source_without_span_and_empty_file_has_bare_prefix() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_source("fn main() {}\n")
            .with_file_name("");
        let out = ShortRenderer::new().render(&diag, &ctx(&DiagOpts::default()));
        assert_eq!(out, "error[E030]: boom\n");
    }

    /// The pairing field makes the renderer's silent-cross-file hazard checkable.
    #[test]
    fn source_file_pairing_renders_a_matching_diagnostic() {
        let src = "let x = 1;\n";
        let ok = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::from_raw(3), 0, 3))
            .with_source_for(FileId::from_raw(3), src)
            .with_file_name("src/main.ps");
        let out = ShortRenderer::new().render(&ok, &ctx(&DiagOpts::default()));
        assert!(out.contains("src/main.ps:1:1"), "{out:?}");
    }

    /// A span from another file mapped through this buffer used to print plausible coordinates
    /// under the attached file's name — the one renderer with no anchor gate.  With the pairing
    /// recorded it is a producer bug and must be loud in debug builds.
    #[test]
    #[should_panic(expected = "the attached source belongs to")]
    fn source_file_mismatch_is_loud() {
        let mismatch = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::from_raw(3), 0, 3))
            .with_source_for(FileId::from_raw(4), "let x = 1;\n");
        let _ = ShortRenderer::new().render(&mismatch, &ctx(&DiagOpts::default()));
    }

    #[test]
    fn renders_file_line_col_level_code_message() {
        let src = "let x = 1;\nlet y = 2;\n";
        let diag = Diagnostic::error("type mismatch")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 12, 13))
            .with_source(src)
            .with_file_name("src/main.ps");
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "src/main.ps:2:2: error[E030]: type mismatch\n");
    }

    /// The empty-buffer contract is a hard assertion, enforced in every profile: a release
    /// splice would be silent cross-line corruption in the one format whose contract is one row
    /// per diagnostic, so the codebase chooses the panic over the plausible output.  Every
    /// in-tree emitter clears first (`fill_internal_error` clears too), so a fire is a caller bug.
    #[test]
    #[should_panic(expected = "short renderer expects an empty buffer")]
    fn render_into_requires_an_empty_buffer() {
        use crate::diagnostics::render::Renderer as _;
        let diag = Diagnostic::error("boom");
        let opts = DiagOpts::default();
        let mut out = String::from("stale");
        ShortRenderer::new().render_into(&diag, &ctx(&opts), &mut out);
    }

    /// Pin the *current* decision for adversarial identity characters: the tag is not escaped, so
    /// `[`/`]` in an unknown code reach the wire verbatim, and a `:` in a file name is the
    /// consumer's responsibility (parse from the right).  Pinned so a future change is a
    /// deliberate decision rather than silent drift.
    #[test]
    fn unknown_code_brackets_and_file_colons_render_verbatim() {
        let diag = Diagnostic::error("boom")
            .with_code_str("a]b")
            .with_file_name("a:b")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source("x\n");
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert!(out.contains("a:b:1:1"), "{out}");
        assert!(out.contains("error[a]b]"), "{out}");
    }

    /// A code that flattens to **empty** (`with_code_str("\n")`) counts as absent: the tag must not
    /// degenerate to `error[]:`, the shape a CI summariser's `error\[[^\]]*\]` matches as an empty
    /// code.  Pins the chosen rule ("empty after flattening counts as absent").
    #[test]
    fn a_code_that_flattens_to_empty_is_absent() {
        let diag = Diagnostic::error("boom")
            .with_code_str("\n")
            .with_span(Span::new(FileId::DUMMY, 0, 3));
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "<input>:0..3: error: boom\n", "{out}");
    }

    /// The short renderer's reservation is exact on every arm: rendering into a fresh buffer must
    /// not reallocate.  `reserve` from an empty `String` allocates exactly the requested capacity
    /// and every write is accounted for.  The witness is `capacity >= len` with less than one
    /// `MIN_NON_ZERO_CAP` (8 bytes for `u8`) of slack: `String::reserve(n)` from empty allocates
    /// `max(8, n)`, so an exact `capacity == len` claim is false for rows shorter than 8 bytes
    /// (a span-less `note` row is 7).  Slack beyond allocator rounding would indicate a sizing
    /// bug; allocator rounding is not one.
    #[test]
    fn reservation_is_exact_and_never_reallocates() {
        use crate::diagnostics::render::Renderer as _;
        let span = Span::new(FileId::DUMMY, 3, 7);
        let opts = DiagOpts::default();
        let mut cases: Vec<(Diagnostic<'_>, bool)> = vec![
            // line/column arm
            (
                Diagnostic::error("boom")
                    .with_file_name("src/main.ps")
                    .with_source("abc\n")
                    .with_span(span),
                false,
            ),
            // dirty message: control bytes and a quote
            (
                Diagnostic::error("a\tb\"c\nd")
                    .with_file_name("src/main.ps")
                    .with_source("abc\n")
                    .with_span(span),
                false,
            ),
            // byte-range fallback (no source attached)
            (
                Diagnostic::error("boom")
                    .with_file_name("src/main.ps")
                    .with_span(Span::new(FileId::DUMMY, 12, 4096)),
                false,
            ),
            // source attached, no span
            (
                Diagnostic::error("boom")
                    .with_file_name("src/main.ps")
                    .with_source("abc\n"),
                false,
            ),
            // coloured tag with a code
            (
                Diagnostic::error("boom")
                    .with_code_str(ErrCode::E030)
                    .with_file_name("src/main.ps")
                    .with_source("abc\n")
                    .with_span(span),
                true,
            ),
            // coloured tag **without** a code: the arm whose reservation adds the level tag but
            // no `code` term, so it is the likeliest to drift if the colour reservation is edited
            (
                Diagnostic::error("boom")
                    .with_file_name("src/main.ps")
                    .with_source("abc\n")
                    .with_span(span),
                true,
            ),
        ];
        for (diag, color) in cases.drain(..) {
            let cx = ctx(&opts);
            let renderer = if color {
                ShortRenderer::colored()
            } else {
                ShortRenderer::new()
            };
            let mut out = String::new();
            renderer.render_into(&diag, &cx, &mut out);
            assert!(
                out.capacity() >= out.len(),
                "short renderer under-reserved for {out:?}"
            );
            assert!(
                out.capacity() - out.len() < 8,
                "short renderer over-reserved ({} bytes of slack) for {out:?}",
                out.capacity() - out.len()
            );
        }
    }

    #[test]
    fn no_source_falls_back_to_byte_range() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 3));
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        // Exact shape: editor error-list parsers consume this, and a regression
        // printing `0-3` / `[0,3)` or dropping the trailing `": "` would pass
        // every `contains` assertion while breaking them.
        assert_eq!(out, "<input>:0..3: error[E030]: boom\n");
    }

    /// Every untrusted component of the one-line format must be flattened, not
    /// merely sanitized: a break byte in a file name or an unknown code would
    /// otherwise split the row (and a `\r` would make a terminal redraw it).
    #[test]
    fn file_name_and_unknown_code_are_flattened() {
        let diag = Diagnostic::error("boom")
            .with_code_str("bad\tcode")
            .with_file_name("a\nb\r c")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source("x\n");
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        // A maximal break run collapses to one space, and a literal space that
        // abuts a break belongs to that run — so `a\nb\r c` flattens to `a b c`
        // (the space before `c` is absorbed).  Pinned exactly in both the fused
        // and the reference path.
        assert_eq!(out, "a b c:1:1: error[bad code]: boom\n");
        assert_eq!(
            out.lines().count(),
            1,
            "component break split the row: {out:?}"
        );
    }

    /// The byte-range fallback (`span` present, **no** source) prints `file:start..end` too, so
    /// the flatten gate must key on the span rather than on coordinates: with no source there are
    /// no coordinates, and the old `linecol.is_some() || src.is_some()` gate skipped the scan on
    /// exactly that shape — an untrusted name reached the wire with its newlines and `\r` intact.
    #[test]
    fn byte_range_fallback_still_flattens_the_file_name() {
        let diag = Diagnostic::error("boom")
            .with_file_name("a\nb\r c")
            .with_span(Span::new(FileId::DUMMY, 0, 1));
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(
            out, "a b c:0..1: error: boom\n",
            "the no-source arm must flatten the name too: {out:?}"
        );
        assert_eq!(out.lines().count(), 1, "component break split the row");
    }

    #[test]
    /// Pins: a machine format must never grow a prose trailer, and a
    /// contained render panic must still produce a greppable, newline-terminated
    /// row (the default marker was prose with neither).
    fn machine_format_rows_and_summary_stay_machine_shaped() {
        use super::Renderer as _;
        let renderer = super::ShortRenderer::default();
        let diag = Diagnostic::error("boom");
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        let mut out = String::new();
        renderer.render_into(&diag, &cx, &mut out);
        assert!(
            out.ends_with('\n'),
            "every short row ends in a newline: {out:?}"
        );
        assert_eq!(renderer.render_summary_full(1, 0, 3), "");
        let mut panic_row = String::new();
        renderer.render_internal_error(&mut panic_row);
        assert!(panic_row.ends_with('\n'), "{panic_row:?}");
        assert!(
            panic_row.starts_with("error[internal]: "),
            "a CI summariser must be able to grep the row: {panic_row:?}"
        );
    }

    #[test]
    fn separator_is_empty() {
        // A non-empty separator would double-space the output and break the
        // one-line contract the summary/suppressed hooks were given.
        assert_eq!(ShortRenderer::new().render_separator(), "");
    }

    /// The shape whose omission used to look accidental (the old pin only used
    /// the default `<input>` name): a real file name is still omitted when there
    /// is neither a span nor a source, because a name alone cannot place the
    /// message.
    /// The SWAR gate must equal the scalar predicate for every byte and every length
    /// across the 8-byte boundary.
    ///
    /// A false negative would let a control/break/bidi character reach the "one
    /// physical line" output unchanged, so this is an equivalence check, not a
    /// spot-check: every single byte 0..=255 alone, and every byte inside an otherwise
    /// clean 8-, 9- and 16-byte row.
    #[test]
    fn swar_gate_matches_the_scalar_predicate() {
        fn scalar(s: &[u8]) -> bool {
            // Shared definition, precise at the sequence level: a bare `0xC2`/`0xD8`/`0xE2` byte is
            // not an event by itself (see `ascii::special_at`).
            (0..s.len()).any(|i| crate::diagnostics::ascii::special_at(s, i, false))
        }
        for b in 0u8..=255 {
            for len in [1usize, 8, 9, 16] {
                for pos in 0..len {
                    let mut row = vec![b'a'; len];
                    row[pos] = b;
                    assert_eq!(
                        needs_flatten_or_sanitize(&row),
                        scalar(&row),
                        "byte {b:#04x} at {pos} of a {len}-byte row"
                    );
                }
            }
        }
        // Clean rows of every length past the chunk size stay clean (no false
        // positive from the `!x` masking of the low-control mask).
        for len in 0..=24 {
            let row = vec![b'x'; len];
            assert!(!needs_flatten_or_sanitize(&row), "len {len}");
            let cjk = "中文".repeat(len / 2 + 1);
            let bytes = cjk.as_bytes();
            assert!(
                !needs_flatten_or_sanitize(bytes),
                "CJK text must not trip the gate (len {} bytes)",
                bytes.len()
            );
        }
    }

    /// Clean input must reach the identity fast path, and dirty input must not.
    ///
    /// The predicate is conservative-complete (`< 0x20`, DEL, `0xC2`, `0xE2`), so
    /// "no such byte ⇒ output == input" is a proof rather than a hope: nothing else
    /// can be a break, a control or a bidi character. Both directions are pinned — a
    /// predicate that flagged too much would merely be slow, while one that flagged
    /// too little is a correctness bug.
    #[test]
    fn clean_messages_take_the_identity_path_and_dirty_ones_do_not() {
        for clean in [
            "",
            "plain ascii sentence",
            "  leading and trailing spaces  ",
            "a   b     c",
            "中文 注释 with ascii",
            "тип: тип",
            "café résumé",
        ] {
            assert!(
                !needs_flatten_or_sanitize(clean.as_bytes()),
                "predicate flagged a clean string: {clean:?}"
            );
            let mut out = String::new();
            push_sanitized_flattened(&mut out, clean);
            assert_eq!(out, clean, "clean input must be byte-identical");
        }
        for dirty in [
            "a\nb",
            "a\rb",
            "a\tb",
            "a\u{85}b",
            "a\u{2028}b",
            "a\u{202E}b",
            "del\u{7f}",
            "nul\u{0}",
        ] {
            assert!(
                needs_flatten_or_sanitize(dirty.as_bytes()),
                "predicate missed a dirty string: {dirty:?}"
            );
        }
        // The gate is now precise at the sequence level, so typographic punctuation and non-C1
        // `C2` sequences no longer take the state machine at all: an em dash (`E2 80 94`), NBSP
        // (`C2 A0`) and an accented Latin char are identity for the machine, and they reach the
        // one-`memcpy` fast path.  The gate/machine equivalence is what makes that safe: anything
        // the machine WOULD change is in the event set and still trips (see
        // `every_special_char_trips_the_gate` and `non_special_chars_do_not_trip_the_gate`).
        for (flagged, text) in [
            (false, "en dash \u{2014} here"),
            (false, "nbsp\u{a0}here"),
            (false, "plain café"),
        ] {
            assert_eq!(
                needs_flatten_or_sanitize(text.as_bytes()),
                flagged,
                "{text:?}"
            );
            let mut out = String::new();
            push_sanitized_flattened(&mut out, text);
            assert_eq!(
                out, text,
                "false positives must still be identity: {text:?}"
            );
        }
        // `flatten_component` borrows exactly when the predicate says clean.
        for clean in ["plain", "  spaced  ", "中文"] {
            assert!(matches!(flatten_component(clean), Cow::Borrowed(_)));
        }
        for dirty in ["a\nb", "a\u{202E}b"] {
            assert!(matches!(flatten_component(dirty), Cow::Owned(_)));
        }
    }

    /// A span starting inside a multi-byte codepoint must floor to the char
    /// boundary, not emit a column that does not exist.
    ///
    /// `json.rs` pins the same invariant for its coordinates
    /// (`span_start_inside_a_multibyte_char_lands_on_the_boundary`); `short.rs`
    /// consumes the *same* `LineIndex` but had no equivalent test, so the floor
    /// behaviour was claimed in one renderer and merely inherited in the other.
    #[test]
    fn span_start_inside_a_multibyte_char_floors_to_the_boundary() {
        use super::Renderer as _;
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        // (source, byte offset, expected column) — 1-based columns, char-based.
        let cases = [
            ("éa\n", 1usize, 1usize), // inside `é` (2 bytes) -> floors to byte 0
            ("雪a\n", 2, 1),          // inside `雪` (3 bytes) -> floors to byte 0
            ("雪a\n", 1, 1),          // also inside `雪`
            ("a雪b\n", 2, 2),         // inside `雪` -> floors to the `雪` boundary
        ];
        for (src, start, want_col) in cases {
            let span = Span::new(FileId::DUMMY, start as u32, start as u32 + 1);
            let diag = Diagnostic::error("boom")
                .with_span(span)
                .with_source(src)
                .with_file_name("x.ps");
            let mut out = String::new();
            super::ShortRenderer::default().render_into(&diag, &cx, &mut out);
            assert!(
                out.contains(&format!(":1:{want_col}:")),
                "start {start} of {src:?} must report column {want_col}: {out:?}"
            );
        }
    }

    /// The location must come from the **primary** span, not from insertion order.
    ///
    /// `with_span` + `with_additional_span` leaves `spans()` in insertion order
    /// (here: the later-positioned span first) while `primary_ref()` sorts, so
    /// reading `spans().first()` printed the additional span's coordinates as THE
    /// location while `json.rs` printed the primary's — two renderers disagreeing
    /// about where the same diagnostic is.
    #[test]
    fn location_comes_from_the_primary_span_not_insertion_order() {
        use super::Renderer as _;
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        let src = "aaa\nbbb\n";
        let later = Span::new(FileId::DUMMY, 4, 7); // line 2, pushed first
        let earlier = Span::new(FileId::DUMMY, 0, 3); // line 1
        let diag = Diagnostic::error("boom")
            .with_span(later)
            .with_additional_span(earlier)
            .with_source(src)
            .with_file_name("x.ps");

        // Both accessors agree, and both are sorted: `MultiSpan` holds only primary
        // spans and every read goes through the dedup'd sorted view, so the
        // "secondary registered first" hazard cannot arise in
        // this model.  The alignment on `primary_ref()` is therefore consistency, not
        // repair — and this pins the equivalence so a future accessor split cannot
        // reintroduce the divergence silently.
        assert_eq!(diag.spans.primary_ref().first(), Some(&earlier));
        assert_eq!(
            diag.spans().first(),
            Some(earlier),
            "spans() must be the same sorted view as primary_ref()"
        );

        let mut out = String::new();
        super::ShortRenderer::default().render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("1:1"),
            "the primary span's location is expected: {out:?}"
        );
        assert!(
            !out.contains("2:1"),
            "the additional span leaked into the location: {out:?}"
        );
    }

    /// An **empty** file name with a span still prints bare coordinates — decided, not emergent.
    ///
    /// `file:line:col` is a three-part prefix, and an empty `file` collapses it to `1:1: `, which a
    /// grep-style consumer reads as `file="1"`.  `with_file_name("")` is the only way to reach it, and
    /// the with-span shape was unpinned (only the no-span one was), so this records the choice:
    /// omit the empty name and keep the coordinates, exactly as the no-span arm does.
    #[test]
    fn empty_file_name_with_a_span_prints_bare_coordinates() {
        let span = Span::new(FileId::DUMMY, 0, 1);
        let diag = Diagnostic::error("boom")
            .with_file_name("")
            .with_source("x\n")
            .with_span(span);
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert!(out.contains("1:1: "), "{out}");
        assert!(
            !out.contains(": 1:1"),
            "an empty name must not leave a leading colon: {out}"
        );
    }

    /// A file name that **flattens to empty** must take the omitted-name shape, not a stray colon.
    ///
    /// `with_file_name("\n")` is not the same input as `with_file_name("")`, but it reaches the same
    /// `file.is_empty()` arm after flattening — that was emergent, not pinned: the empty-name tests
    /// passed `""` directly and the flattening test always flattened to something non-empty.  Both
    /// multi-byte separators are covered because they are the class the old `memchr3` oracle missed.
    #[test]
    fn a_file_name_that_flattens_to_empty_omits_the_name() {
        for raw in ["\n", "\t", "\u{2028}", "\u{2029}"] {
            let span = Span::new(FileId::DUMMY, 0, 1);
            let mut diag = Diagnostic::error("boom")
                .with_file_name(raw)
                .with_source("x\n")
                .with_span(span);
            diag.set_file_name(raw);
            let opts = DiagOpts::default();
            let out = ShortRenderer::new().render(&diag, &ctx(&opts));
            assert_eq!(
                out, "1:1: error: boom\n",
                "file name {raw:?} must flatten away entirely, got {out:?}"
            );
        }
    }

    /// A message that flattens to empty keeps the tag and the terminator, and nothing else.
    ///
    /// The flatten rule retracts a space run **only where a break follows** (the split/trim/join
    /// reference), so a message that is nothing but breaks collapses to nothing while a message of
    /// nothing but spaces keeps them.  That asymmetry is decided, not emergent — the second half of
    /// this test pins it, because "trailing whitespace is trimmed" would predict the wrong answer.
    #[test]
    fn a_message_that_flattens_to_empty_keeps_only_the_tag() {
        let opts = DiagOpts::default();
        for raw in ["\n\t\n", "\u{2028}\u{2029}", "\n   \n"] {
            let diag = Diagnostic::error(raw).with_code_str(ErrCode::E030);
            let out = ShortRenderer::new().render(&diag, &ctx(&opts));
            assert_eq!(
                out, "error[E030]: \n",
                "message {raw:?} must flatten to nothing but the tag, got {out:?}"
            );
        }
        // Break-free space-only message: no break ever sets `pending_break`, so nothing retracts the
        // run — the spaces are the message.
        let diag = Diagnostic::error("   ").with_code_str(ErrCode::E030);
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(
            out, "error[E030]:    \n",
            "a break-free space run must be preserved, got {out:?}"
        );
    }

    /// U+2028 / U+2029 in a **component** (`file`, unknown `code`) must not split the one-line contract.
    ///
    /// The message path has `push_sanitized_flattened`; these components go through
    /// `flatten_component`, whose equivalence to that rule is what keeps a JS consumer from seeing two
    /// lines.  The old `memchr3` oracle only knew `\n`/`\r`/`\t`, so the separator class in a
    /// component was unpinned.
    #[test]
    fn component_separators_cannot_split_the_line() {
        let opts = DiagOpts::default();
        for raw in ["a\u{2028}b", "a\u{2029}b", "a\u{2028}\u{2029}b"] {
            let diag = Diagnostic::error("boom")
                .with_code(ErrCode::unknown(raw))
                .with_file_name(raw);
            let out = ShortRenderer::new().render(&diag, &ctx(&opts));
            assert!(
                !out.contains('\u{2028}') && !out.contains('\u{2029}'),
                "a separator reached the output for {raw:?}: {out:?}"
            );
            assert_eq!(
                out.matches('\n').count(),
                1,
                "the message must stay one physical line for {raw:?}: {out:?}"
            );
        }
    }

    #[test]
    fn no_source_no_span_omits_the_file_name() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_file_name("src/lib.ps");
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "error[E030]: boom\n");
    }

    /// A span-less, source-less diagnostic renders the bare shape — no location
    /// prefix at all (distinct from the file-omission pin above, which keeps a
    /// source attached).
    #[test]
    fn no_span_has_no_location_prefix() {
        let diag = Diagnostic::error("boom").with_code_str(ErrCode::E030);
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "error[E030]: boom\n");
    }

    #[test]
    fn source_without_span_keeps_file_prefix() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_file_name("input.ps")
            .with_source("fn main() {}\n");
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "input.ps: error[E030]: boom\n");
    }

    #[test]
    fn colored_wraps_only_the_tag() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 3));
        let opts = DiagOpts::default();
        let out = ShortRenderer::colored().render(&diag, &ctx(&opts));
        assert!(out.contains("\x1b[1merror\x1b[0m"), "{out:?}");
        assert!(out.contains("\x1b[2m[E030]\x1b[0m"), "{out:?}");
        // Location and message stay plain.
        assert!(!out.contains("\x1b[1m<input>"), "{out:?}");
    }

    #[test]
    fn no_summary_or_suppressed_note() {
        let mut r = ShortRenderer::new();
        assert_eq!(r.render_summary(3, 1), "");
        assert_eq!(r.render_suppressed_note(2), "");
    }

    #[test]
    fn multiline_message_is_flattened() {
        let src = "x\n";
        let diag = Diagnostic::error("line one\nline two")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source(src);
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out.matches('\n').count(), 1, "must be one line: {out:?}");
        assert!(out.contains("line one line two"), "{out}");
    }

    // ── Tab normalization: the one-line format is a flat field stream ──

    /// A tab in a message must never reach the one-line output verbatim:
    /// tab-splitting consumers (editor error lists) would treat it as a
    /// field separator.  `push_flattened` consumes `\t` as a break run,
    /// collapsing it to a single space exactly like `\n`/`\r`.
    #[test]
    fn tabs_are_flattened_to_spaces() {
        let src = "x\n";
        for (raw, expect) in [
            ("a\tb", "a b"),
            ("a\t\tb", "a b"),
            ("a\t b", "a b"),
            ("\ta", "a"),
            ("a\t", "a"),
            ("a\n\tb", "a b"),
        ] {
            let diag = Diagnostic::error(raw)
                .with_code_str(ErrCode::E030)
                .with_span(Span::new(FileId::DUMMY, 0, 1))
                .with_source(src);
            let opts = DiagOpts::default();
            let out = ShortRenderer::new().render(&diag, &ctx(&opts));
            assert_eq!(out.matches('\t').count(), 0, "tab survived: {out:?}");
            assert!(out.contains(expect), "{raw:?} → {out:?}, want …{expect:?}");
        }
    }

    // ── CR / CRLF / consecutive newline folding ─────────────────────

    #[test]
    fn crlf_bare_cr_and_break_runs_are_flattened() {
        let src = "x\n";
        for raw in [
            "line one\r\nline two",
            "line one\rline two",
            "line one\n\r\nline two",
            "line one\n\nline two",
        ] {
            let diag = Diagnostic::error(raw)
                .with_code_str(ErrCode::E030)
                .with_span(Span::new(FileId::DUMMY, 0, 1))
                .with_source(src);
            let opts = DiagOpts::default();
            let out = ShortRenderer::new().render(&diag, &ctx(&opts));
            assert_eq!(out.matches('\n').count(), 1, "must be one line: {out:?}");
            assert!(!out.contains('\r'), "no CR may survive: {out:?}");
            assert!(out.contains("line one line two"), "{out:?}");
        }
    }

    #[test]
    fn edge_breaks_do_not_leave_stray_spaces() {
        let src = "x\n";
        let diag = Diagnostic::error("\nboom\r\n")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source(src);
        let opts = DiagOpts::default();
        let out = ShortRenderer::new().render(&diag, &ctx(&opts));
        assert_eq!(out, "<input>:1:1: error[E030]: boom\n");
    }

    // ── Colored output without a code emits no empty escape ────────

    #[test]
    fn colored_without_code_emits_no_empty_dim_pair() {
        let diag = Diagnostic::error("boom").with_span(Span::new(FileId::DUMMY, 0, 3));
        let opts = DiagOpts::default();
        let out = ShortRenderer::colored().render(&diag, &ctx(&opts));
        // The dim pair only appears when there is a code to wrap.
        assert!(!out.contains("\x1b[2m\x1b[0m"), "empty dim pair: {out:?}");
        assert!(out.contains("\x1b[1merror\x1b[0m"), "{out:?}");
    }
}
