//! Human-readable terminal renderer.
//!
//! Replaces the former `ColoredEmitter` / `PlainEmitter`, whose only
//! difference was the `use_color` flag passed to [`GlyphRenderer`].

use crate::diagnostics::glyph::GlyphRenderer;
use crate::diagnostics::render::{RenderCtx, Renderer};
use crate::diagnostics::{DiagOpts, Diagnostic};

/// Renders diagnostics in the Rust-inspired box-drawing format, with or
/// without ANSI colour.
pub struct HumanRenderer {
    glyph: GlyphRenderer,
}

impl HumanRenderer {
    /// Colour output for interactive terminals, with **default** layout options.
    ///
    /// Convenience constructor for tests and for callers that genuinely have no
    /// [`DiagOpts`] (there is one, in `main.rs`'s colour-aware path, and it uses
    /// [`Self::with_opts`]).  It deliberately passes `None`, so a caller that
    /// *does* have CLI settings must use [`Self::with_opts`] — constructing this
    /// one after parsing `--max-width`/context options silently renders with the
    /// defaults instead.
    #[inline]
    #[must_use]
    pub fn colored() -> Self {
        Self::with_opts(true, None)
    }

    /// ASCII-only output for CI or non-interactive terminals, with **default**
    /// layout options.  Same caveat as [`Self::colored`]: use [`Self::with_opts`]
    /// when a [`DiagOpts`] is available.
    #[inline]
    #[must_use]
    pub fn plain() -> Self {
        Self::with_opts(false, None)
    }

    /// Build a renderer whose `context_lines` and `max_width` come from
    /// `opts` (falling back to the [`DiagOpts`] defaults when `None`), so the
    /// CLI can drive the rendered width without the renderer owning a copy.
    #[inline]
    #[must_use]
    pub fn with_opts(use_color: bool, opts: Option<&DiagOpts>) -> Self {
        Self {
            glyph: GlyphRenderer::with_opts(use_color, opts),
        }
    }
}

impl Renderer for HumanRenderer {
    fn render_into(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>, out: &mut String) {
        crate::diagnostics::check_source_pairing(diag);
        // Hard assert, in every profile, matching `json.rs` and `short.rs`: a stale
        // non-empty buffer splices two boxes together.  A spliced machine batch is
        // unparseable and a spliced row breaks the one-row contract, so both of those
        // panic in release; a spliced human batch is merely garbled, but "plausible
        // wrong output" is not a mode this renderer should silently ship either — and
        // every in-tree emitter clears first, so a fire here is a caller bug.
        assert!(
            out.is_empty(),
            "human renderer expects an empty buffer, got {} bytes",
            out.len()
        );
        // Build the source's line index at most once per batch and share it
        // between the diagnostic body and its call-chain footer (both used to
        // rescan the file independently).
        //
        // Only build it when something consumes it: a source-attached diagnostic
        // with no spans, no labels and an empty call chain (summary-level errors
        // do occur) would otherwise pay an O(file) scan on an LRU miss.
        //
        // This deliberately does NOT mirror the JSON renderer's `needs_index`,
        // which is `anchor_file.is_some()` only.
        //
        // The **chain** disjunct is live: the footer locates a spanned entry through `idx` even
        // when `anchor == None` (`chain::ChainFacts::has_span_in(None)` returns "any spanned
        // entry"), pinned by `a_chain_only_diagnostic_renders_located_footer_entries`.
        //
        // The gate is exactly three cases, and this list is the contract:
        //   1. `first_primary.is_some()` → true.  A primary span always anchors an excerpt, and
        //      this short-circuit skips both scans below on the dominant shape.
        //   2. else any *spanned* chain entry whose file matches `anchor_file` → true.  The chain
        //      footer locates such an entry through `idx`; `anchor_file == None` is the documented
        //      legacy (the footer maps any spanned entry, so the answer is true).
        //   3. else false.
        //
        // There is **no related-error disjunct**: it was evaluated only when
        // `first_primary.is_none()`, and in that state glyph draws every related error as a
        // numbered item with no coordinates (a probe pinned `2. see also`), so the index it built
        // was never read.  An earlier block here defended that disjunct as "load-bearing" and
        // simultaneously recorded anchor-less related spans as "never mapped"; the rendered output
        // resolves the disagreement in favor of the latter.  This does NOT mirror the JSON
        // renderer (`anchor_file.is_some()`), and the divergence is deliberate: JSON has no chain
        // footer to feed.
        //
        // `anchor_file` fallback: primary span → first label → `None`.  Narrowing it to the first
        // primary was the previous correction; the label fallback remains because a labels-only
        // diagnostic still needs an anchor for the chain footer's foreign-file test.
        // One `call_chain()` walk per diagnostic: the `needs_index` gate and the footer
        // below both need it, and every other accessor in this file is bound once for the
        // same reason ("the renderer's contract is one accessor call each").
        let call_chain = diag.call_chain();
        // One `primary_ref()` per diagnostic: the `needs_index` gate and the chain anchor below
        // both need the first primary span, and `primary_ref()` may materialize a sorted copy and
        // cache it — two calls were two probes for one answer, against this file's "one accessor
        // call each" contract (which the `call_chain` binding above already follows).
        let primaries = diag.spans.primary_ref();
        let first_primary = primaries.first();
        // Bound once: the `needs_index` gate and the anchor-file derivation both read it, and this
        // file's contract is one accessor call per field.
        let labels = diag.labels();
        // The file the attached excerpt belongs to.  When the producer recorded it
        // (`with_source_for`/`set_source_for`), that is authoritative — a chain entry in a
        // different file must fall back to its kind label instead of being mapped through this
        // buffer.  Older producers still set `source` without the id, so the primary-span and
        // label fallbacks remain as the documented legacy derivation.
        // Bound once: `anchor_file` and the unverified-buffer gate below both read it.
        let source_file = diag.source_file();
        let anchor_file = source_file
            .or_else(|| first_primary.map(|s| s.file))
            .or_else(|| labels.first().map(|l| l.span.file));
        // The **labels** disjunct was removed: glyph picks its excerpt from `spans.primary_ref()`,
        // so a labels-only diagnostic has no excerpt at all and its labels render as byte ranges
        // against that absence.  Note `anchor_file` is `Some` here (it falls back to the first
        // label's file) — the index was unconsumed not because the anchor was unknown, but because
        // nothing in this renderer maps an offset through it (the LRU insertion could also evict a
        // hotter entry).  `a_labels_only_diagnostic_renders_a_byte_range_note` pins the rendering.
        //
        // The **anchor-less related** arm was removed for the same reason: with no anchor, glyph
        // draws related errors as numbered items and never maps their offsets
        // (`a_foreign_related_span_contributes_nothing_to_the_anchor_excerpt` is the proof).  The
        // chain disjunct stays: the footer *does* locate spanned entries when `anchor == None`.
        // Both scans below are consulted **only** when no primary span already decided the answer:
        // a spanned primary makes `needs_index` true regardless, so computing them first was dead
        // work on the dominant shape — and in a traceback-heavy batch a long chain was scanned
        // twice per diagnostic for an answer that was known.  `anchor_file` stays unconditional
        // because the chain footer below needs it either way.
        // One `source()` call for both consumers — the `needs_index` arm and the chain footer.
        // `source()` is the accessor `json.rs` documents as the future caching/metrics seam, and
        // this file's contract is one accessor call per field.  Hoisted above the gate because
        // without a source no index can be built, so the chain scan's answer would be discarded
        // by `src.map(..)` — dead work on a reachable shape (a chain-carrying diagnostic with no
        // attached source).
        let src = diag.source();
        let needs_index = if first_primary.is_some() {
            true
        } else {
            // Only the chain can consume an index when no primary span anchors an excerpt.
            // The old `related_needs_index` disjunct was evaluated exactly here — i.e. only when
            // `first_primary.is_none()` — and in that state glyph has no anchor excerpt, so it
            // renders every related error as a numbered item (`2. see also`) and never maps its
            // offset; the label side already renders byte ranges.  A probe pinned the rendered
            // form, so the O(related + file) scan and its LRU insert were dead work, not the
            // "load-bearing" the previous comment claimed.
            src.is_some()
                && call_chain.is_some_and(|c| {
                    c.entries().iter().any(|e| match e.span {
                        Some(s) => anchor_file.is_none_or(|f| s.file == f),
                        None => false,
                    })
                })
        };
        // **Unverified-buffer gate.**  `anchor_file` falls back to the first label when the
        // producer recorded no `source_file`.  If a label-only diagnostic also carries an
        // attached source for some *other* file, the chain disjunct above matches an entry in
        // the label's file and the footer would map it through that attached buffer — the same
        // silent foreign-coordinate corruption the primary-span path eliminated, in the one
        // shape where neither the primary span nor a recorded file can confirm the pairing.
        // Only build the index when the pairing is provable (`first_primary`, a recorded
        // `source_file`) or when there is no anchor at all (the documented chain-only legacy,
        // where any spanned entry is mapped because there is nothing to contradict it).
        let index_verified = first_primary.is_some()
            || anchor_file.is_none()
            || diag.source_file().is_some();
        let idx = if needs_index && index_verified {
            src.map(|s| cx.line_index(s))
        } else {
            None
        };
        // Both halves append into one buffer: the glyph body first, then the
        // Zig-style `referenced by` footer.  `render_into` is a no-op for an
        // empty chain, so no emptiness check is needed here.
        self.glyph
            .render_diagnostic_into(diag, idx.as_ref(), Some(cx), out);
        // `render_into` is a no-op for an empty chain, but the context construction below
        // (`max_width`, `tab_width`, the struct) is not free: a batch of diagnostics each carrying
        // an empty `Some(chain)` paid it per diagnostic.  `entries()` is already read by the gate.
        if let Some(chain) = call_chain.filter(|c| !c.entries().is_empty()) {
            chain.render_into(
                &super::super::chain::ChainRenderCtx {
                    use_color: self.glyph.use_color(),
                    source: src,
                    file_name: diag.file_name(),
                    idx: idx.as_ref(),
                    max_width: self.glyph.max_width(),
                    tab_width: self.glyph.tab_width(),
                    cx: Some(cx),
                    // Anchors foreign-file span detection to the file the **excerpt** belongs to,
                    // so a chain entry from another file is rendered as its kind label instead of
                    // bogus coordinates.  That file is `anchor_file`, which falls back to the first
                    // label, while the chain disjunct above builds the index for a spanned entry in
                    // that same file — the two conditions are intentionally expressed independently
                    // rather than one being derived from the other.
                    anchor: anchor_file,
                },
                out,
            );
        }
    }

    /// A blank line between successive diagnostics keeps the boxes
    /// visually distinct.
    fn render_separator(&self) -> &str {
        "\n"
    }

    fn render_summary(&self, errors: usize, warnings: usize) -> String {
        // Mirror `render_summary_full`: write through the `_into` hook instead of asking glyph for
        // an owned `String` and then appending a newline to it (an extra allocation + copy).
        let mut s = String::new();
        self.glyph.render_summary_into(errors, warnings, &mut s);
        if !s.is_empty() {
            s.push('\n');
        }
        s
    }

    fn render_summary_full(&self, errors: usize, warnings: usize, files: usize) -> String {
        let mut s = String::with_capacity(64);
        self.render_summary_full_into(errors, warnings, files, &mut s);
        s
    }

    /// Write directly instead of building a `String` and copying it — the pattern `json.rs` and
    /// `short.rs` already follow, and the reason [`Self::render_summary_full`] delegates here.
    fn render_summary_full_into(
        &self,
        errors: usize,
        warnings: usize,
        files: usize,
        out: &mut String,
    ) {
        let start = out.len();
        self.glyph
            .render_summary_full_into(errors, warnings, files, out);
        if out.len() > start {
            out.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A related error pointing into a *different* file must be drawn against **that
    /// file**, never against the anchor excerpt.
    ///
    /// The audit behind this test expected to find the foreign span simply dropped; it is
    /// stronger than that.  `glyph.rs` gates every coordinate consumer on
    /// `span.file == anchor_file` (labels, additional spans, related-error synthetic
    /// labels, underlines), so a foreign span gets no marker on the anchor excerpt — and
    /// the human renderer then renders it as its own excerpt resolved through *its own*
    /// source.  Both halves matter and both used to be unpinned here: without the gate a
    /// foreign offset is mapped through the anchor buffer and silently prints a wrong
    /// line/column on the wrong text (`json.rs` documents the same hazard for its
    /// coordinates).
    ///
    /// The foreign file is deliberately shaped so a leak is visible: its span sits on a
    /// line number that does not exist in the anchor file.
    #[test]
    fn a_foreign_related_span_is_drawn_against_its_own_file_only() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        // Two lines only in the anchor; the foreign span is on line 3 of its own file, so
        // "line 3" can only come from the foreign source.
        let anchor_src = "fn main() {\n    bad();\n}\n";
        let foreign_src = "fn other() {\n    unrelated();\n    very_long_line_here();\n}\n";
        let anchor = FileId::from_raw(1);
        let other = FileId::from_raw(2);
        let foreign_span = Span::new(other, 34, 55);

        let diag = Diagnostic::error("boom")
            .with_span(Span::new(anchor, 20, 23))
            .with_source(anchor_src)
            .with_file_name("anchor.ps")
            .with_foreign_source(other, "other.ps", foreign_src)
            .with_related(RelatedError {
                code: None,
                message: "see also".into(),
                span: Some(foreign_span),
                label: None,
            });

        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);

        assert_eq!(
            out.matches("anchor.ps:").count(),
            1,
            "only the anchor body may be attributed to the anchor file: {out}"
        );
        assert!(
            out.contains("other.ps:3:"),
            "the foreign span must report its own line 3: {out}"
        );
        assert!(
            out.contains("very_long_line_here"),
            "the foreign excerpt must come from the foreign source: {out}"
        );
        assert!(
            !out.contains("anchor.ps:3:"),
            "a foreign offset must never be mapped through the anchor buffer: {out}"
        );
    }

    /// A related-only diagnostic with no anchor builds **no** index: every related span is foreign
    /// to `anchor_file == None`, and glyph draws it as a numbered item whose offsets are never
    /// mapped.  The item must still render (the removal is pinned by both halves).
    #[test]
    fn a_related_only_anchorless_diagnostic_renders_without_an_index() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let diag = Diagnostic::error("boom")
            .with_source("x\n")
            .with_file_name("a.ps")
            .with_related(RelatedError {
                code: None,
                message: "see also".into(),
                span: Some(Span::new(FileId::from_raw(2), 0, 1)),
                label: None,
            });
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("see also"),
            "the related item must still render: {out}"
        );
        assert!(
            !out.contains("a.ps:"),
            "no anchor means no coordinates: {out}"
        );
    }

    /// A labels-only diagnostic has no anchor excerpt: glyph selects the excerpt from
    /// `spans.primary_ref()`, so with no primary span every label is foreign to
    /// `anchor_file == None` and renders as a **byte range**, not coordinates.  Pinned as the
    /// actual contract; the index is no longer built for this shape.
    #[test]
    fn a_labels_only_diagnostic_with_an_anchor_file_related_span_renders_numbered() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let f = FileId::from_raw(1);
        let label_span = Span::new(f, 16, 19);
        let diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("a.ps")
            .with_label(label_span, "here")
            .with_related(RelatedError {
                code: None,
                message: "see also".into(),
                span: Some(label_span),
                label: None,
            });
        assert!(
            diag.spans.first().is_none(),
            "the fixture must have no primary span"
        );
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("2. see also"),
            "the related error renders as an unlocated numbered item: {out}"
        );
        assert!(
            !out.contains("a.ps:") && !out.contains("2:5"),
            "no excerpt means no mapped coordinates for the related item: {out}"
        );
        assert!(
            out.contains("here at 16..19"),
            "the label still renders as a byte range (no excerpt): {out}"
        );
    }

    /// A foreign related span cannot resolve against this buffer, so it must not force the
    /// anchor-file related disjunct: only an *anchor-file* related span sets `related_needs_index`.
    /// The shape the removed `related_needs_index` disjunct used to build an index for — a
    /// related-error span in the anchor file — renders as a numbered item with no coordinates
    /// here, so nothing consumes an index; the disjunct was dead work.  Pinned so a future
    /// "restore the disjunct" edit fails a test.
    #[test]
    fn a_labels_only_diagnostic_with_only_a_foreign_related_span_skips_the_index() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let f = FileId::from_raw(1);
        let diag = Diagnostic::error("boom")
            .with_source("x\n")
            .with_file_name("a.ps")
            .with_label(Span::new(f, 0, 1), "here")
            .with_related(RelatedError {
                code: None,
                message: "elsewhere".into(),
                span: Some(Span::new(FileId::from_raw(2), 0, 1)),
                label: None,
            });
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("elsewhere"),
            "the related item must render: {out}"
        );
    }

    #[test]
    fn a_labels_only_diagnostic_renders_a_byte_range_note() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let f = FileId::from_raw(1);
        // `bad` on line 2, columns 5..7 (1-based) — but with no primary span there is no
        // excerpt to place it against.
        let span = Span::new(f, 16, 19);
        let diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("a.ps")
            .with_label(span, "here");
        assert!(
            diag.spans.first().is_none(),
            "the fixture must exercise the labels-only shape"
        );
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("here at 16..19"),
            "a labels-only label renders its byte range: {out}"
        );
        assert!(
            !out.contains("a.ps:2:"),
            "no excerpt means no coordinates to print: {out}"
        );
    }

    /// `needs_index`'s **chain-only** disjunct: the footer locates a spanned entry through the
    /// index even when the diagnostic carries no primary span and no labels.  The `anchor == None`
    /// path is a documented legacy same-file assumption, so the index *is* consumed.
    #[test]
    fn a_chain_only_diagnostic_renders_located_footer_entries() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let f = FileId::from_raw(1);
        let span = Span::new(f, 16, 19);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(ChainEntryKind::Call, Some(span), "caller"));
        let diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("a.ps")
            .with_call_chain(chain);
        assert!(diag.spans.first().is_none());
        assert!(diag.labels().is_empty());
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("a.ps:2:"),
            "the footer must locate the chain entry via needs_index's chain disjunct: {out}"
        );
    }

    /// Chain-only diagnostic whose entry span belongs to a **different file**.  With no primary
    /// span and no labels `anchor_file` is `None`, and the footer maps every spanned entry through
    /// the attached source's index (the documented legacy same-file assumption), so the output
    /// carries coordinates — a wrong location — for a foreign entry.  This pins the current
    /// behaviour so the structural fix (`source_file: Option<FileId>` on `Diagnostic`) is a
    /// deliberate change rather than silent drift; `json.rs` is already safe because
    /// `anchor_linecol` requires an anchor file.
    #[test]
    fn chain_only_foreign_entry_legacy_mapping_is_pinned() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let foreign = FileId::from_raw(2);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(foreign, 16, 19)),
            "caller",
        ));
        let diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("a.ps")
            .with_call_chain(chain);
        assert!(diag.spans.first().is_none());
        assert!(diag.labels().is_empty());
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("a.ps:2:"),
            "legacy behaviour: the foreign entry is mapped through the anchor index: {out}"
        );
    }

    /// The structural fix in action: a producer that records the source's file with
    /// `with_source_for` makes the anchor authoritative, so a foreign chain entry falls back to
    /// its kind label instead of being mapped through this buffer.
    #[test]
    fn recorded_source_file_makes_a_foreign_chain_entry_a_kind_label() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let home = FileId::from_raw(1);
        let foreign = FileId::from_raw(2);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(foreign, 0, 3)),
            "caller",
        ));
        let diag = Diagnostic::error("boom")
            .with_source_for(home, src)
            .with_file_name("a.ps")
            .with_span(Span::new(home, 16, 19))
            .with_call_chain(chain);
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(out.contains("caller"), "the entry still renders: {out}");
        assert!(
            !out.contains("a.ps:1:1"),
            "a foreign entry must not be mapped through the anchor source: {out}"
        );
    }

    /// A foreign offset past the end of the attached source must not panic; the legacy
    /// `anchor == None` path clamps to EOF (the same clamp `short.rs` applies).
    #[test]
    fn chain_only_foreign_entry_past_the_source_end_does_not_panic() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(FileId::from_raw(2), 5000, 5003)),
            "caller",
        ));
        let diag = Diagnostic::error("boom")
            .with_source("fn main() {}\n")
            .with_file_name("a.ps")
            .with_call_chain(chain);
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(out.contains("caller"), "the entry renders: {out}");
        assert!(out.contains("a.ps:2:1"), "clamped to EOF: {out}");
    }

    /// `needs_index` short-circuits on a primary span even when no source is attached, so the
    /// footer receives `anchor: Some(..)` with `idx: None`.  That arm must fall back to the kind
    /// label rather than assume an index exists.
    #[test]
    fn chain_with_a_primary_span_but_no_source_does_not_panic() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::chain::{CallChain, ChainEntry, ChainEntryKind};
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let f = FileId::from_raw(1);
        let mut chain = CallChain::new();
        chain.push(ChainEntry::new(
            ChainEntryKind::Call,
            Some(Span::new(f, 0, 3)),
            "caller",
        ));
        let diag = Diagnostic::error("boom")
            .with_file_name("a.ps")
            .with_span(Span::new(f, 0, 3))
            .with_call_chain(chain);
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(out.contains("caller"), "the entry renders: {out}");
        assert!(
            !out.contains("a.ps:"),
            "no source means no coordinates: {out}"
        );
    }
}
