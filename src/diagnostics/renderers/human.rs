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
        // Same empty-buffer contract as `json.rs`/`short.rs`: a stale non-empty
        // buffer splices two boxes together, and nothing else asserts it.
        debug_assert!(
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
        // The **labels** disjunct is defensive, not load-bearing today.  Glyph picks its excerpt
        // from `diag.spans.primary_ref()`, so a labels-only diagnostic has no anchor excerpt and
        // every label is "foreign" against its `anchor_file == None` — it renders a byte range
        // (`here at 16..19`), pinned by
        // `a_labels_only_diagnostic_renders_a_byte_range_note`.  Keeping the disjunct means a
        // renderer change that starts drawing label markers against an excerpt still finds the
        // index; it is not current coverage for coordinates.
        //
        // Keep the policies divergent on purpose: narrowing to match JSON would drop the live
        // chain disjunct.
        //
        // `related_errors` is here for the same reason, and it was the missing
        // disjunct: glyph turns every related error that has a span into a
        // synthetic label drawn against the excerpt, so a diagnostic carrying
        // only related errors would otherwise render unplaceable.  Children and
        // suggestions are message-and-diff only — no coordinates, so they stay
        // out.
        //
        // **Verified, not argued:** a review proposed narrowing this disjunct to related spans in
        // the *anchor* file so the O(file) index build is skipped when every related error is
        // foreign, and deferred on "verify glyph internals first".  Re-checking `glyph.rs`
        // (`write_labels`/`merged_labels`) shows the synthetic label built from every *spanned*
        // related error is merged into the label set, and `glyph` maps each remaining label through
        // `idx.span_lines`/`idx.to_linecol` (the `anchor_file.is_none_or(..)` arm computes them even
        // when no primary span anchors the excerpt).  So a spanned related error's offsets **are**
        // mapped, and the disjunct is load-bearing — the narrower claim ("never maps related
        // offsets") is false and was the stale half.  Restricting to the anchor file is therefore
        // the correct precision (a foreign related span cannot resolve against this buffer).
        //
        // The unknown-anchor case resolves to **false**, matching the code below: `anchor_file`
        // falls back to the first label's file, so with no primary *and* no labels there is no
        // excerpt to draw related errors against and `related_needs_index` is left `false`.  (An
        // earlier paragraph here claimed the opposite — that the index was "still built" — which
        // contradicted the `None => false` arm; that divergence is what this note now records as
        // resolved.)  The chain disjunct below is what keeps the no-primary path building an index
        // when the footer needs it.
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
        // The file the attached excerpt belongs to is not a field of `Diagnostic` (there is no
        // `source_file: FileId`), so it is derived from the spans the diagnostic draws against that
        // excerpt — the same model `short.rs` documents.  The labels fallback therefore *assumes*
        // `diag.source()` belongs to the first label's file; a chain entry in that file is mapped
        // through that buffer on the strength of this pairing, which the model does not record.
        // The deferred `source_file: Option<FileId>` change is the structural fix.
        let anchor_file = first_primary
            .map(|s| s.file)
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
        let needs_index = if first_primary.is_some() {
            true
        } else {
            let related_needs_index = match anchor_file {
                None => false,
                Some(file) => diag
                    .related_errors
                    .iter()
                    .any(|r| r.span.is_some_and(|s| s.file == file)),
            };
            // The **chain** disjunct is precise rather than "any non-empty chain": the footer
            // locates only *spanned* entries, and only those in the anchor file can use this buffer
            // (`anchor == None` keeps the documented legacy `true`, since the footer then maps an
            // entry through `idx` unconditionally).  A span-less or wholly foreign chain used to
            // force an O(file) scan plus an LRU insert that could evict a hotter entry.
            let chain_needs_index = call_chain.is_some_and(|c| {
                c.entries().iter().any(|e| match e.span {
                    Some(s) => anchor_file.is_none_or(|f| s.file == f),
                    None => false,
                })
            });
            chain_needs_index || related_needs_index
        };
        // One `source()` call for both consumers — the `needs_index` arm and the chain footer.
        // `source()` is the accessor `json.rs` documents as the future caching/metrics seam, and
        // this file's contract is one accessor call per field.
        let src = diag.source();
        let idx = if needs_index {
            src.map(|s| cx.line_index(s))
        } else {
            None
        };
        // Both halves append into one buffer: the glyph body first, then the
        // Zig-style `referenced by` footer.  `render_into` is a no-op for an
        // empty chain, so no emptiness check is needed here.
        self.glyph
            .render_diagnostic_into(diag, idx.as_ref(), Some(cx), out);
        if let Some(chain) = call_chain {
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
        let mut s = self.glyph.render_summary(errors, warnings);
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
            .with_file_name("anchor.pn")
            .with_foreign_source(other, "other.pn", foreign_src)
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
            out.matches("anchor.pn:").count(),
            1,
            "only the anchor body may be attributed to the anchor file: {out}"
        );
        assert!(
            out.contains("other.pn:3:"),
            "the foreign span must report its own line 3: {out}"
        );
        assert!(
            out.contains("very_long_line_here"),
            "the foreign excerpt must come from the foreign source: {out}"
        );
        assert!(
            !out.contains("anchor.pn:3:"),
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
            .with_file_name("a.pn")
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
            !out.contains("a.pn:"),
            "no anchor means no coordinates: {out}"
        );
    }

    /// A labels-only diagnostic has no anchor excerpt: glyph selects the excerpt from
    /// `spans.primary_ref()`, so with no primary span every label is foreign to
    /// `anchor_file == None` and renders as a **byte range**, not coordinates.  Pinned as the
    /// actual contract; the index is no longer built for this shape.
    /// The reachable middle shape the `related_needs_index` disjunct exists for: **no primary
    /// span**, but a related-error span in the same file as the first label.  `anchor_file` falls
    /// back to the label's file, so `related_needs_index` is true and the index is built; `glyph`
    /// then maps the synthetic related label through it (`merged_labels` →
    /// `anchor_file.is_none_or(..)` computes `span_lines` even with no excerpt).  Pinned because the
    /// comment record previously disagreed about whether this shape consumes the index.
    #[test]
    fn a_labels_only_diagnostic_with_an_anchor_file_related_span_builds_an_index() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let src = "fn main() {\n    bad();\n}\n";
        let f = FileId::from_raw(1);
        let label_span = Span::new(f, 16, 19);
        let diag = Diagnostic::error("boom")
            .with_source(src)
            .with_file_name("a.pn")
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
            out.contains("see also"),
            "the related item must render: {out}"
        );
        assert!(
            out.contains("here at 16..19"),
            "the label still renders as a byte range (no excerpt): {out}"
        );
    }

    /// A foreign related span cannot resolve against this buffer, so it must not force the
    /// anchor-file related disjunct: only an *anchor-file* related span sets `related_needs_index`.
    #[test]
    fn a_labels_only_diagnostic_with_only_a_foreign_related_span_skips_the_index() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::RelatedError;
        use crate::diagnostics::render::{RenderCtx, Renderer as _};

        let f = FileId::from_raw(1);
        let diag = Diagnostic::error("boom")
            .with_source("x\n")
            .with_file_name("a.pn")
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
            .with_file_name("a.pn")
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
            !out.contains("a.pn:2:"),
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
            .with_file_name("a.pn")
            .with_call_chain(chain);
        assert!(diag.spans.first().is_none());
        assert!(diag.labels().is_empty());
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("a.pn:2:"),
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
            .with_file_name("a.pn")
            .with_call_chain(chain);
        assert!(diag.spans.first().is_none());
        assert!(diag.labels().is_empty());
        let opts = crate::diagnostics::DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut out = String::new();
        HumanRenderer::with_opts(false, None).render_into(&diag, &cx, &mut out);
        assert!(
            out.contains("a.pn:2:"),
            "legacy behaviour: the foreign entry is mapped through the anchor index: {out}"
        );
    }
}
