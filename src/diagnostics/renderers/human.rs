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
        // which is `anchor_file.is_some()` only.  JSON narrowed to the anchor
        // because none of its other consumers (labels, suggestions, children)
        // ever read line/column, so the extra disjuncts only forced an O(n) scan
        // for data it discards.  The glyph renderer *does* draw label markers
        // and the call-chain footer against the source excerpt, so it needs the
        // index for a span-less diagnostic that carries labels or a chain —
        // dropping those disjuncts here would silently render such a diagnostic
        // without line numbers.  Keep the policies divergent on purpose: this
        // disjunction IS the pin, so narrowing it to match JSON is a rendering
        // regression, not a cleanup.
        //
        // `related_errors` is here for the same reason, and it was the missing
        // disjunct: glyph turns every related error that has a span into a
        // synthetic label drawn against the excerpt, so a diagnostic carrying
        // only related errors would otherwise render unplaceable.  Children and
        // suggestions are message-and-diff only — no coordinates, so they stay
        // out.
        //
        // **Adopted**, and the reason is a pin rather than an argument: a review proposed
        // narrowing this disjunct to related spans in the *anchor* file so the O(file) index build is
        // skipped when every related error is foreign, and deferred on "verify glyph internals
        // first".  `glyph::tests::a_foreign_related_span_contributes_nothing_to_the_anchor_excerpt`
        // is that verification, and it proves something stronger than the trigger assumed: the bytes
        // are **identical** to the same related error with `span: None`, because glyph draws a
        // related error's message as a numbered item but never maps its offset through the anchor
        // buffer.  So only an anchor-file related span can make the index necessary.
        //
        // The unknown-anchor case stays conservative: with no primary span and no labels there is
        // nothing to identify the excerpt's file with, and a related span could then be *in* that
        // file — so the index is still built.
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
        // excerpt — the same model `short.rs` documents.
        let anchor_file = first_primary
            .map(|s| s.file)
            .or_else(|| labels.first().map(|l| l.span.file));
        let related_needs_index = match anchor_file {
            None => diag.related_errors.iter().any(|r| r.span.is_some()),
            Some(file) => diag
                .related_errors
                .iter()
                .any(|r| r.span.is_some_and(|s| s.file == file)),
        };
        let needs_index = first_primary.is_some()
            || !labels.is_empty()
            || call_chain.is_some_and(|c| !c.is_empty())
            || related_needs_index;
        let idx = if needs_index {
            diag.source().map(|s| cx.line_index(s))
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
                    source: diag.source(),
                    file_name: diag.file_name(),
                    idx: idx.as_ref(),
                    max_width: self.glyph.max_width(),
                    tab_width: self.glyph.tab_width(),
                    cx: Some(cx),
                    // Anchors foreign-file span detection to the file the **excerpt** belongs to,
                    // so a chain entry from another file is rendered as its kind label instead of
                    // bogus coordinates.  That file is `anchor_file`, which falls back to the first
                    // label — `needs_index` is deliberately widened to build the index in exactly the
                    // "labels but no primary span" shape, so anchoring to `first_primary` alone made
                    // a same-file chain entry render with no coordinates even though the renderer
                    // held a usable index for it.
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
}
