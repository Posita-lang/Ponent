//! The doc/trivia side channel (two-channel lexing).
//!
//! The parser's grammar stream intentionally keeps trivia skipped and
//! routes `///`/`//!` doc comments into item `doc` fields for
//! compatibility.  This module is the *second* channel: the same
//! upfront lex also records every doc comment (anchored to the next
//! semantic token) and every skipped trivia run (with its span), so
//! that docs/formatter/IDE features can consume them WITHOUT any
//! semantic query ever depending on source text or positions.
//!
//! Everything here is position-bearing by design and therefore NEVER
//! takes part in `StableHash` fingerprints — see the `StableHash`
//! contract in `hir::query`.

use crate::ast::{FileId, Span};

/// A semantic-token index in the parser's grammar stream — the same
/// numbering the doc anchors use.  Never hashed (position channel).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TokenIndex(usize);

impl TokenIndex {
    pub const ZERO: TokenIndex = TokenIndex(0);

    #[inline]
    pub const fn new(raw: usize) -> Self {
        TokenIndex(raw)
    }

    /// The underlying stream position (for `tokens[idx]` indexing and
    /// arithmetic at the parser's single access point).
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

/// Doc-channel + trivia-channel contents of one source file, captured
/// during the parser's upfront lex.
#[derive(Debug, Clone, PartialEq)]
pub struct DocMap<'src> {
    /// Doc comments (`///`, `//!`) in source order, anchored to the
    /// index of the next semantic token in the parser's stream.
    pub docs: Vec<DocEntry<'src>>,
    /// Every non-grammar byte run, in source order:
    /// `TriviaKind::{Whitespace, Comment, Invalid}`.  Since comments are no longer grammar tokens,
    /// `grammar-token spans` (in the parser's token stream) plus these runs tile the source
    /// exactly — there is no variant that must be excluded from one side.
    pub trivia: Vec<TriviaEntry>,
    /// The file this doc map was captured from; stamped into every span
    /// built from a doc anchor so a query never needs the file id per entry.
    pub file: FileId,
}

impl<'src> Default for DocMap<'src> {
    fn default() -> Self {
        Self {
            docs: Vec::new(),
            trivia: Vec::new(),
            file: FileId::DUMMY,
        }
    }
}

/// One doc comment captured into the doc channel.
#[derive(Debug, Clone, PartialEq)]
pub struct DocEntry<'src> {
    /// Trimmed comment body (`/// @spec foo` → `@spec foo`).
    pub text: &'src str,
    /// Index of the next semantic token in the parser's token stream
    /// at the time this comment was seen — the item it documents.
    pub anchor: TokenIndex,
    /// `//!` module-level doc (as opposed to `///`).
    pub is_module: bool,
    /// Byte span of the **anchor token** (the item's first token).  Captured here rather than
    /// looked up in a per-token sidetable: a doc query needs it per doc, and the sidetable cost
    /// 8 bytes × tokens (≈2 MB for a 1 MB source) to serve lookups only docs perform.
    ///
    /// `None` for a doc at end of file (its anchor is one past the last token): such a trailing
    /// file doc deliberately participates in no anchored query.
    pub anchor_span: Option<Span>,
    /// Byte span of the raw comment (diagnostics/IDE only; never hashed).
    pub span: Span,
}

/// One skipped trivia run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriviaEntry {
    pub span: Span,
    pub kind: TriviaKind,
}

/// One skipped trivia run — classified by the LEXER (single source of
/// truth); the parser only attaches the span.
pub use crate::lexer::TriviaKind;

impl<'src> DocMap<'src> {
    /// Doc lines anchored strictly inside `start..end` (an item's
    /// span).  Text only — spans stay behind.
    pub fn doc_lines_between(&self, start: u32, end: u32) -> impl Iterator<Item = &str> + '_ {
        // `docs` is in source order and comment blocks do not overlap, so both
        // `span.start` and `span.end` are non-decreasing: skip to the first
        // doc at/after `start`, stop at the first one ending past `end`.
        let lo = self.docs.partition_point(|d| d.span.start < start);
        self.docs[lo..]
            .iter()
            .take_while(move |d| d.span.end <= end)
            .map(|d| d.text)
    }

    /// Doc lines whose ANCHOR token lies inside `start..end` (an item's
    /// span).  A `///` comment precedes the item it documents, so the
    /// comment's own span is NOT inside the item span — the anchor token's span is.
    /// Module docs (`//!`) never anchor to an item and are excluded.  This is the lookup the
    /// `DocTokens` query uses.
    ///
    /// Two edge cases, stated because they are deliberate:
    /// * A doc at end of file has `anchor_span == None`, so `take_while` stops there — a trailing
    ///   file doc belongs to no item and is never claimed by one.
    /// * The lower bound compares `anchor_span.start`, so a query whose `start` falls *inside* an
    ///   anchor token excludes that token rather than partially claiming an item.
    pub fn doc_lines_anchored_in(&self, start: u32, end: u32) -> impl Iterator<Item = &str> + '_ {
        // `docs` is anchor-sorted, so `anchor_span` is non-decreasing and one binary search plus
        // two integer compares per candidate replaces the old sidetable probe (`Span::new` per doc
        // on top of a second binary search).
        let lo = self
            .docs
            .partition_point(|d| d.anchor_span.is_some_and(|s| s.start < start));
        self.docs[lo..]
            .iter()
            .filter(|d| !d.is_module)
            .take_while(move |d| d.anchor_span.is_some_and(|s| s.end <= end))
            .map(|d| d.text)
    }

    /// Every non-module doc anchored to `anchor`, in source order.
    ///
    /// `docs` is sorted by anchor, so this is two `partition_point`s rather than a scan of the
    /// whole list — the parser's per-item doc lookup was O(total docs) per call, i.e.
    /// O(items × docs) per file.  An interleaved module doc inside an equal-anchor run stops the
    /// run, matching `doc_lines_anchored_in`'s behaviour.
    pub fn docs_at(&self, anchor: TokenIndex) -> &[DocEntry<'src>] {
        let lo = self.docs.partition_point(|d| d.anchor < anchor);
        let hi = lo
            + self.docs[lo..]
                .iter()
                .take_while(|d| d.anchor == anchor && !d.is_module)
                .count();
        &self.docs[lo..hi]
    }

    /// Debug-only construction invariants.
    ///
    /// Every query above binary-searches `docs` (by anchor and by source position) and the
    /// sidetable; unsorted data makes a binary search return *garbage without panicking*, which
    /// is the failure mode the field docs warn about.  Asserting at construction turns a future
    /// out-of-order push into a loud failure at its source instead of wrong IDE docs weeks later.
    #[cfg(debug_assertions)]
    pub fn validate(&self) {
        debug_assert!(
            self.docs.windows(2).all(|w| w[0].anchor <= w[1].anchor),
            "DocMap docs must be sorted by anchor"
        );
        debug_assert!(
            self.docs.windows(2).all(|w| w[0].span.start <= w[1].span.start),
            "DocMap docs must be in source order"
        );
        debug_assert!(
            self.docs
                .windows(2)
                .all(|w| match (w[0].anchor_span, w[1].anchor_span) {
                    // Anchors are non-decreasing, so their spans are too; a `None` (end-of-file
                    // anchor) can only be the last entry.
                    (Some(a), Some(b)) => a.start <= b.start,
                    (Some(_), None) => true,
                    (None, _) => false,
                }),
            "DocMap anchor spans must be non-decreasing, with end-of-file anchors last"
        );
        debug_assert!(
            self.trivia
                .windows(2)
                .all(|w| w[0].span.end <= w[1].span.start),
            "DocMap trivia must be sorted and non-overlapping"
        );
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// A doc's anchor span is the span of the token that follows it — the item it documents — and
    /// it is stored on the entry, so no per-token sidetable is needed to answer a doc query.
    #[test]
    fn anchor_spans_point_at_the_documented_token() {
        // Top-level `let` is rejected (E003), so the two `let` statements live inside a top-level
        // `comptime` block.
        let source = "/// doc\ncomptime {\nlet x = 1;\n  // trivia\nlet y = 2;\n}";
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let program = crate::parser::Parser::new(source, FileId::DUMMY, &arena)
            .parse_program()
            .expect("parse must succeed");
        let dm = &program.doc_map;

        assert_eq!(dm.docs.len(), 1, "one doc comment");
        let head = dm.docs[0]
            .anchor_span
            .expect("a leading doc has a following token");
        assert_eq!(&source[head.start as usize..head.end as usize], "comptime");
        assert_eq!(
            dm.docs_at(dm.docs[0].anchor).len(),
            1,
            "the doc is anchored at its item head"
        );
        assert!(
            dm.doc_lines_anchored_in(head.start, source.len() as u32)
                .any(|t| t == "doc"),
            "the anchored query returns the doc"
        );
        assert!(
            dm.trivia.iter().any(|t| t.kind == TriviaKind::Comment),
            "the `// trivia` comment must appear as a Comment trivia run"
        );

        // A doc at end of file anchors past the last token: it has no anchor span and belongs to
        // no item, so an anchored query never claims it.
        let tail = "def f() { }\n/// trailing\n";
        let program = crate::parser::Parser::new(tail, FileId::DUMMY, &arena)
            .parse_program()
            .expect("parse must succeed");
        let dm = &program.doc_map;
        assert_eq!(dm.docs.len(), 1);
        assert!(
            dm.docs[0].anchor_span.is_none(),
            "an end-of-file doc has no anchor token"
        );
        assert_eq!(
            dm.doc_lines_anchored_in(0, tail.len() as u32).count(),
            0,
            "a trailing file doc is claimed by no item"
        );
    }

    /// D1: the position channel is a genuine partition — semantic-token spans
    /// plus trivia spans tile the source exactly, with no gap and no overlap.
    /// This is the property the old "deterministic stream" test could not see.
    #[test]
    fn token_and_trivia_spans_partition_the_source() {
        let sources = [
            "/// doc\ncomptime {\nlet x = 1;\n  // trivia\nlet y = 2;\n}",
            "def f(x) { return x; }",
            "/* block */def f() { }",
            "def f() { } // trailing",
            "\n\n  def f() { }\t\n",
        ];
        for source in sources {
            let mut bump = bumpalo::Bump::new();
            let arena = crate::arena::SyncArena::new(&mut bump);
            let program = crate::parser::Parser::new(source, FileId::DUMMY, &arena)
                .parse_program()
                .expect("parse must succeed");
            let dm = &program.doc_map;
            assert!(
                dm.trivia.windows(2).all(|w| w[0].span.end <= w[1].span.start),
                "trivia channel out of source order for {source:?}"
            );
            let mut spans: Vec<(u32, u32)> = Vec::new();
            // The grammar stream is the lexer's, verbatim — comments never enter it.
            let mut lexer = crate::lexer::Token::lexer(source);
            while let Some(tok) = lexer.next() {
                if tok.is_ok() {
                    let r = lexer.span();
                    spans.push((r.start as u32, r.end as u32));
                }
            }
            spans.extend(dm.trivia.iter().map(|t| (t.span.start, t.span.end)));
            spans.sort_unstable();
            let mut cursor = 0u32;
            for (s, e) in spans {
                assert_eq!(s, cursor, "gap/overlap at byte {s} in {source:?}");
                assert!(e > s, "empty span at byte {s} in {source:?}");
                cursor = e;
            }
            assert_eq!(cursor as usize, source.len(), "coverage for {source:?}");
        }
    }
}
