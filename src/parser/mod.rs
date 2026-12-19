//! Posita parser: core token pipeline, checkpoint, and module dispatch.
//!
//! This file defines the `Parser` struct and the low-level token handling
//! machinery. All grammar rules are implemented in sibling modules.

use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::lexer::Token;
use crate::symbol::Symbol;
use bitflags::bitflags;
use std::mem;

// ── Track‑A (Engineering Canon) ──────────────────────────────────────────────
// Keyword-as-identifier policy (see `Token::as_ident_symbol` in lexer.rs):
//
// Posita keywords are *not* reserved in path position.  Any keyword token may
// appear after `::` — e.g. `T::default()`, `T::move()`, `Module::type` — because
// method / variant / associated-type names are always user-chosen identifiers
// that happen to overlap with keyword strings.
//
// When adding a new keyword:
//   1. Add it to the lexer (`Token` enum in lexer.rs).
//   2. Add it to `Token::as_ident_symbol()`.
//   3. This module will *automatically* accept it after `::` in paths, patterns,
//      and expressions — no parser changes needed.
//   4. Add a parser test that exercises the keyword in a qualified path.
// ──────────────────────────────────────────────────────────────────────────────

// -----------------------------------------------------------------------------
// Sub‑modules (grammar domains)
// -----------------------------------------------------------------------------
mod attr;
mod const_arg;
mod expr;
mod generics;
mod item;
mod pattern;
mod recovery;
mod stmt;
mod ty;
mod type_def;

#[cfg(all(test, not(feature = "shuttle")))]
mod tests;

// -----------------------------------------------------------------------------
// Public exports
// -----------------------------------------------------------------------------
pub(crate) use recovery::osa_distance_limited_into;
pub use recovery::{
    KeywordContext, KeywordSet, SuggestionBuffers, did_you_mean_keyword, did_you_mean_keyword_for,
    did_you_mean_keyword_for_with_buffers, did_you_mean_keyword_with_buffers, keyword_sets,
};

// -----------------------------------------------------------------------------
// Core types
// -----------------------------------------------------------------------------

/// Whether parser recovery is allowed at a given call site (rustc-style).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    Allowed,
    Forbidden,
}

/// Result of parser recovery (rustc-style).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovered {
    No,
    Yes(ErrorGuaranteed),
}

/// Zero-sized proof that a diagnostic has been reported (rustc-style).
///
/// The type deliberately carries no payload: consumers only need the
/// guarantee that an error was emitted, and a ZST makes that proof free to
/// pass around (and lets `Option`/`Result` niche-optimize it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorGuaranteed(());

impl ErrorGuaranteed {
    pub const fn new_unchecked() -> Self {
        ErrorGuaranteed(())
    }
}

const _: () = assert!(std::mem::size_of::<ErrorGuaranteed>() == 0);

bitflags! {
    /// Parse‑time context restrictions that influence how tokens are interpreted.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct ParseRestrictions: u8 {
        const NO_STRUCT_LITERAL = 1 << 0;
        const ALLOW_TYPE_PARAMS = 1 << 1;
        const STMT_EXPR         = 1 << 2;
        const VALUE_BLOCK       = 1 << 3;
        /// When set, comparison operators (>, >=, <, <=, ==, !=) are
        /// treated as expression terminators rather than infix operators.
        /// Used inside generic argument parsing so that a const expression
        /// like `Val >> 2` does not consume the closing `>`.
        const NO_COMPARISON     = 1 << 4;
    }
}

/// A fully-buffered token: the token itself plus its source span.
/// All tokens are lexed upfront into a `Vec<SpannedToken>`, avoiding
/// the lifetime coupling of `logos::Lexer` and enabling arbitrary
/// lookahead without cloning the lexer state. This mirrors the
/// `TokenCursor` / `TokenStream` architecture used by rustc.
#[derive(Debug, Clone)]
struct SpannedToken<'src> {
    token: Token<'src>,
    span: Span,
}

/// A snapshot of the parser's token-stream state for backtracking.
/// Created by [`Parser::checkpoint`] and restored by [`Parser::restore`].
/// Inspired by rustc's `Parser::checkpoint` / `Parser::rewind`.
struct Checkpoint<'src> {
    cursor: TokenIndex,
    peeked: Option<Token<'src>>,
    pending: Vec<Token<'src>>,
    progress: u64,
    sync_stall: Option<u64>,
}

// -----------------------------------------------------------------------------
// Restriction RAII guard
// -----------------------------------------------------------------------------

/// Restores the parser's [`ParseRestrictions`] to the value captured at
/// [`Parser::push_restrictions`] time when dropped.  Derefs to the parser so
/// the guarded scope can keep parsing through the guard itself.
struct RestrictionsGuard<'p, 'src, 'input> {
    saved: ParseRestrictions,
    parser: &'p mut Parser<'src, 'input>,
}

impl<'src, 'input> std::ops::Deref for RestrictionsGuard<'_, 'src, 'input> {
    type Target = Parser<'src, 'input>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parser
    }
}

impl<'src, 'input> std::ops::DerefMut for RestrictionsGuard<'_, 'src, 'input> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.parser
    }
}

impl Drop for RestrictionsGuard<'_, '_, '_> {
    fn drop(&mut self) {
        self.parser.restrictions = self.saved;
    }
}

// -----------------------------------------------------------------------------
// Parser struct
// -----------------------------------------------------------------------------

pub struct Parser<'src, 'input> {
    /// The parser allocates AST nodes through a `SyncArena`, not a bare
    /// `&Bump`: a bare `&Bump` is `!Send`, and allocating through the raw
    /// borrow would bypass `SyncArena`'s allocation lock.  See
    /// `crate::arena`.
    arena: &'input crate::arena::SyncArena<'input>,
    /// The source text being parsed — attached to diagnostics so the emitter
    /// can render `^`-underline context without a later copy.
    ///
    /// INVARIANT: every `Span` this parser produces carries `file_id`, so
    /// byte offsets in `source` and the span's file always correspond.
    source: &'src str,
    /// The file this source was registered as; stamped into every span.
    file_id: FileId,
    tokens: Vec<SpannedToken<'src>>,
    cursor: TokenIndex,
    peeked: Option<Token<'src>>,
    pending: Vec<Token<'src>>,
    pub diagnostics: Vec<Diagnostic<'src>>,
    /// Non-fatal diagnostics (e.g. deprecated syntax warnings).  Kept apart
    /// from `diagnostics` so a warning does not turn a successful parse into
    /// an `Err`; callers that render diagnostics surface these alongside the
    /// later phase diagnostics.
    pub warnings: Vec<Diagnostic<'src>>,
    recursion_depth: usize,
    max_recursion_depth: usize,
    restrictions: ParseRestrictions,
    /// Once set after a top-level parse error, suppresses subsequent
    /// "unexpected token at top level" diagnostics until one item
    /// parses successfully.  Prevents the cascade of 20+ errors from
    /// a single typo like `defw`.
    cascade_suppressed: bool,
    /// Whether parser recovery is allowed (rustc-style).
    recovery: Recovery,
    /// Span of the last unexpected token, used to detect infinite recovery loops.
    last_unexpected_token_span: Option<Span>,
    /// Monotonic count of tokens consumed by `advance` — detects
    /// zero-progress error-recovery loops (the stall detector).
    progress: u64,
    /// Progress value when `synchronize` last stopped before a protected
    /// statement-start keyword; if reached again at the same progress,
    /// recovery force-consumes a token (no net progress was made).
    sync_stall: Option<u64>,
    /// Reusable scratch buffers for `did_you_mean` keyword suggestions
    /// (error path only).  Owning them lets repeated suggestions within
    /// one parse reuse the same allocations instead of re-allocating four
    /// `Vec`s per misspelled identifier.
    suggestion_buffers: SuggestionBuffers,
    /// Doc/trivia side channel captured during the upfront lex.
    pub doc_map: DocMap<'src>,
}

impl<'src, 'input> Parser<'src, 'input> {
    // -------------------------------------------------------------------------
    // Construction and token pipeline
    // -------------------------------------------------------------------------

    pub fn new(
        source: &'src str,
        file_id: FileId,
        arena: &'input crate::arena::SyncArena<'input>,
    ) -> Self {
        // Heuristic: on average, each token is ≈ 4 source bytes (identifier/keyword + delimiter).
        // Guessing wrong only means one extra allocation (freed along with the parser); guessing right saves log(n) reallocation copies.
        let token_cap = source.len() / 4 + 1;
        let mut tokens = Vec::with_capacity(token_cap);
        let mut doc_map = DocMap::default();
        doc_map.file = file_id;
        // Single usize→u32 conversion point for lexer byte ranges: spans store
        // u32 offsets, saturating at the 4 GiB per-file limit.
        let mk_span = |start: usize, end: usize| {
            Span::new(
                file_id,
                u32::try_from(start).unwrap_or(u32::MAX),
                u32::try_from(end).unwrap_or(u32::MAX),
            )
        };
        let mut lexer = Token::lexer(source);
        let mut diagnostics = Vec::new();
        loop {
            let (token, span_range) = match lexer.next() {
                // No comment arms: whitespace, line comments, block comments and doc comments are
                // trivia/doc-channel data only, so every token the lexer yields is a grammar token.
                // (This loop used to carry three arms — one documented as "LOAD-BEARING, not dead",
                // which is exactly the kind of convention the channel split removes.)
                Some(Ok(token)) => (token, lexer.span()),
                Some(Err(kind)) => {
                    let bad_span = lexer.span();
                    // The lexer widens an unrecognized character's span to its
                    // whole scalar, so this is char-aligned for valid UTF-8;
                    // a malformed byte run can still split a scalar, so fall
                    // back to a lossy view rather than panicking on the slice.
                    let mut bad_end = bad_span.end.min(source.len());
                    // A malformed byte run can split a scalar; snap the
                    // diagnostic span OUTWARD to scalar boundaries so later
                    // char-boundary slicing of the span is representable.
                    while bad_end < source.len() && !source.is_char_boundary(bad_end) {
                        bad_end += 1;
                    }
                    let mut bad_start = bad_span.start.min(bad_end);
                    while bad_start > 0 && !source.is_char_boundary(bad_start) {
                        bad_start -= 1;
                    }
                    let text = match source.get(bad_start..bad_end) {
                        Some(s) => s.to_string(),
                        None => String::from_utf8_lossy(&source.as_bytes()[bad_start..bad_end])
                            .into_owned(),
                    };
                    let message = match kind {
                        crate::lexer::LexError::UnrecognizedChar => {
                            format!("unexpected character '{text}'")
                        }
                        crate::lexer::LexError::NulByte => "NUL byte in source".to_string(),
                        crate::lexer::LexError::MisplacedBom => {
                            "a byte-order mark is only allowed at the start of the file"
                                .to_string()
                        }
                        crate::lexer::LexError::UnterminatedBlockComment => {
                            "unterminated block comment".to_string()
                        }
                        crate::lexer::LexError::UnterminatedString => {
                            "unterminated string literal".to_string()
                        }
                        crate::lexer::LexError::NewlineInString => {
                            "raw newline in a string literal (use the `\\n` escape)".to_string()
                        }
                    };
                    diagnostics.push(
                        Diagnostic::error(message)
                            .with_span(mk_span(bad_start, bad_end)),
                    );
                    continue;
                }
                None => break,
            };
            let span = mk_span(span_range.start, span_range.end);
            tokens.push(SpannedToken { token, span });
        }
        // Doc channel: the lexer records doc comments as it scans — they are never grammar tokens —
        // and anchors them to the index of the next token it emits, which is exactly the item the
        // comment documents.  The channel arrives in source order, so `docs` is anchor-sorted.
        for d in lexer.take_docs() {
            doc_map.docs.push(DocEntry {
                text: d.body,
                anchor: TokenIndex::new(d.anchor),
                // The anchor token's span travels with the entry, so a doc query is a binary
                // search plus integer compares — no per-token sidetable, and nothing to keep in
                // sync with `tokens`.
                anchor_span: tokens.get(d.anchor).map(|st| st.span),
                is_module: d.is_module,
                span: mk_span(d.start, d.end),
            });
        }
        // Trivia channel: the LEXER records every skipped run with its kind
        // as it scans — whitespace, line/block comments and rejected error spans; doc comments go
        // to the doc channel instead.  The parser therefore never re-classifies gap substrings
        // (`gap.contains("//")`).  The runs arrive in source order (the lexer's `pos` advances
        // monotonically), which keeps the channel sorted for span queries.
        for (start, end, kind) in lexer.take_trivia() {
            doc_map.trivia.push(TriviaEntry {
                span: mk_span(start, end),
                kind,
            });
        }
        // Loud at the definition site: every doc query binary-searches these channels, and a
        // binary search over unsorted data returns garbage without panicking.
        #[cfg(debug_assertions)]
        doc_map.validate();
        Parser {
            arena,
            source,
            file_id,
            tokens,
            cursor: TokenIndex::ZERO,
            peeked: None,
            pending: Vec::new(),
            diagnostics,
            warnings: Vec::new(),
            recursion_depth: 0,
            max_recursion_depth: 256,
            restrictions: ParseRestrictions::STMT_EXPR,
            cascade_suppressed: false,
            recovery: Recovery::Allowed,
            last_unexpected_token_span: None,
            progress: 0,
            sync_stall: None,
            suggestion_buffers: SuggestionBuffers::default(),
            doc_map,
        }
    }

    /// Allocate an AST node in the parse arena, returning a SHARED `&'input`
    /// reference.  `bump` is the raw arena bump obtained from
    /// [`SyncArena::scope`](crate::arena::SyncArena::scope) for the duration
    /// of the parse; it is threaded as a parameter (never stored) so that
    /// `Parser` stays `Send + Sync`.
    fn alloc_shared<T>(bump: &'input bumpalo::Bump, val: T) -> &'input T {
        bump.alloc(val)
    }

    fn alloc_slice<T: Clone>(bump: &'input bumpalo::Bump, v: &[T]) -> &'input [T] {
        bump.alloc_slice_clone(v)
    }

    /// The semantic token stream as seen by the parser (doc comments
    /// and trivia already diverted to the doc channel).  Exposed for
    /// the d8b two-channel invariance test.
    pub fn semantic_tokens(&self) -> impl Iterator<Item = &Token<'src>> + '_ {
        self.tokens.iter().map(|st| &st.token)
    }

    /// Pop every doc entry anchored exactly at `anchor` (the semantic
    /// token position of the item being parsed) and merge their texts
    /// into one doc string.  Module-level docs (`//!`) are left in the
    /// channel — they are not item docs.
    fn take_doc_for_anchor(&mut self, anchor: TokenIndex) -> Option<String> {
        // `docs_at` is two `partition_point`s over the anchor-sorted channel; the filter scan
        // this replaces walked every doc for every item — O(items × docs) per file, which is
        // what a doc-heavy generated source actually pays.
        let mut iter = self.doc_map.docs_at(anchor).iter().map(|d| d.text);
        let first = match iter.next() {
            None => return None,
            Some(d) => d,
        };
        let second = match iter.next() {
            None => return Some(first.to_owned()),
            Some(d) => d,
        };
        let mut s = String::with_capacity(first.len() + second.len() + 1);
        s.push_str(first);
        s.push('\n');
        s.push_str(second);
        for d in iter {
            s.push('\n');
            s.push_str(d);
        }
        Some(s)
    }

    fn next_token(&mut self) -> Option<Token<'src>> {
        // Check the pending stack first (e.g. Shr-split Gt).
        if let Some(tok) = self.pending.pop() {
            return Some(tok);
        }
        if self.cursor.as_usize() < self.tokens.len() {
            let st = &self.tokens[self.cursor.as_usize()];
            self.cursor = TokenIndex::new(self.cursor.as_usize() + 1);
            Some(st.token.clone())
        } else {
            None
        }
    }

    fn peek(&mut self) -> &Option<Token<'src>> {
        if self.peeked.is_none() {
            self.peeked = self.next_token();
        }
        &self.peeked
    }

    fn advance(&mut self) -> Option<Token<'src>> {
        let tok = match self.peeked.take() {
            Some(tok) => Some(tok),
            None => self.next_token(),
        };
        if tok.is_some() {
            self.progress += 1;
        }
        tok
    }

    /// Return the token AFTER the one `peek()` would return
    /// (lookahead-2), without consuming anything.
    ///
    /// `peek()` consumes pending tokens FIRST (`next_token` pops the
    /// pending stack), so when `pending` is non-empty the "next" token
    /// is the NEW stack top after the pop — or the token-stream position
    /// when the stack empties (the pop does not advance `cursor`).
    /// `peeked` caches the token `peek()` already consumed; once it is
    /// populated the pending stack is necessarily empty (a prior
    /// `next_token` drained it), so the two branches never overlap.
    fn peek_next(&mut self) -> Option<&Token<'src>> {
        // Invariant: `pending` holds at most ONE token at any time — every
        // `pending.push` (`>>` split in `expect_gt`, `<<` split in the
        // nested-projection path) is immediately followed by consuming it
        // via `expect_gt`.  Therefore a populated `peeked` (which would
        // have popped the stack) and a non-empty `pending` cannot
        // co-occur.  The assert guards this invariant: if a future
        // extension ever pushes >=2 tokens, the pending branch below
        // (which assumes `peeked` is empty) must be revisited.
        debug_assert!(
            !(self.peeked.is_some() && !self.pending.is_empty()),
            "peek_next: peeked cache and pending stack cannot both be non-empty"
        );
        if !self.pending.is_empty() {
            if self.pending.len() > 1 {
                return Some(&self.pending[self.pending.len() - 2]);
            }
            return self.tokens.get(self.cursor.as_usize()).map(|st| &st.token);
        }
        self.peek();
        self.tokens.get(self.cursor.as_usize()).map(|st| &st.token)
    }

    fn span(&self) -> Span {
        let c = self.cursor.as_usize();
        if c > 0 && c - 1 < self.tokens.len() {
            self.tokens[c - 1].span
        } else if c < self.tokens.len() {
            self.tokens[c].span
        } else if !self.tokens.is_empty() {
            self.tokens[self.tokens.len() - 1].span
        } else {
            Span::new(self.file_id, 0, 0)
        }
    }

    // -------------------------------------------------------------------------
    // Expect / consume helpers
    // -------------------------------------------------------------------------

    pub fn expect(&mut self, expected: Token<'src>) -> Result<Token<'src>, Diagnostic<'src>> {
        if matches!(self.peek(), Some(tok) if tok == &expected) {
            self.advance();
            Ok(expected)
        } else {
            // `to_user_string`, not `{:?}`: Debug rendered variant names and payload internals
            // (`expected Gt, found Ident("x")`) while the rest of the parser already speaks the
            // source spelling — two diagnostic conventions in one compiler.
            let found = match self.peek() {
                Some(tok) => tok.to_user_string().into_owned(),
                None => "end of file".to_string(),
            };
            let want = expected.to_user_string().into_owned();
            Err(
                Diagnostic::error(format!("expected {want}, found {found}"))
                    .with_code_str(ErrCode::E001)
                    .with_help(format!(
                        "expected {want} but saw {found} — check for missing or extra tokens"
                    ))
                    .with_suggestion(format!("try adding {want} before the {found}"))
                    .with_span(self.span()),
            )
        }
    }

    /// Consume `>` potentially by splitting `>>` into two `>` tokens.
    /// This mirrors rustc's `break_and_eat` approach: in generic contexts,
    /// `>>` is ambiguous — it could be a right-shift or two closing angle brackets.
    /// `expect_gt()` greedily treats it as the latter, pushing the second `>`
    /// onto the pending stack for the outer generic level.
    fn expect_gt(&mut self) -> Result<(), Diagnostic<'src>> {
        match self.peek() {
            Some(Token::Gt) => {
                self.advance();
                Ok(())
            }
            Some(Token::Shr) => {
                self.advance();
                self.pending.push(Token::Gt);
                Ok(())
            }
            _ => Err(Diagnostic::error("expected '>'")
                .with_code_str(ErrCode::E004)
                .with_span(self.span())),
        }
    }

    fn expect_one_of(
        &mut self,
        edible: &[Token<'src>],
        inedible: &[Token<'src>],
    ) -> Result<Recovered, ()> {
        for exp in edible {
            if matches!(self.peek(), Some(tok) if tok == exp) {
                self.advance();
                return Ok(Recovered::No);
            }
        }
        for exp in inedible {
            if matches!(self.peek(), Some(tok) if tok == exp) {
                return Ok(Recovered::No);
            }
        }
        let expected = edible.first().or_else(|| inedible.first()).cloned();
        match self.unexpected_err(&expected) {
            Some(recovered) => Ok(recovered),
            None => Err(()),
        }
    }

    // -------------------------------------------------------------------------
    // Checkpoint‑based backtracking
    // -------------------------------------------------------------------------

    fn checkpoint(&self) -> Checkpoint<'src> {
        Checkpoint {
            cursor: self.cursor,
            // `None` is preserved as `None`: `restore` puts it back, and a
            // later `peek` lazily re-reads the next token.  (The previous
            // `unwrap_or(Some(Token::WhitespaceOrComment))` fabricated a
            // phantom token that `restore` would have handed to `peek` as
            // if it came from the stream.  Unreachable today only because
            // every live checkpoint site peeks first.)
            peeked: self.peeked.clone(),
            pending: self.pending.clone(),
            progress: self.progress,
            sync_stall: self.sync_stall,
        }
    }

    fn restore(&mut self, cp: Checkpoint<'src>) {
        self.cursor = cp.cursor;
        self.peeked = cp.peeked;
        self.pending = cp.pending;
        self.progress = cp.progress;
        self.sync_stall = cp.sync_stall;
    }

    /// Try parsing with `f`. If `f` succeeds, keep the result and the
    /// advanced parser state. If `f` fails, restore the parser state
    /// to before `f` was called and return the error.
    fn try_parse<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, Diagnostic<'src>>,
    ) -> Result<T, Diagnostic<'src>> {
        let cp = self.checkpoint();
        match f(self) {
            Ok(val) => Ok(val),
            Err(e) => {
                self.restore(cp);
                Err(e)
            }
        }
    }

    /// Try parsing with `f`. If `f` succeeds, keep the result. If `f`
    /// fails, restore the parser state and call `fallback` instead.
    ///
    /// This is the primary pattern for ambiguous constructs: try one
    /// interpretation, and if it doesn't work, try the other.
    fn try_parse_or<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, Diagnostic<'src>>,
        fallback: impl FnOnce(&mut Self) -> Result<T, Diagnostic<'src>>,
    ) -> Result<T, Diagnostic<'src>> {
        let cp = self.checkpoint();
        match f(self) {
            Ok(val) => Ok(val),
            Err(_) => {
                self.restore(cp);
                fallback(self)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Restriction management
    // -------------------------------------------------------------------------

    fn with_restrictions<T>(
        &mut self,
        extra: ParseRestrictions,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let old = self.restrictions;
        self.restrictions |= extra;
        let result = f(self);
        self.restrictions = old;
        result
    }

    fn without_restrictions<T>(
        &mut self,
        remove: ParseRestrictions,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let old = self.restrictions;
        self.restrictions -= remove;
        let result = f(self);
        self.restrictions = old;
        result
    }

    /// RAII counterpart to [`Parser::with_restrictions`]: push `add` onto
    /// the restriction set and get a guard that restores the previous set
    /// on drop.  Reads better than nested closures at call sites that
    /// already thread `&mut self` through several levels — take the guard,
    /// call through it (it derefs to [`Parser`]), and the scope end undoes
    /// the push even on `?` early-return.
    fn push_restrictions(&mut self, add: ParseRestrictions) -> RestrictionsGuard<'_, 'src, 'input> {
        // Save **before** the OR.  Saving after it stored `old | add` and `Drop` restored that,
        // so the guard never removed the restriction: after any `while let`, `NO_STRUCT_LITERAL`
        // leaked for the rest of the function and every later struct literal misparsed as a
        // block.  `with_restrictions` already saved first — this is the same mechanism, so the
        // two can no longer disagree.
        let saved = self.restrictions;
        self.restrictions |= add;
        RestrictionsGuard {
            saved,
            parser: self,
        }
    }

    // -------------------------------------------------------------------------
    // Recovery mode
    // -------------------------------------------------------------------------

    fn set_recovery(&mut self, recovery: Recovery) -> Recovery {
        let old = self.recovery;
        self.recovery = recovery;
        old
    }

    fn with_recovery<F, T>(&mut self, recovery: Recovery, f: F) -> T
    where
        F: FnOnce(&mut Self) -> T,
    {
        let old = self.set_recovery(recovery);
        let result = f(self);
        self.recovery = old;
        result
    }

    // -------------------------------------------------------------------------
    // Keyword‑to‑ident conversion (path positions)
    // -------------------------------------------------------------------------

    fn keyword_to_ident(&self, tok: &Token<'src>) -> Option<Symbol> {
        tok.as_ident_symbol()
    }

    // -------------------------------------------------------------------------
    // Top‑level entry point
    // -------------------------------------------------------------------------

    /// Parse the full program source into an AST.
    ///
    /// # Errors
    ///
    /// Returns `Err(Vec<Diagnostic>)` with one or more parse errors if the
    /// source contains syntax errors.  The parser attempts to recover and
    /// continue after each error, so multiple diagnostics may be returned.
    #[must_use]
    pub fn parse_program(&mut self) -> Result<Program<'input, 'src>, Vec<Diagnostic<'src>>> {
        // Take exclusive access to the backing bump for the whole parse: the
        // raw `&Bump` threaded through the grammar is sound only while this
        // scope holds `alloc_lock` (see `crate::arena`).  The scope drops at
        // return, before any post-parse allocation, so it cannot deadlock the
        // checker.
        let scope = self.arena.scope();
        // SAFETY: `parse_program_inner` only ever threads `bump` through the
        // grammar as a parameter; it never stores the reference in the AST or
        // anywhere else that outlives this call.  Values *allocated* through
        // it are owned by the arena for `'input` and may safely escape.
        let bump = unsafe { scope.bump_unchecked() };
        self.parse_program_inner(bump)
    }

    fn parse_program_inner(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Program<'input, 'src>, Vec<Diagnostic<'src>>> {
        let start = self.span().start;
        let mut items: Vec<Item<'input>> = Vec::new();
        loop {
            match self.peek() {
                None => break,
                _ => match self.parse_item(bump) {
                    Ok(item) => {
                        if !matches!(item, Item::Error(_)) {
                            self.cascade_suppressed = false;
                        }
                        items.push(item);
                    }
                    Err(diag) => {
                        self.diagnostics.push(diag);
                        // Top-level recovery: skip to the next genuine
                        // top-level keyword (def/type/trait/impl/import/…)
                        // WITHOUT swallowing it — those are legal item
                        // starts, so the outer loop parses them fresh.
                        // (`synchronize` would consume them; it is only
                        // correct for the block-level statement loop.)
                        self.skip_to_next_top_level();
                    }
                },
            }
        }
        let end = self.span().end;
        let span = Span::new(self.file_id, start, end);
        for d in &mut self.warnings {
            if d.source().is_none() {
                d.set_source(self.source);
            }
        }
        if self.diagnostics.is_empty() {
            Ok(Program {
                items,
                span,
                doc_map: mem::take(&mut self.doc_map),
            })
        } else {
            let mut diags = mem::take(&mut self.diagnostics);
            // Attach the source to every diagnostic so the emitter can render
            // `^`-underline context (idempotent — later callers are no-ops).
            for d in &mut diags {
                if d.source().is_none() {
                    d.set_source(self.source);
                }
            }
            Err(diags)
        }
    }
}
