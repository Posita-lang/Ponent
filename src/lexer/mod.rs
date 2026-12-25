//! Lexer module — tokenizes Posita source code.
//!
//! Architecture:
//!   token.rs   — `Token` enum, `TokenClass`, `token_class()`
//!   literal.rs — escape-sequence parsing for string/char/number literals
//!   keyword.rs — `Token::as_ident_symbol`: keyword→Symbol mapping
//!   display.rs — `Token::to_user_string`: user-friendly token display

/// Kind of a source run that does not survive as a grammar token.  The
/// LEXER classifies every run as it scans, so the parser's trivia channel
/// never re-derives the kind from gap substrings (the old
/// `gap.contains("//")` heuristic).
///
/// `Comment` covers line comments (skipped outright) and doc / `/* … */`
/// comments (emitted as tokens, then removed from the grammar stream by the
/// parser).  An offset-0 BOM is `Whitespace` (a zero-width run); a lexer
/// error's span is `Invalid`.  Only `Comment` is semantically a comment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriviaKind {
    /// Lexical whitespace (0x09..=0x0D, 0x20) or an offset-0 BOM.
    Whitespace,
    /// A line comment (`//…`), a doc comment (`///`, `//!`), or a block
    /// comment (`/* … */`).
    Comment,
    /// A byte run the lexer rejected (a `LexError` span).  It never enters
    /// the grammar stream and the parse is already failing, but recording
    /// it keeps `grammar-token spans ∪ trivia runs` a total partition.
    Invalid,
}

/// One packed skipped-run entry.  Byte offsets use the same `u32` domain as
/// `Span`; the struct is 12 bytes instead of the 24-byte `(usize, usize, kind)`
/// tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriviaRun {
    pub start: u32,
    pub end: u32,
    pub kind: TriviaKind,
}

pub mod display;
pub mod handrolled;
pub use handrolled::LexError;
pub mod keyword;
pub mod literal;
pub mod token;

pub use token::{Token, TokenClass, token_class};

#[cfg(all(test, not(feature = "shuttle")))]
mod tests;
