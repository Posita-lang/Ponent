//! Parsing of const generic arguments: detection and simple‑expression validation.

use super::*;
use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::lexer::Token;

impl<'src, 'input, A: ParseArenaSource<'input>> Parser<'src, 'input, A> {
    /// Rustc-style pre-check: does the current token definitively start a
    /// const generic argument rather than a type? When true, the generic arg
    /// loop parses directly as an expression without any type-first attempt.
    /// Analogous to rustc's `can_begin_const_arg`/`check_const_arg`.
    pub(super) fn check_const_arg(&mut self) -> bool {
        if matches!(
            self.peek(),
            Some(Token::True)
                | Some(Token::False)
                | Some(Token::CharLiteral(_))
                | Some(Token::ByteCharLiteral(_))
                | Some(Token::StringLiteral(_))
                | Some(Token::ByteStringLiteral(_))
                | Some(Token::FloatLiteral(_))
                | Some(Token::Minus)
                | Some(Token::LBrace)
                | Some(Token::If)
                | Some(Token::Match)
                // Every one of these is a never-typed constructor whose
                // expression form is unambiguous in argument position; leaving
                // them out sent `Vec<loop …>` down the type-first path while
                // `Vec<if …>` got the correct "wrap in braces" diagnostic.
                | Some(Token::Loop)
                | Some(Token::While)
                | Some(Token::For)
                | Some(Token::Catch)
                | Some(Token::Panic)
        ) {
            return true;
        }
        matches!(self.peek(), Some(Token::Ident(_)))
            // `f!()` is an unbraced comptime call — a documented, supported form whose
            // `Expr::Call { comptime: true }` result `is_simple_const_expr` already accepts.  The
            // old `LParen`-only test sent `Vec<f!()>` down the type-first path and errored at the
            // `!` with "expected ',' or '>'".
            && matches!(
                self.peek_next(),
                Some(Token::LParen) | Some(Token::Bang)
            )
    }

    /// Parse a const generic argument (value side), e.g. `<{ 2 + 2 }>`, `<N>`, or `{ 42 }`.
    /// Returns an `AnonConst<'input>` wrapping the expression.
    /// Per the Posita syntax spec: complex expressions MUST be wrapped in `{ }`;
    /// literals, single-segment identifier paths, and `comptime` calls
    /// (`f!()`) may appear unbraced.
    /// Analogous to rustc's `parse_const_arg` (rustc_parse/src/parser/path.rs).
    pub(super) fn parse_const_arg(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<AnonConst<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        let value = if matches!(self.peek(), Some(Token::LBrace)) {
            self.advance();
            let body = self.parse_block(bump)?;
            self.expect(Token::RBrace)?;
            let end = self.last_span().end;
            Expr::Block(body, Span::new(self.file_id, start, end))
        } else {
            let expr = self.with_restrictions(ParseRestrictions::NO_COMPARISON, |this| {
                this.parse_expr(bump)
            })?;
            if !Self::is_simple_const_expr(&expr) {
                let span = expr.span();
                let end = self.last_span().end;
                return Err(Diagnostic::error(
                    "complex const generic argument must be wrapped in `{ }`",
                )
                .with_code_str(ErrCode::E004)
                .with_help(
                    "wrap the expression in braces — e.g. `<{ N + 1 }>` instead of `<N + 1>`",
                )
                .with_suggestion("add `{` before and `}` after the expression")
                .with_span(Span::new(self.file_id, start, end)));
            }
            expr
        };
        let end = self.last_span().end;
        Ok(AnonConst {
            value: Self::alloc_shared(bump, value),
            span: Span::new(self.file_id, start, end),
        })
    }

    /// Check whether an unbraced const generic argument expression is simple enough
    /// to be unambiguous — a literal, a single-segment identifier path, or a unary
    /// `-`/`+` applied to one of those. Complex expressions like `N + 1` must be
    /// wrapped in `{ }`.
    pub(super) fn is_simple_const_expr(expr: &Expr<'input>) -> bool {
        match expr {
            Expr::Literal(..) => true,
            Expr::Ident(..) => true,
            Expr::Path(path, _) if path.len() <= 1 => true,
            Expr::UnaryOp {
                op, expr: inner, ..
            } if matches!(op, UnaryOp::Neg) => Self::is_simple_const_expr(inner),
            Expr::Call { comptime: true, .. } => true,
            _ => false,
        }
    }
}
