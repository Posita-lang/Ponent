//! Parsing of patterns: literals, identifiers, structs, enums, and or‑patterns.

use super::*;
use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::lexer::Token;
use crate::symbol::Symbol;

impl<'src, 'input, A: ParseArenaSource<'input>> Parser<'src, 'input, A> {
    // -------------------------------------------------------------------------
    // Pattern entry
    // -------------------------------------------------------------------------

    pub(super) fn parse_pattern(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Pattern<'input>, Diagnostic<'src>> {
        self.recursion_depth += 1;
        if self.recursion_depth > self.max_recursion_depth {
            self.recursion_depth -= 1;
            return Err(Diagnostic::error(format!("maximum recursion depth {} exceeded", self.max_recursion_depth))
                .with_code_str(ErrCode::E006)
                .with_help("the parser reached its recursion limit — the type/structure may be deeply nested or self-referential")
                .with_suggestion("try breaking up deeply nested structures, or use less complex type expressions")
                .with_span(self.current_span()));
        }
        let result = self.parse_pattern_inner(bump);
        self.recursion_depth -= 1;
        result
    }

    // -------------------------------------------------------------------------
    // Or‑pattern (used in match arms and catch)
    // -------------------------------------------------------------------------

    pub(super) fn parse_or_pattern(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Pattern<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        let first = self.parse_pattern(bump)?;
        if matches!(self.peek(), Some(Token::Pipe)) {
            let mut patterns = bumpalo::collections::Vec::with_capacity_in(4, bump);
            patterns.push(first);
            while matches!(self.peek(), Some(Token::Pipe)) {
                self.advance();
                patterns.push(self.parse_pattern(bump)?);
            }
            Ok(Pattern::Or(
                patterns.into_bump_slice(),
                Span::new(self.file_id, start, self.last_span().end),
            ))
        } else {
            Ok(first)
        }
    }

    // -------------------------------------------------------------------------
    // Inner pattern parser
    // -------------------------------------------------------------------------

    fn parse_pattern_inner(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Pattern<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        let tok = match self.peek() {
            Some(t) => *t,
            None => return Err(Diagnostic::error("unexpected end of file in pattern")
                .with_code_str(ErrCode::E002)
                .with_help("pattern is incomplete — expected a pattern expression (literal, variable, `_`, etc.)")
                .with_suggestion("add a pattern like `x`, `_`, `42`, or `Some(val)`")
                .with_span(self.current_span())),
        };
        match tok {
            Token::IntLiteral(_) | Token::FloatLiteral(_) | Token::StringLiteral(_)
            | Token::ByteStringLiteral(_) | Token::CharLiteral(_)
            | Token::ByteCharLiteral(_) | Token::True | Token::False => {
                let lit = self.parse_literal(bump)?;
                Ok(Pattern::Literal(Self::alloc_shared(bump, lit), Span::new(self.file_id, start, self.last_span().end)))
            }
            Token::Ident(s) if s.eq_str("_") => {
                self.advance();
                Ok(Pattern::Wildcard(Span::new(self.file_id, start, self.last_span().end)))
            }
            Token::Ident(_) => {
                let name = match self.advance() {
                    Some(Token::Ident(n)) => n,
                    _ => unreachable!(),
                };
                if matches!(self.peek(), Some(Token::LBrace)) {
                    let (fields, rest, _) = self.parse_struct_pattern_fields(bump)?;
                    let end = self.last_span().end;
                    let path = bump.alloc_slice_clone(&[name]);
                    Ok(Pattern::Struct { path, fields, rest, span: Span::new(self.file_id, start, end) })
                } else if matches!(self.peek(), Some(Token::LParen)) {
                    self.advance();
                    let inner = self.parse_pattern(bump)?;
                    if matches!(self.peek(), Some(Token::Colon)) {
                        self.advance();
                        let ty = self.parse_type(bump)?;
                        self.expect(Token::RParen)?;
                        let end = self.last_span().end;
                        let annotated = Pattern::Annotated {
                            inner: Self::alloc_shared(bump, inner),
                            ty: Self::alloc_shared(bump, ty),
                            span: Span::new(self.file_id, start, end),
                        };
                        Ok(Pattern::Enum { path: &[], variant: name, inner: Some(Self::alloc_shared(bump, annotated)), span: Span::new(self.file_id, start, end) })
                    } else {
                        self.expect(Token::RParen)?;
                        let end = self.last_span().end;
                        Ok(Pattern::Enum { path: &[], variant: name, inner: Some(Self::alloc_shared(bump, inner)), span: Span::new(self.file_id, start, end) })
                    }
                } else if matches!(self.peek(), Some(Token::ColonColon)) {
                    let mut path = vec![name];
                    self.advance();
                    let variant_sym = match self.advance() {
                        Some(tok) if tok.as_ident_symbol().is_some() => tok.as_ident_symbol().expect("guarded by is_some() above"),
                        _ => return Err(Diagnostic::error("expected variant name")
                            .with_code_str(ErrCode::E004)
                            .with_help("expected a variant name after `::` in enum pattern")
                            .with_suggestion("add a variant name after `::`, e.g. `Option::Some(val)`")
                            .with_span(self.current_span())),
                    };
                    if matches!(self.peek(), Some(Token::LBrace)) {
                        let (fields, rest, _) = self.parse_struct_pattern_fields(bump)?;
                        path.push(variant_sym);
                        let end = self.last_span().end;
                        Ok(Pattern::Struct { path: bump.alloc_slice_clone(&path), fields, rest, span: Span::new(self.file_id, start, end) })
                    } else if matches!(self.peek(), Some(Token::LParen)) {
                        self.advance();
                        let p = self.parse_pattern(bump)?;
                        if matches!(self.peek(), Some(Token::Colon)) {
                            self.advance();
                            let ty = self.parse_type(bump)?;
                            self.expect(Token::RParen)?;
                            let end = self.last_span().end;
                            let annotated = Pattern::Annotated {
                                inner: Self::alloc_shared(bump, p),
                                ty: Self::alloc_shared(bump, ty),
                                span: Span::new(self.file_id, start, end),
                            };
                            Ok(Pattern::Enum { path: bump.alloc_slice_clone(&path), variant: variant_sym, inner: Some(Self::alloc_shared(bump, annotated)), span: Span::new(self.file_id, start, end) })
                        } else {
                            self.expect(Token::RParen)?;
                            let end = self.last_span().end;
                            Ok(Pattern::Enum { path: bump.alloc_slice_clone(&path), variant: variant_sym, inner: Some(Self::alloc_shared(bump, p)), span: Span::new(self.file_id, start, end) })
                        }
                    } else {
                        let end = self.last_span().end;
                        Ok(Pattern::Enum { path: bump.alloc_slice_clone(&path), variant: variant_sym, inner: None, span: Span::new(self.file_id, start, end) })
                    }
                } else {
                    Ok(Pattern::Ident(name, Span::new(self.file_id, start, self.last_span().end)))
                }
            }
            Token::LBracket => {
                self.advance();
                let mut before = bumpalo::collections::Vec::with_capacity_in(4, bump);
                let mut after = bumpalo::collections::Vec::with_capacity_in(4, bump);
                let mut middle: Option<&'input Pattern<'input>> = None;
                let mut saw_rest = false;
                loop {
                    if matches!(self.peek(), Some(Token::RBracket)) {
                        self.advance();
                        break;
                    }
                    if matches!(self.peek(), Some(Token::DotDot)) {
                        if saw_rest {
                            return Err(Diagnostic::error("duplicate `..` in slice pattern")
                                .with_code_str(ErrCode::E004)
                                .with_span(self.current_span()));
                        }
                        self.advance();
                        saw_rest = true;
                        if !matches!(
                            self.peek(),
                            Some(Token::Comma) | Some(Token::RBracket)
                        ) {
                            let pat = self.parse_or_pattern(bump)?;
                            middle = Some(Self::alloc_shared(bump, pat));
                        }
                        if matches!(self.peek(), Some(Token::Comma)) {
                            self.advance();
                        }
                        continue;
                    }
                    let pat = self.parse_or_pattern(bump)?;
                    if saw_rest {
                        after.push(pat);
                    } else {
                        before.push(pat);
                    }
                    if matches!(self.peek(), Some(Token::Comma)) {
                        self.advance();
                    } else {
                        self.expect(Token::RBracket)?;
                        break;
                    }
                }
                let end = self.last_span().end;
                Ok(Pattern::Slice(
                    before.into_bump_slice(),
                    middle,
                    after.into_bump_slice(),
                    Span::new(self.file_id, start, end),
                ))
            }
            Token::LParen => {
                self.advance();
                let first = self.parse_pattern(bump)?;
                if matches!(self.peek(), Some(Token::Colon)) {
                    self.advance();
                    let ty = self.parse_type(bump)?;
                    self.expect(Token::RParen)?;
                    let end = self.last_span().end;
                    Ok(Pattern::Annotated {
                        inner: Self::alloc_shared(bump, first),
                        ty: Self::alloc_shared(bump, ty),
                        span: Span::new(self.file_id, start, end),
                    })
                } else if matches!(self.peek(), Some(Token::Comma)) {
                    let mut patterns = bumpalo::collections::Vec::with_capacity_in(4, bump);
                    patterns.push(first);
                    loop {
                        self.advance();
                        // `(a,)` is the one-element tuple pattern; `(a, b,)` the usual trailing
                        // comma.  The loop used to re-enter `parse_pattern` at `)` and error, so
                        // there was no way to write a 1-tuple pattern at all.
                        if matches!(self.peek(), Some(Token::RParen)) {
                            break;
                        }
                        patterns.push(self.parse_pattern(bump)?);
                        if !matches!(self.peek(), Some(Token::Comma)) {
                            break;
                        }
                    }
                    self.expect(Token::RParen)?;
                    Ok(Pattern::Tuple(patterns.into_bump_slice(), Span::new(self.file_id, start, self.last_span().end)))
                } else {
                    self.expect(Token::RParen)?;
                    // Grouping, matching expression position: `(a)` is `a`, not a 1-tuple.  The
                    // two sides used to disagree — the same text meant different trees depending
                    // on whether it appeared in a pattern or an expression.
                    Ok(first)
                }
            }
            _ => Err(Diagnostic::error("expected pattern")
                .with_code_str(ErrCode::E004)
                .with_help("expected a valid pattern — try a literal, variable name, `_`, struct pattern, or tuple pattern")
                .with_suggestion("try `x`, `_`, `42`, `true`, `Point { x, y }`, or `Some(val)`")
                .with_span(self.current_span())),
        }
    }

    // -------------------------------------------------------------------------
    // Struct pattern fields: `{ field1, field2: pat, .. }`
    // -------------------------------------------------------------------------

    pub(super) fn parse_struct_pattern_fields(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<(&'input [(Symbol, Pattern<'input>)], bool, Span), Diagnostic<'src>> {
        let start = self.current_span().start;
        self.expect(Token::LBrace)?;
        let mut fields = bumpalo::collections::Vec::with_capacity_in(4, bump);
        let mut rest = false;
        loop {
            if matches!(self.peek(), Some(Token::RBrace)) {
                self.advance();
                break;
            }
            if matches!(self.peek(), Some(Token::DotDot)) {
                self.advance();
                rest = true;
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.advance();
                }
                // `..` must be the last element: a field after it is unreachable in the match and
                // rustc rejects the shape for exactly that reason.  It used to parse and simply
                // mean nothing.
                if !matches!(self.peek(), Some(Token::RBrace)) {
                    return Err(
                        Diagnostic::error("`..` must be the last element in a struct pattern")
                            .with_code_str(ErrCode::E004)
                            .with_span(self.current_span())
                            .with_help("move `..` after every field pattern"),
                    );
                }
                continue;
            }
            let field_tok = self.advance();
            match field_tok {
                Some(tok) if tok.as_ident_symbol().is_some() => {
                    let field_name = tok.as_ident_symbol().expect("guarded by is_some() above");
                    let field_pattern = if matches!(self.peek(), Some(Token::Colon)) {
                        self.advance();
                        self.parse_pattern(bump)?
                    } else {
                        Pattern::Ident(field_name, self.last_span())
                    };
                    fields.push((field_name, field_pattern));
                }
                _ => return Err(Diagnostic::error("expected field name or `..`")
                    .with_code_str(ErrCode::E004)
                    .with_help("pattern fields must have a name — e.g. `Point { x, y }`, or use `..` for remaining fields")
                    .with_suggestion("add a field name like `x`, `name`, or `value`, or add `..` to ignore the rest")
                    .with_span(self.current_span())),
            }
            if matches!(self.peek(), Some(Token::Comma)) {
                self.advance();
            } else {
                self.expect(Token::RBrace)?;
                break;
            }
        }
        let end = self.last_span().end;
        Ok((
            fields.into_bump_slice(),
            rest,
            Span::new(self.file_id, start, end),
        ))
    }
}
