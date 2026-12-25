//! Parsing of attributes: `@name`, `@name(...)`, and `@name = value`.

use super::*;
use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::lexer::Token;
use crate::symbol::Symbol;

impl<'src, 'input, A: ParseArenaSource<'input>> Parser<'src, 'input, A> {
    // -------------------------------------------------------------------------
    // Attribute parser
    // -------------------------------------------------------------------------

    pub(super) fn parse_attribute(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Attribute<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            Some(tok) => match self.keyword_to_ident(&tok) {
                Some(name) => name,
                // Interning the debug spelling made `@+`/`@codomain` flow
                // downstream as `Plus`/`Codomain`, growing the process interner
                // unboundedly and producing absurd errors instead of one clear
                // diagnostic at the site.
                None => {
                    return Err(Diagnostic::error("expected an attribute name after `@`")
                        .with_code_str(ErrCode::E002)
                        .with_help(
                            "attributes must be named — e.g. `@deprecated` or `@cfg(...)`",
                        )
                        .with_suggestion(
                            "use an identifier or a keyword that may serve as a name",
                        )
                        .with_span(self.current_span()));
                }
            },
            None => return Err(Diagnostic::error("unexpected end of file in attribute")
                .with_code_str(ErrCode::E002)
                .with_help("attributes must have a name — e.g. `@deprecated` or `@cfg(...)`")
                .with_suggestion("add an attribute name after `@`, or remove the `@` if this is not an attribute")
                .with_span(self.current_span())),
        };
        let mut args = Vec::new();
        let mut named_args = Vec::new();
        if matches!(self.peek(), Some(Token::LParen)) {
            self.advance();
            loop {
                if matches!(self.peek(), Some(Token::RParen)) {
                    self.advance();
                    break;
                }
                // Keywords are weak identifiers in path position (`T::default()`),
                // so `@foo(default = 1)` must accept one as a named-arg key too.
                let named_key = self.peek().as_ref().and_then(|t| t.as_ident_symbol());
                let is_named =
                    named_key.is_some() && matches!(self.peek_next(), Some(Token::Assign));
                if is_named {
                    self.advance();
                    let key = named_key.expect("is_named checked `as_ident_symbol`");
                    self.expect(Token::Assign)?;
                    let value = self.parse_expr(bump)?;
                    named_args.push((key, value));
                } else {
                    args.push(self.parse_expr(bump)?);
                }
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.advance();
                } else {
                    self.expect(Token::RParen)?;
                    break;
                }
            }
        } else if matches!(self.peek(), Some(Token::Assign)) {
            self.advance();
            args.push(self.parse_expr(bump)?);
        }
        let end = self.last_span().end;
        Ok(Attribute {
            name,
            args,
            named_args,
            span: Span::new(self.file_id, start, end),
        })
    }
}
