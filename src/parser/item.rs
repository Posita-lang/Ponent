//! Parsing of top‑level items: `def`, `trait`, `impl`, `extern`, `import`, `constraint`, etc.

use super::*;
use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::lexer::Token;
use crate::lexer::literal::parse_string_literal;
use crate::symbol::Symbol;
use smallvec::smallvec;

fn item_pub_flag_mut<'a, 'input>(item: &'a mut Item<'input>) -> Option<&'a mut bool> {
    match item {
        Item::FunctionDef { is_pub, .. }
        | Item::TypeDef { is_pub, .. }
        | Item::TraitDef { is_pub, .. }
        | Item::ExternFunction { is_pub, .. }
        | Item::Constraint { is_pub, .. }
        | Item::Const { is_pub, .. }
        | Item::Static { is_pub, .. }
        | Item::LayoutDef { is_pub, .. } => Some(is_pub),
        _ => None,
    }
}

impl<'src, 'input, A: ParseArenaSource<'input>> Parser<'src, 'input, A> {
    // -------------------------------------------------------------------------
    // Item dispatch
    // -------------------------------------------------------------------------

    pub(super) fn parse_item(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        // Collect leading @attributes.  Doc comments are NOT in the
        // grammar stream (they live in the doc side channel); pull this
        // item's docs back from the channel by anchor position.
        let mut attributes = Vec::new();
        let mut pub_span = None;
        loop {
            match self.peek() {
                Some(Token::At) => attributes.push(self.parse_attribute(bump)?),
                Some(Token::Pub) => {
                    if pub_span.is_some() {
                        return Err(Diagnostic::error("duplicate `pub` modifier")
                            .with_code_str(ErrCode::E004)
                            .with_help("write `pub` once before the declaration")
                            .with_span(self.current_span()));
                    }
                    pub_span = Some(self.current_span());
                    self.advance();
                }
                _ => break,
            }
        }
        let mut item = match self.peek() {
            Some(Token::Comptime) => self.parse_comptime_item(attributes, bump)?,
            Some(Token::Async) => {
                self.advance();
                self.expect(Token::Def)?;
                self.with_restrictions(ParseRestrictions::ALLOW_TYPE_PARAMS, |this| {
                    this.parse_function_def(attributes, false, true, bump)
                })?
            }
            Some(Token::Def) => {
                // Nested function definitions: parse them as function
                // definitions (rustc-style — items in blocks are collected
                // and referenced, not rejected).
                self.advance();
                self.with_restrictions(ParseRestrictions::ALLOW_TYPE_PARAMS, |this| {
                    this.parse_function_def(attributes, false, false, bump)
                })?
            }
            Some(Token::Edition) => self.parse_edition()?,
            Some(Token::Import) => self.parse_import(bump)?,
            Some(Token::Extern) => self.parse_extern_function(attributes, bump)?,
            Some(Token::Type) => {
                // Nested type definitions — blocks may contain items
                // (rustc-style).  Before this arm existed, `type` fell
                // through to the expression fallback and produced a
                // misleading "expected expression" (E007) false negative;
                // the synchronize fix only prevented the infinite
                // recovery loop, not the error itself.
                //
                // NOTE: do NOT pre-consume `type` here — unlike
                // parse_function_def (which expects `def` already
                // consumed), parse_type_def consumes the `type` keyword
                // itself.
                self.with_restrictions(ParseRestrictions::ALLOW_TYPE_PARAMS, |this| {
                    this.parse_type_def(attributes, bump)
                })?
            }
            Some(Token::Trait) => self.parse_trait_def(attributes, bump)?,
            Some(Token::Impl) => self
                .with_restrictions(ParseRestrictions::ALLOW_TYPE_PARAMS, |this| {
                    this.parse_impl_block(attributes, bump)
                })?,
            Some(Token::Constraint) => self.parse_constraint(bump)?,
            Some(Token::Const) => self.parse_const_item(attributes, bump)?,
            Some(Token::Static) => self.parse_static_item(attributes, bump)?,
            Some(Token::Set) | Some(Token::Let) => {
                self.advance();
                return Err(Diagnostic::error(
                    "`set` and `let` statements are not allowed at the top level; use `const NAME: T = ...;` or `static NAME: T = ...;` for module-scope bindings",
                )
                .with_code_str(ErrCode::E003)
                .with_help("top-level bindings are immutable `const` or `static` declarations")
                .with_span(self.current_span()));
            }
            Some(Token::Layout) => {
                self.advance();
                self.parse_layout_def(attributes, bump)?
            }
            Some(Token::Generate) => self.parse_generate_item(attributes, bump)?,
            _ => {
                let tok = self.advance();
                let mut diag = Diagnostic::error(format!("unexpected token at top level: {}", tok.as_ref().map(|t| t.to_user_string()).unwrap_or_else(|| "end of file".into())))
                    .with_code_str(ErrCode::E003)
                    .with_help("only items (`def`, `const`, `static`, `type`, `trait`, `import`, `edition`, `constraint`, `extern`, `impl`, `comptime`, `async`, `layout`, `generate`) are allowed at the top level")
                    .with_span(self.current_span());
                if let Some(Token::Ident(name)) = &tok {
                    // Reuse the parser-owned suggestion buffers (error path;
                    // avoids re-allocating the char/DP vectors per diagnostic).
                    if let Some(suggestion) = did_you_mean_keyword_for_with_buffers::<
                        keyword_sets::TopLevelKeywords,
                    >(
                        &mut self.suggestion_buffers, &name.as_str()
                    ) {
                        diag = diag.with_suggestion(suggestion);
                    } else {
                        diag = diag.with_suggestion("move this token inside a function body, or start a new top-level declaration");
                    }
                } else {
                    diag = diag.with_suggestion("enclose this in a function definition, or start a new top-level declaration");
                }
                if self.cascade_suppressed {
                    // Carry the offending token's span: a zero span made the
                    // error item anchor at offset 0, so doc comments attached
                    // to it and IDE navigation pointed at the file start.
                    let err_span = self.current_span();
                    self.skip_to_next_top_level();
                    return Ok(Item::Error(err_span));
                }
                self.cascade_suppressed = true;
                return Err(diag);
            }
        };
        if let Some(pub_span) = pub_span {
            match item_pub_flag_mut(&mut item) {
                Some(flag) => *flag = true,
                None => {
                    return Err(Diagnostic::error("`pub` is only allowed on named declarations")
                        .with_code_str(ErrCode::E004)
                        .with_help(
                            "`pub` exports `def`, `type`, `trait`, `extern`, `constraint`, `const`, `static`, or `layout` declarations",
                        )
                        .with_span(pub_span));
                }
            }
        }
        Ok(item)
    }

    // -------------------------------------------------------------------------
    // `comptime` items (def or block)
    // -------------------------------------------------------------------------

    fn parse_comptime_item(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let trusted = if matches!(self.peek(), Some(Token::At)) {
            let attr = self.parse_attribute(bump)?;
            if !attr.name.eq_str("trusted") {
                return Err(
                    Diagnostic::error("only `@trusted` is allowed after `comptime`")
                        .with_code_str(ErrCode::E004)
                        .with_span(attr.span)
                        .with_help("use `comptime @trusted { ... }` for a trusted comptime block")
                        .with_suggestion("remove the unknown attribute, or use `@trusted`"),
                );
            }
            true
        } else {
            false
        };
        match self.peek() {
            Some(Token::Def) => {
                if trusted {
                    return Err(Diagnostic::error("`comptime @trusted def` is not valid")
                        .with_code_str(ErrCode::E004)
                        .with_help("for functions, use `@trusted comptime def f(...) { ... }` — `@trusted` should appear before `comptime`")
                        .with_suggestion("move `@trusted` before `comptime`: `@trusted comptime def f(...) { ... }`")
                        .with_span(self.current_span()));
                }
                self.advance();
                self.with_restrictions(ParseRestrictions::ALLOW_TYPE_PARAMS, |this| {
                    this.parse_function_def(attributes, true, false, bump)
                })
            }
            Some(Token::LBracket) => {
                let start = self.current_span().start;
                self.advance();
                let mut captures = bumpalo::collections::Vec::with_capacity_in(4, bump);
                loop {
                    let name_span = self.current_span();
                    match self.peek() {
                        Some(Token::RBracket) => {
                            self.advance();
                            break;
                        }
                        Some(Token::Ident(name)) => {
                            captures.push((*name, name_span));
                            self.advance();
                            match self.peek() {
                                Some(Token::Comma) => {
                                    self.advance();
                                }
                                Some(Token::RBracket) => continue,
                                other => {
                                    return Err(Diagnostic::error(format!(
                                        "expected ',' or ']' after capture name, found {:?}",
                                        other
                                    ))
                                    .with_code_str(ErrCode::E005)
                                    .with_span(self.current_span()));
                                }
                            }
                        }
                        other => {
                            return Err(Diagnostic::error(format!(
                                "expected capture name or ']', found {:?}",
                                other
                            ))
                            .with_code_str(ErrCode::E005)
                            .with_span(self.current_span()));
                        }
                    }
                }
                let trusted = if matches!(self.peek(), Some(Token::At)) {
                    let attr = self.parse_attribute(bump)?;
                    if !attr.name.eq_str("trusted") {
                        return Err(Diagnostic::error("only `@trusted` is allowed after `comptime [captures]`")
                            .with_code_str(ErrCode::E004)
                            .with_span(attr.span)
                            .with_help("use `comptime [captures] @trusted { ... }` for a trusted comptime block with captures")
                            .with_suggestion("remove the unknown attribute, or use `@trusted`"));
                    }
                    true
                } else {
                    trusted
                };
                self.expect(Token::LBrace)?;
                let body = self.parse_block(bump)?;
                self.expect(Token::RBrace)?;
                let end = self.last_span().end;
                Ok(Item::ComptimeBlock {
                    captures: captures.into_bump_slice(),
                    trusted,
                    attributes: bump.alloc_slice_clone(&attributes),
                    body,
                    span: Span::new(self.file_id, start, end),
                })
            }
            Some(Token::LBrace) => {
                let start = self.current_span().start;
                self.expect(Token::LBrace)?;
                let body = self.parse_block(bump)?;
                self.expect(Token::RBrace)?;
                let end = self.last_span().end;
                Ok(Item::ComptimeBlock {
                    captures: &[],
                    trusted,
                    attributes: bump.alloc_slice_clone(&attributes),
                    body,
                    span: Span::new(self.file_id, start, end),
                })
            }
            _ => {
                let tok = self.advance();
                Err(Diagnostic::error(format!("expected 'def' or '{{' after comptime, found {:?}", tok))
                    .with_code_str(ErrCode::E004)
                    .with_help("`comptime` must be followed by `def` (to declare a comptime function) or `{` (to start a comptime block)")
                    .with_suggestion("try `comptime def name(...) { ... }` for a comptime function, or `comptime { ... }` for a comptime block")
                    .with_span(self.current_span()))
            }
        }
    }

    // -------------------------------------------------------------------------
    // Function definitions
    // -------------------------------------------------------------------------

    pub(super) fn parse_function_def(
        &mut self,
        mut attributes: Vec<Attribute<'input>>,
        is_comptime: bool,
        is_async: bool,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        // `def` was consumed by the caller (`parse_item` / `comptime` /
        // `async def`); the declaration span must start at that keyword,
        // not at the function name. Doc anchors point at the first token of
        // the item (`def`), so starting at the name would place the anchor
        // outside the item span and lose all attached docs.
        let start = self.last_span().start;
        let name = match self.advance() {
            Some(Token::Ident(name)) => {
                if name.eq_str("layout_of") {
                    return Err(Diagnostic::error("`layout_of` is a reserved identifier and cannot be used as a function name")
                        .with_code_str(ErrCode::E004)
                        .with_span(self.current_span())
                        .with_help("`layout_of` is a built-in comptime intrinsic that reports a type's layout")
                        .with_suggestion("rename the function to something else, or use `layout_of!(Type)` syntax to invoke the builtin"));
                }
                name
            }
            Some(tok) => return Err(Diagnostic::error(format!("expected function name, found {:?}", tok))
                .with_code_str(ErrCode::E004)
                .with_help("a function name must follow `def` — use a valid identifier")
                .with_suggestion("use a valid identifier like `my_function` — keywords cannot be used as function names")
                .with_span(self.current_span())),
            None => return Err(Diagnostic::error("unexpected end of file in function definition")
                .with_code_str(ErrCode::E002)
                .with_help("function definition is incomplete — expected a name after `def`")
                .with_suggestion("add a function name after `def`, e.g. `def main() { ... }`")
                .with_span(self.current_span())),
        };
        let type_params = if self
            .restrictions
            .contains(ParseRestrictions::ALLOW_TYPE_PARAMS)
            && matches!(self.peek(), Some(Token::Lt))
        {
            self.parse_type_params(bump)?
        } else {
            Vec::new()
        };
        self.expect(Token::LParen)?;
        let mut params = bumpalo::collections::Vec::with_capacity_in(4, bump);
        let mut param_grades: Vec<(Symbol, crate::grade::GradeBound, &'input Expr<'input>)> =
            Vec::new();
        loop {
            match self.peek() {
                Some(Token::RParen) => {
                    self.advance();
                    break;
                }
                _ => {
                    let param = self.parse_param(bump, Some(&mut param_grades))?;
                    params.push(param);
                    if matches!(self.peek(), Some(Token::Comma)) {
                        self.advance();
                    } else {
                        self.expect(Token::RParen)?;
                        break;
                    }
                }
            }
        }
        self.push_consume_attribute(
            &mut attributes,
            &param_grades,
            Span::new(self.file_id, start, start),
        );
        let return_type = if matches!(self.peek(), Some(Token::Arrow)) {
            self.advance();
            Some(self.parse_type(bump)?)
        } else {
            None
        };
        let mut contracts = Vec::new();
        while matches!(
            self.peek(),
            Some(Token::Requires)
                | Some(Token::Ensures)
                | Some(Token::Invariant)
                | Some(Token::Decreases)
                | Some(Token::Terminates)
        ) {
            contracts.push(self.parse_contract(bump)?);
        }
        let where_clause = if matches!(self.peek(), Some(Token::Where)) {
            Some(self.parse_where_clause(bump)?)
        } else {
            None
        };
        self.expect(Token::LBrace)?;
        let body = self.parse_block(bump)?;
        self.expect(Token::RBrace)?;
        let finally = if matches!(self.peek(), Some(Token::Finally)) {
            self.advance();
            self.expect(Token::LBrace)?;
            let block = self.parse_block(bump)?;
            self.expect(Token::RBrace)?;
            Some(block)
        } else {
            None
        };
        let end = self.last_span().end;
        Ok(Item::FunctionDef {
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            contracts: bump.alloc_slice_clone(&contracts),
            name,
            params: params.into_bump_slice(),
            return_type,
            body: Some(body),
            type_params: bump.alloc_slice_clone(&type_params),
            where_clause,
            finally,
            is_comptime,
            is_async,
            is_pub: false,
        })
    }

    // -------------------------------------------------------------------------
    // Trait definitions
    // -------------------------------------------------------------------------

    pub(super) fn parse_trait_def(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let name =
            match self.advance() {
                Some(Token::Ident(name)) => name,
                _ => return Err(Diagnostic::error("expected trait name")
                    .with_code_str(ErrCode::E004)
                    .with_help("`trait` must be followed by a name — e.g. `trait Display { ... }`")
                    .with_suggestion(
                        "add a trait name after `trait`, e.g. `trait MyTrait { def foo(&self); }`",
                    )
                    .with_span(self.current_span())),
            };
        let type_params = if matches!(self.peek(), Some(Token::Lt)) {
            self.parse_type_params(bump)?
        } else {
            Vec::new()
        };
        let mut methods = Vec::new();
        let mut associated_types = Vec::new();
        // Supertraits: `trait Derived: Base + Other { … }`. They are part of the declaration because a
        // subtrait's implementations owe whatever the parent declared.
        let mut super_traits = Vec::new();
        if matches!(self.peek(), Some(Token::Colon)) {
            self.advance();
            loop {
                super_traits.push(self.parse_type(bump)?);
                if matches!(self.peek(), Some(Token::Plus)) {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        let where_clause = if matches!(self.peek(), Some(Token::Where)) {
            Some(self.parse_where_clause(bump)?)
        } else {
            None
        };
        if matches!(self.peek(), Some(Token::LBrace)) {
            self.expect(Token::LBrace)?;
            loop {
                if matches!(self.peek(), Some(Token::RBrace)) {
                    self.advance();
                    break;
                }
                match self.peek() {
                    Some(Token::Type) => {
                        self.advance();
                        let assoc_name = match self.advance() {
                            Some(Token::Ident(n)) => n,
                            _ => return Err(Diagnostic::error("expected associated type name")
                                .with_code_str(ErrCode::E004)
                                .with_help("`type` in a trait body must be followed by a name — e.g. `type Output;`")
                                .with_suggestion("add an associated type name, e.g. `type Output;` or `type Item = Int<32>;`")
                                .with_span(self.current_span())),
                        };
                        let (lifetime_params, const_params) =
                            self.parse_associated_type_lifetime_params(bump)?;
                        let mut where_clause = if matches!(self.peek(), Some(Token::Where)) {
                            Some(self.parse_where_clause(bump)?)
                        } else {
                            None
                        };
                        let default = if matches!(self.peek(), Some(Token::Assign)) {
                            self.advance();
                            Some(self.parse_type(bump)?)
                        } else {
                            None
                        };
                        if where_clause.is_none() && matches!(self.peek(), Some(Token::Where)) {
                            where_clause = Some(self.parse_where_clause(bump)?);
                        }
                        self.expect(Token::Semicolon)?;
                        associated_types.push(AssociatedType {
                            name: assoc_name,
                            lifetime_params,
                            const_params,
                            where_clause,
                            default,
                            span: Span::new(self.file_id, start, self.last_span().end),
                        });
                    }
                    Some(Token::Def) => {
                        let method_start = self.current_span().start;
                        self.advance();
                        let method_name = match self.advance() {
                            Some(Token::Ident(n)) => n,
                            _ => return Err(Diagnostic::error("expected method name")
                                .with_code_str(ErrCode::E004)
                                .with_help("`def` in a trait body must be followed by a method name")
                                .with_suggestion("add a method name after `def`, e.g. `def method_name(&self) -> Int<32>;`")
                                .with_span(self.current_span())),
                        };
                        let method_type_params = if matches!(self.peek(), Some(Token::Lt)) {
                            self.parse_type_params(bump)?
                        } else {
                            Vec::new()
                        };
                        self.expect(Token::LParen)?;
                        let mut params = bumpalo::collections::Vec::with_capacity_in(4, bump);
                        let mut param_grades: Vec<(Symbol, crate::grade::GradeBound, &'input Expr<'input>)> =
                            Vec::new();
                        loop {
                            match self.peek() {
                                Some(Token::RParen) => { self.advance(); break; }
                                Some(Token::Ampersand) => {
                                    let param = self.parse_self_param(bump)?;
                                    params.push(param);
                                }
                                // `Self` is a token variant, not an identifier: the old
                                // `s.eq_str("SelfKw")` compared *source text* against the variant's
                                // debug name, so it matched only an identifier literally spelled
                                // `SelfKw`, while genuine `Self` fell through to `parse_param`
                                // ("expected parameter name, found SelfKw").
                                Some(Token::SelfKw) => {
                                    let param = self.parse_self_param(bump)?;
                                    params.push(param);
                                }
                                Some(Token::Ident(s)) if s.eq_str("self") => {
                                    let param = self.parse_self_param(bump)?;
                                    params.push(param);
                                }
                                _ => {
                                    let param = self.parse_param(bump, Some(&mut param_grades))?;
                                    params.push(param);
                                }
                            }
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.advance();
                            } else {
                                self.expect(Token::RParen)?;
                                break;
                            }
                        }
                        let mut method_attributes = Vec::new();
                        self.push_consume_attribute(
                            &mut method_attributes,
                            &param_grades,
                            Span::new(self.file_id, method_start, method_start),
                        );
                        let return_type = if matches!(self.peek(), Some(Token::Arrow)) {
                            self.advance();
                            self.parse_type(bump)?
                        } else {
                            Type::Never(self.current_span())
                        };
                        let mut contracts = Vec::new();
                        while matches!(
                            self.peek(),
                            Some(Token::Requires)
                                | Some(Token::Ensures)
                                | Some(Token::Invariant)
                                | Some(Token::Decreases)
                                | Some(Token::Terminates)
                        ) {
                            contracts.push(self.parse_contract(bump)?);
                        }
                        let body = if matches!(self.peek(), Some(Token::LBrace)) {
                            self.advance();
                            let block = self.parse_block(bump)?;
                            self.expect(Token::RBrace)?;
                            Some(block)
                        } else {
                            self.expect(Token::Semicolon)?;
                            None
                        };
                        methods.push(TraitMethod {
                            name: method_name,
                            type_params: method_type_params,
                            params: params.into_bump_slice(),
                            return_type,
                            attributes: method_attributes,
                            body,
                            contracts: bump.alloc_slice_clone(&contracts),
                            span: Span::new(self.file_id, start, self.last_span().end),
                        });
                    }
                    _ => return Err(Diagnostic::error("expected 'type' or 'def' in trait body")
                        .with_code_str(ErrCode::E004)
                        .with_help("trait bodies can contain `type` (associated types) or `def` (method signatures)")
                        .with_suggestion("use `type AssocType;` for an associated type or `def method(&self);` for a method")
                        .with_span(self.current_span())),
                }
            }
        }
        let end = self.last_span().end;
        Ok(Item::TraitDef {
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            name,
            type_params: bump.alloc_slice_clone(&type_params),
            super_traits: bump.alloc_slice_clone(&super_traits),
            where_clause,
            methods: bump.alloc_slice_clone(&methods),
            associated_types: bump.alloc_slice_clone(&associated_types),
            is_pub: false,
        })
    }

    // -------------------------------------------------------------------------
    // Impl blocks
    // -------------------------------------------------------------------------

    pub(super) fn parse_impl_block(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let type_params = if matches!(self.peek(), Some(Token::Lt)) {
            self.parse_type_params(bump)?
        } else {
            Vec::new()
        };
        let (trait_path, for_type) = if matches!(self.peek(), Some(Token::For)) {
            self.advance();
            let for_ty = self.parse_type(bump)?;
            (None, for_ty)
        } else {
            let first_type = self.parse_type(bump)?;
            if matches!(self.peek(), Some(Token::For)) {
                self.advance();
                let for_ty = self.parse_type(bump)?;
                (Some(Self::alloc_shared(bump, first_type)), for_ty)
            } else {
                (None, first_type)
            }
        };
        let where_clause = if matches!(self.peek(), Some(Token::Where)) {
            Some(self.parse_where_clause(bump)?)
        } else {
            None
        };
        self.expect(Token::LBrace)?;
        let mut methods = bumpalo::collections::Vec::with_capacity_in(4, bump);
        let mut associated_types = Vec::new();
        loop {
            if matches!(self.peek(), Some(Token::RBrace)) {
                break;
            }
            if matches!(self.peek(), Some(Token::Type)) {
                self.advance();
                let assoc_name = match self.advance() {
                    Some(Token::Ident(n)) => n,
                    _ => return Err(Diagnostic::error("expected associated type name")
                        .with_code_str(ErrCode::E004)
                        .with_help("`type` in an impl block must be followed by a name — e.g. `type Output = Int<32>;`")
                        .with_span(self.current_span())),
                };
                let (lifetime_params, const_params) =
                    self.parse_associated_type_lifetime_params(bump)?;
                self.expect(Token::Assign)?;
                let assoc_ty = self.parse_type(bump)?;
                let where_clause = if matches!(self.peek(), Some(Token::Where)) {
                    Some(self.parse_where_clause(bump)?)
                } else {
                    None
                };
                self.expect(Token::Semicolon)?;
                associated_types.push(AssociatedType {
                    name: assoc_name,
                    lifetime_params,
                    const_params,
                    where_clause,
                    default: Some(assoc_ty),
                    span: Span::new(self.file_id, start, self.last_span().end),
                });
            } else {
                methods.push(self.parse_impl_method(bump)?);
            }
        }
        self.expect(Token::RBrace)?;
        let end = self.last_span().end;
        Ok(Item::ImplBlock {
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            trait_path,
            for_type,
            methods: methods.into_bump_slice(),
            associated_types: bump.alloc_slice_clone(&associated_types),
            where_clause,
            type_params: bump.alloc_slice_clone(&type_params),
        })
    }

    pub(super) fn parse_impl_method(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<ImplMethod<'input>, Diagnostic<'src>> {
        let mut attributes = Vec::new();
        while matches!(self.peek(), Some(Token::At)) {
            attributes.push(self.parse_attribute(bump)?);
        }
        let start = self.current_span().start;
        if !matches!(self.peek(), Some(Token::Def)) {
            return Err(Diagnostic::error("expected `def` before impl method name")
                .with_code_str(ErrCode::E004)
                .with_help("impl methods are declared with `def name(...) -> Type { ... }`")
                .with_suggestion("write `def method_name(...)` inside the impl block")
                .with_span(self.current_span()));
        }
        self.advance();
        let name =
            match self.advance() {
                Some(Token::Ident(name)) => name,
                Some(tok) => {
                    return Err(Diagnostic::error(format!(
                        "expected method name, found {:?}",
                        tok
                    ))
                    .with_code_str(ErrCode::E004)
                    .with_help("a method name must follow `def` in an impl block")
                    .with_suggestion("use a valid identifier like `my_method` for the method name")
                    .with_span(self.current_span()));
                }
                None => return Err(Diagnostic::error(
                    "unexpected end of file in method definition",
                )
                .with_code_str(ErrCode::E002)
                .with_help("method definition is incomplete — expected a name after `def`")
                .with_suggestion(
                    "add a method name after `def`, e.g. `def process(&mut self) { ... }`",
                )
                .with_span(self.current_span())),
            };
        let type_params = if matches!(self.peek(), Some(Token::Lt)) {
            self.parse_type_params(bump)?
        } else {
            Vec::new()
        };
        self.expect(Token::LParen)?;
        let mut params = bumpalo::collections::Vec::with_capacity_in(4, bump);
        // Method parameters carry grades exactly like free-function parameters; the checker uses them
        // to discharge a symbolic grade where the owner type is instantiated (`SYNTAX.md` §Graded
        // Function Types, and `research/graded-types/DESIGN.md` §6 Option A).
        let mut param_grades: Vec<(Symbol, crate::grade::GradeBound, &'input Expr<'input>)> =
            Vec::new();
        loop {
            match self.peek() {
                Some(Token::RParen) => {
                    self.advance();
                    break;
                }
                Some(Token::Ampersand) => {
                    let param = self.parse_self_param(bump)?;
                    params.push(param);
                }
                // See the trait-method loop: `Self` is a variant, not ident text.
                Some(Token::SelfKw) => {
                    let param = self.parse_self_param(bump)?;
                    params.push(param);
                }
                Some(Token::Ident(s)) if s.eq_str("self") => {
                    let param = self.parse_self_param(bump)?;
                    params.push(param);
                }
                _ => {
                    let param = self.parse_param(bump, Some(&mut param_grades))?;
                    params.push(param);
                }
            }
            if matches!(self.peek(), Some(Token::Comma)) {
                self.advance();
            } else {
                self.expect(Token::RParen)?;
                break;
            }
        }
        self.push_consume_attribute(
            &mut attributes,
            &param_grades,
            Span::new(self.file_id, start, start),
        );
        let return_type = if matches!(self.peek(), Some(Token::Arrow)) {
            self.advance();
            self.parse_type(bump)?
        } else {
            Type::Never(self.current_span())
        };
        // A method's contracts sit exactly where a free function's do: after the return type, before the
        // body (or the `;` of a trait declaration).
        let mut contracts = Vec::new();
        while matches!(
            self.peek(),
            Some(Token::Requires)
                | Some(Token::Ensures)
                | Some(Token::Invariant)
                | Some(Token::Decreases)
                | Some(Token::Terminates)
        ) {
            contracts.push(self.parse_contract(bump)?);
        }
        let body = if matches!(self.peek(), Some(Token::LBrace)) {
            self.advance();
            let block = self.parse_block(bump)?;
            self.expect(Token::RBrace)?;
            Some(block)
        } else {
            // Mirrors `parse_trait_def`: a declaration without a body terminates with `;`.
            // Accepting it silently here made `def a() def b() { … }` parse as two methods with
            // the missing body surfacing later as an opaque checker error.
            self.expect(Token::Semicolon)?;
            None
        };
        let end = self.last_span().end;
        Ok(ImplMethod {
            name,
            type_params,
            attributes,
            params: params.into_bump_slice(),
            return_type,
            contracts,
            body,
            span: Span::new(self.file_id, start, end),
        })
    }

    // -------------------------------------------------------------------------
    // `self` parameter
    // -------------------------------------------------------------------------

    pub(super) fn parse_self_param(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Param<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        let has_ampersand = matches!(self.peek(), Some(Token::Ampersand));
        let mut lifetime: Option<Symbol> = None;
        let mutable = if has_ampersand {
            self.advance();
            if matches!(self.peek(), Some(Token::Apostrophe)) {
                self.advance();
                match self.advance() {
                    Some(Token::Ident(name)) => {
                        lifetime = Some(Symbol::intern_prefixed('\'', name.as_str()));
                    }
                    _ => {
                        return Err(Diagnostic::error("expected lifetime name after `'`")
                            .with_code_str(ErrCode::E004)
                            .with_help("reference lifetimes use `'name` syntax — e.g. `&'a self`")
                            .with_span(self.current_span()));
                    }
                }
            }
            let m = matches!(self.peek(), Some(Token::Mut));
            if m {
                self.advance();
            }
            m
        } else {
            false
        };
        match self.advance() {
            Some(Token::Ident(s)) if s.eq_str("self") => {
                let end = self.last_span().end;
                let ty: Type<'input> = if has_ampersand {
                    Type::Reference {
                        inner: Self::alloc_shared(
                            bump,
                            Type::Path(
                                bump.alloc_slice_clone(&[Symbol::intern("Self")]),
                                Span::new(self.file_id, start, end),
                            ),
                        ),
                        mutable,
                        lifetime,
                        span: Span::new(self.file_id, start, end),
                    }
                } else {
                    Type::Path(
                        bump.alloc_slice_clone(&[Symbol::intern("Self")]),
                        Span::new(self.file_id, start, end),
                    )
                };
                Ok(Param {
                    name: "self".into(),
                    ty: Some(ty),
                    default: None,
                    span: Span::new(self.file_id, start, end),
                })
            }
            Some(Token::SelfKw) => {
                let end = self.last_span().end;
                let ty: Type<'input> = if has_ampersand {
                    Type::Reference {
                        inner: Self::alloc_shared(
                            bump,
                            Type::Path(
                                bump.alloc_slice_clone(&[Symbol::intern("Self")]),
                                Span::new(self.file_id, start, end),
                            ),
                        ),
                        mutable,
                        lifetime,
                        span: Span::new(self.file_id, start, end),
                    }
                } else {
                    Type::Path(
                        bump.alloc_slice_clone(&[Symbol::intern("Self")]),
                        Span::new(self.file_id, start, end),
                    )
                };
                Ok(Param {
                    name: "self".into(),
                    ty: Some(ty),
                    default: None,
                    span: Span::new(self.file_id, start, end),
                })
            }
            _ => Err(Diagnostic::error("expected 'self'")
                .with_code_str(ErrCode::E004)
                .with_help("method parameters must start with `self`, `&self`, or `&mut self`")
                .with_suggestion("try `self`, `&self`, or `&mut self` as the first parameter")
                .with_span(self.current_span())),
        }
    }

    // -------------------------------------------------------------------------
    // Function / closure parameter
    // -------------------------------------------------------------------------

    /// Parse an optional graded-parameter annotation: `@consume(<grade>)` or `@consume(<= <grade>)`.
    ///
    /// Grammar only — [`crate::grade`] owns the algebra and the checker owns enforcement. The body of
    /// the annotation must be a usage literal (`0`, `1`, …, `ω`, `inf`). SYNTAX.md also allows a
    /// `const` generic parameter or a `comptime` result there; those forms are future syntax and are
    /// **reported** rather than read as `ω`, because a mis-read grade would silently change what the
    /// checker enforces.
    fn parse_param_grade(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Option<(crate::grade::GradeBound, &'input Expr<'input>)>, Diagnostic<'src>> {
        if !matches!(self.peek(), Some(Token::At)) {
            return Ok(None);
        }
        let span = self.current_span();
        self.advance(); // `@`
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            // `consume` (and `linear`) are reserved words, so the lexer hands them over as keywords —
            // the same normalization `parse_attribute` applies to annotation names.
            Some(tok) => match self.keyword_to_ident(&tok) {
                Some(name) => name,
                None => {
                    return Err(Diagnostic::error("expected an annotation name after '@'")
                        .with_code_str(ErrCode::E004)
                        .with_help("parameter annotations take the form `@consume(<grade>)`")
                        .with_suggestion("write `@consume(1)`, or remove the `@`")
                        .with_span(span));
                }
            },
            None => {
                return Err(Diagnostic::error("expected an annotation name after '@'")
                    .with_code_str(ErrCode::E004)
                    .with_help("parameter annotations take the form `@consume(<grade>)`")
                    .with_suggestion("write `@consume(1)`, or remove the `@`")
                    .with_span(span));
            }
        };
        if !name.eq_str("consume") {
            return Err(
                Diagnostic::error(format!("unsupported parameter annotation '@{}'", name))
                    .with_code_str(ErrCode::E004)
                    .with_help("only `@consume(<grade>)` is accepted on a parameter")
                    .with_suggestion("use `@consume(1)` or `@consume(<= 2)`")
                    .with_span(span),
            );
        }
        self.expect(Token::LParen)?;
        // Carry the operand as a real expression node: `SYNTAX.md` allows a literal, a `const`
        // parameter, or a `comptime` result, and only the AST shape lets the checker fold a constant,
        // match a parameter name, or evaluate a call. Flattening to text here would throw that away.
        let bound = if matches!(self.peek(), Some(Token::Le)) {
            self.advance();
            crate::grade::GradeBound::AtMost
        } else {
            crate::grade::GradeBound::Exact
        };
        let expr = Self::alloc_shared(bump, self.parse_expr(bump)?);
        self.expect(Token::RParen)?;
        if crate::grade::DeclaredGrade::from_expr(bound, expr).is_none() {
            return Err(Diagnostic::error("expected a usage grade")
                .with_code_str(ErrCode::E004)
                .with_help(
                    "a grade is a use count: `0`, `1`, `2`, `ω`, a `const` parameter (`N`), or a \
                     `comptime` call (`capacity()`)",
                )
                .with_suggestion("write `@consume(1)`, `@consume(<= 2)`, or `@consume(<= N)`")
                .with_span(self.current_span()));
        }
        Ok(Some((bound, expr)))
    }

    /// Attach graded binders to an item as a synthetic `@consume` annotation.
    ///
    /// Both parameter lists that can carry grades (free functions and impl methods) use this, so the
    /// encoding — one named argument per binder, the spec text as the value — has one definition.
    /// The parameter list itself has no grade slot; the grade is annotation data the item carries.
    fn push_consume_attribute(
        &self,
        attributes: &mut Vec<Attribute<'input>>,
        grades: &[(Symbol, crate::grade::GradeBound, &'input Expr<'input>)],
        span: Span,
    ) {
        // One annotation per declaration form: the form rides in the synthesized name (`consume` for
        // exact, `consume_le` for the bound), and the operand is the expression node itself.
        for (bound, name) in [
            (crate::grade::GradeBound::Exact, "consume"),
            (crate::grade::GradeBound::AtMost, "consume_le"),
        ] {
            let named_args: Vec<(Symbol, Expr<'input>)> = grades
                .iter()
                .filter(|(_, form, _)| *form == bound)
                .map(|(param, _, expr)| (*param, (*expr).clone()))
                .collect();
            if named_args.is_empty() {
                continue;
            }
            attributes.push(Attribute {
                name: Symbol::intern(name),
                args: Vec::new(),
                named_args,
                span,
            });
        }
    }

    pub(super) fn parse_param(
        &mut self,
        bump: &'input bumpalo::Bump,
        mut grades: Option<&mut Vec<(Symbol, crate::grade::GradeBound, &'input Expr<'input>)>>,
    ) -> Result<Param<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        let grade = self.parse_param_grade(bump)?;
        if grade.is_some() && grades.is_none() {
            return Err(Diagnostic::error(
                "a graded parameter is only supported on a function definition",
            )
            .with_code_str(ErrCode::E004)
            .with_help(
                "`@consume(<grade>)` describes how many times a body uses a parameter, so it needs a \
                 body to check against",
            )
            .with_suggestion("move the parameter to a `def`, or drop the `@consume` annotation")
            .with_span(self.current_span()));
        }
        let variadic = matches!(self.peek(), Some(Token::Ellipsis));
        if variadic {
            self.advance();
        }
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            Some(tok) => {
                return Err(
                    Diagnostic::error(format!("expected parameter name, found {:?}", tok))
                        .with_code_str(ErrCode::E004)
                        .with_help("parameters must have a name — e.g. `def foo(x: Int<32>)`")
                        .with_suggestion(
                            "use a valid identifier like `x` or `value` for the parameter",
                        )
                        .with_span(self.current_span()),
                );
            }
            None => {
                return Err(
                    Diagnostic::error("unexpected end of file in parameter list")
                        .with_code_str(ErrCode::E002)
                        .with_help(
                            "parameter list is incomplete — expected a parameter name or `)`",
                        )
                        .with_suggestion("close the parameter list with `)` or add more parameters")
                        .with_span(self.current_span()),
                );
            }
        };
        if let Some((bound, expr)) = grade {
            // Recorded against the binder here; the item-level annotation is synthesized by the
            // caller once the whole parameter list is known.
            if let Some(grades) = grades.as_mut() {
                grades.push((name, bound, expr));
            }
        }
        let mut ty = if matches!(self.peek(), Some(Token::Colon)) {
            self.advance();
            Some(self.parse_type(bump)?)
        } else {
            None
        };
        if variadic {
            let Some(inner_ty) = ty.take() else {
                return Err(Diagnostic::error(
                    "variadic parameter requires a type annotation",
                )
                .with_code_str(ErrCode::E004)
                .with_help("variadic parameters are written `...args: T` and have type `&[T]` inside the body")
                .with_span(self.current_span()));
            };
            let span = Span::new(self.file_id, start, self.last_span().end);
            let slice_ty = Type::Slice(Self::alloc_shared(bump, inner_ty), span);
            ty = Some(Type::Reference {
                inner: Self::alloc_shared(bump, slice_ty),
                mutable: false,
                lifetime: None,
                span,
            });
        }
        let default = if matches!(self.peek(), Some(Token::Assign)) {
            self.advance();
            Some(self.parse_expr(bump)?)
        } else {
            None
        };
        let end = self.last_span().end;
        Ok(Param {
            name,
            ty,
            default,
            span: Span::new(self.file_id, start, end),
        })
    }

    // -------------------------------------------------------------------------
    // Contracts (requires / ensures / invariant / decreases / terminates)
    // -------------------------------------------------------------------------

    pub(super) fn parse_contract(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Contract<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        match self.advance().ok_or_else(|| Diagnostic::error("unexpected token")
            .with_code_str(ErrCode::E003)
            .with_help("unexpected syntax in contract — expected `requires`, `ensures`, `invariant`, `decreases`, or `terminates`")
            .with_span(Span::new(self.file_id, 0, 0)))?
        {
            Token::Requires => {
                let expr = self.with_restrictions(ParseRestrictions::NO_STRUCT_LITERAL, |this| this.parse_expr(bump))?;
                let end = self.last_span().end;
                Ok(Contract::Requires(
                    Self::alloc_shared(bump, expr),
                    Span::new(self.file_id, start, end),
                ))
            }
            Token::Ensures => {
                let mut target = EnsuresTarget::Unconditional;
                match self.peek() {
                    // `on_timeout` / `on_cancel` / `on` are contextual
                    // keywords (not in SYNTAX.md's keyword list) — matched
                    // on the identifier, never globally reserved.
                    Some(Token::Ident(s)) if s.eq_str("on_timeout") => {
                        self.advance();
                        if !matches!(self.peek(), Some(Token::FatArrow)) {
                            return Err(Diagnostic::error("expected '=>' after on_timeout")
                                .with_code_str(ErrCode::E004)
                                .with_help("`ensures on_timeout` must be followed by `=> <expression>`")
                                .with_suggestion("add `=> <expression>` after `on_timeout`")
                                .with_span(self.current_span()));
                        }
                        self.advance();
                        target = EnsuresTarget::OnTimeout;
                    }
                    Some(Token::Ident(s)) if s.eq_str("on_cancel") => {
                        self.advance();
                        if !matches!(self.peek(), Some(Token::FatArrow)) {
                            return Err(Diagnostic::error("expected '=>' after on_cancel")
                                .with_code_str(ErrCode::E004)
                                .with_help("`ensures on_cancel` must be followed by `=> <expression>`")
                                .with_suggestion("add `=> <expression>` after `on_cancel`")
                                .with_span(self.current_span()));
                        }
                        self.advance();
                        target = EnsuresTarget::OnCancel;
                    }
                    Some(Token::Ident(s)) if s.eq_str("on") => {
                        self.advance();
                        match self.peek() {
                            Some(Token::Ident(s)) if s.eq_str("Ok") => {
                                self.advance();
                                self.expect(Token::LParen)?;
                                let pat = if !matches!(self.peek(), Some(Token::RParen)) {
                                    Some(self.parse_pattern(bump)?)
                                } else {
                                    None
                                };
                                self.expect(Token::RParen)?;
                                if !matches!(self.peek(), Some(Token::FatArrow)) {
                                    return Err(Diagnostic::error("expected '=>' after on Ok(...)")
                                        .with_code_str(ErrCode::E004)
                                        .with_help("`ensures on Ok(...)` must be followed by `=> <expression>`")
                                        .with_suggestion("add `=> <expression>` after `on Ok(pat)`")
                                        .with_span(self.current_span()));
                                }
                                self.advance();
                                target = EnsuresTarget::OnOk(pat);
                            }
                            Some(Token::Ident(s)) if s.eq_str("Err") => {
                                self.advance();
                                self.expect(Token::LParen)?;
                                let pat = if !matches!(self.peek(), Some(Token::RParen)) {
                                    Some(self.parse_pattern(bump)?)
                                } else {
                                    None
                                };
                                self.expect(Token::RParen)?;
                                if !matches!(self.peek(), Some(Token::FatArrow)) {
                                    return Err(Diagnostic::error("expected '=>' after on Err(...)")
                                        .with_code_str(ErrCode::E004)
                                        .with_help("`ensures on Err(...)` must be followed by `=> <expression>`")
                                        .with_suggestion("add `=> <expression>` after `on Err(pat)`")
                                        .with_span(self.current_span()));
                                }
                                self.advance();
                                target = EnsuresTarget::OnErr(pat);
                            }
                            _ => return Err(Diagnostic::error("expected 'Ok' or 'Err' after 'on'")
                                .with_code_str(ErrCode::E004)
                                .with_help("`ensures on` must be followed by `Ok(...)` or `Err(...)`")
                                .with_suggestion("try `ensures on Ok(result) => result != 0` or `ensures on Err(e) => e != 0`")
                                .with_span(self.current_span())),
                        }
                    }
                    _ => {}
                }
                let expr = self.with_restrictions(ParseRestrictions::NO_STRUCT_LITERAL, |this| this.parse_expr(bump))?;
                let mut labels = Vec::new();
                crate::ast::collect_path_labels_in_expr(&expr, &mut labels);
                let end = self.last_span().end;
                Ok(Contract::Ensures {
                    expr: Self::alloc_shared(bump, expr),
                    span: Span::new(self.file_id, start, end),
                    target,
                    labels,
                })
            }
            Token::Invariant => {
                let expr = self.with_restrictions(ParseRestrictions::NO_STRUCT_LITERAL, |this| this.parse_expr(bump))?;
                let end = self.last_span().end;
                Ok(Contract::Invariant(
                    Self::alloc_shared(bump, expr),
                    Span::new(self.file_id, start, end),
                ))
            }
            Token::Decreases => {
                let expr = self.with_restrictions(ParseRestrictions::NO_STRUCT_LITERAL, |this| this.parse_expr(bump))?;
                let end = self.last_span().end;
                Ok(Contract::Decreases(
                    Self::alloc_shared(bump, expr),
                    Span::new(self.file_id, start, end),
                ))
            }
            Token::Terminates => {
                let expr = self.with_restrictions(ParseRestrictions::NO_STRUCT_LITERAL, |this| this.parse_expr(bump))?;
                let end = self.last_span().end;
                Ok(Contract::Terminates(
                    Self::alloc_shared(bump, expr),
                    Span::new(self.file_id, start, end),
                ))
            }
            _ => unreachable!(),
        }
    }

    // -------------------------------------------------------------------------
    // Where clause
    // -------------------------------------------------------------------------

    pub(super) fn parse_where_clause(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<WhereClause<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let mut predicates = Vec::new();
        let mut equalities = Vec::new();
        let mut lifetime_outlives = Vec::new();
        loop {
            if matches!(self.peek(), Some(Token::Apostrophe)) {
                self.advance();
                let lt = match self.advance() {
                    Some(Token::Ident(name)) => name,
                    _ => {
                        return Err(Diagnostic::error(
                            "expected a lifetime name after `'` in where clause",
                        )
                        .with_code_str(ErrCode::E004)
                        .with_span(self.current_span()));
                    }
                };
                self.expect(Token::Colon)?;
                let mut outlives = Vec::new();
                loop {
                    if !matches!(self.peek(), Some(Token::Apostrophe)) {
                        return Err(Diagnostic::error(
                            "expected a lifetime (`'a`) after `:` in a lifetime outlives predicate",
                        )
                        .with_code_str(ErrCode::E004)
                        .with_span(self.current_span()));
                    }
                    self.advance();
                    let bound = match self.advance() {
                        Some(Token::Ident(name)) => name,
                        _ => {
                            return Err(Diagnostic::error(
                                "expected a lifetime name after `'` in where clause",
                            )
                            .with_code_str(ErrCode::E004)
                            .with_span(self.current_span()));
                        }
                    };
                    outlives.push(bound);
                    if !matches!(self.peek(), Some(Token::Plus)) {
                        break;
                    }
                    self.advance();
                }
                lifetime_outlives.push((lt, outlives));
            } else {
                let ty = self.parse_type(bump)?;
                if matches!(self.peek(), Some(Token::EqEq)) {
                    self.advance();
                    let right = self.parse_type(bump)?;
                    equalities.push(WhereEquality {
                        left: ty,
                        right,
                        span: Span::new(self.file_id, start, self.last_span().end),
                    });
                } else {
                    self.expect(Token::Colon)?;
                    let mut bounds = Vec::new();
                    loop {
                        bounds.push(self.parse_type(bump)?);
                        if !matches!(self.peek(), Some(Token::Plus)) {
                            break;
                        }
                        self.advance();
                    }
                    let end = self.last_span().end;
                    predicates.push(WherePredicate {
                        ty,
                        bounds: bump.alloc_slice_clone(&bounds),
                        span: Span::new(self.file_id, start, end),
                    });
                }
            }
            if !matches!(self.peek(), Some(Token::Comma)) {
                break;
            }
            self.advance();
        }
        let lifetime_outlives: Vec<(Symbol, &[Symbol])> = lifetime_outlives
            .into_iter()
            .map(|(lt, outlives)| (lt, bump.alloc_slice_clone(&outlives) as &[Symbol]))
            .collect();
        Ok(WhereClause {
            predicates: bump.alloc_slice_clone(&predicates),
            equalities: bump.alloc_slice_clone(&equalities),
            lifetime_outlives: bump.alloc_slice_clone(&lifetime_outlives),
        })
    }

    // -------------------------------------------------------------------------
    // Top-level const / static bindings
    // -------------------------------------------------------------------------

    pub(super) fn parse_const_item(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            _ => {
                return Err(Diagnostic::error("expected constant name after `const`")
                    .with_code_str(ErrCode::E004)
                    .with_help("use `const NAME: Type = expr;` for a compile-time constant")
                    .with_span(self.current_span()));
            }
        };
        self.expect(Token::Colon)?;
        let ty = self.parse_type(bump)?;
        self.expect(Token::Assign)?;
        let value = Self::alloc_shared(bump, self.parse_expr(bump)?);
        self.expect(Token::Semicolon)?;
        let end = self.last_span().end;
        Ok(Item::Const {
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            name,
            ty: Self::alloc_shared(bump, ty),
            value,
            is_pub: false,
        })
    }

    pub(super) fn parse_static_item(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        if matches!(self.peek(), Some(Token::Mut)) {
            return Err(Diagnostic::error("`static mut` is not supported")
                .with_code_str(ErrCode::E003)
                .with_help(
                    "a top-level `static` binding is immutable; mutable shared state belongs in `Global<T, P>`",
                )
                .with_suggestion("write `static NAME: Global<T, Atomic>` or `static NAME: Global<T, Mutex>`")
                .with_span(self.current_span()));
        }
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            _ => {
                return Err(Diagnostic::error("expected static binding name after `static`")
                    .with_code_str(ErrCode::E004)
                    .with_help("use `static NAME: Type = expr;` or `static NAME: Type;`")
                    .with_span(self.current_span()));
            }
        };
        self.expect(Token::Colon)?;
        let ty = self.parse_type(bump)?;
        let value = if matches!(self.peek(), Some(Token::Assign)) {
            self.advance();
            Some(Self::alloc_shared(bump, self.parse_expr(bump)?))
        } else {
            None
        };
        self.expect(Token::Semicolon)?;
        let end = self.last_span().end;
        Ok(Item::Static {
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            name,
            ty: Self::alloc_shared(bump, ty),
            value,
            is_pub: false,
        })
    }

    // -------------------------------------------------------------------------
    // Extern function
    // -------------------------------------------------------------------------

    pub(super) fn parse_extern_function(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let abi = match self.advance() {
            Some(Token::StringLiteral(s)) => match parse_string_literal(s) {
                Ok(c) => c.into_owned(),
                Err(e) => {
                    return Err(Diagnostic::error(format!(
                        "invalid ABI string literal after 'extern': {}",
                        e
                    ))
                    .with_code_str(ErrCode::E004)
                    .with_span(self.current_span()));
                }
            },
            _ => {
                return Err(Diagnostic::error("expected ABI string after 'extern'")
                    .with_code_str(ErrCode::E004)
                    .with_help("`extern` must be followed by an ABI string — e.g. `extern \"C\"`")
                    .with_suggestion("add an ABI string like `\"C\"` after `extern`")
                    .with_span(self.current_span()));
            }
        };
        self.expect(Token::Def)?;
        let name =
            match self.advance() {
                Some(Token::Ident(name)) => name,
                _ => return Err(Diagnostic::error("expected function name")
                    .with_code_str(ErrCode::E004)
                    .with_help("after `extern \"<ABI>\" def`, a function name is expected")
                    .with_suggestion(
                        "add a function name after `def`, e.g. `extern \"C\" def my_function()`",
                    )
                    .with_span(self.current_span())),
            };
        self.expect(Token::LParen)?;
        let mut params = bumpalo::collections::Vec::with_capacity_in(4, bump);
        loop {
            match self.peek() {
                Some(Token::RParen) => {
                    self.advance();
                    break;
                }
                _ => {
                    let param = self.parse_param(bump, None)?;
                    params.push(param);
                    if matches!(self.peek(), Some(Token::Comma)) {
                        self.advance();
                    } else {
                        self.expect(Token::RParen)?;
                        break;
                    }
                }
            }
        }
        let return_type = if matches!(self.peek(), Some(Token::Arrow)) {
            self.advance();
            self.parse_type(bump)?
        } else {
            Type::Never(self.current_span())
        };
        self.expect(Token::Semicolon)?;
        let end = self.last_span().end;
        Ok(Item::ExternFunction {
            abi,
            name,
            params: params.into_bump_slice(),
            return_type,
            span: Span::new(self.file_id, start, end),
            attributes: bump.alloc_slice_clone(&attributes),
            is_pub: false,
        })
    }

    // -------------------------------------------------------------------------
    // Edition
    // -------------------------------------------------------------------------

    pub(super) fn parse_edition(&mut self) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        self.expect(Token::Assign)?;
        let edition = match self.advance() {
            Some(Token::StringLiteral(s)) => match parse_string_literal(s) {
                Ok(c) => c.into_owned(),
                Err(e) => return Err(Diagnostic::error(format!("invalid edition string: {}", e))
                    .with_code_str(ErrCode::E004)
                    .with_span(self.current_span())),
            },
            Some(tok) => return Err(Diagnostic::error(format!("expected edition string, found {:?}", tok))
                .with_code_str(ErrCode::E004)
                .with_help("`edition = \"<version>\"` expects a string literal — e.g. `edition = \"2024\"`")
                .with_suggestion("use a string literal like `\"2024\"` for the edition")
                .with_span(self.current_span())),
            None => return Err(Diagnostic::error("unexpected end of file in edition declaration")
                .with_code_str(ErrCode::E002)
                .with_help("`edition = \"<version>\"` declaration is incomplete — expected a string literal after `=`")
                .with_suggestion("add a string literal after `=`, e.g. `edition = \"2024\";`")
                .with_span(self.current_span())),
        };
        self.expect(Token::Semicolon)?;
        let end = self.last_span().end;
        Ok(Item::Edition(edition, Span::new(self.file_id, start, end)))
    }

    // -------------------------------------------------------------------------
    // Import
    // -------------------------------------------------------------------------

    pub(super) fn parse_import(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        // Consume the leading `import` keyword (the item dispatcher
        // matches `Token::Import` by peek only) — this arm is the
        // single place that consumes it.
        if matches!(self.peek(), Some(Token::Import)) {
            self.advance();
        }
        let mut path = Vec::new();
        match self.advance() {
            Some(Token::Star) => return Err(Diagnostic::error("wildcard import is prohibited: `import *` is illegal")
                .with_code_str(ErrCode::E005)
                .with_help("explicit imports improve clarity and maintainability — list the items you need, or use `import path` for the module itself")
                .with_suggestion("use named imports: `import path::Item` or `import path::{Item1, Item2}`")
                .with_span(self.current_span())),
            // Path position accepts any keyword (Track-A: keywords are
            // not reserved in path position — `import std::io;`).
            Some(tok) if tok.as_ident_symbol().is_some() => path.push(tok.as_ident_symbol().unwrap()),
            _ => return Err(Diagnostic::error("expected module path")
                .with_code_str(ErrCode::E004)
                .with_help("after `import`, provide a module path — e.g. `import std::collections`")
                .with_suggestion("add a module path like `std::collections` or `my_module`")
                .with_span(self.current_span())),
        }
        while matches!(self.peek(), Some(Token::ColonColon)) {
            self.advance();
            if matches!(self.peek(), Some(Token::LBrace)) {
                break;
            }
            match self.advance() {
                Some(Token::Star) => {
                    return Err(Diagnostic::error("wildcard import is prohibited")
                        .with_code_str(ErrCode::E005)
                        .with_help("explicit imports improve clarity and maintainability")
                        .with_suggestion("use named imports: `import path::Item`")
                        .with_span(self.current_span()));
                }
                // Keyword in path position (`std::io`) — Track-A.
                Some(tok) if tok.as_ident_symbol().is_some() => {
                    path.push(tok.as_ident_symbol().unwrap())
                }
                _ => return Err(Diagnostic::error("expected identifier after '::'")
                    .with_code_str(ErrCode::E004)
                    .with_help(
                        "`::` must be followed by an identifier — e.g. `std::collections::HashMap`",
                    )
                    .with_suggestion("add an identifier after `::`, e.g. `MyModule::MyType`")
                    .with_span(self.current_span())),
            }
        }
        if matches!(self.peek(), Some(Token::LBrace)) {
            self.advance();
            let mut items = Vec::new();
            loop {
                if matches!(self.peek(), Some(Token::RBrace)) {
                    self.advance();
                    break;
                }
                items.push(match self.advance() {
                    Some(Token::Star) => return Err(Diagnostic::error("wildcard import is prohibited")
                        .with_code_str(ErrCode::E005)
                        .with_help("explicit imports improve clarity and maintainability")
                        .with_suggestion("use named imports: `import path::Item`")
                        .with_span(self.current_span())),
                    // Item names accept keywords too (`import m::{io}`).
                    Some(tok) if tok.as_ident_symbol().is_some() => tok.as_ident_symbol().unwrap(),
                    _ => return Err(Diagnostic::error("expected import item name")
                        .with_code_str(ErrCode::E004)
                        .with_help("import items must be identifiers — e.g. `import std::{HashMap, HashSet}`")
                        .with_suggestion("list specific item names: `import path::{Item1, Item2}`")
                        .with_span(self.current_span())),
                });
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.advance();
                } else {
                    self.expect(Token::RBrace)?;
                    break;
                }
            }
            let alias = if matches!(self.peek(), Some(Token::As)) {
                self.advance();
                match self.advance() {
                    Some(Token::Ident(a)) => Some(a),
                    _ => return Err(Diagnostic::error("expected alias name")
                        .with_code_str(ErrCode::E004)
                        .with_help(
                            "`as` must be followed by an alias name — e.g. `import path as alias`",
                        )
                        .with_suggestion(
                            "add an alias name after `as`, e.g. `import path as MyAlias`",
                        )
                        .with_span(self.current_span())),
                }
            } else {
                None
            };
            self.expect(Token::Semicolon)?;
            let end = self.last_span().end;
            return Ok(Item::Import {
                path: bump.alloc_slice_clone(&path),
                items: Some(bump.alloc_slice_clone(&items)),
                alias,
                span: Span::new(self.file_id, start, end),
            });
        }
        // `import path::{a, b}` above is the only brace form; a bare
        // `import path` imports the module itself (items = None).
        let items = None;
        let alias =
            if matches!(self.peek(), Some(Token::As)) {
                self.advance();
                match self.advance() {
                    Some(Token::Ident(a)) => Some(a),
                    _ => return Err(Diagnostic::error("expected alias name")
                        .with_code_str(ErrCode::E004)
                        .with_help(
                            "`as` must be followed by an alias name — e.g. `import path as alias`",
                        )
                        .with_suggestion(
                            "add an alias name after `as`, e.g. `import path as MyAlias`",
                        )
                        .with_span(self.current_span())),
                }
            } else {
                None
            };
        self.expect(Token::Semicolon)?;
        let end = self.last_span().end;
        Ok(Item::Import {
            path: bump.alloc_slice_clone(&path),
            items,
            alias,
            span: Span::new(self.file_id, start, end),
        })
    }

    // -------------------------------------------------------------------------
    // Constraint definition
    // -------------------------------------------------------------------------

    pub(super) fn parse_constraint(
        &mut self,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        let name = match self.advance() {
            Some(Token::Ident(name)) => name,
            _ => return Err(Diagnostic::error("expected constraint name")
                .with_code_str(ErrCode::E004)
                .with_help("`constraint` must be followed by a name — e.g. `constraint MyConstraint { ... }`")
                .with_suggestion("add a name after `constraint`, e.g. `constraint MyConstraint { T: Display + Debug }`")
                .with_span(self.current_span())),
        };
        let params = if matches!(self.peek(), Some(Token::Lt)) {
            self.parse_type_params(bump)?
        } else {
            Vec::new()
        };
        self.expect(Token::LBrace)?;
        let mut predicates = Vec::new();
        loop {
            if matches!(self.peek(), Some(Token::RBrace)) {
                self.advance();
                break;
            }
            let pred_start = self.current_span().start;
            let subject = self.parse_type(bump)?;
            if !matches!(self.peek(), Some(Token::Colon)) {
                return Err(Diagnostic::error(
                    "expected `:` after subject type in constraint predicate",
                )
                .with_code_str(ErrCode::E004)
                .with_help("constraint predicates must have the form `Subject: Bound1 + Bound2`")
                .with_suggestion("add a colon after the subject type, e.g. `T: Display + Debug`")
                .with_span(self.current_span()));
            }
            self.advance();
            let mut bs = vec![self.parse_type(bump)?];
            while matches!(self.peek(), Some(Token::Plus)) {
                self.advance();
                bs.push(self.parse_type(bump)?);
            }
            predicates.push(WherePredicate {
                ty: subject,
                bounds: bump.alloc_slice_clone(&bs),
                span: Span::new(self.file_id, pred_start, self.last_span().end),
            });
            if !matches!(self.peek(), Some(Token::Comma)) {
                break;
            }
            self.advance();
        }
        self.expect(Token::RBrace)?;
        let end = self.last_span().end;
        Ok(Item::Constraint {
            name,
            params: bump.alloc_slice_clone(&params),
            predicates: bump.alloc_slice_clone(&predicates),
            span: Span::new(self.file_id, start, end),
            is_pub: false,
        })
    }

    // -------------------------------------------------------------------------
    // Generate block
    // -------------------------------------------------------------------------

    fn parse_generate_item(
        &mut self,
        attributes: Vec<Attribute<'input>>,
        bump: &'input bumpalo::Bump,
    ) -> Result<Item<'input>, Diagnostic<'src>> {
        let start = self.current_span().start;
        self.advance();
        match self.advance() {
            Some(Token::For) => {}
            Some(tok) => {
                return Err(Diagnostic::error(format!(
                    "expected `for` after `generate`, found {:?}",
                    tok
                ))
                .with_code_str(ErrCode::E004)
                .with_help("`generate` must be followed by `for` and a type name or module path")
                .with_span(self.current_span()));
            }
            None => {
                return Err(Diagnostic::error(
                    "expected `for` after `generate`, found end of file",
                )
                .with_code_str(ErrCode::E004)
                .with_span(self.current_span()));
            }
        }
        let for_type = Self::alloc_shared(bump, self.parse_type(bump)?);
        self.expect(Token::LBrace)?;
        let body = self.parse_block(bump)?;
        self.expect(Token::RBrace)?;
        let end = self.last_span().end;
        Ok(Item::Generate {
            attributes: bump.alloc_slice_clone(&attributes),
            for_type,
            body,
            span: Span::new(self.file_id, start, end),
        })
    }
}
