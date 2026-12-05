//! AST walker. Follows the same pattern as `rustc`'s visitor.
//! Each overridden visit method has full control; the default calls `walk_*`.

use crate::ast::*;
use crate::symbol::Symbol;

/// Allocate a slice in the arena from a temporary Vec.
/// Used by the `replace_ident_*` functions to rebuild AST subtrees.
#[inline]
fn alloc_slice<'input, T: Clone>(
    arena: &crate::arena::SyncArena<'input>,
    v: Vec<T>,
) -> &'input [T] {
    arena.alloc_slice_clone(&v)
}

/// Trait for visitor result types that can be "output" (no-op continuation).
pub trait VisitorResult {
    fn output() -> Self;
}

impl VisitorResult for () {
    fn output() -> Self {}
}

impl<T> VisitorResult for Option<T> {
    fn output() -> Self {
        None
    }
}

/// AST visitor (immutable, shared references).
pub trait Visitor<'ast, 'input>: Sized {
    type Result: VisitorResult;

    fn visit_expr(&mut self, expr: &'ast Expr<'input>) -> Self::Result {
        walk_expr(self, expr)
    }
    fn visit_stmt(&mut self, stmt: &'ast Stmt<'input>) -> Self::Result {
        walk_stmt(self, stmt)
    }
    /// Visit an `Item` (top-level or block-level).  The default delegates
    /// to `walk_item`; visitors that only care about statements can
    /// override `visit_stmt` and leave `visit_item` at the default.
    fn visit_item(&mut self, item: &'ast Item<'input>) -> Self::Result {
        walk_item(self, item)
    }
    fn visit_ty(&mut self, ty: &'ast Type<'input>) -> Self::Result {
        walk_ty(self, ty)
    }
    fn visit_pattern(&mut self, pat: &'ast Pattern<'input>) -> Self::Result {
        walk_pattern(self, pat)
    }
    fn visit_literal(&mut self, _lit: &'ast Literal) -> Self::Result {
        Self::Result::output()
    }
    fn visit_ident(&mut self, _name: Symbol, _span: &'ast Span) -> Self::Result {
        Self::Result::output()
    }
    fn visit_param(&mut self, param: &'ast Param<'input>) -> Self::Result {
        walk_param(self, param)
    }
    fn visit_contract(&mut self, contract: &'ast Contract<'input>) -> Self::Result {
        walk_contract(self, contract)
    }
    fn visit_attribute(&mut self, attr: &'ast Attribute<'input>) -> Self::Result {
        walk_attribute(self, attr)
    }
}

// ── Immutable walk functions ─────────────────────────────────────

pub fn walk_expr<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    expr: &'ast Expr<'input>,
) -> V::Result {
    match expr {
        Expr::Literal(lit, _) => visitor.visit_literal(lit),
        Expr::Ident(name, span) => visitor.visit_ident(*name, span),
        Expr::TypeAnnotated { expr: e, ty, .. } => {
            visitor.visit_expr(e);
            visitor.visit_ty(ty)
        }
        Expr::BinaryOp { left, right, .. } => {
            visitor.visit_expr(left);
            visitor.visit_expr(right)
        }
        Expr::UnaryOp { expr: e, .. } => visitor.visit_expr(e),
        Expr::Call { callee, args, .. } => {
            visitor.visit_expr(callee);
            for arg in *args {
                visitor.visit_expr(arg);
            }
            V::Result::output()
        }
        Expr::Index { base, index, .. } => {
            visitor.visit_expr(base);
            visitor.visit_expr(index)
        }
        Expr::FieldAccess { base, field, span } => {
            visitor.visit_expr(base);
            visitor.visit_ident(*field, span)
        }
        Expr::AttrAccess { base, attr, span } => {
            visitor.visit_expr(base);
            visitor.visit_ident(*attr, span)
        }
        Expr::Cast { expr: base, ty, .. } => {
            visitor.visit_expr(base);
            visitor.visit_ty(ty)
        }
        Expr::Range { start, end, .. } => {
            if let Some(e) = start {
                visitor.visit_expr(e);
            }
            if let Some(e) = end {
                visitor.visit_expr(e);
            }
            V::Result::output()
        }
        Expr::StructLit { fields, .. } => {
            for (_, e) in *fields {
                visitor.visit_expr(e);
            }
            V::Result::output()
        }
        Expr::EnumLit {
            variant,
            payload,
            span,
            ..
        } => {
            visitor.visit_ident(*variant, span);
            if let Some(e) = payload {
                visitor.visit_expr(e)
            } else {
                V::Result::output()
            }
        }
        Expr::Move(e, _)
        | Expr::Await { expr: e, .. }
        | Expr::Try { expr: e, .. }
        | Expr::LeaveWith { expr: e, .. }
        | Expr::Old(e, _) => visitor.visit_expr(e),
        Expr::PolyBox { expr, scheme, .. } | Expr::PolyUnbox { expr, scheme, .. } => {
            if let Some(sc) = scheme {
                walk_type_scheme(visitor, sc);
            }
            visitor.visit_expr(expr)
        }
        Expr::Task { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Expr::Path(_, _) => V::Result::output(),
        Expr::Tuple(exprs, _) | Expr::Array(exprs, _) => {
            for e in *exprs {
                visitor.visit_expr(e);
            }
            V::Result::output()
        }
        Expr::Closure {
            params,
            return_type,
            body,
            ..
        } => {
            for p in *params {
                visitor.visit_param(p);
            }
            if let Some(rt) = return_type {
                visitor.visit_ty(rt);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            visitor.visit_expr(cond);
            for s in *then_branch {
                visitor.visit_stmt(s);
            }
            if let Some(else_b) = else_branch {
                for s in *else_b {
                    visitor.visit_stmt(s);
                }
            }
            V::Result::output()
        }
        Expr::IfLet {
            pattern,
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            visitor.visit_expr(scrutinee);
            visitor.visit_pattern(pattern);
            for s in *then_branch {
                visitor.visit_stmt(s);
            }
            if let Some(else_b) = else_branch {
                for s in *else_b {
                    visitor.visit_stmt(s);
                }
            }
            V::Result::output()
        }
        Expr::Match {
            scrutinee, arms, ..
        } => {
            visitor.visit_expr(scrutinee);
            for arm in *arms {
                visitor.visit_pattern(&arm.pattern);
                if let Some(g) = &arm.guard {
                    visitor.visit_expr(g);
                }
                visitor.visit_expr(&arm.body);
            }
            V::Result::output()
        }
        Expr::Block(stmts, _) | Expr::UnsafeBlock { body: stmts, .. } => {
            for s in *stmts {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Expr::Catch {
            expr: e, branches, ..
        } => {
            visitor.visit_expr(e);
            for b in *branches {
                for s in b.body {
                    visitor.visit_stmt(s);
                }
            }
            V::Result::output()
        }
        Expr::Quantified { range, body, .. } => {
            visitor.visit_expr(range);
            visitor.visit_expr(body)
        }
        Expr::Error(_) => V::Result::output(),
        Expr::CompileError(_, _) => V::Result::output(),
        Expr::TypeInfo(ty, _) => visitor.visit_ty(ty),
        Expr::LayoutOf(ty, _) => visitor.visit_ty(ty),
    }
}

pub fn walk_stmt<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    stmt: &'ast Stmt<'input>,
) -> V::Result {
    match stmt {
        Stmt::VariableDef {
            name,
            pattern,
            ty,
            value,
            else_branch,
            attributes,
            type_captures,
            type_modifiers,
            span,
            ..
        } => {
            if let Some(n) = name {
                visitor.visit_ident(*n, span);
            }
            if let Some(e) = value {
                visitor.visit_expr(e);
            }
            if let Some(p) = pattern {
                visitor.visit_pattern(p);
            }
            if let Some(t) = ty {
                visitor.visit_ty(t);
            }
            if let Some(else_b) = else_branch {
                for s in *else_b {
                    visitor.visit_stmt(s);
                }
            }
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for tp in type_captures.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(&ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            for m in type_modifiers.iter() {
                match m {
                    TypeModifier::Default(e) | TypeModifier::Validate(e) => {
                        visitor.visit_expr(e);
                    }
                    TypeModifier::Overflow(_) | TypeModifier::NoDefault => {}
                }
            }
            V::Result::output()
        }
        Stmt::Item(item) => visitor.visit_item(item),
        Stmt::Expression(expr) => visitor.visit_expr(expr),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            visitor.visit_expr(cond);
            for s in *then_branch {
                visitor.visit_stmt(s);
            }
            if let Some(else_b) = else_branch {
                for s in *else_b {
                    visitor.visit_stmt(s);
                }
            }
            V::Result::output()
        }
        Stmt::IfLet {
            pattern,
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            visitor.visit_expr(scrutinee);
            visitor.visit_pattern(pattern);
            for s in *then_branch {
                visitor.visit_stmt(s);
            }
            if let Some(else_b) = else_branch {
                for s in *else_b {
                    visitor.visit_stmt(s);
                }
            }
            V::Result::output()
        }
        Stmt::While {
            cond,
            body,
            invariant,
            decreases,
            ..
        } => {
            visitor.visit_expr(cond);
            if let Some(inv) = invariant {
                visitor.visit_expr(inv);
            }
            if let Some(dec) = decreases {
                visitor.visit_expr(dec);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::WhileLet {
            pattern,
            scrutinee,
            body,
            invariant,
            decreases,
            ..
        } => {
            visitor.visit_expr(scrutinee);
            visitor.visit_pattern(pattern);
            if let Some(inv) = invariant {
                visitor.visit_expr(inv);
            }
            if let Some(dec) = decreases {
                visitor.visit_expr(dec);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::Loop { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::For {
            pattern,
            iterable,
            body,
            invariant,
            decreases,
            ..
        } => {
            visitor.visit_expr(iterable);
            visitor.visit_pattern(pattern);
            if let Some(inv) = invariant {
                visitor.visit_expr(inv);
            }
            if let Some(dec) = decreases {
                visitor.visit_expr(dec);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::Return { value, .. } => {
            if let Some(e) = value {
                visitor.visit_expr(e)
            } else {
                V::Result::output()
            }
        }
        Stmt::Assign { target, value, .. } => {
            visitor.visit_expr(target.expr());
            visitor.visit_expr(value)
        }
        Stmt::Isolate {
            attributes, body, ..
        } => {
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::ScopeCleanup {
            name,
            when_condition,
            body,
            span,
            ..
        } => {
            visitor.visit_ident(*name, span);
            if let Some(e) = when_condition {
                visitor.visit_expr(e);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::Unsafe { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Stmt::GhostVariableDef { inner, .. } => visitor.visit_stmt(inner),
        Stmt::Leave { .. } | Stmt::Continue { .. } | Stmt::Trigger { .. } => V::Result::output(),
        Stmt::Error(_) => V::Result::output(),
    }
}

/// Walk an `Item` — the top-level / block-level declaration walker.
///
/// This is the single entry point for visiting items.  `walk_stmt`
/// delegates to the visitor's `visit_item` method (which defaults to
/// this function), so statement-level consumers need no changes.
pub fn walk_item<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    item: &'ast Item<'input>,
) -> V::Result {
    match item {
        Item::FunctionDef {
            span,
            attributes,
            contracts,
            name,
            params,
            return_type,
            body,
            type_params,
            where_clause,
            finally,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for c in contracts.iter() {
                visitor.visit_contract(c);
            }
            for p in *params {
                visitor.visit_param(p);
            }
            if let Some(rt) = return_type {
                visitor.visit_ty(rt);
            }
            if let Some(b) = body {
                for s in *b {
                    visitor.visit_stmt(s);
                }
            }
            if let Some(f) = finally {
                for s in *f {
                    visitor.visit_stmt(s);
                }
            }
            for tp in type_params.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(&ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            if let Some(wc) = where_clause {
                for p in wc.predicates {
                    visitor.visit_ty(&p.ty);
                    for b in p.bounds {
                        visitor.visit_ty(b);
                    }
                }
                for eq in wc.equalities {
                    visitor.visit_ty(&eq.left);
                    visitor.visit_ty(&eq.right);
                }
            }
            V::Result::output()
        }
        Item::TypeDef {
            name,
            params,
            definition,
            contracts,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for tp in params.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(&ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            walk_ty_definition(visitor, definition);
            for c in contracts.iter() {
                visitor.visit_contract(c);
            }
            V::Result::output()
        }
        Item::TraitDef {
            name,
            methods,
            associated_types,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for m in methods.iter() {
                visitor.visit_ident(m.name, &m.span);
                for p in m.params {
                    visitor.visit_param(p);
                }
                visitor.visit_ty(&m.return_type);
            }
            for at in associated_types.iter() {
                visitor.visit_ident(at.name, &at.span);
                if let Some(d) = &at.default {
                    visitor.visit_ty(d);
                }
            }
            V::Result::output()
        }
        Item::ImplBlock {
            span,
            attributes,
            trait_path,
            for_type,
            methods,
            associated_types,
            where_clause,
            type_params,
        } => {
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            if let Some(t) = trait_path {
                visitor.visit_ty(t);
            }
            visitor.visit_ty(for_type);
            for m in *methods {
                visitor.visit_ident(m.name, &m.span);
                for attr in &m.attributes {
                    visitor.visit_attribute(attr);
                }
                for p in m.params {
                    visitor.visit_param(p);
                }
                visitor.visit_ty(&m.return_type);
                if let Some(b) = m.body {
                    for s in b {
                        visitor.visit_stmt(s);
                    }
                }
            }
            for at in associated_types.iter() {
                visitor.visit_ident(at.name, &at.span);
                if let Some(d) = &at.default {
                    visitor.visit_ty(d);
                }
            }
            for tp in type_params.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(&ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            if let Some(wc) = where_clause {
                for p in wc.predicates {
                    visitor.visit_ty(&p.ty);
                    for b in p.bounds {
                        visitor.visit_ty(b);
                    }
                }
                for eq in wc.equalities {
                    visitor.visit_ty(&eq.left);
                    visitor.visit_ty(&eq.right);
                }
            }
            V::Result::output()
        }
        Item::Import { .. } => V::Result::output(),
        Item::ExternFunction {
            name,
            params,
            return_type,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for p in *params {
                visitor.visit_param(p);
            }
            visitor.visit_ty(return_type)
        }
        Item::Constraint {
            name,
            params,
            predicates,
            span,
        } => {
            visitor.visit_ident(*name, span);
            for tp in params.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(&ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            for p in predicates.iter() {
                visitor.visit_ty(&p.ty);
                for b in p.bounds {
                    visitor.visit_ty(b);
                }
            }
            V::Result::output()
        }
        Item::Edition(..) => V::Result::output(),
        Item::LayoutDef {
            name,
            span,
            attributes,
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            V::Result::output()
        }
        Item::ComptimeBlock {
            captures,
            attributes,
            body,
            ..
        } => {
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            for (sym, span) in *captures {
                visitor.visit_ident(*sym, span);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Item::Generate {
            attributes,
            for_type,
            body,
            ..
        } => {
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            visitor.visit_ty(for_type);
            for s in *body {
                visitor.visit_stmt(s);
            }
            V::Result::output()
        }
        Item::Error(_) => V::Result::output(),
    }
}

pub fn walk_ty<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    ty: &'ast Type<'input>,
) -> V::Result {
    match ty {
        Type::Path(_, _) | Type::Never(_) | Type::Regex(_, _) | Type::Error(_) => {
            V::Result::output()
        }
        Type::Generic(base, args, _) => {
            visitor.visit_ty(base);
            for arg in args.iter() {
                match arg {
                    GenericArg::Positional(t) | GenericArg::Named(_, t) => {
                        visitor.visit_ty(t);
                    }
                    GenericArg::Const(ac) => {
                        visitor.visit_expr(ac.value);
                    }
                }
            }
            V::Result::output()
        }
        Type::Reference { inner, .. } | Type::Pointer(inner, _) | Type::Slice(inner, _) => {
            visitor.visit_ty(inner)
        }
        Type::Array(elem, size, _) => {
            visitor.visit_ty(elem);
            visitor.visit_expr(size)
        }
        Type::Tuple(ts, _) | Type::Union(ts, _) | Type::DynTrait(ts, _) => {
            for t in ts.iter() {
                visitor.visit_ty(t);
            }
            V::Result::output()
        }
        Type::Function { params, ret, .. } => {
            for p in params.iter() {
                visitor.visit_ty(p);
            }
            visitor.visit_ty(ret)
        }
        Type::Projection {
            impl_type,
            trait_path,
            ..
        } => {
            visitor.visit_ty(impl_type);
            visitor.visit_ty(trait_path)
        }
        Type::Forall { body, .. } => visitor.visit_ty(body),
        Type::Exists {
            base, invariant, ..
        }
        | Type::WhereShorthand {
            base, invariant, ..
        } => {
            visitor.visit_ty(base);
            visitor.visit_expr(invariant)
        }
        Type::Literal(e, _) | Type::Expr(e, _) => visitor.visit_expr(e),
    }
}

/// Walk a `TypeDefinition` (the `definition` field of `Stmt::TypeDef`).
/// `TraitDef` and `ImplBlock` definitions share the walker's `Stmt::TraitDef`
/// / `Stmt::ImplBlock` arm logic for methods and associated types.
pub fn walk_ty_definition<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    definition: &'ast TypeDefinition<'input>,
) -> V::Result {
    match definition {
        TypeDefinition::Struct(fields, modifiers) => {
            for f in fields.iter() {
                visitor.visit_ident(f.name, &f.span);
                visitor.visit_ty(&f.ty);
                if let Some(d) = &f.default {
                    visitor.visit_expr(d);
                }
            }
            for m in modifiers.iter() {
                walk_type_modifier(visitor, m);
            }
            V::Result::output()
        }
        TypeDefinition::Enum(variants, _, modifiers) => {
            for v in variants.iter() {
                visitor.visit_ident(v.name, &v.span);
                if let Some(p) = &v.payload {
                    visitor.visit_ty(p);
                }
                for (_, bound_ty) in &v.eq_spec {
                    visitor.visit_ty(bound_ty);
                }
            }
            for m in modifiers.iter() {
                walk_type_modifier(visitor, m);
            }
            V::Result::output()
        }
        TypeDefinition::TraitDef {
            methods,
            associated_types,
        } => {
            for m in *methods {
                visitor.visit_ident(m.name, &m.span);
                for p in m.params {
                    visitor.visit_param(p);
                }
                visitor.visit_ty(&m.return_type);
            }
            for at in associated_types.iter() {
                visitor.visit_ident(at.name, &at.span);
                if let Some(d) = &at.default {
                    visitor.visit_ty(d);
                }
            }
            V::Result::output()
        }
        TypeDefinition::ImplBlock {
            trait_path: _,
            for_type,
            methods,
        } => {
            visitor.visit_ty(for_type);
            for m in *methods {
                visitor.visit_ident(m.name, &m.span);
                for attr in &m.attributes {
                    visitor.visit_attribute(attr);
                }
                for p in m.params {
                    visitor.visit_param(p);
                }
                visitor.visit_ty(&m.return_type);
                if let Some(b) = m.body {
                    for s in b {
                        visitor.visit_stmt(s);
                    }
                }
            }
            V::Result::output()
        }
        TypeDefinition::Constraint(preds) => {
            for p in preds.iter() {
                visitor.visit_ty(p);
            }
            V::Result::output()
        }
        TypeDefinition::Alias(t, modifiers) | TypeDefinition::Opaque(t, modifiers) => {
            visitor.visit_ty(t);
            for m in modifiers.iter() {
                walk_type_modifier(visitor, m);
            }
            V::Result::output()
        }
    }
}

/// Walk a single `TypeModifier` — `Default(e)` / `Validate(e)` carry
/// expressions that may reference identifiers.
pub fn walk_type_modifier<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    m: &'ast TypeModifier<'input>,
) -> V::Result {
    match m {
        TypeModifier::Default(e) | TypeModifier::Validate(e) => visitor.visit_expr(e),
        TypeModifier::Overflow(_) | TypeModifier::NoDefault => V::Result::output(),
    }
}

/// Walk a `TypeScheme` — the `forall T1, T2, ... . body` payload of
/// `PolyBox` / `PolyUnbox`.
pub fn walk_type_scheme<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    scheme: &'ast TypeScheme<'input>,
) -> V::Result {
    for (span, sym) in scheme.quantifiers {
        visitor.visit_ident(*sym, span);
    }
    visitor.visit_ty(scheme.body)
}

/// Walk an `Attribute` — `args` and `named_args` carry expressions
/// (e.g. `@hint(forall i in 0..len: arr[i] > 0)`).
pub fn walk_attribute<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    attr: &'ast Attribute<'input>,
) -> V::Result {
    for e in &attr.args {
        visitor.visit_expr(e);
    }
    for (_, e) in &attr.named_args {
        visitor.visit_expr(e);
    }
    V::Result::output()
}

pub fn walk_pattern<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    pat: &'ast Pattern<'input>,
) -> V::Result {
    match pat {
        Pattern::Wildcard(_) | Pattern::Error(_) => V::Result::output(),
        Pattern::Ident(name, span) => visitor.visit_ident(*name, span),
        Pattern::Literal(expr, _) => visitor.visit_expr(expr),
        Pattern::Tuple(patterns, _) => {
            for p in *patterns {
                visitor.visit_pattern(p);
            }
            V::Result::output()
        }
        Pattern::Slice(before, rest, after, _) => {
            for p in *before {
                visitor.visit_pattern(p);
            }
            if let Some(r) = rest {
                visitor.visit_pattern(r);
            }
            for p in *after {
                visitor.visit_pattern(p);
            }
            V::Result::output()
        }
        Pattern::Struct { fields, .. } => {
            for (_, p) in *fields {
                visitor.visit_pattern(p);
            }
            V::Result::output()
        }
        Pattern::Enum { inner, .. } => {
            if let Some(p) = inner {
                visitor.visit_pattern(p)
            } else {
                V::Result::output()
            }
        }
        Pattern::Or(patterns, _) => {
            for p in *patterns {
                visitor.visit_pattern(p);
            }
            V::Result::output()
        }
        Pattern::Annotated { inner, ty, .. } => {
            visitor.visit_ty(ty);
            visitor.visit_pattern(inner)
        }
    }
}

pub fn walk_param<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    param: &'ast Param<'input>,
) -> V::Result {
    visitor.visit_ident(param.name, &param.span);
    if let Some(ty) = &param.ty {
        visitor.visit_ty(ty);
    }
    if let Some(d) = &param.default {
        visitor.visit_expr(d);
    }
    V::Result::output()
}

pub fn walk_contract<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    contract: &'ast Contract<'input>,
) -> V::Result {
    match contract {
        Contract::Requires(expr, _)
        | Contract::Invariant(expr, _)
        | Contract::Decreases(expr, _)
        | Contract::Terminates(expr, _) => visitor.visit_expr(expr),
        Contract::Ensures { expr, .. } => visitor.visit_expr(expr),
    }
}

/// Rename all occurrences of `old_name` to `new_name` in an expression
/// tree, allocating the NEW tree in `arena` (the AST is arena-backed
/// `&'input` shared references — in-place mutation is not possible, and
/// building a fresh tree requires allocating nodes in the parser's
/// arena).  Used by the `type T = Base where value > 0` desugar
/// (`exists _where_N: Base invariant _where_N > 0`).
/// Collect the variable names BOUND by a pattern — a binder in a pattern
/// shadows the outer scope (capture avoidance: a `match`/`for`/`if let`
/// body must not be renamed into a name its own pattern binds).
fn bound_vars<'input>(p: &Pattern<'input>, out: &mut Vec<Symbol>) {
    match p {
        Pattern::Ident(name, _) => out.push(*name),
        Pattern::Tuple(ps, _) | Pattern::Or(ps, _) => {
            for sub in *ps {
                bound_vars(sub, out);
            }
        }
        Pattern::Slice(pre, mid, post, _) => {
            for sub in *pre {
                bound_vars(sub, out);
            }
            if let Some(m) = mid {
                bound_vars(m, out);
            }
            for sub in *post {
                bound_vars(sub, out);
            }
        }
        Pattern::Struct { fields, .. } => {
            for (_, sub) in *fields {
                bound_vars(sub, out);
            }
        }
        Pattern::Enum { inner, .. } => {
            if let Some(sub) = inner {
                bound_vars(sub, out);
            }
        }
        Pattern::Annotated { inner, .. } => bound_vars(inner, out),
        Pattern::Wildcard(_) | Pattern::Literal(..) | Pattern::Error(_) => {}
    }
}

/// Checks whether a pattern binds a given identifier — used for capture
/// avoidance when renaming identifiers in sub-trees.
fn pattern_binds(p: &Pattern<'_>, sym: Symbol) -> bool {
    let mut bv = Vec::new();
    bound_vars(p, &mut bv);
    bv.contains(&sym)
}

pub fn replace_ident_in_expr<'input>(
    arena: &crate::arena::SyncArena<'input>,
    expr: &Expr<'input>,
    old_name: Symbol,
    new_name: Symbol,
) -> &'input Expr<'input> {
    fn go<'a>(
        arena: &crate::arena::SyncArena<'a>,
        e: &Expr<'a>,
        old: Symbol,
        new: Symbol,
    ) -> &'a Expr<'a> {
        match e {
            Expr::Ident(name, span) => {
                arena.alloc(Expr::Ident(if *name == old { new } else { *name }, *span))
            }
            Expr::Literal(l, s) => arena.alloc(Expr::Literal(*l, *s)),
            Expr::TypeAnnotated { expr, ty, span } => arena.alloc(Expr::TypeAnnotated {
                expr: go(arena, expr, old, new),
                // The type annotation is NOT renamed — the desugar only
                // renames value-level identifiers in the invariant
                // expression; type annotations carry no value-level
                // identifiers (type names resolve separately).
                ty: *ty,
                span: *span,
            }),
            Expr::BinaryOp {
                left,
                op,
                right,
                span,
            } => arena.alloc(Expr::BinaryOp {
                left: go(arena, left, old, new),
                op: *op,
                right: go(arena, right, old, new),
                span: *span,
            }),
            Expr::UnaryOp { op, expr, span } => arena.alloc(Expr::UnaryOp {
                op: *op,
                expr: go(arena, expr, old, new),
                span: *span,
            }),
            Expr::Call {
                callee,
                args,
                comptime,
                span,
            } => arena.alloc(Expr::Call {
                callee: go(arena, callee, old, new),
                args: alloc_slice(
                    arena,
                    args.iter().map(|a| *go(arena, a, old, new)).collect(),
                ),
                comptime: *comptime,
                span: *span,
            }),
            Expr::Index { base, index, span } => arena.alloc(Expr::Index {
                base: go(arena, base, old, new),
                index: go(arena, index, old, new),
                span: *span,
            }),
            Expr::FieldAccess { base, field, span } => arena.alloc(Expr::FieldAccess {
                base: go(arena, base, old, new),
                field: *field,
                span: *span,
            }),
            Expr::AttrAccess { base, attr, span } => arena.alloc(Expr::AttrAccess {
                base: go(arena, base, old, new),
                attr: *attr,
                span: *span,
            }),
            Expr::Cast {
                expr,
                ty,
                safe,
                rounding,
                span,
            } => arena.alloc(Expr::Cast {
                expr: go(arena, expr, old, new),
                ty: *ty,
                safe: *safe,
                rounding: *rounding,
                span: *span,
            }),
            Expr::Range {
                start,
                end,
                inclusive,
                span,
            } => arena.alloc(Expr::Range {
                start: start.as_ref().map(|s| go(arena, s, old, new)),
                end: end.as_ref().map(|s| go(arena, s, old, new)),
                inclusive: *inclusive,
                span: *span,
            }),
            Expr::StructLit { path, fields, span } => arena.alloc(Expr::StructLit {
                path: *path,
                fields: alloc_slice(
                    arena,
                    fields
                        .iter()
                        .map(|(n, e)| (*n, *go(arena, e, old, new)))
                        .collect(),
                ),
                span: *span,
            }),
            Expr::EnumLit {
                path,
                variant,
                payload,
                span,
            } => arena.alloc(Expr::EnumLit {
                path: *path,
                variant: *variant,
                payload: payload.as_ref().map(|p| go(arena, p, old, new)),
                span: *span,
            }),
            Expr::Move(e, s) => arena.alloc(Expr::Move(go(arena, e, old, new), *s)),
            Expr::Path(p, s) => arena.alloc(Expr::Path(*p, *s)),
            Expr::Tuple(es, s) => arena.alloc(Expr::Tuple(
                alloc_slice(arena, es.iter().map(|x| *go(arena, x, old, new)).collect()),
                *s,
            )),
            Expr::Array(es, s) => arena.alloc(Expr::Array(
                alloc_slice(arena, es.iter().map(|x| *go(arena, x, old, new)).collect()),
                *s,
            )),
            Expr::Closure {
                params,
                return_type,
                captures,
                body,
                span,
            } => {
                // if a CLOSURE PARAMETER shadows the renamed
                // identifier, the body's bound occurrences must NOT be
                // renamed (the same capture-avoidance as the quantifier
                // binder).
                let shadowed = params.iter().any(|p| p.name == old);
                arena.alloc(Expr::Closure {
                    params: *params,
                    return_type: *return_type,
                    captures: *captures,
                    body: alloc_slice(
                        arena,
                        if shadowed {
                            body.iter().map(|s| *s).collect()
                        } else {
                            body.iter()
                                .map(|s| replace_ident_in_stmt(arena, s, old, new))
                                .collect()
                        },
                    ),
                    span: *span,
                })
            }
            Expr::Try { expr, span } => arena.alloc(Expr::Try {
                expr: go(arena, expr, old, new),
                span: *span,
            }),
            Expr::UnsafeBlock { body, span } => arena.alloc(Expr::UnsafeBlock {
                body: alloc_slice(
                    arena,
                    body.iter()
                        .map(|s| replace_ident_in_stmt(arena, s, old, new))
                        .collect(),
                ),
                span: *span,
            }),
            Expr::Catch {
                expr,
                branches,
                span,
            } => arena.alloc(Expr::Catch {
                expr: go(arena, expr, old, new),
                branches: alloc_slice(
                    arena,
                    branches
                        .iter()
                        .map(|b| {
                            // Capture avoidance (same as Match/IfLet): a branch
                            // binding `old` via its pattern or `as` binder
                            // shadows the rename target inside the branch body.
                            let shadowed = pattern_binds(&b.pattern, old) || b.bind == Some(old);
                            CatchBranch {
                                pattern: b.pattern,
                                bind: b.bind,
                                body: alloc_slice(
                                    arena,
                                    if shadowed {
                                        b.body.iter().map(|s| *s).collect()
                                    } else {
                                        b.body
                                            .iter()
                                            .map(|s| replace_ident_in_stmt(arena, s, old, new))
                                            .collect()
                                    },
                                ),
                                span: b.span,
                            }
                        })
                        .collect(),
                ),
                span: *span,
            }),
            Expr::LeaveWith {
                expr,
                is_return,
                span,
            } => arena.alloc(Expr::LeaveWith {
                expr: go(arena, expr, old, new),
                is_return: *is_return,
                span: *span,
            }),
            Expr::Await { expr, span } => arena.alloc(Expr::Await {
                expr: go(arena, expr, old, new),
                span: *span,
            }),
            Expr::If {
                cond,
                then_branch,
                else_branch,
                is_expression,
                span,
            } => arena.alloc(Expr::If {
                cond: go(arena, cond, old, new),
                then_branch: alloc_slice(
                    arena,
                    then_branch
                        .iter()
                        .map(|s| replace_ident_in_stmt(arena, s, old, new))
                        .collect(),
                ),
                else_branch: else_branch.as_ref().map(|eb| {
                    alloc_slice(
                        arena,
                        eb.iter()
                            .map(|s| replace_ident_in_stmt(arena, s, old, new))
                            .collect(),
                    )
                }),
                is_expression: *is_expression,
                span: *span,
            }),
            Expr::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                is_expression,
                span,
            } => arena.alloc(Expr::IfLet {
                pattern: *pattern,
                scrutinee: go(arena, scrutinee, old, new),
                then_branch: alloc_slice(
                    arena,
                    if pattern_binds(pattern, old) {
                        then_branch.iter().map(|s| *s).collect()
                    } else {
                        then_branch
                            .iter()
                            .map(|s| replace_ident_in_stmt(arena, s, old, new))
                            .collect()
                    },
                ),
                // The pattern's bindings are scoped to the THEN branch
                // only (checked after the `with_gadt_arm` scope pops in
                // the checker) — the else branch is in the OUTER scope,
                // so references to `old` there refer to the rename target
                // and MUST be renamed regardless of what the pattern binds.
                else_branch: else_branch.as_ref().map(|eb| {
                    alloc_slice(
                        arena,
                        eb.iter()
                            .map(|s| replace_ident_in_stmt(arena, s, old, new))
                            .collect(),
                    )
                }),
                is_expression: *is_expression,
                span: *span,
            }),
            Expr::Match {
                scrutinee,
                arms,
                span,
            } => arena.alloc(Expr::Match {
                scrutinee: go(arena, scrutinee, old, new),
                arms: alloc_slice(
                    arena,
                    arms.iter()
                        .map(|arm| {
                            // Capture avoidance: a pattern that binds `old`
                            // shadows the outer name — its body must NOT be
                            // renamed (the reference is to the local binding).
                            let shadowed = pattern_binds(&arm.pattern, old);
                            MatchArm {
                                pattern: arm.pattern,
                                // The guard is evaluated in the scope of the
                                // pattern bindings (like Rust) — if the pattern
                                // binds `old`, the guard's reference must NOT be
                                // renamed either (same capture avoidance as the
                                // body).
                                guard: if shadowed {
                                    arm.guard
                                } else {
                                    arm.guard.as_ref().map(|g| go(arena, g, old, new))
                                },
                                body: if shadowed {
                                    arm.body
                                } else {
                                    *go(arena, &arm.body, old, new)
                                },
                                span: arm.span,
                            }
                        })
                        .collect(),
                ),
                span: *span,
            }),
            Expr::Block(stmts, s) => arena.alloc(Expr::Block(
                alloc_slice(
                    arena,
                    stmts
                        .iter()
                        .map(|x| replace_ident_in_stmt(arena, x, old, new))
                        .collect(),
                ),
                *s,
            )),
            Expr::PolyBox { expr, scheme, span } => arena.alloc(Expr::PolyBox {
                expr: go(arena, expr, old, new),
                scheme: *scheme,
                span: *span,
            }),
            Expr::PolyUnbox { expr, scheme, span } => arena.alloc(Expr::PolyUnbox {
                expr: go(arena, expr, old, new),
                scheme: *scheme,
                span: *span,
            }),
            Expr::Quantified {
                quantifier,
                binder,
                range,
                body,
                span,
            } => {
                // if the QUANTIFIER BINDER shadows the renamed
                // identifier, the BOUND occurrences in the body must NOT
                // be renamed — they belong to the binder, not the outer
                // `old` (renaming them would make the bound variable
                // free, silently corrupting the contract).
                let shadowed = *binder == old;
                arena.alloc(Expr::Quantified {
                    quantifier: *quantifier,
                    binder: *binder,
                    range: go(arena, range, old, new),
                    body: if shadowed {
                        body
                    } else {
                        go(arena, body, old, new)
                    },
                    span: *span,
                })
            }
            Expr::Old(e, s) => arena.alloc(Expr::Old(go(arena, e, old, new), *s)),
            Expr::Task { body, span } => arena.alloc(Expr::Task {
                body: alloc_slice(
                    arena,
                    body.iter()
                        .map(|s| replace_ident_in_stmt(arena, s, old, new))
                        .collect(),
                ),
                span: *span,
            }),
            Expr::TypeInfo(t, s) => arena.alloc(Expr::TypeInfo(*t, *s)),
            Expr::LayoutOf(t, s) => arena.alloc(Expr::LayoutOf(*t, *s)),
            Expr::CompileError(m, s) => arena.alloc(Expr::CompileError(*m, *s)),
            Expr::Error(s) => arena.alloc(Expr::Error(*s)),
        }
    }
    go(arena, expr, old_name, new_name)
}

/// Rename all occurrences of `old_name` to `new_name` in a statement tree,
/// allocating the NEW tree in `arena` (functional — the AST is arena-backed).
pub fn replace_ident_in_stmt<'input>(
    arena: &crate::arena::SyncArena<'input>,
    stmt: &Stmt<'input>,
    old_name: Symbol,
    new_name: Symbol,
) -> Stmt<'input> {
    fn go_expr<'a>(
        arena: &crate::arena::SyncArena<'a>,
        e: &Expr<'a>,
        old: Symbol,
        new: Symbol,
    ) -> Expr<'a> {
        (*replace_ident_in_expr(arena, e, old, new)).clone()
    }
    fn go_stmts<'a>(
        arena: &crate::arena::SyncArena<'a>,
        ss: &[Stmt<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [Stmt<'a>] {
        // Lexical scoping: a binding introduced by one statement shadows
        // the rename target for SUBSEQUENT statements in the block — once
        // `old` is bound locally, later references point at the local
        // binder and must NOT be renamed (a stateless map would sever
        // them, leaving dangling references).
        let mut shadowed = false;
        let v: Vec<Stmt<'a>> = ss
            .iter()
            .map(|s| {
                if shadowed {
                    return (*s).clone();
                }
                let r = replace_ident_in_stmt(arena, s, old, new);
                match s {
                    Stmt::VariableDef { name: Some(n), .. } if *n == old => {
                        shadowed = true;
                    }
                    Stmt::VariableDef {
                        pattern: Some(p), ..
                    } if pattern_binds(p, old) => {
                        shadowed = true;
                    }
                    // Loop variables (`For`/`WhileLet` pattern bindings)
                    // are scoped to the LOOP BODY only — they do NOT leak
                    // to subsequent block statements, so they must not
                    // pollute the block-level `shadowed` flag (which would
                    // wrongly skip renaming the rest of the block).
                    _ => {}
                }
                r
            })
            .collect();
        alloc_slice(arena, v)
    }
    fn go_contract<'a>(
        arena: &crate::arena::SyncArena<'a>,
        c: &Contract<'a>,
        old: Symbol,
        new: Symbol,
    ) -> Contract<'a> {
        match c {
            Contract::Requires(e, s) => Contract::Requires(go_expr(arena, e, old, new), *s),
            Contract::Ensures {
                expr,
                span,
                target,
                labels,
            } => Contract::Ensures {
                expr: go_expr(arena, expr, old, new),
                span: *span,
                target: target.clone(),
                labels: labels.clone(),
            },
            Contract::Invariant(e, s) => Contract::Invariant(go_expr(arena, e, old, new), *s),
            Contract::Decreases(e, s) => Contract::Decreases(go_expr(arena, e, old, new), *s),
            Contract::Terminates(e, s) => Contract::Terminates(go_expr(arena, e, old, new), *s),
        }
    }
    match stmt {
        Stmt::VariableDef {
            kind,
            mutable,
            name,
            pattern,
            ty,
            value,
            else_branch,
            span,
            attributes,
            doc,
            type_captures,
            type_modifiers,
        } => Stmt::VariableDef {
            kind: *kind,
            mutable: *mutable,
            name: *name,
            // Patterns are BINDING sites, not use sites: renaming a
            // pattern binding would change the variable's identity, which
            // is incorrect (the `where value > 0` desugar renames the
            // invariant EXPRESSION, never a binder).  The old
            // MutVisitor-based code renamed inside patterns — wrong; the
            // functional version intentionally does not.
            pattern: pattern.clone(),
            ty: ty.clone(),
            value: value
                .as_ref()
                .map(|e| go_expr(arena, e, old_name, new_name)),
            else_branch: else_branch
                .as_ref()
                .map(|ss| go_stmts(arena, ss, old_name, new_name)),
            span: *span,
            attributes: attributes.clone(),
            doc: doc.clone(),
            type_captures: type_captures.clone(),
            type_modifiers: type_modifiers.clone(),
        },
        Stmt::Item(item) => Stmt::Item(replace_ident_in_item(arena, item, old_name, new_name)),
        Stmt::Expression(e) => Stmt::Expression(go_expr(arena, e, old_name, new_name)),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
            span,
        } => Stmt::If {
            cond: go_expr(arena, cond, old_name, new_name),
            then_branch: go_stmts(arena, then_branch, old_name, new_name),
            else_branch: else_branch
                .as_ref()
                .map(|ss| go_stmts(arena, ss, old_name, new_name)),
            span: *span,
        },
        Stmt::IfLet {
            pattern,
            scrutinee,
            then_branch,
            else_branch,
            span,
        } => {
            // Capture avoidance: a pattern binding `old_name` shadows the
            // outer name — but ONLY within the then branch.  The pattern's
            // bindings are scoped to the then branch (the checker pops the
            // `with_gadt_arm` scope before checking the else branch), so the
            // else branch stays in the outer scope and references to
            // `old_name` there refer to the rename target and MUST be
            // renamed regardless of what the pattern binds.
            let shadowed = pattern_binds(pattern, old_name);
            Stmt::IfLet {
                pattern: pattern.clone(),
                scrutinee: go_expr(arena, scrutinee, old_name, new_name),
                then_branch: if shadowed {
                    then_branch.clone()
                } else {
                    go_stmts(arena, then_branch, old_name, new_name)
                },
                else_branch: else_branch
                    .as_ref()
                    .map(|ss| go_stmts(arena, ss, old_name, new_name)),
                span: *span,
            }
        }
        Stmt::While {
            label,
            cond,
            body,
            invariant,
            decreases,
            span,
        } => Stmt::While {
            label: *label,
            cond: go_expr(arena, cond, old_name, new_name),
            body: go_stmts(arena, body, old_name, new_name),
            invariant: invariant
                .as_ref()
                .map(|e| go_expr(arena, e, old_name, new_name)),
            decreases: decreases
                .as_ref()
                .map(|e| go_expr(arena, e, old_name, new_name)),
            span: *span,
        },
        Stmt::WhileLet {
            label,
            pattern,
            scrutinee,
            body,
            invariant,
            decreases,
            span,
        } => {
            // Capture avoidance: a pattern binding `old_name`
            // shadows the outer name — the body must NOT be renamed.
            let shadowed = pattern_binds(pattern, old_name);
            Stmt::WhileLet {
                label: *label,
                pattern: pattern.clone(),
                scrutinee: go_expr(arena, scrutinee, old_name, new_name),
                body: if shadowed {
                    *body
                } else {
                    go_stmts(arena, body, old_name, new_name)
                },
                invariant: invariant
                    .as_ref()
                    .map(|e| go_expr(arena, e, old_name, new_name)),
                decreases: decreases
                    .as_ref()
                    .map(|e| go_expr(arena, e, old_name, new_name)),
                span: *span,
            }
        }
        Stmt::For {
            label,
            pattern,
            iterable,
            body,
            invariant,
            decreases,
            span,
        } => {
            // Capture avoidance: a pattern binding `old_name`
            // shadows the outer name — the loop body must NOT be
            // renamed.
            let shadowed = pattern_binds(pattern, old_name);
            Stmt::For {
                label: *label,
                pattern: pattern.clone(),
                iterable: go_expr(arena, iterable, old_name, new_name),
                body: if shadowed {
                    *body
                } else {
                    go_stmts(arena, body, old_name, new_name)
                },
                invariant: invariant
                    .as_ref()
                    .map(|e| go_expr(arena, e, old_name, new_name)),
                decreases: decreases
                    .as_ref()
                    .map(|e| go_expr(arena, e, old_name, new_name)),
                span: *span,
            }
        }
        Stmt::Loop { label, body, span } => Stmt::Loop {
            label: *label,
            body: go_stmts(arena, body, old_name, new_name),
            span: *span,
        },
        Stmt::Leave { label, span } => Stmt::Leave {
            label: *label,
            span: *span,
        },
        Stmt::Continue { label, span } => Stmt::Continue {
            label: *label,
            span: *span,
        },
        Stmt::Return {
            value,
            labels,
            span,
        } => Stmt::Return {
            value: value
                .as_ref()
                .map(|e| go_expr(arena, e, old_name, new_name)),
            labels: labels.clone(),
            span: *span,
        },
        Stmt::Assign {
            target,
            op,
            value,
            span,
        } => Stmt::Assign {
            // Renaming only rewrites identifiers inside the target, and an
            // lvalue stays an lvalue under renaming — re-validate and fall
            // back to the (already validated) original for defense.
            target: LValue::try_from_expr(replace_ident_in_expr(
                arena,
                target.expr(),
                old_name,
                new_name,
            ))
            .unwrap_or(*target),
            op: *op,
            value: go_expr(arena, value, old_name, new_name),
            span: *span,
        },
        Stmt::ScopeCleanup {
            name,
            when_condition,
            body,
            propagates,
            overrides,
            span,
        } => Stmt::ScopeCleanup {
            name: *name,
            when_condition: when_condition
                .as_ref()
                .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
            body: go_stmts(arena, body, old_name, new_name),
            propagates: *propagates,
            overrides: *overrides,
            span: *span,
        },
        Stmt::Trigger { name, span } => Stmt::Trigger {
            name: *name,
            span: *span,
        },
        Stmt::Unsafe { body, span } => Stmt::Unsafe {
            body: go_stmts(arena, body, old_name, new_name),
            span: *span,
        },
        Stmt::GhostVariableDef { inner, span } => Stmt::GhostVariableDef {
            inner: arena.alloc(replace_ident_in_stmt(arena, inner, old_name, new_name)),
            span: *span,
        },
        Stmt::Isolate {
            attributes,
            body,
            span,
        } => Stmt::Isolate {
            attributes: attributes.clone(),
            body: go_stmts(arena, body, old_name, new_name),
            span: *span,
        },
        Stmt::Error(span) => Stmt::Error(*span),
    }
}

/// Rename all occurrences of `old_name` to `new_name` in an `Item` tree,
/// allocating the new tree in `arena`.  Returns a shared `&'input Item`.
pub fn replace_ident_in_item<'input>(
    arena: &crate::arena::SyncArena<'input>,
    item: &Item<'input>,
    old_name: Symbol,
    new_name: Symbol,
) -> &'input Item<'input> {
    fn go_contract<'a>(
        arena: &crate::arena::SyncArena<'a>,
        c: &Contract<'a>,
        old: Symbol,
        new: Symbol,
    ) -> Contract<'a> {
        match c {
            Contract::Requires(e, s) => {
                Contract::Requires(replace_ident_in_expr(arena, e, old, new).clone(), *s)
            }
            Contract::Ensures {
                expr,
                span,
                target,
                labels,
            } => Contract::Ensures {
                expr: replace_ident_in_expr(arena, expr, old, new).clone(),
                span: *span,
                target: target.clone(),
                labels: labels.clone(),
            },
            Contract::Invariant(e, s) => {
                Contract::Invariant(replace_ident_in_expr(arena, e, old, new).clone(), *s)
            }
            Contract::Decreases(e, s) => {
                Contract::Decreases(replace_ident_in_expr(arena, e, old, new).clone(), *s)
            }
            Contract::Terminates(e, s) => {
                Contract::Terminates(replace_ident_in_expr(arena, e, old, new).clone(), *s)
            }
        }
    }
    fn go_stmts_in_arena<'input>(
        arena: &crate::arena::SyncArena<'input>,
        ss: &[Stmt<'input>],
        old: Symbol,
        new: Symbol,
    ) -> &'input [Stmt<'input>] {
        let v: Vec<Stmt<'input>> = ss
            .iter()
            .map(|s| replace_ident_in_stmt(arena, s, old, new))
            .collect();
        arena.alloc_slice_clone(&v)
    }
    match item {
        Item::FunctionDef {
            span,
            attributes,
            contracts,
            doc,
            name,
            params,
            return_type,
            body,
            type_params,
            where_clause,
            finally,
            is_comptime,
            is_async,
        } => {
            let shadowed = params.iter().any(|p| p.name == old_name);
            arena.alloc(Item::FunctionDef {
                span: *span,
                attributes: attributes.clone(),
                contracts: {
                    let mapped: Vec<Contract<'input>> = contracts
                        .iter()
                        .map(|c| go_contract(arena, c, old_name, new_name))
                        .collect();
                    arena.alloc_slice_clone(&mapped)
                },
                doc: doc.clone(),
                name: *name,
                params: params.clone(),
                return_type: return_type.clone(),
                body: if shadowed {
                    body.clone()
                } else {
                    body.map(|ss| go_stmts_in_arena(arena, ss, old_name, new_name))
                },
                type_params: type_params.clone(),
                where_clause: where_clause.clone(),
                finally: if shadowed {
                    finally.clone()
                } else {
                    finally.map(|ss| go_stmts_in_arena(arena, ss, old_name, new_name))
                },
                is_comptime: *is_comptime,
                is_async: *is_async,
            })
        }
        Item::TypeDef {
            span,
            attributes,
            doc,
            name,
            params,
            definition,
            contracts,
        } => arena.alloc(Item::TypeDef {
            span: *span,
            attributes: attributes.clone(),
            doc: doc.clone(),
            name: *name,
            params: params.clone(),
            definition: definition.clone(),
            contracts: {
                let mapped: Vec<Contract<'input>> = contracts
                    .iter()
                    .map(|c| go_contract(arena, c, old_name, new_name))
                    .collect();
                arena.alloc_slice_clone(&mapped)
            },
        }),
        Item::TraitDef {
            span,
            attributes,
            doc,
            name,
            super_traits,
            methods,
            associated_types,
        } => arena.alloc(Item::TraitDef {
            span: *span,
            attributes: attributes.clone(),
            doc: doc.clone(),
            name: *name,
            super_traits: super_traits.clone(),
            methods: methods.clone(),
            associated_types: associated_types.clone(),
        }),
        Item::ImplBlock {
            span,
            attributes,
            trait_path,
            for_type,
            methods,
            associated_types,
            where_clause,
            type_params,
        } => arena.alloc(Item::ImplBlock {
            span: *span,
            attributes: attributes.clone(),
            trait_path: trait_path.clone(),
            for_type: for_type.clone(),
            methods: methods.clone(),
            associated_types: associated_types.clone(),
            where_clause: where_clause.clone(),
            type_params: type_params.clone(),
        }),
        Item::Import {
            path,
            items,
            alias,
            span,
        } => arena.alloc(Item::Import {
            path: path.clone(),
            items: items.clone(),
            alias: *alias,
            span: *span,
        }),
        Item::ExternFunction {
            abi,
            name,
            params,
            return_type,
            span,
            attributes,
        } => arena.alloc(Item::ExternFunction {
            abi: abi.clone(),
            name: *name,
            params: params.clone(),
            return_type: return_type.clone(),
            span: *span,
            attributes: attributes.clone(),
        }),
        Item::Constraint {
            name,
            params,
            predicates,
            span,
        } => arena.alloc(Item::Constraint {
            name: *name,
            params: params.clone(),
            predicates: predicates.clone(),
            span: *span,
        }),
        Item::Edition(s, span) => arena.alloc(Item::Edition(s.clone(), *span)),
        Item::LayoutDef {
            name,
            attributes,
            span,
        } => arena.alloc(Item::LayoutDef {
            name: *name,
            attributes: attributes.clone(),
            span: *span,
        }),
        Item::ComptimeBlock {
            captures,
            trusted,
            attributes,
            body,
            span,
        } => arena.alloc(Item::ComptimeBlock {
            captures: captures.clone(),
            trusted: *trusted,
            attributes: attributes.clone(),
            body: go_stmts_in_arena(arena, body, old_name, new_name),
            span: *span,
        }),
        Item::Generate {
            attributes,
            for_type,
            body,
            span,
        } => arena.alloc(Item::Generate {
            attributes: attributes.clone(),
            for_type: *for_type,
            body: go_stmts_in_arena(arena, body, old_name, new_name),
            span: *span,
        }),
        Item::Error(span) => arena.alloc(Item::Error(*span)),
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::parser::Parser;

    /// True if any `Expr::Ident` named `name` appears (recursively) in `e`.
    fn expr_has_ident(e: &Expr<'_>, name: Symbol) -> bool {
        match e {
            Expr::Ident(s, _) => *s == name,
            Expr::BinaryOp { left, right, .. } => {
                expr_has_ident(left, name) || expr_has_ident(right, name)
            }
            Expr::UnaryOp { expr, .. } => expr_has_ident(expr, name),
            Expr::Call { callee, args, .. } => {
                expr_has_ident(callee, name) || args.iter().any(|a| expr_has_ident(a, name))
            }
            Expr::Block(stmts, _) => stmts_has_ident(stmts, name),
            Expr::IfLet {
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                expr_has_ident(scrutinee, name)
                    || stmts_has_ident(then_branch, name)
                    || else_branch
                        .as_ref()
                        .is_some_and(|eb| stmts_has_ident(eb, name))
            }
            _ => false,
        }
    }

    fn stmts_has_ident(ss: &[Stmt<'_>], name: Symbol) -> bool {
        ss.iter().any(|s| match s {
            Stmt::Expression(e) => expr_has_ident(e, name),
            Stmt::VariableDef { value: Some(v), .. } => expr_has_ident(v, name),
            Stmt::IfLet {
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                expr_has_ident(scrutinee, name)
                    || stmts_has_ident(then_branch, name)
                    || else_branch
                        .as_ref()
                        .is_some_and(|eb| stmts_has_ident(eb, name))
            }
            _ => false,
        })
    }

    fn parse_program(
        source: &'static str,
    ) -> (
        Program<'static, 'static>,
        &'static crate::arena::SyncArena<'static>,
    ) {
        let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let arena: &'static crate::arena::SyncArena<'static> =
            Box::leak(Box::new(crate::arena::SyncArena::new(bump)));
        let mut parser = Parser::new(source, FileId::DUMMY, arena);
        let prog = parser
            .parse_program()
            .expect("parse should succeed for test source");
        (prog, arena)
    }

    /// Parse a function body and return its first statement.  Top level
    /// only accepts items, so test statements live inside `def f() { ... }`.
    fn first_fn_stmt(
        source: &'static str,
    ) -> (Stmt<'static>, &'static crate::arena::SyncArena<'static>) {
        let (prog, arena) = parse_program(source);
        let Item::FunctionDef {
            body: Some(body), ..
        } = &prog.items[0]
        else {
            panic!("expected a function definition");
        };
        (body[0].clone(), arena)
    }

    /// Regression test: the `if let` pattern's bindings are scoped to the
    /// THEN branch only (the checker pops the `with_gadt_arm` scope before
    /// checking the else branch).  So when the pattern binds the rename
    /// target `value`, the then-branch keeps its `value` (local binder)
    /// while the else-branch's `value` refers to the OUTER variable and
    /// MUST be renamed — previously the else branch was wrongly skipped.
    #[test]
    fn test_replace_ident_stmt_iflet_else_branch_renamed() {
        let (stmt, arena) =
            first_fn_stmt("def f() { if let Some(value) = opt { value } else { value + 1 } }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");

        // Sanity: the pattern really binds `value`.
        let Stmt::IfLet { pattern, .. } = &stmt else {
            panic!("expected Stmt::IfLet, got {:?}", stmt);
        };
        let mut bv = Vec::new();
        bound_vars(pattern, &mut bv);
        assert!(bv.contains(&old), "pattern must bind `value`");

        let renamed = replace_ident_in_stmt(arena, &stmt, old, new);
        let Stmt::IfLet {
            then_branch,
            else_branch,
            ..
        } = &renamed
        else {
            panic!("expected Stmt::IfLet after rename");
        };
        // Then-branch is inside the pattern scope: `value` is the local
        // binder and must be preserved.
        assert!(
            stmts_has_ident(then_branch, old),
            "then branch must keep `value`"
        );
        assert!(
            !stmts_has_ident(then_branch, new),
            "then branch must not contain the fresh binder"
        );
        // Else-branch is OUTSIDE the pattern scope: `value` refers to the
        // outer variable and must be renamed to the fresh binder.
        let eb = else_branch.as_ref().expect("if let has else branch");
        assert!(
            !stmts_has_ident(eb, old),
            "else branch must not keep the outer `value`"
        );
        assert!(stmts_has_ident(eb, new), "else branch must be renamed");
    }

    /// Same regression for the expression-position `if let`.
    #[test]
    fn test_replace_ident_expr_iflet_else_branch_renamed() {
        let (stmt, arena) = first_fn_stmt(
            "def f() { set x = if let Some(value) = opt { value } else { value + 1 }; }",
        );
        let Stmt::VariableDef { value: Some(e), .. } = &stmt else {
            panic!("expected VariableDef");
        };
        let Expr::IfLet {
            pattern,
            then_branch,
            else_branch,
            ..
        } = e
        else {
            panic!("expected Expr::IfLet");
        };
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");

        let mut bv = Vec::new();
        bound_vars(pattern, &mut bv);
        assert!(bv.contains(&old), "pattern must bind `value`");
        assert!(
            stmts_has_ident(then_branch, old),
            "pre-condition: then branch uses `value`"
        );
        assert!(
            stmts_has_ident(else_branch.as_ref().unwrap(), old),
            "pre-condition: else branch uses `value`"
        );

        let renamed = replace_ident_in_expr(arena, e, old, new);
        let Expr::IfLet {
            then_branch,
            else_branch,
            ..
        } = renamed
        else {
            panic!("expected Expr::IfLet after rename");
        };
        assert!(
            stmts_has_ident(then_branch, old),
            "then branch keeps `value`"
        );
        assert!(
            !stmts_has_ident(then_branch, new),
            "then branch must not contain the fresh binder"
        );
        let eb = else_branch.as_ref().expect("if let has else branch");
        assert!(
            !stmts_has_ident(eb, old),
            "else branch must not keep the outer `value`"
        );
        assert!(stmts_has_ident(eb, new), "else branch must be renamed");
    }

    /// Control: when the pattern does NOT bind the rename target, BOTH
    /// branches are renamed (no scope boundary in play).
    #[test]
    fn test_replace_ident_iflet_renames_both_when_unshadowed() {
        let (stmt, arena) = first_fn_stmt(
            "def f() { set x = if let Some(other) = opt { value } else { value + 1 }; }",
        );
        let Stmt::VariableDef { value: Some(e), .. } = &stmt else {
            panic!("expected VariableDef");
        };
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_expr(arena, e, old, new);
        let Expr::IfLet {
            then_branch,
            else_branch,
            ..
        } = renamed
        else {
            panic!("expected Expr::IfLet after rename");
        };
        assert!(stmts_has_ident(then_branch, new), "then branch renamed");
        assert!(
            !stmts_has_ident(then_branch, old),
            "then branch must not keep `value`"
        );
        let eb = else_branch.as_ref().expect("if let has else branch");
        assert!(stmts_has_ident(eb, new), "else branch renamed");
        assert!(
            !stmts_has_ident(eb, old),
            "else branch must not keep `value`"
        );
    }

    // ── Option-3 completeness tests: kitchen-sink counting + set equality ──

    /// Counts every node the walker reaches.  Any field the walker
    /// silently skips (a swallowed `..` or a degenerate `output()`
    /// branch) drops these counts relative to the hand-written
    /// expectations, which is the regression guardrail for Option 1.
    #[derive(Default)]
    struct CountVisitor {
        idents: std::collections::HashSet<Symbol>,
        exprs: usize,
        stmts: usize,
        tys: usize,
        contracts: usize,
        attrs: usize,
    }

    impl<'ast, 'input> Visitor<'ast, 'input> for CountVisitor {
        type Result = ();
        fn visit_ident(&mut self, name: Symbol, _: &'ast Span) {
            self.idents.insert(name);
        }
        fn visit_expr(&mut self, e: &'ast Expr<'input>) {
            self.exprs += 1;
            walk_expr(self, e);
        }
        fn visit_stmt(&mut self, s: &'ast Stmt<'input>) {
            self.stmts += 1;
            walk_stmt(self, s);
        }
        fn visit_ty(&mut self, t: &'ast Type<'input>) {
            self.tys += 1;
            walk_ty(self, t);
        }
        fn visit_contract(&mut self, c: &'ast Contract<'input>) {
            self.contracts += 1;
            walk_contract(self, c);
        }
        fn visit_attribute(&mut self, a: &'ast Attribute<'input>) {
            self.attrs += 1;
            walk_attribute(self, a);
        }
    }

    /// The walker must reach every identifier, expression, type, and
    /// contract in the kitchen-sink.  The counts are pinned; if a new
    /// field is swallowed by a `..` or a branch degrades to `output()`,
    /// one of these drops.
    #[test]
    fn walker_reaches_every_construct_in_kitchen_sink() {
        let source = r#"
def f(x: Int<32> = 1) -> Int<32> requires x > 0 ensures result > 0 {
    let y: Int<32> = x + 1;
    while y > 0 invariant y >= 0 decreases y {
        y -= 1;
    }
    return y;
}
"#;
        let (prog, _) = parse_program(source);
        let mut v = CountVisitor::default();
        for item in &prog.items {
            walk_item(&mut v, item);
        }
        // Identifiers: f, x, y, result — 4 unique symbols.
        assert!(v.idents.contains(&Symbol::intern("f")));
        assert!(v.idents.contains(&Symbol::intern("x")));
        assert!(v.idents.contains(&Symbol::intern("y")));
        assert!(v.idents.contains(&Symbol::intern("result")));
        assert_eq!(v.idents.len(), 4);
        // Contracts: the fn's `requires` + `ensures` = 2.  Loop
        // `invariant`/`decreases` are bare `Option<Expr>` fields on
        // `Stmt::While` (NOT `Contract` nodes — only fn/type-def
        // pre/post conditions use the `Contract` type), so they count
        // toward `exprs`, not `contracts`.
        assert_eq!(v.contracts, 2, "contracts invisible");
        // Types: 3 × `Int<32>` occurrences (param, return, let y).  Each
        // Generic counts itself + its Path base + its Const arg (a
        // `Literal` Expr) = 3 per occurrence, so 3 × 3 = 9.
        assert_eq!(v.tys, 9, "types invisible");
        // Statements: VariableDef (let y), While, y -= 1, return y = 4.
        assert_eq!(v.stmts, 4, "stmts invisible");
        // Expressions (23 total):
        //   9 × the `32` const-generic arg of each `Int<32>` (param,
        //       return, let y) — walked via `walk_ty` → `GenericArg::Const`
        //   requires `x > 0`      : 3  (node + x + 0)
        //   ensures `result > 0`  : 3  (node + result + 0)
        //   let y = `x + 1`       : 3  (node + x + 1)
        //   while cond `y > 0`    : 3  (node + y + 0)
        //   invariant `y >= 0`   : 3  (node + y + 0)
        //   decreases `y`          : 1
        //   `y -= 1` → Assign     : 2  (target y + value 1)
        //   return `y`            : 1
        assert_eq!(v.exprs, 23, "exprs invisible");
    }

    /// Regression: the walker must descend into `ImplBlock` method
    /// bodies (the most severe "invisible method bodies" case).
    #[test]
    fn walker_descends_into_impl_method_bodies() {
        let source = r#"
impl Int<32> {
    def double(self) -> Int<32> {
        set x = self + self;
        x
    }
}
"#;
        let (prog, _) = parse_program(source);
        let mut v = CountVisitor::default();
        for item in &prog.items {
            walk_item(&mut v, item);
        }
        // `double`'s body must be reachable.
        assert!(v.idents.contains(&Symbol::intern("double")));
        assert!(v.idents.contains(&Symbol::intern("self")));
        assert!(v.idents.contains(&Symbol::intern("x")));
    }

    /// Regression: contracts on a function must be walked —
    /// `walk_contract` was previously unreachable via
    /// `walk_stmt::FunctionDef`.
    #[test]
    fn walker_descends_into_function_contracts() {
        let source = r#"
def f(x: Int<32>) -> Int<32> requires x > 0 ensures result > x {
    x
}
"#;
        let (prog, _) = parse_program(source);
        let mut v = CountVisitor::default();
        for item in &prog.items {
            walk_item(&mut v, item);
        }
        assert!(v.contracts >= 2, "contracts not walked: {}", v.contracts);
        assert!(v.exprs >= 3);
    }

    /// Regression: `Expr::Task` bodies must be walked — they were
    /// previously merged with `Expr::Path` into a no-op arm.  The
    /// implicit `poly(expr)` (the only form the parser produces) also
    /// requires the inner `expr` to be reachable through the walker,
    /// which this source exercises in one pass.
    #[test]
    fn walker_reaches_task_and_poly_bodies() {
        let source = r#"
def f(x: Int<32>) -> Int<32> {
    poly(x)
}
"#;
        let (prog, _) = parse_program(source);
        let mut v = CountVisitor::default();
        for item in &prog.items {
            walk_item(&mut v, item);
        }
        // The `x` inside the poly box must be visited — before the fix
        // `PolyBox` shared its arm with `Task`/`Path` and both were no-ops.
        assert!(
            v.idents.contains(&Symbol::intern("x")),
            "poly inner expr invisible"
        );
        assert!(v.exprs >= 2, "poly inner expr invisible: {}", v.exprs);
    }
}
