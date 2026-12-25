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

/// AST visitor (immutable, shared references).
pub trait Visitor<'ast, 'input>: Sized {

    fn visit_expr(&mut self, expr: &'ast Expr<'input>) -> () {
        walk_expr(self, expr)
    }
    fn visit_stmt(&mut self, stmt: &'ast Stmt<'input>) -> () {
        walk_stmt(self, stmt)
    }
    /// Visit an `Item` (top-level or block-level).  The default delegates
    /// to `walk_item`; visitors that only care about statements can
    /// override `visit_stmt` and leave `visit_item` at the default.
    fn visit_item(&mut self, item: &'ast Item<'input>) -> () {
        walk_item(self, item)
    }
    fn visit_ty(&mut self, ty: &'ast Type<'input>) -> () {
        walk_ty(self, ty)
    }
    fn visit_pattern(&mut self, pat: &'ast Pattern<'input>) -> () {
        walk_pattern(self, pat)
    }
    fn visit_literal(&mut self, _lit: &'ast Literal) -> () {
        ()
    }
    fn visit_ident(&mut self, _name: Symbol, _span: &'ast Span) -> () {
        ()
    }
    /// One segment of a path (`A::B::c` — `A`, `B`, `c` separately).  Paths
    /// were invisible to every tool built on the walker before this hook.
    fn visit_path_segment(&mut self, _name: Symbol, _span: &'ast Span) {}
    /// A struct-literal or record field name.
    fn visit_field_name(&mut self, _name: Symbol, _span: &'ast Span) {}
    /// A closure capture.
    fn visit_capture(&mut self, _capture: &'ast Capture) {}
    /// A contract label (`@ok(pat)`, `@err(pat)`).
    fn visit_label(&mut self, _name: Symbol, _span: &'ast Span) {}
    fn visit_param(&mut self, param: &'ast Param<'input>) -> () {
        walk_param(self, param)
    }
    fn visit_contract(&mut self, contract: &'ast Contract<'input>) -> () {
        walk_contract(self, contract)
    }
    fn visit_attribute(&mut self, attr: &'ast Attribute<'input>) -> () {
        walk_attribute(self, attr)
    }
}

// ── Immutable walk functions ─────────────────────────────────────

pub fn walk_expr<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    expr: &'ast Expr<'input>,
) -> () {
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
            ()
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
            ()
        }
        Expr::StructLit {
            path,
            args,
            fields,
            span,
        } => {
            for s in *path {
                visitor.visit_path_segment(*s, span);
            }
            for arg in *args {
                match arg {
                    crate::ast::GenericArg::Positional(ty)
                    | crate::ast::GenericArg::Named(_, ty) => visitor.visit_ty(ty),
                    crate::ast::GenericArg::Const(ac)
                    | crate::ast::GenericArg::NamedConst(_, ac) => {
                        visitor.visit_expr(ac.value)
                    }
                }
            }
            for (name, e) in *fields {
                visitor.visit_field_name(*name, span);
                visitor.visit_expr(e);
            }
            ()
        }
        Expr::EnumLit {
            path,
            variant,
            payload,
            span,
            ..
        } => {
            for s in *path {
                visitor.visit_path_segment(*s, span);
            }
            visitor.visit_ident(*variant, span);
            if let Some(e) = payload {
                visitor.visit_expr(e)
            } else {
                ()
            }
        }
        Expr::Move(e, _)
        | Expr::Await { expr: e, .. }
        | Expr::Try { expr: e, .. }
        | Expr::LeaveWith { expr: e, .. }
        | Expr::Old(e, _) => visitor.visit_expr(e),
        Expr::PolyBox { expr, scheme, .. } | Expr::PolyUnbox { expr, scheme, .. } => {
            if let Some(sc) = scheme {
                // `scheme` is an arena reference now.
                walk_type_scheme(visitor, *sc);
            }
            visitor.visit_expr(expr)
        }
        Expr::Task { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            ()
        }
        Expr::Path(segs, span) => {
            for s in *segs {
                visitor.visit_path_segment(*s, span);
            }
            ()
        }
        Expr::GenericPath(segs, args, span) => {
            for s in *segs {
                visitor.visit_path_segment(*s, span);
            }
            for arg in *args {
                match arg {
                    crate::ast::GenericArg::Positional(ty)
                    | crate::ast::GenericArg::Named(_, ty) => visitor.visit_ty(ty),
                    crate::ast::GenericArg::Const(ac)
                    | crate::ast::GenericArg::NamedConst(_, ac) => {
                        visitor.visit_expr(ac.value)
                    }
                }
            }
            ()
        }
        Expr::Tuple(exprs, _) | Expr::Array(exprs, _) => {
            for e in *exprs {
                visitor.visit_expr(e);
            }
            ()
        }
        Expr::Closure {
            params,
            captures,
            return_type,
            body,
            ..
        } => {
            for c in *captures {
                visitor.visit_capture(c);
            }
            for p in *params {
                visitor.visit_param(p);
            }
            if let Some(rt) = return_type {
                visitor.visit_ty(rt);
            }
            for s in *body {
                visitor.visit_stmt(s);
            }
            ()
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
            ()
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
            ()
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
            ()
        }
        Expr::Block(stmts, _) | Expr::UnsafeBlock { body: stmts, .. } => {
            for s in *stmts {
                visitor.visit_stmt(s);
            }
            ()
        }
        Expr::Catch {
            expr: e, branches, ..
        } => {
            visitor.visit_expr(e);
            for b in *branches {
                // The pattern and its binder are binding sites in the tree — the renamer already
                // honours them (`pattern_binds`/`bind`), so a walker that skipped them disagreed
                // with the AST it walks.
                visitor.visit_pattern(&b.pattern);
                if let Some(name) = b.bind {
                    visitor.visit_ident(name, &b.span);
                }
                for s in b.body {
                    visitor.visit_stmt(s);
                }
            }
            ()
        }
        Expr::Quantified {
            binder,
            range,
            body,
            span,
            ..
        } => {
            // The one binding site in an expression the walker could not see; `Match`/`IfLet`
            // patterns were already visited.
            visitor.visit_ident(*binder, span);
            visitor.visit_expr(range);
            visitor.visit_expr(body)
        }
        Expr::Error(_) => (),
        Expr::CompileError(_, _) => (),
        Expr::TypeInfo(ty, _) => visitor.visit_ty(ty),
        Expr::LayoutOf(ty, _) => visitor.visit_ty(ty),
    }
}

pub fn walk_stmt<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    stmt: &'ast Stmt<'input>,
) -> () {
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
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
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
            ()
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
            ()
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
            ()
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
            ()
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
            ()
        }
        Stmt::Loop { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            ()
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
            ()
        }
        Stmt::Return {
            value,
            labels,
            span,
        } => {
            // `return @label1 expr` labels are matched against `ensures @label` clauses:
            // skipping them made every label-based consumer blind to labeled returns.
            for l in *labels {
                visitor.visit_label(*l, span);
            }
            if let Some(e) = value {
                visitor.visit_expr(e)
            } else {
                ()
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
            ()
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
            ()
        }
        Stmt::Unsafe { body, .. } => {
            for s in *body {
                visitor.visit_stmt(s);
            }
            ()
        }
        Stmt::GhostVariableDef { inner, .. } => visitor.visit_stmt(inner),
        Stmt::Leave { .. } | Stmt::Continue { .. } | Stmt::Trigger { .. } => (),
        Stmt::Error(_) => (),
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
) -> () {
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
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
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
            ()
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
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            walk_ty_definition(visitor, definition);
            for c in contracts.iter() {
                visitor.visit_contract(c);
            }
            ()
        }
        Item::TraitDef {
            name,
            type_params,
            super_traits,
            where_clause,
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
            for tp in type_params.iter() {
                visitor.visit_ident(tp.name, &tp.span);
                for b in tp.bounds {
                    visitor.visit_ty(b);
                }
                match tp.kind {
                    TypeParamKind::Const { ref ty, default } => {
                        visitor.visit_ty(ty);
                        if let Some(d) = default {
                            visitor.visit_expr(d);
                        }
                    }
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
                    }
                    TypeParamKind::Type | TypeParamKind::Lifetime => {}
                }
            }
            for t in *super_traits {
                visitor.visit_ty(t);
            }
            if let Some(wc) = where_clause {
                for pred in wc.predicates.iter() {
                    visitor.visit_ty(&pred.ty);
                    for bound in pred.bounds.iter() {
                        visitor.visit_ty(bound);
                    }
                }
                for eq in wc.equalities.iter() {
                    visitor.visit_ty(&eq.left);
                    visitor.visit_ty(&eq.right);
                }
            }
            for m in methods.iter() {
                visitor.visit_ident(m.name, &m.span);
                for c in m.contracts {
                    visitor.visit_contract(c);
                }
                for p in m.params {
                    visitor.visit_param(p);
                }
                visitor.visit_ty(&m.return_type);
                if let Some(body) = m.body {
                    for s in body {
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
            ()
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
                // A method owes and yields contracts exactly like a free function (the AST says
                // so); skipping them made every walker-built consumer — contract extraction,
                // rename, doc generation — silently miss impl-method contracts.  `TraitMethod`
                // was already visited, so the omission was asymmetric.
                for c in m.contracts.iter() {
                    visitor.visit_contract(c);
                }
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
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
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
            ()
        }
        Item::Import {
            path,
            items,
            alias,
            span,
        } => {
            for s in *path {
                visitor.visit_path_segment(*s, span);
            }
            if let Some(names) = items {
                for n in *names {
                    visitor.visit_path_segment(*n, span);
                }
            }
            if let Some(a) = alias {
                visitor.visit_path_segment(*a, span);
            }
            ()
        }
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
            ..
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
                    TypeParamKind::Ghost { ref ty } => {
                        visitor.visit_ty(&ty);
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
            ()
        }
        Item::Edition(..) => (),
        Item::Const {
            name,
            ty,
            value,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            visitor.visit_ty(ty);
            visitor.visit_expr(value);
        }
        Item::Static {
            name,
            ty,
            value,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            visitor.visit_ty(ty);
            if let Some(value) = value {
                visitor.visit_expr(value);
            }
        }
        Item::LayoutDef {
            name,
            span,
            attributes,
            ..
        } => {
            visitor.visit_ident(*name, span);
            for attr in attributes.iter() {
                visitor.visit_attribute(attr);
            }
            ()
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
            ()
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
            ()
        }
        Item::Error(_) => (),
    }
}

pub fn walk_ty<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    ty: &'ast Type<'input>,
) -> () {
    match ty {
        Type::Path(segs, span) => {
            for s in *segs {
                visitor.visit_path_segment(*s, span);
            }
            ()
        }
        Type::Never(_) | Type::Regex(_, _) | Type::Error(_) => (),
        Type::Generic(base, args, span) => {
            visitor.visit_ty(base);
            for arg in args.iter() {
                match arg {
                    GenericArg::Named(name, t) => {
                        visitor.visit_field_name(*name, span);
                        visitor.visit_ty(t);
                    }
                    GenericArg::NamedConst(name, ac) => {
                        visitor.visit_field_name(*name, span);
                        visitor.visit_expr(ac.value);
                    }
                    GenericArg::Positional(t) => {
                        visitor.visit_ty(t);
                    }
                    GenericArg::Const(ac) => {
                        visitor.visit_expr(ac.value);
                    }
                }
            }
            ()
        }
        Type::Reference {
            inner,
            lifetime,
            span,
            ..
        } => {
            if let Some(lt) = lifetime {
                visitor.visit_ident(*lt, span);
            }
            visitor.visit_ty(inner)
        }
        Type::Pointer(inner, _, _) | Type::Slice(inner, _) => visitor.visit_ty(inner),
        Type::Array(elem, size, _) => {
            visitor.visit_ty(elem);
            visitor.visit_expr(size)
        }
        Type::Tuple(ts, _) | Type::Union(ts, _) | Type::DynTrait(ts, _) => {
            for t in ts.iter() {
                visitor.visit_ty(t);
            }
            ()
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
            assoc_name,
            span,
        } => {
            visitor.visit_ty(impl_type);
            visitor.visit_ty(trait_path);
            visitor.visit_path_segment(*assoc_name, span)
        }
        Type::Forall {
            lifetime,
            body,
            span,
        } => {
            visitor.visit_ident(*lifetime, span);
            visitor.visit_ty(body)
        }
        Type::Exists {
            name,
            base,
            invariant,
            span,
        } => {
            visitor.visit_ident(*name, span);
            visitor.visit_ty(base);
            visitor.visit_expr(invariant)
        }
        Type::WhereShorthand {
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
) -> () {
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
            ()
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
            ()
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
            ()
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
                // See `Item::ImplBlock`: impl-method contracts are part of the tree.
                for c in m.contracts.iter() {
                    visitor.visit_contract(c);
                }
                if let Some(b) = m.body {
                    for s in b {
                        visitor.visit_stmt(s);
                    }
                }
            }
            ()
        }
        TypeDefinition::Constraint(preds) => {
            for p in preds.iter() {
                visitor.visit_ty(p);
            }
            ()
        }
        TypeDefinition::Alias(t, modifiers) | TypeDefinition::Opaque(t, modifiers) => {
            visitor.visit_ty(t);
            for m in modifiers.iter() {
                walk_type_modifier(visitor, m);
            }
            ()
        }
    }
}

/// Walk a single `TypeModifier` — `Default(e)` / `Validate(e)` carry
/// expressions that may reference identifiers.
pub fn walk_type_modifier<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    m: &'ast TypeModifier<'input>,
) -> () {
    match m {
        TypeModifier::Default(e) | TypeModifier::Validate(e) => visitor.visit_expr(e),
        TypeModifier::Overflow(_) | TypeModifier::NoDefault => (),
    }
}

/// Walk a `TypeScheme` — the `forall T1, T2, ... . body` payload of
/// `PolyBox` / `PolyUnbox`.
pub fn walk_type_scheme<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    scheme: &'ast TypeScheme<'input>,
) -> () {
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
) -> () {
    for e in &attr.args {
        visitor.visit_expr(e);
    }
    for (_, e) in &attr.named_args {
        visitor.visit_expr(e);
    }
    ()
}

pub fn walk_pattern<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    pat: &'ast Pattern<'input>,
) -> () {
    match pat {
        Pattern::Wildcard(_) | Pattern::Error(_) => (),
        Pattern::Ident(name, span) => visitor.visit_ident(*name, span),
        Pattern::Literal(expr, _) => visitor.visit_expr(expr),
        Pattern::Tuple(patterns, _) => {
            for p in *patterns {
                visitor.visit_pattern(p);
            }
            ()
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
            ()
        }
        Pattern::Struct { fields, .. } => {
            for (_, p) in *fields {
                visitor.visit_pattern(p);
            }
            ()
        }
        Pattern::Enum { inner, .. } => {
            if let Some(p) = inner {
                visitor.visit_pattern(p)
            } else {
                ()
            }
        }
        Pattern::Or(patterns, _) => {
            for p in *patterns {
                visitor.visit_pattern(p);
            }
            ()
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
) -> () {
    visitor.visit_ident(param.name, &param.span);
    if let Some(ty) = &param.ty {
        visitor.visit_ty(ty);
    }
    if let Some(d) = &param.default {
        visitor.visit_expr(d);
    }
    ()
}

pub fn walk_contract<'ast, 'input, V: Visitor<'ast, 'input>>(
    visitor: &mut V,
    contract: &'ast Contract<'input>,
) -> () {
    match contract {
        Contract::Requires(expr, _)
        | Contract::Invariant(expr, _)
        | Contract::Decreases(expr, _)
        | Contract::Terminates(expr, _) => visitor.visit_expr(expr),
        Contract::Ensures {
            expr,
            span,
            target,
            labels,
        } => {
            match target {
                EnsuresTarget::OnOk(Some(p)) | EnsuresTarget::OnErr(Some(p)) => {
                    visitor.visit_pattern(p)
                }
                _ => (),
            }
            for l in labels {
                visitor.visit_label(*l, span);
            }
            visitor.visit_expr(expr)
        }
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
#[cfg(test)]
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


/// Cheap occurrence probe: does this statement mention `sym` anywhere?
///
/// `rewrite_block` uses it to decide whether to rename a statement at all.  The alternative —
/// rename unconditionally, then compare structurally to recover the original — deep-clones the
/// statement *and* runs a derived `PartialEq` over its whole subtree, which now also compares the
/// expressions behind its `&'input Expr` fields by value.  One non-allocating walk is far cheaper,
/// and it is sound in the direction that matters: a statement that never mentions the symbol
/// cannot change.
fn stmt_mentions(stmt: &Stmt<'_>, sym: Symbol) -> bool {
    struct Probe {
        sym: Symbol,
        found: bool,
    }
    impl<'ast, 'input> Visitor<'ast, 'input> for Probe {
        fn visit_ident(&mut self, name: Symbol, _span: &'ast crate::ast::Span) {
            if name == self.sym {
                self.found = true;
            }
        }
    }
    let mut probe = Probe {
        sym,
        found: false,
    };
    walk_stmt(&mut probe, stmt);
    probe.found
}

/// Rewrite a block with lexical scoping: a statement that binds `old` shadows
/// the rename target for the **remaining** statements.  Every block-walking
/// path must use this one implementation; when each path carried its own map,
/// the ones that forgot the scope renamed through the shadow (function bodies,
/// comptime/generate blocks and expression blocks all had the bug).
/// Whether a block-level item introduces `sym` as a block binding.
fn item_binds(item: &Item<'_>, sym: Symbol) -> bool {
    match item {
        Item::FunctionDef { name, .. }
        | Item::TypeDef { name, .. }
        | Item::TraitDef { name, .. }
        | Item::Constraint { name, .. }
        | Item::LayoutDef { name, .. }
        | Item::Const { name, .. }
        | Item::Static { name, .. } => *name == sym,
        // `import a::b as value` binds `value` at block level (and a braced item list binds each
        // listed name).  Omitted from the table since it was added — a rename then walked through
        // the binder.
        Item::Import {
            items, alias: _, ..
        } if items.is_some_and(|names| names.iter().any(|n| *n == sym)) => true,
        Item::Import { alias, .. } => alias.is_some_and(|a| a == sym),
        // `extern "C" def value(…);` binds `value`.
        Item::ExternFunction { name, .. } => *name == sym,
        _ => false,
    }
}

fn rewrite_block<'a>(
    arena: &crate::arena::SyncArena<'a>,
    ss: &'a [&'a Stmt<'a>],
    old: Symbol,
    new: Symbol,
) -> &'a [&'a Stmt<'a>] {
    let mut shadowed = false;
    let mut changed = false;
    let v: Vec<&'a Stmt<'a>> = ss
        .iter()
        .map(|s| {
            if shadowed {
                // Already inside a shadowing binder: the original node, by pointer.
                return *s;
            }
            // Probe before rebuilding: `changed` is only a "does the slice need re-allocating"
            // flag, and a statement that does not mention the symbol cannot differ.  (A hit under a
            // binder can produce an identical rebuild — that over-allocates one slice, never a wrong
            // tree.)
            let r: &'a Stmt<'a> = replace_ident_in_stmt(arena, s, old, new);
            // Pointer identity: `replace_ident_in_stmt` returns the original node whenever nothing
            // in the statement changed, so this is one compare instead of a deep structural walk.
            changed |= !std::ptr::eq(r, *s);
            match s {
                // Block-level item binders (`def value() {}`, `type value = …`,
                // `trait value`, `constraint value`, `layout value`) shadow the
                // rename target for the rest of the block too.
                Stmt::Item(item) if item_binds(item, old) => shadowed = true,
                Stmt::VariableDef {
                    name: Some(n), ..
                } if *n == old => shadowed = true,
                Stmt::VariableDef {
                    pattern: Some(p), ..
                } if pattern_binds(p, old) => shadowed = true,
                // `ghost set value = …` binds exactly like the `set` inside it.  The variant was
                // added to the AST after this table existed and never entered it, so a rename
                // walked through the ghost binder and rebound free variables to the wrong entity
                // — the same bug the item arm above records having fixed once already.
                Stmt::GhostVariableDef { inner, .. } => match &**inner {
                    Stmt::VariableDef {
                        name: Some(n), ..
                    } if *n == old => shadowed = true,
                    Stmt::VariableDef {
                        pattern: Some(p), ..
                    } if pattern_binds(p, old) => shadowed = true,
                    _ => {}
                },
                _ => {}
            }
            r
        })
        .collect();
    if changed {
        alloc_slice(arena, v)
    } else {
        ss
    }
}

/// Checks whether a pattern binds a given identifier — used for capture
/// avoidance when renaming identifiers in sub-trees.
fn pattern_binds(p: &Pattern<'_>, sym: Symbol) -> bool {
    // Allocation-free and short-circuiting: this runs per match arm, per catch
    // branch and per pattern-bearing statement during a rename, and the old
    // `bound_vars` + `contains` allocated a `Vec` and walked the whole pattern
    // even when the first binder matched.
    match p {
        Pattern::Ident(name, _) => *name == sym,
        Pattern::Tuple(ps, _) | Pattern::Or(ps, _) => {
            ps.iter().any(|sub| pattern_binds(sub, sym))
        }
        Pattern::Slice(pre, mid, post, _) => {
            pre.iter().any(|sub| pattern_binds(sub, sym))
                || mid.as_ref().is_some_and(|sub| pattern_binds(*sub, sym))
                || post.iter().any(|sub| pattern_binds(sub, sym))
        }
        Pattern::Struct { fields, .. } => {
            fields.iter().any(|(_, sub)| pattern_binds(sub, sym))
        }
        Pattern::Enum { inner, .. } => {
            inner.as_ref().is_some_and(|sub| pattern_binds(*sub, sym))
        }
        Pattern::Annotated { inner, .. } => pattern_binds(inner, sym),
        Pattern::Wildcard(_) | Pattern::Literal(..) | Pattern::Error(_) => false,
    }
}

pub fn replace_ident_in_expr<'input>(
    arena: &crate::arena::SyncArena<'input>,
    expr: &Expr<'input>,
    old_name: Symbol,
    new_name: Symbol,
) -> &'input Expr<'input> {
    fn go<'a>(
        arena: &crate::arena::SyncArena<'a>,
        e: &'a Expr<'a>,
        old: Symbol,
        new: Symbol,
    ) -> &'a Expr<'a> {
        match e {
            // Pointer sharing: a subtree with no renamed identifier is
            // returned as the original node, so a rename costs O(path), not
            // O(tree).  Sound because arena nodes are immutable and stable.
            Expr::Ident(name, span) => {
                if *name == old {
                    arena.alloc(Expr::Ident(new, *span))
                } else {
                    e
                }
            }
            Expr::Literal(..) => e,
            Expr::TypeAnnotated { expr, ty, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    // The type annotation is NOT renamed — the desugar only
                    // renames value-level identifiers in the invariant
                    // expression; type annotations carry no value-level
                    // identifiers (type names resolve separately).
                    arena.alloc(Expr::TypeAnnotated {
                        expr: ne,
                        ty: *ty,
                        span: *span,
                    })
                }
            }
            Expr::BinaryOp {
                left,
                op,
                right,
                span,
            } => {
                let nl = go(arena, left, old, new);
                let nr = go(arena, right, old, new);
                if std::ptr::eq(nl, *left) && std::ptr::eq(nr, *right) {
                    e
                } else {
                    arena.alloc(Expr::BinaryOp {
                        left: nl,
                        op: *op,
                        right: nr,
                        span: *span,
                    })
                }
            }
            Expr::UnaryOp { op, expr, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::UnaryOp {
                        op: *op,
                        expr: ne,
                        span: *span,
                    })
                }
            }
            Expr::Call {
                callee,
                args,
                comptime,
                span,
            } => {
                let nc = go(arena, callee, old, new);
                let mut changed = !std::ptr::eq(nc, *callee);
                let new_args: Vec<Expr<'a>> = args
                    .iter()
                    .map(|arg| {
                        let na = go(arena, arg, old, new);
                        changed |= !std::ptr::eq(na, arg);
                        *na
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::Call {
                        callee: nc,
                        args: alloc_slice(arena, new_args),
                        comptime: *comptime,
                        span: *span,
                    })
                }
            }
            Expr::Index { base, index, span } => {
                let nb = go(arena, base, old, new);
                let ni = go(arena, index, old, new);
                if std::ptr::eq(nb, *base) && std::ptr::eq(ni, *index) {
                    e
                } else {
                    arena.alloc(Expr::Index {
                        base: nb,
                        index: ni,
                        span: *span,
                    })
                }
            }
            Expr::FieldAccess { base, field, span } => {
                // **Namespace rule:** a rename of a *value* may only touch value-namespace use
                // sites (bare `Expr::Ident`).  `field` resolves in the field namespace, so
                // rewriting it when it merely shared the target's spelling produced
                // `p._where_1` — code the user never wrote, surfacing later as an unresolvable
                // field.  (`StructLit`'s field names were already left alone, which is how the
                // asymmetry went unnoticed.)
                let nb = go(arena, base, old, new);
                if std::ptr::eq(nb, *base) {
                    e
                } else {
                    arena.alloc(Expr::FieldAccess {
                        base: nb,
                        field: *field,
                        span: *span,
                    })
                }
            }
            Expr::AttrAccess { base, attr, span } => {
                // Same namespace rule as `FieldAccess`: `attr` names an attribute, not a value.
                let nb = go(arena, base, old, new);
                if std::ptr::eq(nb, *base) {
                    e
                } else {
                    arena.alloc(Expr::AttrAccess {
                        base: nb,
                        attr: *attr,
                        span: *span,
                    })
                }
            }
            Expr::Cast {
                expr,
                ty,
                safe,
                rounding,
                span,
            } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::Cast {
                        expr: ne,
                        ty: *ty,
                        safe: *safe,
                        rounding: *rounding,
                        span: *span,
                    })
                }
            }
            Expr::Range {
                start,
                end,
                inclusive,
                span,
            } => {
                let ns = start.as_ref().map(|s| go(arena, s, old, new));
                let ne = end.as_ref().map(|s| go(arena, s, old, new));
                let same_start = match (start.as_ref(), ns) {
                    (None, None) => true,
                    (Some(a), Some(b)) => std::ptr::eq(*a, b),
                    _ => false,
                };
                let same_end = match (end.as_ref(), ne) {
                    (None, None) => true,
                    (Some(a), Some(b)) => std::ptr::eq(*a, b),
                    _ => false,
                };
                if same_start && same_end {
                    e
                } else {
                    arena.alloc(Expr::Range {
                        start: ns,
                        end: ne,
                        inclusive: *inclusive,
                        span: *span,
                    })
                }
            }
            Expr::StructLit { path, args, fields, span } => {
                // `path` is a **type** name: value renames never touch it (nor the field names,
                // which were already excluded).
                let mut changed = false;
                let new_fields: Vec<(Symbol, Expr<'a>)> = fields
                    .iter()
                    .map(|(n, fe)| {
                        let ne = go(arena, fe, old, new);
                        changed |= !std::ptr::eq(ne, fe);
                        (*n, *ne)
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::StructLit {
                        path: *path,
                        args: *args,
                        fields: alloc_slice(arena, new_fields),
                        span: *span,
                    })
                }
            }
            Expr::EnumLit {
                path,
                variant,
                payload,
                span,
            } => {
                // Path and variant are **type** namespace.  Rewriting them made
                // `Helper::value(x)` become `Helper::_where_1(x)` whenever a value named `value`
                // was renamed — an associated item the user never touched.
                let new_payload = payload.as_ref().map(|p| go(arena, p, old, new));
                let same_payload = match (payload.as_ref(), new_payload) {
                    (None, None) => true,
                    (Some(a), Some(b)) => std::ptr::eq(*a, b),
                    _ => false,
                };
                if same_payload {
                    e
                } else {
                    arena.alloc(Expr::EnumLit {
                        path: *path,
                        variant: *variant,
                        payload: new_payload,
                        span: *span,
                    })
                }
            }
            Expr::Move(inner, s) => {
                let ne = go(arena, inner, old, new);
                if std::ptr::eq(ne, *inner) {
                    e
                } else {
                    arena.alloc(Expr::Move(ne, *s))
                }
            }
            Expr::Path(_, _) | Expr::GenericPath(_, _, _) => {
                // A qualified path names modules/types, never a local value — renaming a
                // segment (`value::f(x)` → `_where_1::f(x)`) corrupted a module name.  Value
                // references reach the renamer as bare `Expr::Ident`, which this match handles
                // above.
                e
            }
            Expr::Tuple(es, s) => {
                let mut changed = false;
                let new_es: Vec<Expr<'a>> = es
                    .iter()
                    .map(|x| {
                        let n = go(arena, x, old, new);
                        changed |= !std::ptr::eq(n, x);
                        *n
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::Tuple(alloc_slice(arena, new_es), *s))
                }
            }
            Expr::Array(es, s) => {
                let mut changed = false;
                let new_es: Vec<Expr<'a>> = es
                    .iter()
                    .map(|x| {
                        let n = go(arena, x, old, new);
                        changed |= !std::ptr::eq(n, x);
                        *n
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::Array(alloc_slice(arena, new_es), *s))
                }
            }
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
                if shadowed {
                    return e;
                }
                // Captures are by-name references to the *outer* binding, so
                // they rename exactly when the body does.
                let new_captures: &'a [Capture] = if captures.iter().any(|c| c.name == old) {
                    alloc_slice(
                        arena,
                        captures
                            .iter()
                            .map(|c| Capture {
                                name: if c.name == old { new } else { c.name },
                                mode: c.mode,
                                span: c.span,
                            })
                            .collect(),
                    )
                } else {
                    *captures
                };
                let new_body = rewrite_block(arena, body, old, new);
                if std::ptr::eq(new_captures, *captures) && std::ptr::eq(new_body, *body) {
                    e
                } else {
                    arena.alloc(Expr::Closure {
                        params: *params,
                        return_type: *return_type,
                        captures: new_captures,
                        body: new_body,
                        span: *span,
                    })
                }
            }
            Expr::Try { expr, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::Try {
                        expr: ne,
                        span: *span,
                    })
                }
            }
            Expr::UnsafeBlock { body, span } => {
                let nb = rewrite_block(arena, body, old, new);
                if std::ptr::eq(nb, *body) {
                    e
                } else {
                    arena.alloc(Expr::UnsafeBlock {
                        body: nb,
                        span: *span,
                    })
                }
            }
            Expr::Catch {
                expr,
                branches,
                span,
            } => {
                let ne = go(arena, expr, old, new);
                let mut changed = !std::ptr::eq(ne, *expr);
                let new_branches: Vec<CatchBranch<'a>> = branches
                    .iter()
                    .map(|b| {
                        // Capture avoidance (same as Match/IfLet): a branch
                        // binding `old` via its pattern or `as` binder shadows
                        // the rename target inside the branch body.
                        let shadowed = pattern_binds(&b.pattern, old) || b.bind == Some(old);
                        let nb = if shadowed {
                            b.body
                        } else {
                            rewrite_block(arena, b.body, old, new)
                        };
                        changed |= !std::ptr::eq(nb, b.body);
                        CatchBranch {
                            pattern: b.pattern,
                            bind: b.bind,
                            body: nb,
                            span: b.span,
                        }
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::Catch {
                        expr: ne,
                        branches: alloc_slice(arena, new_branches),
                        span: *span,
                    })
                }
            }
            Expr::LeaveWith {
                expr,
                is_return,
                span,
            } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::LeaveWith {
                        expr: ne,
                        is_return: *is_return,
                        span: *span,
                    })
                }
            }
            Expr::Await { expr, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::Await {
                        expr: ne,
                        span: *span,
                    })
                }
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
                is_expression,
                span,
            } => {
                let nc = go(arena, cond, old, new);
                let nt = rewrite_block(arena, then_branch, old, new);
                let ne = else_branch
                    .as_ref()
                    .map(|eb| rewrite_block(arena, eb, old, new));
                let same_else = match (else_branch.as_ref(), ne) {
                    (None, None) => true,
                    (Some(a), Some(b)) => std::ptr::eq(*a, b),
                    _ => false,
                };
                if std::ptr::eq(nc, *cond) && std::ptr::eq(nt, *then_branch) && same_else {
                    e
                } else {
                    arena.alloc(Expr::If {
                        cond: nc,
                        then_branch: nt,
                        else_branch: ne,
                        is_expression: *is_expression,
                        span: *span,
                    })
                }
            }
            Expr::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                is_expression,
                span,
            } => {
                let ns = go(arena, scrutinee, old, new);
                let nt = if pattern_binds(pattern, old) {
                    *then_branch
                } else {
                    rewrite_block(arena, then_branch, old, new)
                };
                let ne = else_branch
                    .as_ref()
                    .map(|eb| rewrite_block(arena, eb, old, new));
                let same_else = match (else_branch.as_ref(), ne) {
                    (None, None) => true,
                    (Some(a), Some(b)) => std::ptr::eq(*a, b),
                    _ => false,
                };
                if std::ptr::eq(ns, *scrutinee)
                    && std::ptr::eq(nt, *then_branch)
                    && same_else
                {
                    e
                } else {
                    arena.alloc(Expr::IfLet {
                        pattern: *pattern,
                        scrutinee: ns,
                        then_branch: nt,
                        // The pattern's bindings are scoped to the THEN branch
                        // only (the else branch is in the OUTER scope), so
                        // references to `old` there are always renamed.
                        else_branch: ne,
                        is_expression: *is_expression,
                        span: *span,
                    })
                }
            }
            Expr::Match {
                scrutinee,
                arms,
                span,
            } => {
                let ns = go(arena, scrutinee, old, new);
                let mut changed = !std::ptr::eq(ns, *scrutinee);
                let new_arms: Vec<MatchArm<'a>> = arms
                    .iter()
                    .map(|arm| {
                        // Capture avoidance: a pattern that binds `old`
                        // shadows the outer name — its body (and its guard,
                        // which is evaluated in the pattern's scope) must NOT
                        // be renamed.
                        let shadowed = pattern_binds(&arm.pattern, old);
                        let ng = if shadowed {
                            arm.guard
                        } else {
                            arm.guard.as_ref().map(|g| go(arena, g, old, new))
                        };
                        let nb_ptr = if shadowed {
                            &arm.body
                        } else {
                            go(arena, &arm.body, old, new)
                        };
                        let guard_same = match (arm.guard.as_ref(), ng) {
                            (None, None) => true,
                            (Some(a), Some(b)) => std::ptr::eq(*a, b),
                            _ => false,
                        };
                        changed |= !guard_same || !std::ptr::eq(nb_ptr, &arm.body);
                        MatchArm {
                            pattern: arm.pattern,
                            guard: ng,
                            body: *nb_ptr,
                            span: arm.span,
                        }
                    })
                    .collect();
                if !changed {
                    e
                } else {
                    arena.alloc(Expr::Match {
                        scrutinee: ns,
                        arms: alloc_slice(arena, new_arms),
                        span: *span,
                    })
                }
            }
            Expr::Block(stmts, s) => {
                let nb = rewrite_block(arena, stmts, old, new);
                if std::ptr::eq(nb, *stmts) {
                    e
                } else {
                    arena.alloc(Expr::Block(nb, *s))
                }
            }
            Expr::PolyBox { expr, scheme, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::PolyBox {
                        expr: ne,
                        scheme: *scheme,
                        span: *span,
                    })
                }
            }
            Expr::PolyUnbox { expr, scheme, span } => {
                let ne = go(arena, expr, old, new);
                if std::ptr::eq(ne, *expr) {
                    e
                } else {
                    arena.alloc(Expr::PolyUnbox {
                        expr: ne,
                        scheme: *scheme,
                        span: *span,
                    })
                }
            }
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
                let nr = go(arena, range, old, new);
                let nb = if shadowed {
                    *body
                } else {
                    go(arena, body, old, new)
                };
                if std::ptr::eq(nr, *range) && std::ptr::eq(nb, *body) {
                    e
                } else {
                    arena.alloc(Expr::Quantified {
                        quantifier: *quantifier,
                        binder: *binder,
                        range: nr,
                        body: nb,
                        span: *span,
                    })
                }
            }
            Expr::Old(inner, s) => {
                let ne = go(arena, inner, old, new);
                if std::ptr::eq(ne, *inner) {
                    e
                } else {
                    arena.alloc(Expr::Old(ne, *s))
                }
            }
            Expr::Task { body, span } => {
                let nb = rewrite_block(arena, body, old, new);
                if std::ptr::eq(nb, *body) {
                    e
                } else {
                    arena.alloc(Expr::Task {
                        body: nb,
                        span: *span,
                    })
                }
            }
            // Type-position nodes carry no value identifiers.
            Expr::TypeInfo(..) | Expr::LayoutOf(..) | Expr::CompileError(..) | Expr::Error(..) => e,
        }
    }
    // Materialise the root: the caller's borrow need not be `'input` (the
    // checker passes a locally-built `Expr`), while every subtree below it is
    // arena-backed, so sharing still applies to them.
    go(arena, arena.alloc(*expr), old_name, new_name)
}

/// Rename all occurrences of `old_name` to `new_name` in a statement tree,
/// allocating the NEW tree in `arena` (functional — the AST is arena-backed).
pub fn replace_ident_in_stmt<'input>(
    arena: &crate::arena::SyncArena<'input>,
    stmt: &'input Stmt<'input>,
    old_name: Symbol,
    new_name: Symbol,
) -> &'input Stmt<'input> {
    // Fast path, and the whole point of the reference-carrying AST: a statement that never
    // mentions the target cannot change, so return the original node — no clone, no rebuild, and
    // the caller can detect "unchanged" with a pointer compare instead of a deep `PartialEq`.
    if !stmt_mentions(stmt, old_name) {
        return stmt;
    }
    /// Rename an expression **by reference**: statement and contract nodes hold arena
    /// references now, and `replace_ident_in_expr` already returns the original pointer when
    /// nothing beneath changed.  This used to clone unconditionally, which allocated and
    /// defeated the renamer's sharing contract.
    fn go_expr<'a>(
        arena: &crate::arena::SyncArena<'a>,
        e: &'a Expr<'a>,
        old: Symbol,
        new: Symbol,
    ) -> &'a Expr<'a> {
        replace_ident_in_expr(arena, e, old, new)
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
    let renamed = match stmt {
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
                .map(|ss| rewrite_block(arena, ss, old_name, new_name)),
            span: *span,
            attributes: attributes.clone(),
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
            then_branch: rewrite_block(arena, then_branch, old_name, new_name),
            else_branch: else_branch
                .as_ref()
                .map(|ss| rewrite_block(arena, ss, old_name, new_name)),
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
                    rewrite_block(arena, then_branch, old_name, new_name)
                },
                else_branch: else_branch
                    .as_ref()
                    .map(|ss| rewrite_block(arena, ss, old_name, new_name)),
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
            body: rewrite_block(arena, body, old_name, new_name),
            invariant: invariant
                .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
            decreases: decreases
                .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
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
                    rewrite_block(arena, body, old_name, new_name)
                },
                invariant: invariant
                    .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
                decreases: decreases
                    .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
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
                    rewrite_block(arena, body, old_name, new_name)
                },
                invariant: invariant
                    .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
                decreases: decreases
                    .map(|e| replace_ident_in_expr(arena, e, old_name, new_name)),
                span: *span,
            }
        }
        Stmt::Loop { label, body, span } => Stmt::Loop {
            label: *label,
            body: rewrite_block(arena, body, old_name, new_name),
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
            body: rewrite_block(arena, body, old_name, new_name),
            propagates: *propagates,
            overrides: *overrides,
            span: *span,
        },
        Stmt::Trigger { name, span } => Stmt::Trigger {
            name: *name,
            span: *span,
        },
        Stmt::Unsafe { body, span } => Stmt::Unsafe {
            body: rewrite_block(arena, body, old_name, new_name),
            span: *span,
        },
        Stmt::GhostVariableDef { inner, span } => Stmt::GhostVariableDef {
            inner: replace_ident_in_stmt(arena, inner, old_name, new_name),
            span: *span,
        },
        Stmt::Isolate {
            attributes,
            body,
            span,
        } => Stmt::Isolate {
            attributes: attributes.clone(),
            body: rewrite_block(arena, body, old_name, new_name),
            span: *span,
        },
        Stmt::Error(span) => Stmt::Error(*span),
    };
    // Something in this statement named the target, so ship the rebuilt node from the arena.
    &*arena.alloc(renamed)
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
            Contract::Requires(e, s) => Contract::Requires(replace_ident_in_expr(arena, e, old, new), *s),
            Contract::Ensures {
                expr,
                span,
                target,
                labels,
            } => Contract::Ensures {
                expr: replace_ident_in_expr(arena, expr, old, new),
                span: *span,
                target: target.clone(),
                labels: labels.clone(),
            },
            Contract::Invariant(e, s) => {
                Contract::Invariant(replace_ident_in_expr(arena, e, old, new), *s)
            }
            Contract::Decreases(e, s) => {
                Contract::Decreases(replace_ident_in_expr(arena, e, old, new), *s)
            }
            Contract::Terminates(e, s) => {
                Contract::Terminates(replace_ident_in_expr(arena, e, old, new), *s)
            }
        }
    }
    fn go_stmts_in_arena<'input>(
        arena: &crate::arena::SyncArena<'input>,
        ss: &'input [&'input Stmt<'input>],
        old: Symbol,
        new: Symbol,
    ) -> &'input [&'input Stmt<'input>] {
        rewrite_block(arena, ss, old, new)
    }
    // ── Type-definition walkers ──────────────────────────────────────────
    //
    // `replace_ident_in_item` promises to rename every occurrence in an item tree, but the
    // `TypeDef`/`TraitDef`/`ImplBlock` arms cloned their subtrees wholesale: struct field
    // defaults, `with default`/`with validate` modifiers, `where`-shorthand invariants, and every
    // trait/impl method body and contract were invisible to the rename — including the exact
    // subtree the where-shorthand desugar conceptually operates on.
    //
    // Scope note: only **expressions** are renamed.  Types are the type namespace (see
    // `replace_ident_in_expr`), so a value rename has no business inside `for_type`,
    // `return_type` or a bound.
    fn go_modifier<'a>(
        arena: &crate::arena::SyncArena<'a>,
        m: &TypeModifier<'a>,
        old: Symbol,
        new: Symbol,
    ) -> TypeModifier<'a> {
        match m {
            TypeModifier::Overflow(p) => TypeModifier::Overflow(*p),
            TypeModifier::NoDefault => TypeModifier::NoDefault,
            TypeModifier::Default(e) => {
                TypeModifier::Default(replace_ident_in_expr(arena, e, old, new).clone())
            }
            TypeModifier::Validate(e) => {
                TypeModifier::Validate(replace_ident_in_expr(arena, e, old, new).clone())
            }
        }
    }
    fn go_modifiers<'a>(
        arena: &crate::arena::SyncArena<'a>,
        ms: &'a [TypeModifier<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [TypeModifier<'a>] {
        let mapped: Vec<TypeModifier<'a>> =
            ms.iter().map(|m| go_modifier(arena, m, old, new)).collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_param<'a>(
        arena: &crate::arena::SyncArena<'a>,
        p: &Param<'a>,
        old: Symbol,
        new: Symbol,
    ) -> Param<'a> {
        Param {
            name: p.name,
            ty: p.ty.clone(),
            default: p
                .default
                .as_ref()
                .map(|e| replace_ident_in_expr(arena, e, old, new).clone()),
            span: p.span,
        }
    }
    fn go_params<'a>(
        arena: &crate::arena::SyncArena<'a>,
        ps: &'a [Param<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [Param<'a>] {
        let mapped: Vec<Param<'a>> = ps.iter().map(|p| go_param(arena, p, old, new)).collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_type_params<'a>(
        arena: &crate::arena::SyncArena<'a>,
        tps: &'a [TypeParam<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [TypeParam<'a>] {
        let mapped: Vec<TypeParam<'a>> = tps
            .iter()
            .map(|tp| TypeParam {
                name: tp.name,
                bounds: tp.bounds,
                kind: match tp.kind {
                    TypeParamKind::Const { ty, default } => TypeParamKind::Const {
                        ty: ty.clone(),
                        default: default.map(|e| {
                            &*arena.alloc(replace_ident_in_expr(arena, e, old, new).clone())
                        }),
                    },
                    TypeParamKind::Ghost { ty } => TypeParamKind::Ghost { ty: ty.clone() },
                    TypeParamKind::Type => TypeParamKind::Type,
                    TypeParamKind::Lifetime => TypeParamKind::Lifetime,
                },
                span: tp.span,
            })
            .collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_contract_slice<'a>(
        arena: &crate::arena::SyncArena<'a>,
        cs: &'a [Contract<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [Contract<'a>] {
        let mapped: Vec<Contract<'a>> = cs
            .iter()
            .map(|c| go_contract(arena, c, old, new))
            .collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_contract_vec<'a>(
        arena: &crate::arena::SyncArena<'a>,
        cs: &[Contract<'a>],
        old: Symbol,
        new: Symbol,
    ) -> Vec<Contract<'a>> {
        cs.iter().map(|c| go_contract(arena, c, old, new)).collect()
    }
    fn go_struct_fields<'a>(
        arena: &crate::arena::SyncArena<'a>,
        fs: &'a [StructField<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [StructField<'a>] {
        let mapped: Vec<StructField<'a>> = fs
            .iter()
            .map(|f| StructField {
                name: f.name,
                ty: f.ty.clone(),
                default: f
                    .default
                    .as_ref()
                    .map(|e| replace_ident_in_expr(arena, e, old, new).clone()),
                span: f.span,
            })
            .collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_variants<'a>(
        arena: &crate::arena::SyncArena<'a>,
        vs: &'a [EnumVariant<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [EnumVariant<'a>] {
        // Variant names and `eq_spec`/`exists_params` are type- and variant-namespace data; only
        // the variant's modifiers (which some forms carry as a payload type) could hold
        // expressions, and a payload is a `Type`.  So a value rename leaves variants alone —
        // the same rule the expression renamer applies to `EnumLit`.
        let _ = (old, new);
        vs
    }
    fn go_trait_methods<'a>(
        arena: &crate::arena::SyncArena<'a>,
        ms: &'a [TraitMethod<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [TraitMethod<'a>] {
        let mapped: Vec<TraitMethod<'a>> = ms
            .iter()
            .map(|m| TraitMethod {
                name: m.name,
                type_params: m.type_params.clone(),
                attributes: m.attributes.clone(),
                params: go_params(arena, m.params, old, new),
                return_type: m.return_type.clone(),
                body: m.body.map(|b| rewrite_block(arena, b, old, new)),
                contracts: go_contract_slice(arena, m.contracts, old, new),
                span: m.span,
            })
            .collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_impl_methods<'a>(
        arena: &crate::arena::SyncArena<'a>,
        ms: &'a [ImplMethod<'a>],
        old: Symbol,
        new: Symbol,
    ) -> &'a [ImplMethod<'a>] {
        let mapped: Vec<ImplMethod<'a>> = ms
            .iter()
            .map(|m| ImplMethod {
                name: m.name,
                type_params: m.type_params.clone(),
                attributes: m.attributes.clone(),
                params: go_params(arena, m.params, old, new),
                return_type: m.return_type.clone(),
                contracts: go_contract_vec(arena, &m.contracts, old, new),
                body: m.body.map(|b| rewrite_block(arena, b, old, new)),
                span: m.span,
            })
            .collect();
        arena.alloc_slice_clone(&mapped)
    }
    fn go_definition<'a>(
        arena: &crate::arena::SyncArena<'a>,
        def: &TypeDefinition<'a>,
        old: Symbol,
        new: Symbol,
    ) -> TypeDefinition<'a> {
        match def {
            TypeDefinition::Struct(fields, mods) => TypeDefinition::Struct(
                go_struct_fields(arena, fields, old, new),
                go_modifiers(arena, mods, old, new),
            ),
            TypeDefinition::Enum(variants, missing, mods) => TypeDefinition::Enum(
                go_variants(arena, variants, old, new),
                missing.clone(),
                go_modifiers(arena, mods, old, new),
            ),
            TypeDefinition::TraitDef {
                methods,
                associated_types,
            } => TypeDefinition::TraitDef {
                methods: go_trait_methods(arena, methods, old, new),
                associated_types,
            },
            TypeDefinition::ImplBlock {
                trait_path,
                for_type,
                methods,
            } => TypeDefinition::ImplBlock {
                trait_path: *trait_path,
                for_type: for_type.clone(),
                methods: go_impl_methods(arena, methods, old, new),
            },
            TypeDefinition::Constraint(preds) => TypeDefinition::Constraint(preds),
            TypeDefinition::Alias(ty, mods) => {
                TypeDefinition::Alias(ty.clone(), go_modifiers(arena, mods, old, new))
            }
            TypeDefinition::Opaque(ty, mods) => {
                TypeDefinition::Opaque(ty.clone(), go_modifiers(arena, mods, old, new))
            }
        }
    }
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
            is_comptime,
            is_async,
            is_pub,
        } => {
            // The item's own name is a binder as well: renaming `value` in
            // `def value() { value() }` used to rewrite the recursive call while keeping the
            // name, pointing the call at a binding that does not exist.
            let shadowed = *name == old_name || params.iter().any(|p| p.name == old_name);
            arena.alloc(Item::FunctionDef {
                span: *span,
                attributes: attributes.clone(),
                contracts: if shadowed {
                    // A contract quotes the parameters it constrains
                    // (`requires value > 0`), so a shadowing parameter means
                    // those occurrences refer to the parameter, not to the
                    // renamed outer binding.
                    contracts.clone()
                } else {
                    let mapped: Vec<Contract<'input>> = contracts
                        .iter()
                        .map(|c| go_contract(arena, c, old_name, new_name))
                        .collect();
                    arena.alloc_slice_clone(&mapped)
                },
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
                is_pub: *is_pub,
            })
        }
        Item::TypeDef {
            span,
            attributes,
            name,
            params,
            definition,
            contracts,
            is_pub,
        } => {
            // An item's own name is a binder.  When it *is* the rename target, the body and
            // contracts keep referring to it: renaming a recursive call while the name stays would
            // point at a binding that does not exist.  (The previous behaviour was a silent third
            // option — keep the name, rename the body.)
            let shadowed = *name == old_name;
            arena.alloc(Item::TypeDef {
                span: *span,
                attributes: attributes.clone(),
                name: *name,
                params: params.clone(),
                definition: if shadowed {
                    definition.clone()
                } else {
                    go_definition(arena, definition, old_name, new_name)
                },
                contracts: if shadowed {
                    contracts.clone()
                } else {
                    go_contract_slice(arena, contracts, old_name, new_name)
                },
                is_pub: *is_pub,
            })
        }
        Item::TraitDef {
            span,
            attributes,
            name,
            type_params,
            super_traits,
            where_clause,
            methods,
            associated_types,
            is_pub,
        } => {
            let shadowed = *name == old_name;
            arena.alloc(Item::TraitDef {
                span: *span,
                attributes: attributes.clone(),
                name: *name,
                type_params: go_type_params(arena, type_params, old_name, new_name),
                super_traits: super_traits.clone(),
                where_clause: where_clause.clone(),
                methods: if shadowed {
                    methods.clone()
                } else {
                    go_trait_methods(arena, methods, old_name, new_name)
                },
                associated_types: associated_types.clone(),
                is_pub: *is_pub,
            })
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
        } => arena.alloc(Item::ImplBlock {
            span: *span,
            attributes: attributes.clone(),
            trait_path: trait_path.clone(),
            for_type: for_type.clone(),
            methods: go_impl_methods(arena, methods, old_name, new_name),
            associated_types: associated_types.clone(),
            where_clause: where_clause.clone(),
            // Const-generic defaults are expressions, so a value rename reaches them.
            type_params: go_type_params(arena, type_params, old_name, new_name),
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
            is_pub,
        } => arena.alloc(Item::ExternFunction {
            abi: abi.clone(),
            name: *name,
            params: params.clone(),
            return_type: return_type.clone(),
            span: *span,
            attributes: attributes.clone(),
            is_pub: *is_pub,
        }),
        Item::Constraint {
            name,
            params,
            predicates,
            span,
            is_pub,
        } => arena.alloc(Item::Constraint {
            name: *name,
            params: params.clone(),
            predicates: predicates.clone(),
            span: *span,
            is_pub: *is_pub,
        }),
        Item::Edition(s, span) => arena.alloc(Item::Edition(s.clone(), *span)),
        Item::Const {
            span,
            attributes,
            name,
            ty,
            value,
            is_pub,
        } => {
            let shadowed = *name == old_name;
            arena.alloc(Item::Const {
                span: *span,
                attributes: attributes.clone(),
                name: *name,
                ty,
                value: if shadowed {
                    *value
                } else {
                    replace_ident_in_expr(arena, *value, old_name, new_name)
                },
                is_pub: *is_pub,
            })
        }
        Item::Static {
            span,
            attributes,
            name,
            ty,
            value,
            is_pub,
        } => {
            let shadowed = *name == old_name;
            arena.alloc(Item::Static {
                span: *span,
                attributes: attributes.clone(),
                name: *name,
                ty,
                value: if shadowed {
                    *value
                } else {
                    value.map(|v| replace_ident_in_expr(arena, v, old_name, new_name))
                },
                is_pub: *is_pub,
            })
        }
        Item::LayoutDef {
            name,
            attributes,
            span,
            is_pub,
        } => arena.alloc(Item::LayoutDef {
            name: *name,
            attributes: attributes.clone(),
            span: *span,
            is_pub: *is_pub,
        }),
        Item::ComptimeBlock {
            captures,
            trusted,
            attributes,
            body,
            span,
        } => {
            // A capture named `old` binds inside the body: rewriting it would rebind free
            // variables to the outer entity.  The closure arm already checks its params; this
            // arm was missed when that check was added.
            let shadowed = captures.iter().any(|(sym, _)| *sym == old_name);
            arena.alloc(Item::ComptimeBlock {
                captures: captures.clone(),
                trusted: *trusted,
                attributes: attributes.clone(),
                body: if shadowed {
                    body
                } else {
                    go_stmts_in_arena(arena, body, old_name, new_name)
                },
                span: *span,
            })
        }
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

    fn stmts_has_ident(ss: &[&Stmt<'_>], name: Symbol) -> bool {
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

    #[derive(Default)]
    struct ShapeCounter {
        segments: usize,
        fields: usize,
        captures: usize,
        labels: usize,
    }

    impl<'ast, 'input> Visitor<'ast, 'input> for ShapeCounter {
        fn visit_path_segment(&mut self, _n: Symbol, _s: &'ast Span) {
            self.segments += 1;
        }
        fn visit_field_name(&mut self, _n: Symbol, _s: &'ast Span) {
            self.fields += 1;
        }
        fn visit_capture(&mut self, _c: &'ast Capture) {
            self.captures += 1;
        }
        fn visit_label(&mut self, _n: Symbol, _s: &'ast Span) {
            self.labels += 1;
        }
    }

    /// The kitchen-sink shapes that used to be invisible: supertraits, default
    /// method bodies, path segments and struct-literal field names.
    #[test]
    fn walker_sees_paths_supertraits_and_default_bodies() {
        let (prog, _) = parse_program(
            "trait T: Base { def f(self) -> Int { self } } \
             def g() -> A::B { set x = Point { y = 1 }; x }",
        );
        let mut v = ShapeCounter::default();
        for item in &prog.items {
            walk_item(&mut v, item);
        }
        assert!(
            v.segments >= 4,
            "supertrait, return path and struct path must be visible: segments={}",
            v.segments
        );
        assert!(
            v.fields >= 1,
            "struct-literal field names must be visible: fields={}",
            v.fields
        );
    }

    /// Pointer sharing: an unchanged sibling subtree is returned as the
    /// original arena node, not rebuilt.
    #[test]
    fn rename_shares_unchanged_subtree() {
        let (stmt, arena) =
            first_fn_stmt("def f() { set x = value + (2 + 3); }");
        let Stmt::VariableDef { value: Some(e), .. } = &stmt else {
            panic!("expected VariableDef");
        };
        let Expr::BinaryOp { right, .. } = e else {
            panic!("expected BinaryOp");
        };
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let out = replace_ident_in_expr(arena, e, old, new);
        let Expr::BinaryOp { right: nr, .. } = out else {
            panic!("expected BinaryOp after rename");
        };
        assert!(
            std::ptr::eq(*nr, *right),
            "the unchanged `(2 + 3)` subtree must be shared, not rebuilt"
        );
    }

    /// A body with no occurrence of the renamed identifier is returned as the
    /// original arena slice, not rebuilt.
    #[test]
    fn rename_shares_unchanged_block() {
        let (prog, arena) = parse_program("def f() { set x = 1; set y = 2; }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let (
            Item::FunctionDef {
                body: Some(body), ..
            },
            Item::FunctionDef {
                body: Some(orig), ..
            },
        ) = (&renamed, &prog.items[0])
        else {
            panic!("expected function definitions with bodies");
        };
        assert!(
            std::ptr::eq(*body, *orig),
            "an unchanged body must share the original slice"
        );
    }

    /// A rename that matches nothing returns the **same** statement nodes by pointer, and one that
    /// matches a single statement shares every sibling.  That is what makes an unrelated rename
    /// O(statements) pointer compares instead of a deep rebuild plus a deep structural compare.
    #[test]
    fn rename_shares_unchanged_statements_by_pointer() {
        let (prog, arena) = parse_program("def f() { set x = 1; set y = 2; }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let (
            Item::FunctionDef {
                body: Some(body), ..
            },
            Item::FunctionDef {
                body: Some(orig), ..
            },
        ) = (&renamed, &prog.items[0])
        else {
            panic!("expected function definitions with bodies");
        };
        assert_eq!(body.len(), orig.len());
        for (a, b) in body.iter().zip(orig.iter()) {
            assert!(
                std::ptr::eq(*a, *b),
                "an untouched statement must be returned as the same node"
            );
        }
        // And the whole slice is the original allocation.
        assert!(std::ptr::eq(*body as *const _ as *const u8, *orig as *const _ as *const u8));
    }

    /// A block binding shadows the rename target for the REST of the block, in
    /// a function body (the path that used to map statements with no scope).
    #[test]
    fn test_replace_ident_function_body_respects_shadowing() {
        let (prog, arena) = parse_program("def f() { set value = 1; value }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let Item::FunctionDef {
            body: Some(body), ..
        } = renamed
        else {
            panic!("expected a function definition");
        };
        assert!(
            stmts_has_ident(body, old),
            "the local `value` must survive"
        );
        assert!(
            !stmts_has_ident(body, new),
            "a shadowed binding must not rename the rest of the block"
        );
    }

    /// A block-level item binder (`def value() {}`) shadows too.
    #[test]
    /// The item rename used to clone type definitions wholesale, so a `with default` expression,
    /// a struct field default and every trait/impl method body were invisible to it — including
    /// the subtree the where-shorthand desugar conceptually operates on.
    #[test]
    fn rename_reaches_type_definition_expressions() {
        let (prog, arena) = parse_program("type T = Int<32> with default = value;");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let Item::TypeDef { definition, .. } = renamed else {
            panic!("expected a type definition");
        };
        let TypeDefinition::Alias(_, mods) = definition else {
            panic!("expected an alias, got {definition:?}");
        };
        assert!(
            mods.iter()
                .any(|m| matches!(m, TypeModifier::Default(e) if expr_has_ident(e, new))),
            "a `with default` expression must be renamed: {mods:?}"
        );
    }

    /// An item's own name is a binder: renaming `value` in `def value() { value() }` must leave the
    /// recursive call alone, since the name is what keeps referring to it.
    #[test]
    fn rename_treats_an_items_own_name_as_a_binder() {
        let (prog, arena) = parse_program("def value() { value() }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let Item::FunctionDef { name, body, .. } = renamed else {
            panic!("expected a function definition");
        };
        assert_eq!(*name, old);
        assert!(
            !stmts_has_ident(body.expect("a body"), new),
            "a self-name binder keeps its own body"
        );
    }

    /// The rename touches **only** value-namespace use sites.  A field name, an enum variant and a
    /// type path that merely share the target's spelling must survive: rewriting them produced
    /// `p._where_1`, `Helper::_where_1(x)` and `_where_1::f(x)` — references the user never wrote,
    /// surfacing later as unresolvable-name errors pointing at correct code.
    #[test]
    fn rename_touches_only_the_value_namespace() {
        let (stmt, arena) = first_fn_stmt("def f() { let r = Helper::value(p.value); }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_stmt(arena, &stmt, old, new);
        let Stmt::VariableDef {
            value: Some(v), ..
        } = renamed
        else {
            panic!("expected a variable definition with an initializer");
        };
        let Expr::EnumLit {
            path,
            variant,
            payload,
            ..
        } = v
        else {
            panic!("expected an enum-literal construction, got {v:?}");
        };
        assert_eq!(*variant, old, "an enum variant must not be renamed");
        assert!(
            path.iter().all(|s| *s != new),
            "a type path must not be renamed: {path:?}"
        );
        // `value` is an arena reference now, so the payload arrives as `&Option<&Expr>`.
        let payload = payload.as_ref().expect("the construction carries a payload");
        let Expr::FieldAccess { field, .. } = payload else {
            panic!("expected a field access as the payload");
        };
        assert_eq!(*field, old, "a field name must not be renamed");
    }

    fn test_replace_ident_block_item_binder_shadows() {
        let (prog, arena) = parse_program("def f() { def value() {} value() }");
        let old = Symbol::intern("value");
        let new = Symbol::intern("_where_1");
        let renamed = replace_ident_in_item(arena, &prog.items[0], old, new);
        let Item::FunctionDef {
            body: Some(body), ..
        } = renamed
        else {
            panic!("expected a function definition");
        };
        assert!(
            !stmts_has_ident(body, new),
            "a block-level item binder must shadow the rest of the block"
        );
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
