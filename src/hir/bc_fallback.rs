//! Narrow, sound Borrow Calculus fallback for Polonius borrow errors.
//!
//! The fallback runs only after the Polonius rules report borrow errors.  It
//! returns `Accepted` only when the complete HIR function body is modeled by
//! the BC evaluator; any unsupported node returns `Unsupported`, leaving the
//! Polonius diagnostics untouched.  This is deliberately fail-closed rather
//! than a heuristic pattern match.
//!
//! Frontend discipline: preserve lifetime/type information rather than
//! erasing it, because every fact verified statically removes a runtime
//! check (and makes the program faster).  BC type inference consumes the
//! preserved `TypeData::Adt` lifetime arguments; the upstream mechanized
//! soundness development is https://github.com/AeneasVerif/borrow-calculus.

use crate::ast::{UnaryOp, WhereClause};
use crate::hir::hir::{HirExpr, HirMatchArm, HirParam, HirPattern, HirStmt};
use crate::hir::types::{TypeContext, TypeId};
use crate::mir::bc::{
    BcBorrowKind, BcError, BcLifetime, BcPlace, BcState, BcType, lower_type,
};
use crate::symbol::Symbol;
use rustc_hash::FxHashMap;

#[cfg(all(test, not(feature = "shuttle")))]
pub(crate) static BC_FALLBACK_ACCEPTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(all(test, not(feature = "shuttle")))]
pub(crate) static BC_FALLBACK_CALLED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(all(test, not(feature = "shuttle")))]
static BC_FORCE_FALLBACK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(all(test, not(feature = "shuttle")))]
pub(crate) fn set_force_fallback(v: bool) {
    BC_FORCE_FALLBACK.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn force_fallback_enabled() -> bool {
    #[cfg(all(test, not(feature = "shuttle")))]
    {
        BC_FORCE_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(all(test, not(feature = "shuttle"))))]
    {
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BcFallback {
    Accepted,
    Rejected(String),
    Unsupported(&'static str),
}

enum EvalErr {
    Unsupported(&'static str),
    Rejected(String),
}

impl From<BcError> for EvalErr {
    fn from(e: BcError) -> Self {
        match e {
            BcError::CannotAssignToLoan { .. }
            | BcError::NotForgettable { .. }
            | BcError::TypeMismatch(_)
            | BcError::MissingField { .. }
            | BcError::MissingVariant { .. } => EvalErr::Rejected(e.to_string()),
            BcError::MissingLocal(_) | BcError::MissingAdt(_) | BcError::CannotDeref(_) => {
                EvalErr::Unsupported("BC place/type not modeled")
            }
        }
    }
}

struct Evaluator<'a, 'input> {
    ctx: &'a TypeContext<'input>,
    state: BcState,
    env: FxHashMap<Symbol, BcPlace>,
    return_ty: Option<BcType>,
    returned: bool,
    next_fresh: u32,
}

pub fn check_function<'input>(
    ctx: &TypeContext<'input>,
    params: &[HirParam<'input>],
    return_ty: Option<TypeId>,
    where_clause: Option<&WhereClause<'input>>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
) -> BcFallback {
    #[cfg(all(test, not(feature = "shuttle")))]
    BC_FALLBACK_CALLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !finally.is_empty() {
        return BcFallback::Unsupported("finally block");
    }
    let mut state = BcState::default();
    let mut env: FxHashMap<Symbol, BcPlace> = FxHashMap::default();
    for (lt, outlives) in where_clause
        .map(|w| w.lifetime_outlives)
        .unwrap_or(&[])
    {
        for bound in outlives.iter() {
            state.constraints.add(
                BcLifetime::Named(*lt),
                BcLifetime::Named(*bound),
            );
        }
    }
    // Nested-reference implied bounds: `&'a &'b T` implies `'b: 'a`.
    for p in params {
        add_nested_lifetime_bounds(ctx, p.ty, &mut state, 0);
    }
    if let Some(rt) = return_ty {
        add_nested_lifetime_bounds(ctx, rt, &mut state, 0);
    }
    for p in params {
        let ty = lower_type(ctx, p.ty);
        let place = BcPlace::new(p.name);
        env.insert(p.name, place.clone());
        state.set_local(p.name, ty);
    }
    let ret = return_ty.map(|t| lower_type(ctx, t));
    let mut eval = Evaluator {
        ctx,
        state,
        env,
        return_ty: ret,
        returned: false,
        next_fresh: 0,
    };
    let outcome = match eval.eval_stmts(body) {
        Ok(()) => {
            if !eval.returned {
                if let Some(ret) = &eval.return_ty {
                    if *ret != BcType::Unit {
                        return BcFallback::Rejected(
                            "function body has no modeled return value".to_string(),
                        );
                    }
                }
            }
            match eval.state.check_exit_forgettable() {
                Ok(()) => {
                    #[cfg(all(test, not(feature = "shuttle")))]
                    BC_FALLBACK_ACCEPTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    BcFallback::Accepted
                }
                Err(e) => BcFallback::Rejected(e.to_string()),
            }
        }
        Err(EvalErr::Unsupported(reason)) => BcFallback::Unsupported(reason),
        Err(EvalErr::Rejected(reason)) => BcFallback::Rejected(reason),
    };
    outcome
}

fn add_nested_lifetime_bounds<'input>(
    ctx: &TypeContext<'input>,
    ty: TypeId,
    state: &mut BcState,
    depth: usize,
) {
    if depth > 32 {
        return;
    }
    let resolved = ctx.resolve_binding(ty);
    match ctx.get(resolved) {
        crate::hir::types::TypeData::Ref {
            ty: inner,
            lifetime,
            ..
        } => {
            // Collect nested reference lifetimes under this reference.
            let mut nested = Vec::new();
            collect_ref_lifetimes(ctx, *inner, &mut nested, depth + 1);
            if let Some(outer) = lifetime {
                for inner_lt in nested {
                    state
                        .constraints
                        .add(BcLifetime::Named(inner_lt), BcLifetime::Named(*outer));
                }
            }
            add_nested_lifetime_bounds(ctx, *inner, state, depth + 1);
        }
        _ => {
            crate::hir::types::visit_type_children(resolved, ctx, &mut |child| {
                add_nested_lifetime_bounds(ctx, child, state, depth + 1);
            });
        }
    }
}

fn collect_ref_lifetimes<'input>(
    ctx: &TypeContext<'input>,
    ty: TypeId,
    out: &mut Vec<Symbol>,
    depth: usize,
) {
    if depth > 32 {
        return;
    }
    let resolved = ctx.resolve_binding(ty);
    if let crate::hir::types::TypeData::Ref { lifetime, ty: inner, .. } = ctx.get(resolved)
    {
        if let Some(lt) = lifetime {
            out.push(*lt);
        }
        collect_ref_lifetimes(ctx, *inner, out, depth + 1);
    } else {
        crate::hir::types::visit_type_children(resolved, ctx, &mut |child| {
            collect_ref_lifetimes(ctx, child, out, depth + 1);
        });
    }
}

impl<'a, 'input> Evaluator<'a, 'input> {
    fn freshen_value_type(&mut self, ty: BcType) -> BcType {
        let old = match &ty {
            BcType::Adt { lifetimes, .. } => lifetimes.clone(),
            _ => return ty,
        };
        let mut out = ty;
        for lt in old {
            if matches!(lt, BcLifetime::Named(_)) {
                let fresh = BcLifetime::named(&format!("$bc_fresh_{}", self.next_fresh));
                self.next_fresh = self.next_fresh.wrapping_add(1);
                out = out.subst_lifetime(lt, fresh);
            }
        }
        out
    }

    fn eval_stmts(&mut self, stmts: &[HirStmt<'input>]) -> Result<(), EvalErr> {
        for stmt in stmts {
            self.eval_stmt(stmt)?;
        }
        Ok(())
    }

    fn eval_stmt(&mut self, stmt: &HirStmt<'input>) -> Result<(), EvalErr> {
        match stmt {
            HirStmt::VariableDef {
                name, value, ty, ..
            } => {
                let Some(name) = name else {
                    return Err(EvalErr::Unsupported("pattern-only let"));
                };
                let declared_ty = lower_type(self.ctx, *ty);
                let val_ty = if let Some(value) = value {
                    let actual = self.eval_expr(value)?;
                    if self.state.is_subtype(&actual, &declared_ty) {
                        declared_ty
                    } else if matches!((&actual, &declared_ty), (BcType::Adt { .. }, BcType::Adt { .. }))
                        && self.state.flow_subtype(&actual, &declared_ty)
                    {
                        declared_ty
                    } else {
                        actual
                    }
                } else {
                    declared_ty
                };
                self.env.insert(*name, BcPlace::new(*name));
                self.state.set_local(*name, val_ty);
            }
            HirStmt::Assign {
                target, op, value, ..
            } => {
                if op.is_some() {
                    return Err(EvalErr::Unsupported("compound assignment"));
                }
                let ty = self.eval_expr(value)?;
                let place = self.expr_place(target)?;
                let expected = self.state.place_type(&place)?;
                if !self.state.is_subtype(&ty, &expected)
                    && matches!((&ty, &expected), (BcType::Adt { .. }, BcType::Adt { .. }))
                {
                    if !self.state.flow_subtype(&ty, &expected) {
                        return Err(EvalErr::Rejected(format!(
                            "assignment type mismatch: {ty:?} is not a subtype of {expected:?}"
                        )));
                    }
                    self.state.update_place(&place, expected)?;
                } else {
                    let _ = self.state.assign(&place, ty)?;
                }
            }
            HirStmt::Expression(expr) => {
                let _ = self.eval_expr(expr)?;
            }
            HirStmt::Return { value, .. } => {
                let ty = if let Some(value) = value {
                    self.eval_expr(value)?
                } else {
                    BcType::Unit
                };
                if let Some(ret) = &self.return_ty {
                    if !self.state.flow_subtype(&ty, ret) {
                        return Err(EvalErr::Rejected(format!(
                            "return type {ty:?} is not a subtype of signature {ret:?}"
                        )));
                    }
                }
                self.returned = true;
            }
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let _ = self.eval_expr(cond)?;
                let base = self.state.clone();
                self.state = base.clone();
                self.eval_stmts(then_branch)?;
                let then_state = self.state.clone();
                self.state = base;
                if let Some(else_branch) = else_branch {
                    self.eval_stmts(else_branch)?;
                }
                let else_state = self.state.clone();
                self.state = then_state.join(&else_state)?;
            }
            HirStmt::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                let scrut_place = self.expr_place(scrutinee)?;
                let base = self.state.clone();
                self.state = base.clone();
                self.bind_pattern(pattern, &scrut_place)?;
                self.eval_stmts(then_branch)?;
                let then_state = self.state.clone();
                self.state = base;
                if let Some(else_branch) = else_branch {
                    self.eval_stmts(else_branch)?;
                }
                let else_state = self.state.clone();
                self.state = then_state.join(&else_state)?;
            }
            HirStmt::Stripped { .. } => {}
            _ => return Err(EvalErr::Unsupported("HIR statement form")),
        }
        Ok(())
    }

    fn expr_place(&mut self, expr: &HirExpr<'input>) -> Result<BcPlace, EvalErr> {
        match expr {
            HirExpr::Ident(name, _, _) => self
                .env
                .get(name)
                .cloned()
                .ok_or(EvalErr::Unsupported("non-local identifier place")),
            HirExpr::TypeAnnotated { expr, .. } => self.expr_place(expr),
            HirExpr::FieldAccess { base, field, .. } => {
                let p = self.expr_place(base)?;
                Ok(p.field(*field))
            }
            HirExpr::UnaryOp {
                op: UnaryOp::Deref,
                expr,
                ..
            } => {
                let p = self.expr_place(expr)?;
                Ok(p.deref())
            }
            _ => Err(EvalErr::Unsupported("expression is not a modeled place")),
        }
    }

    fn eval_expr(&mut self, expr: &HirExpr<'input>) -> Result<BcType, EvalErr> {
        match expr {
            HirExpr::Literal(_, ty, _) => Ok(lower_type(self.ctx, *ty)),
            HirExpr::Ident(name, _, _) => {
                let place = self
                    .env
                    .get(name)
                    .cloned()
                    .ok_or(EvalErr::Unsupported("non-local identifier value"))?;
                self.state.place_type(&place).map_err(EvalErr::from)
            }
            HirExpr::TypeAnnotated { expr, .. } => self.eval_expr(expr),
            HirExpr::Move(inner, _, _) => {
                if let Ok(place) = self.expr_place(inner) {
                    let ty = self.state.place_type(&place)?;
                    self.state.update_place(&place, BcType::Bottom)?;
                    Ok(ty)
                } else {
                    self.eval_expr(inner)
                }
            }
            HirExpr::UnaryOp { op, expr, ty, .. } => match op {
                UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Ro => {
                    let place = self.expr_place(expr)?;
                    let target = lower_type(self.ctx, *ty);
                    let lifetime = match &target {
                        BcType::Borrow { lifetime, .. } => *lifetime,
                        _ => BcLifetime::named("elided"),
                    };
                    let kind = match op {
                        UnaryOp::RefMut => BcBorrowKind::Mut,
                        _ => BcBorrowKind::Shared,
                    };
                    let borrow = self.state.borrow(
                        &place,
                        lifetime,
                        lifetime,
                        kind,
                        None,
                    )?;
                    Ok(borrow)
                }
                UnaryOp::Deref => {
                    let place = self.expr_place(expr)?.deref();
                    Ok(self.state.place_type(&place)?)
                }
                _ => {
                    let _ = self.eval_expr(expr)?;
                    Ok(lower_type(self.ctx, *ty))
                }
            },
            HirExpr::FieldAccess { base, field, .. } => {
                let p = self.expr_place(base)?;
                let p = p.field(*field);
                Ok(self.state.place_type(&p)?)
            }
            HirExpr::BinaryOp {
                left, right, ty, ..
            } => {
                let _ = self.eval_expr(left)?;
                let _ = self.eval_expr(right)?;
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::Tuple(elems, ty, _) => {
                for e in elems {
                    let _ = self.eval_expr(e)?;
                }
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::StructLit { fields, ty, .. } => {
                for (_, e) in fields {
                    let _ = self.eval_expr(e)?;
                }
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::EnumLit {
                payload,
                variant,
                ty,
                ..
            } => {
                if let Some(payload) = payload {
                    let _ = self.eval_expr(payload)?;
                }
                let mut base = lower_type(self.ctx, *ty);
                if let BcType::Adt { variant: v, .. } = &mut base {
                    *v = Some(*variant);
                }
                Ok(base)
            }
            HirExpr::Call {
                callee,
                args,
                ty,
                call_kind,
                ..
            } => {
                // Only zero-argument direct calls are modeled: they cannot
                // alias caller places through arguments.  The callee itself
                // is checked separately by the compiler.
                if !args.is_empty() || !matches!(callee.as_ref(), HirExpr::Ident(_, _, _)) {
                    return Err(EvalErr::Unsupported("call with arguments"));
                }
                let _ = call_kind;
                let ty = lower_type(self.ctx, *ty);
                Ok(self.freshen_value_type(ty))
            }
            HirExpr::If {
                cond,
                then_branch,
                else_branch,
                ty,
                ..
            } => {
                let _ = self.eval_expr(cond)?;
                let base = self.state.clone();
                self.eval_stmts(then_branch)?;
                let then_state = self.state.clone();
                self.state = base;
                if let Some(else_branch) = else_branch {
                    self.eval_stmts(else_branch)?;
                }
                let else_state = self.state.clone();
                self.state = then_state.join(&else_state)?;
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                ty,
                ..
            } => {
                let scrut_place = self.expr_place(scrutinee)?;
                let base = self.state.clone();
                self.bind_pattern(pattern, &scrut_place)?;
                self.eval_stmts(then_branch)?;
                let then_state = self.state.clone();
                self.state = base;
                if let Some(else_branch) = else_branch {
                    self.eval_stmts(else_branch)?;
                }
                let else_state = self.state.clone();
                self.state = then_state.join(&else_state)?;
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::Match {
                scrutinee,
                arms,
                ty,
                ..
            } => {
                let scrut_place = self.expr_place(scrutinee)?;
                self.eval_match_arms(&scrut_place, arms)?;
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::Block(stmts, ty, _) => {
                self.eval_stmts(stmts)?;
                Ok(lower_type(self.ctx, *ty))
            }
            HirExpr::Return { value, ty, .. } => {
                let v = self.eval_expr(value)?;
                if let Some(ret) = &self.return_ty {
                    if !self.state.flow_subtype(&v, ret) {
                        return Err(EvalErr::Rejected(format!(
                            "return {v:?} is not a subtype of {ret:?}"
                        )));
                    }
                }
                self.returned = true;
                Ok(lower_type(self.ctx, *ty))
            }
            _ => Err(EvalErr::Unsupported("HIR expression form")),
        }
    }

    fn eval_match_arms(
        &mut self,
        scrut_place: &BcPlace,
        arms: &[HirMatchArm<'input>],
    ) -> Result<(), EvalErr> {
        if arms.is_empty() {
            return Err(EvalErr::Unsupported("empty match"));
        }
        let base = self.state.clone();
        let mut joined: Option<BcState> = None;
        for arm in arms {
            if arm.guard.is_some() {
                return Err(EvalErr::Unsupported("match guard"));
            }
            self.state = base.clone();
            self.bind_pattern(&arm.pattern, scrut_place)?;
            let _ = self.eval_expr(&arm.body)?;
            let arm_state = self.state.clone();
            joined = Some(match joined {
                Some(prev) => prev.join(&arm_state)?,
                None => arm_state,
            });
        }
        self.state = joined.unwrap_or(base);
        Ok(())
    }

    fn bind_pattern(
        &mut self,
        pattern: &HirPattern<'input>,
        place: &BcPlace,
    ) -> Result<(), EvalErr> {
        match pattern {
            HirPattern::Wildcard(_) => Ok(()),
            HirPattern::Ident(name, _, _) => {
                self.env.insert(*name, place.clone());
                Ok(())
            }
            HirPattern::Tuple(patterns, _) => {
                for (i, p) in patterns.iter().enumerate() {
                    let field = Symbol::intern(&i.to_string());
                    self.bind_pattern(p, &place.clone().field(field))?;
                }
                Ok(())
            }
            HirPattern::Enum {
                variant, inner, ..
            } => {
                let payload_ty = inner
                    .as_ref()
                    .and_then(|p| pattern_type(self.ctx, p))
                    .unwrap_or(BcType::Literal);
                let fields = if inner.is_some() {
                    vec![(Symbol::intern("0"), payload_ty)]
                } else {
                    Vec::new()
                };
                self.state
                    .set_place_variant_fields(place, *variant, fields)?;
                if let Some(inner) = inner {
                    let field_place = place.clone().field(Symbol::intern("0"));
                    self.bind_pattern(inner, &field_place)?;
                }
                Ok(())
            }
            _ => Err(EvalErr::Unsupported("HIR pattern form")),
        }
    }
}

fn pattern_type<'input>(
    ctx: &TypeContext<'input>,
    pattern: &HirPattern<'input>,
) -> Option<BcType> {
    match pattern {
        HirPattern::Ident(_, ty, _) => Some(lower_type(ctx, *ty)),
        HirPattern::Tuple(ps, _) => {
            let mut tys = Vec::new();
            for p in ps {
                tys.push(pattern_type(ctx, p)?);
            }
            Some(BcType::Tuple(tys))
        }
        HirPattern::Enum { inner, .. } => inner.as_ref().and_then(|p| pattern_type(ctx, p)),
        _ => None,
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::checker::tests::{check_source, check_source_keep_hir};
    use std::sync::atomic::Ordering;

    static FALLBACK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn bc_fallback_accepts_mutable_iterator_overwrite_source() {
        let _guard = FALLBACK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let src = "type Pair = struct { a: Int<32>, b: Int<32> }
            def next<'a, 'b>(it: &'a mut &'b mut Pair, y: &'b mut Pair) -> Int<32> {
                let r: &mut Int<32> = &mut (**it).a;
                *it = y;
                return *r;
            }
            def main() -> Int<32> { return 0; }";
        let (_program, errors) = check_source_keep_hir(src);
        assert!(
            errors.is_empty(),
            "the nested overwrite source must type-check before borrow checking: {errors:?}"
        );
        BC_FALLBACK_CALLED.store(0, Ordering::Relaxed);
        BC_FALLBACK_ACCEPTED.store(0, Ordering::Relaxed);
        let result = check_source(src);
        assert!(
            result.is_ok(),
            "mutable iterator overwrite must be accepted by Polonius+BC fallback: {:?}",
            result.err()
        );
        assert!(
            BC_FALLBACK_CALLED.load(Ordering::Relaxed) > 0,
            "the mutable-iterator source must reach the BC fallback after a Polonius error"
        );
        assert!(
            BC_FALLBACK_ACCEPTED.load(Ordering::Relaxed) > 0,
            "the BC fallback must accept the mutable-iterator source"
        );
    }

    #[test]
    fn bc_fallback_accepts_lazy_invariant_branch_moves() {
        let _guard = FALLBACK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let src = "type Invariant = struct { marker: Int<32> }
            type Sum = enum { Left(Invariant), Right(Invariant) }
            def create() -> Invariant { return Invariant { marker = 0 }; }
            def use_it(b: Bool) -> Sum {
                let x = create();
                if b { return Sum::Left(move x); }
                else { return Sum::Right(move x); }
            }
            def main() -> Int<32> { return 0; }";
        BC_FALLBACK_CALLED.store(0, Ordering::Relaxed);
        BC_FALLBACK_ACCEPTED.store(0, Ordering::Relaxed);
        let result = check_source(src);
        assert!(
            result.is_ok(),
            "branch-local move in Invariant-like control flow must be accepted: {:?}",
            result.err()
        );
        // This source is intentionally a control-flow model of BC §3.5; if
        // Polonius already accepts it the BC fallback is not required.
    }

    #[test]
    fn bc_fallback_verifies_branch_lifetimes_per_path() {
        let _guard = FALLBACK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            def create_a<'a>() -> Invariant<'a> { return Invariant { marker = 0 }; }
            def create_b<'b>() -> Invariant<'b> { return Invariant { marker = 0 }; }
            def choose<'a>(condition: Bool) -> Invariant<'a> {
                set mut x: Invariant<'a> = create_a();
                if condition { x = create_b(); } else { x = create_a(); }
                return x;
            }
            def main() -> Int<32> { return 0; }";
        BC_FALLBACK_CALLED.store(0, Ordering::Relaxed);
        BC_FALLBACK_ACCEPTED.store(0, Ordering::Relaxed);
        set_force_fallback(true);
        let result = check_source(src);
        set_force_fallback(false);
        assert!(
            result.is_ok(),
            "each branch assignment must be verified independently: {:?}",
            result.err()
        );
        assert!(BC_FALLBACK_ACCEPTED.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn bc_fallback_accepts_invariant_lifetime_source_with_branch_join() {
        let _guard = FALLBACK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            type Sum<'a, 'b> = enum { Left(Invariant<'a>), Right(Invariant<'b>) }
            def create<'a>() -> Invariant<'a> { return Invariant { marker = 0 }; }
            def use_it<'a, 'b>(b: Bool) -> Sum<'a, 'b> {
                let x = create();
                if b { return Sum::Left(move x); }
                return Sum::Right(move x);
            }
            def main() -> Int<32> { return 0; }";
        BC_FALLBACK_CALLED.store(0, Ordering::Relaxed);
        BC_FALLBACK_ACCEPTED.store(0, Ordering::Relaxed);
        set_force_fallback(true);
        let result = check_source(src);
        set_force_fallback(false);
        assert!(
            result.is_ok(),
            "flow-sensitive invariant lifetimes must be accepted: {:?}",
            result.err()
        );
        assert!(
            BC_FALLBACK_CALLED.load(Ordering::Relaxed) > 0,
            "the invariant source must exercise the BC fallback"
        );
        assert!(
            BC_FALLBACK_ACCEPTED.load(Ordering::Relaxed) > 0,
            "the BC fallback must accept the invariant source"
        );
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod adt_lifetime_tests {
    use super::*;

    #[test]
    fn flow_sensitive_invariant_source_typechecks() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            type Sum<'a, 'b> = enum { Left(Invariant<'a>), Right(Invariant<'b>) }
            def create<'a>() -> Invariant<'a> { return Invariant { marker = 0 }; }
            def use_it<'a, 'b>(b: Bool) -> Sum<'a, 'b> {
                let x = create();
                if b { return Sum::Left(move x); }
                return Sum::Right(move x);
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_ok(),
            "flow-sensitive invariant source must typecheck: {:?}",
            result.err()
        );
    }

    #[test]
    fn invariant_adt_flow_subtype_and_branch_join() {
        let inv = |lt: BcLifetime| BcType::Adt {
            name: Symbol::intern("Invariant"),
            args: Vec::new(),
            lifetimes: vec![lt],
            variant: None,
            fields: Vec::new(),
        };
        let gamma = BcLifetime::named("$bc_fresh_0");
        let a = BcLifetime::named("a");
        let b = BcLifetime::named("b");
        let mut left = BcState::default();
        assert!(left.flow_subtype(&inv(gamma), &inv(a)));
        let mut right = BcState::default();
        assert!(right.flow_subtype(&inv(gamma), &inv(b)));
        let joined = left.join(&right).expect("branches join");
        assert_eq!(joined.constraints.path_count(), 2);
        assert!(joined.constraints.path_reaches(0, gamma, a));
        assert!(joined.constraints.path_reaches(0, a, gamma));
        assert!(joined.constraints.path_reaches(1, gamma, b));
        assert!(joined.constraints.path_reaches(1, b, gamma));
        assert!(
            !joined.constraints.reaches(gamma, a),
            "branch-local equality must not be merged into a global constraint"
        );
        let mut after = joined.clone();
        assert!(
            !after.flow_subtype(&inv(gamma), &inv(a)),
            "using the merged value as Invariant<'a> must fail on the else path that bound gamma to b"
        );
    }

    #[test]
    fn loop_fixpoint_composes_multi_iteration_paths_and_detects_conflict() {
        use crate::hir::types::lifetime::{Lifetime, LifetimeConstraints};
        let fresh = Symbol::intern("$lt_loop_fix");
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        let mut p_a = LifetimeConstraints::default();
        p_a.add(Lifetime::Named(fresh), Lifetime::Named(a));
        p_a.add(Lifetime::Named(a), Lifetime::Named(fresh));
        let mut p_b = LifetimeConstraints::default();
        p_b.add(Lifetime::Named(fresh), Lifetime::Named(b));
        p_b.add(Lifetime::Named(b), Lifetime::Named(fresh));
        let mut body = p_a.clone();
        body.join_paths(&p_b);
        let entry = LifetimeConstraints::default();
        let head = LifetimeConstraints::loop_fixpoint(&entry, &body);
        assert!(
            head.has_path_conflict(),
            "multi-iteration path composition must expose fresh = a and fresh = b on one path"
        );
    }

    #[test]
    fn type_layer_loop_body_constraints_do_not_leak_after_loop() {
        use crate::hir::types::lifetime::Lifetime;
        let mut ctx = TypeContext::new();
        let entry = ctx.lifetime_snapshot();
        let fresh = ctx.fresh_lifetime_symbol();
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        assert!(
            ctx.record_adt_lifetime_obligations(&[Some(fresh)], &[Some(a)])
        );
        let body = ctx.lifetime_snapshot();
        assert!(body.reaches(Lifetime::Named(fresh), Lifetime::Named(a)));
        assert!(
            ctx.lifetime_finish_loop(&entry, &body),
            "single-iteration loop constraints are consistent"
        );
        assert_eq!(
            ctx.lifetime_snapshot(),
            entry,
            "body-only constraints must not leak onto the post-loop path"
        );
        assert!(
            ctx.record_adt_lifetime_obligations(&[Some(fresh)], &[Some(b)]),
            "post-loop use may bind the fresh lifetime to b without a body leak"
        );
    }

    #[test]
    fn while_and_for_loops_preserve_post_loop_lifetime_inference() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            def create<'a>() -> Invariant<'a> { return Invariant { marker = 0 }; }
            def choose_while<'a>(condition: Bool) -> Invariant<'a> {
                let x = create();
                set mut i: Int<32> = 0;
                while i < 1 { i = i + 1; }
                return x;
            }
            def choose_for<'a>() -> Invariant<'a> {
                let y = create();
                for i in 0..1 { let z = i; }
                return y;
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_ok(),
            "loop bodies must not leak lifetime constraints after while/for: {:?}",
            result.err()
        );
    }

    #[test]
    fn loop_body_return_diverges_and_restores_entry_lifetime() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            def create<'a>() -> Invariant<'a> { return Invariant { marker = 0 }; }
            def loop_diverge<'a>() -> Invariant<'a> {
                loop { return create(); }
                return create();
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_ok(),
            "diverging loop body must keep the function's lifetime inference sound: {:?}",
            result.err()
        );
    }

    #[test]
    fn type_layer_branch_lifetime_obligations_are_path_sensitive() {
        use crate::ast::{FileId, Span};
        use crate::hir::types::{AdtKind, DefId, Lifetime, TypeContext, TypeData};
        let def_id = DefId(4242);
        let fresh = Symbol::intern("$lt_branch_test");
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        let inv = |ctx: &mut TypeContext, lt: Symbol| {
            ctx.alloc(TypeData::Adt {
                kind: AdtKind::Struct,
                def_id,
                args: Default::default(),
                lifetimes: smallvec::smallvec![Some(lt)],
            })
        };
        let mut left_ctx = TypeContext::new();
        let left_fresh = inv(&mut left_ctx, fresh);
        let left_a = inv(&mut left_ctx, a);
        assert!(
            left_ctx
                .unify_tracked(left_fresh, left_a, Span::new(FileId::DUMMY, 0, 0))
                .is_ok()
        );
        let then_c = left_ctx.lifetime_snapshot();

        let mut right_ctx = TypeContext::new();
        let right_fresh = inv(&mut right_ctx, fresh);
        let right_b = inv(&mut right_ctx, b);
        assert!(
            right_ctx
                .unify_tracked(right_fresh, right_b, Span::new(FileId::DUMMY, 0, 0))
                .is_ok()
        );
        let else_c = right_ctx.lifetime_snapshot();

        let mut joined = then_c.clone();
        joined.join_paths(&else_c);
        assert_eq!(joined.path_count(), 2);
        assert!(joined.path_reaches(0, Lifetime::Named(fresh), Lifetime::Named(a)));
        assert!(joined.path_reaches(1, Lifetime::Named(fresh), Lifetime::Named(b)));
        assert!(
            !joined.reaches(Lifetime::Named(fresh), Lifetime::Named(a)),
            "then-branch equality must not prove the obligation on the else path"
        );

        let mut after_ctx = TypeContext::new();
        after_ctx.lifetime_restore(joined);
        let after_fresh = inv(&mut after_ctx, fresh);
        let after_a = inv(&mut after_ctx, a);
        assert!(
            after_ctx
                .unify_tracked(after_fresh, after_a, Span::new(FileId::DUMMY, 0, 0))
                .is_err(),
            "using the merged value as Invariant<'a> must conflict on the path bound to 'b"
        );
    }

    #[test]
    fn explicit_invariant_lifetime_mismatch_is_rejected() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            def bad<'a, 'b>(x: Invariant<'a>) -> Invariant<'b> { return x; }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_err(),
            "explicit Invariant<'a> must not unify with Invariant<'b>"
        );
    }

    #[test]
    fn method_call_instantiates_lifetime_parameters() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            type Sum<'a, 'b> = enum { Left(Invariant<'a>), Right(Invariant<'b>) }
            type Maker = struct { marker: Int<32> }
            impl for Maker {
                def create<'a>(&self) -> Invariant<'a> { return Invariant { marker = 0 }; }
            }
            def use_it<'a, 'b>(b: Bool, m: &Maker) -> Sum<'a, 'b> {
                let x = m.create();
                if b { return Sum::Left(move x); }
                return Sum::Right(move x);
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_ok(),
            "method-returned generic lifetimes must be instantiated fresh: {:?}",
            result.err()
        );
    }

    #[test]
    fn method_explicit_lifetime_mismatch_is_rejected() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            type Maker = struct { marker: Int<32> }
            impl for Maker {
                def bad<'a, 'b>(&self, x: Invariant<'a>) -> Invariant<'b> { return x; }
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_err(),
            "method body must also reject explicit Invariant<'a> vs Invariant<'b>"
        );
    }

    #[test]
    fn enum_literal_preserves_explicit_lifetime_mismatch_rejection() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            type Sum<'a, 'b> = enum { Left(Invariant<'a>), Right(Invariant<'b>) }
            def bad<'a, 'b>(x: Invariant<'b>) -> Sum<'a, 'b> {
                return Sum::Left(move x);
            }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_err(),
            "enum literal payload must not erase Invariant<'b> to fit Invariant<'a>"
        );
    }

    #[test]
    fn adt_lifetime_generic_arguments_resolve_and_roundtrip() {
        let src = "type Invariant<'a> = struct { marker: Int<32> }
            def keep<'a>(x: Invariant<'a>) -> Invariant<'a> { return x; }
            def main() -> Int<32> { return 0; }";
        let result = crate::hir::checker::tests::check_source(src);
        assert!(
            result.is_ok(),
            "Adt lifetime arguments must resolve and round-trip: {:?}",
            result.err()
        );
    }
}
