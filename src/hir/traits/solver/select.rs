use crate::ast::FileId;
use crate::hir::infer::{Constraint, InferenceContext, MatchBranchSet};
use crate::hir::symbol::SymbolTable;
use crate::hir::traits::TraitEnv;
use crate::hir::traits::solver::builtins::{BuiltinTrait, BuiltinTraitRegistry};
use crate::hir::traits::solver::delegate::SolverDelegate;
use crate::hir::traits::solver::obligation::{
    BuiltinImplSource, ImplSource, Obligation, ObligationCause, ObligationCauseCode, Predicate,
    ProjectionTy, SolveError,
};
use crate::hir::traits::solver::project::{self, ProjectionCache};
use crate::hir::types::{DefId, TypeContext, TypeData, TypeId};
use crate::symbol::Symbol;

/// The core trait resolution engine.
///
/// Analogous to rustc's `SelectionContext`. Responsible for:
/// 1. Candidate assembly (gathering possible impls/bounds/builtins)
/// 2. Winnowing (removing ambiguous/overlapping candidates)
/// 3. Confirmation (verifying the selected candidate and producing sub-obligations)
///
/// Uses `TraitEnv` as a read-only data source for registered impls.
/// Does NOT modify `TraitEnv` — all state mutations go through `TypeContext<'input>` transactions.
///
/// ## Refactoring Note
/// Candidate assembly (impls, caller_bounds, builtins, object_ty, poly) has been
/// moved to the `assembly` module via the `GoalKind` trait.  The `select` method
/// now delegates to `assembly::assemble_and_evaluate_candidates`.
/// The old private assembly methods (`assemble_candidates_from_*`, `try_match_impl`,
/// `winnow`, `specificity`, `confirm_candidate`) have been removed from this file.
/// See `src/hir/traits/solver/assembly/mod.rs` for the new implementation.
pub struct SelectionContext<'a, 'input> {
    pub ctx: &'a mut TypeContext<'input>,
    pub trait_env: &'a TraitEnv<'input>,
    pub symbols: &'a SymbolTable<'input>,
    pub builtin_registry: &'a BuiltinTraitRegistry,
    /// Caller bounds (from where-clauses in scope).
    pub caller_bounds: &'a [Predicate],
    /// Projection cache for associated type normalization.
    pub proj_cache: &'a ProjectionCache,
    /// Suspended match branch table supplied by the inference context.
    /// Empty when the caller has no match constraints to discharge.
    pub match_branches: &'a [MatchBranchSet],
}

/// Maximum recursion depth for trait resolution before overflow.
pub(crate) const MAX_RECURSION_DEPTH: usize = 64;

/// A set of selection candidates.
#[derive(Clone, Debug)]
pub struct Candidates {
    pub vec: Vec<Candidate>,
    pub ambiguous: bool,
}

#[derive(Clone, Debug)]
pub enum Candidate {
    /// User-defined impl, identified by index in TraitEnv::impls.
    ///
    /// SAFETY: The `impl_source` field contains an `ImplSource::UserDefined`
    /// whose `Subst` holds `TypeId` values that were allocated inside a
    /// **rolled-back transaction** during candidate assembly
    /// (`assemble_candidates_from_impls`).  These `TypeId` values are valid
    /// (they were allocated by `alloc_infer_var` which does not go through
    /// the undo log) but the **unification bindings** between them and the
    /// obligation's types were undone by the rollback.
    ///
    /// Therefore the `impl_source` must NOT be used directly.  Instead,
    /// `confirm_candidate` re-runs `try_match_impl` inside a **fresh**
    /// transaction, which re-creates the bindings, and commits only if
    /// the candidate wins.  The `Subst` from the assembly phase is used
    /// only as a quick check that matching is possible — the actual
    /// bindings come from the fresh confirmation run.
    ///
    /// If you modify this code, ensure that:
    /// 1. The `impl_source` stored here is never used for code generation
    ///    or type resolution without re-confirmation.
    /// 2. The `idx` is the sole source of truth for identifying which impl
    ///    was matched.
    Impl { idx: usize, impl_source: ImplSource },
    /// Caller-provided bound (where-clause).
    /// Stores the (self_ty, args) that were matched during assembly so that
    /// confirm_candidate can re-apply the unification in a fresh transaction.
    Param { self_ty: TypeId, args: Vec<TypeId> },
    /// Builtin trait (Sized, Copy, Clone, etc.).
    Builtin(BuiltinImplSource),
    /// Object type bound (dyn Trait).
    Object {
        object_trait_id: DefId,
        nested: Vec<Obligation>,
    },
    /// Poly/unbox (Posita-specific).
    /// During assembly, the allocation ran inside a rolled-back transaction;
    /// confirm_candidate will re-apply it inside a fresh transaction.
    /// Only the quantifier count is needed for confirmation.
    Poly {
        /// Number of quantifiers on the poly type.  Used during confirmation
        /// to re-create fresh inference variables inside a committed transaction.
        quantifier_count: usize,
    },
}

/// A resolved obligation — self_ty has been followed through bindings.
#[derive(Clone, Debug)]
pub struct ResolvedObligation {
    /// `Some` for trait goals (or the built-in `Sized` marker);
    /// `None` for non-trait goals (`Eq` / `Sub` / `Match` / ...).  An
    /// `Option` instead of the old `DefId(0)` / `DefId(usize::MAX)`
    /// sentinels — a real trait's `DefId` can start at 0, which would
    /// collide with the `DefId(0)` "no trait" marker.
    pub trait_id: Option<DefId>,
    pub self_ty: TypeId,
    pub args: Vec<TypeId>,
    /// Whether the self_ty is still an inference variable, meaning the
    /// obligation cannot be resolved yet and should be retried later.
    pub ambiguous: bool,
    /// The recursion depth of the parent obligation that produced this one.
    /// Used to propagate depth when creating nested obligations during
    /// confirmation (e.g., `Candidate::Poly`).
    pub parent_depth: usize,
    /// The source span from the original obligation, preserved for error reporting.
    pub span: crate::ast::Span,
}

impl<'a, 'input> SelectionContext<'a, 'input> {
    pub fn new(
        ctx: &'a mut TypeContext<'input>,
        trait_env: &'a TraitEnv<'input>,
        symbols: &'a SymbolTable<'input>,
        builtin_registry: &'a BuiltinTraitRegistry,
        proj_cache: &'a ProjectionCache,
        caller_bounds: &'a [Predicate],
    ) -> Self {
        SelectionContext {
            ctx,
            trait_env,
            symbols,
            builtin_registry,
            proj_cache,
            caller_bounds,
            match_branches: &[],
        }
    }

    /// Select a candidate for the given obligation.
    ///
    /// Returns the resolved `ImplSource` on success, or a `SolveError` on failure.
    ///
    /// This method now delegates to the `GoalKind`-based assembly engine
    /// (see `assembly::assemble_and_evaluate_candidates`), which replaces
    /// the old inline candidate assembly → winnowing → confirmation pipeline.
    /// The engine uses the `GoalKind` trait to dispatch assembly logic per
    /// predicate type, making it extensible without modifying the core engine.
    #[must_use]
    pub fn select(&mut self, obligation: &Obligation) -> Result<ImplSource, SolveError> {
        // Create an EvalCtxt wrapping self and delegate to the assembly engine.
        let mut search_graph = crate::hir::traits::solver::search_graph::SearchGraph::new();
        let span = obligation.cause.span;
        let mut ecx =
            crate::hir::traits::solver::eval_ctxt::EvalCtxt::new(self, &mut search_graph, span);
        crate::hir::traits::solver::assembly::assemble_and_evaluate_candidates(&mut ecx, obligation)
    }

    /// Resolve the self_ty through bindings and extract the trait predicate.
    fn resolve_obligation(&self, obligation: &Obligation) -> ResolvedObligation {
        match &obligation.predicate {
            Predicate::Trait {
                trait_id,
                self_ty,
                args,
            } => {
                let resolved_self = self.ctx.resolve_binding(*self_ty);
                let resolved_args: Vec<TypeId> =
                    args.iter().map(|a| self.ctx.resolve_binding(*a)).collect();
                let ambiguous = self.ctx.is_infer_var(resolved_self);
                ResolvedObligation {
                    trait_id: Some(*trait_id),
                    self_ty: resolved_self,
                    args: resolved_args,
                    ambiguous,
                    parent_depth: obligation.recursion_depth,
                    span: obligation.cause.span,
                }
            }
            Predicate::AutoTrait { trait_id, self_ty } => {
                let resolved_self = self.ctx.resolve_binding(*self_ty);
                let ambiguous = self.ctx.is_infer_var(resolved_self);
                ResolvedObligation {
                    trait_id: Some(*trait_id),
                    self_ty: resolved_self,
                    args: vec![],
                    ambiguous,
                    parent_depth: obligation.recursion_depth,
                    span: obligation.cause.span,
                }
            }
            Predicate::Sized { ty } => {
                let resolved_ty = self.ctx.resolve_binding(*ty);
                let ambiguous = self.ctx.is_infer_var(resolved_ty);
                ResolvedObligation {
                    trait_id: Some(DefId(usize::MAX)), // built-in Sized
                    self_ty: resolved_ty,
                    args: vec![],
                    ambiguous,
                    parent_depth: obligation.recursion_depth,
                    span: obligation.cause.span,
                }
            }
            _ => {
                // Fallback for other predicate types (ProjectionEq, etc.)
                ResolvedObligation {
                    trait_id: None,
                    self_ty: self.ctx.error(),
                    args: vec![],
                    ambiguous: false,
                    parent_depth: obligation.recursion_depth,
                    span: obligation.cause.span,
                }
            }
        }
    }

    /// Find a matching `ProjectionEq` caller-bound assumption:
    /// `where SelfTy: Trait<Args, Assoc = Value>`.
    fn matching_projection_assumption(
        &self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: &Symbol,
    ) -> Option<TypeId> {
        let resolved_self = self.ctx.resolve_binding(self_ty);
        let resolved_args: Vec<TypeId> = args
            .iter()
            .map(|&arg| self.ctx.resolve_binding(arg))
            .collect();
        for bound in self.caller_bounds.iter().rev() {
            let Predicate::ProjectionEq {
                trait_id: bound_trait,
                self_ty: bound_self,
                args: bound_args,
                assoc_name: bound_assoc,
                value: bound_value,
            } = bound
            else {
                continue;
            };
            if *bound_trait != trait_id
                || bound_assoc != assoc_name
                || bound_args.len() != resolved_args.len()
            {
                continue;
            }
            if self.ctx.resolve_binding(*bound_self) != resolved_self {
                continue;
            }
            if bound_args
                .iter()
                .zip(resolved_args.iter())
                .all(|(&bound_arg, &proj_arg)| {
                    self.ctx.resolve_binding(bound_arg) == proj_arg
                })
            {
                return Some(*bound_value);
            }
        }
        None
    }

    // ── Projection handling ──

    /// Handle `<SelfTy as Trait>::AssocName == Value` — resolve the projection
    /// and unify with the expected value.
    fn handle_projection_eq(
        &mut self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: &Symbol,
        value: TypeId,
        cause: &ObligationCause,
    ) -> Result<ImplSource, SolveError> {
        let resolved_self = self.ctx.resolve_binding(self_ty);
        if let Some(assumed_value) =
            self.matching_projection_assumption(trait_id, resolved_self, args, assoc_name)
        {
            self.ctx
                .unify(value, assumed_value)
                .map_err(|e| SolveError::Mismatch {
                    expected: value,
                    found: assumed_value,
                    span: cause.span,
                    note: format!("unify failed: {e:?}"),
                })?;
            return Ok(ImplSource::Param(vec![]));
        }
        let proj = ProjectionTy {
            trait_id,
            self_ty: resolved_self,
            args: args.to_vec(),
            assoc_name: *assoc_name,
        };
        let normalized = project::normalize_projection(
            &proj,
            self.trait_env,
            self.ctx,
            self.proj_cache,
            self.symbols,
        );
        match normalized {
            project::ProjectionResult::Normalized(concrete_ty) => {
                self.ctx
                    .unify(value, concrete_ty)
                    .map_err(|e| SolveError::Mismatch {
                        expected: value,
                        found: concrete_ty,
                        span: cause.span,
                        note: format!("unify failed: {e:?}"),
                    })?;
                Ok(ImplSource::Param(vec![]))
            }
            project::ProjectionResult::Deferred(stalled_on) => Ok(ImplSource::Deferred {
                stalled_on: vec![stalled_on],
            }),
            // Explicit arm — a newly added ProjectionResult variant is a
            // compile error here instead of being silently swallowed by `_`.
            project::ProjectionResult::Error => Err(SolveError::NotFound {
                trait_id: Some(trait_id),
                self_ty: resolved_self,
                span: cause.span,
            }),
        }
    }

    /// Handle `<SelfTy as Trait>::AssocName` — normalize the projection
    /// and return the concrete type via an ImplSource.
    /// NormalizesTo: see rustc_next_trait_solver::solve::normalizes_to
    fn handle_projection_normalize(
        &mut self,
        projection: &ProjectionTy,
        target: TypeId,
        cause: &ObligationCause,
    ) -> Result<ImplSource, SolveError> {
        let resolved_self = self.ctx.resolve_binding(projection.self_ty);
        if let Some(assumed_value) = self.matching_projection_assumption(
            projection.trait_id,
            resolved_self,
            &projection.args,
            &projection.assoc_name,
        ) {
            self.ctx
                .unify(target, assumed_value)
                .map_err(|e| SolveError::Mismatch {
                    expected: target,
                    found: assumed_value,
                    span: cause.span,
                    note: format!("unify failed: {e:?}"),
                })?;
            return Ok(ImplSource::Param(vec![]));
        }
        let proj = ProjectionTy {
            trait_id: projection.trait_id,
            self_ty: resolved_self,
            args: projection.args.clone(),
            assoc_name: projection.assoc_name,
        };
        let normalized = project::normalize_projection(
            &proj,
            self.trait_env,
            self.ctx,
            self.proj_cache,
            self.symbols,
        );
        match normalized {
            project::ProjectionResult::Normalized(concrete_ty) => {
                self.ctx
                    .unify(target, concrete_ty)
                    .map_err(|e| SolveError::Mismatch {
                        expected: target,
                        found: concrete_ty,
                        span: cause.span,
                        note: format!("unify failed: {e:?}"),
                    })?;
                Ok(ImplSource::Param(vec![]))
            }
            project::ProjectionResult::Deferred(stalled_on) => Ok(ImplSource::Deferred {
                stalled_on: vec![stalled_on],
            }),
            _ => Err(SolveError::NotFound {
                trait_id: Some(projection.trait_id),
                self_ty: resolved_self,
                span: cause.span,
            }),
        }
    }

    // ── Projection handling ──
}

// ── SolverDelegate implementation ───────────────────────────────────

impl<'a, 'input> SolverDelegate<'input> for SelectionContext<'a, 'input> {
    fn ctx(&mut self) -> &mut TypeContext<'input> {
        self.ctx
    }

    fn trait_env(&self) -> &TraitEnv<'input> {
        self.trait_env
    }

    fn symbols(&self) -> &SymbolTable<'input> {
        self.symbols
    }

    fn builtin_registry(&self) -> &BuiltinTraitRegistry {
        self.builtin_registry
    }

    fn proj_cache(&self) -> &ProjectionCache {
        self.proj_cache
    }

    fn caller_bounds(&self) -> &[Predicate] {
        self.caller_bounds
    }

    fn resolve_obligation(&self, obligation: &Obligation) -> ResolvedObligation {
        SelectionContext::resolve_obligation(self, obligation)
    }

    fn trait_is_coinductive(&self, def_id: DefId) -> bool {
        // Built-in auto-traits (Sized, Copy, Clone, ...) OR user traits
        // declared `@coinductive` — mirrors rustc's `TraitDef::is_coinductive`
        // (auto traits or `#[rustc_coinductive]`).
        self.builtin_registry
            .lookup(def_id)
            .is_some_and(|bt| bt.is_coinductive())
            || self
                .symbols
                .lookup_trait_by_def_id(def_id)
                .is_some_and(|b| b.attributes.iter().any(|a| a.name.eq_str("coinductive")))
    }

    fn is_builtin_trait(&self, def_id: DefId) -> Option<BuiltinTrait> {
        self.builtin_registry.lookup(def_id)
    }

    fn handle_projection_eq(
        &mut self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: crate::symbol::Symbol,
        target: TypeId,
        cause: &ObligationCause,
    ) -> Result<ImplSource, SolveError> {
        SelectionContext::handle_projection_eq(
            self,
            trait_id,
            self_ty,
            args,
            &assoc_name,
            target,
            cause,
        )
    }

    fn handle_projection_normalize(
        &mut self,
        projection: &ProjectionTy,
        target: TypeId,
        cause: &ObligationCause,
    ) -> Result<ImplSource, SolveError> {
        SelectionContext::handle_projection_normalize(self, projection, target, cause)
    }

    fn default_variables(&mut self) -> Result<(), crate::hir::types::TypeError> {
        Ok(())
    }

    fn discharge_match(
        &mut self,
        scrutinee: TypeId,
        branches_id: (usize, usize),
    ) -> Result<Vec<Obligation>, ()> {
        let shape = InferenceContext::shape_of_type(&*self.ctx, scrutinee);
        let (start, count) = branches_id;
        if start >= self.match_branches.len() {
            return Err(());
        }
        let end = start.saturating_add(count).min(self.match_branches.len());
        let slice = &self.match_branches[start..end];
        let mut chosen: Option<&[Constraint]> = None;
        for branch in slice {
            if branch.shape_pattern == shape {
                chosen = Some(&branch.continuation);
                break;
            }
        }
        if chosen.is_none() {
            if count == 0 {
                return Err(());
            }
            let first = &self.match_branches[start];
            if !first.else_continuation.is_empty() {
                chosen = Some(&first.else_continuation);
            }
        }
        let chain = chosen.ok_or(())?;
        let mut out = Vec::with_capacity(chain.len());
        for constraint in chain {
            let predicate = constraint_to_solver_predicate(constraint).ok_or(())?;
            out.push(Obligation {
                cause: ObligationCause {
                    span: constraint_span(constraint),
                    code: ObligationCauseCode::Misc,
                },
                predicate,
                recursion_depth: 0,
            });
        }
        Ok(out)
    }
}

fn constraint_span(c: &Constraint) -> crate::ast::Span {
    match c {
        Constraint::Eq(_, _, span, _)
        | Constraint::Sub(_, _, span)
        | Constraint::Match { span, .. }
        | Constraint::Exists { span, .. }
        | Constraint::Forall { span, .. }
        | Constraint::Instance { span, .. }
        | Constraint::Let { span, .. }
        | Constraint::ExitRegion { span, .. }
        | Constraint::LetBarrier { span, .. } => *span,
    }
}

/// Convert an old-solver match-branch continuation constraint into the new
/// solver predicate form. Quantifier/administrative constraints have no
/// exact predicate representation yet, so conversion fails closed.
fn constraint_to_solver_predicate(c: &Constraint) -> Option<Predicate> {
    match c {
        Constraint::Eq(a, b, _, _) => Some(Predicate::Eq { a: *a, b: *b }),
        Constraint::Sub(sub, sup, _) => Some(Predicate::Sub { sub: *sub, sup: *sup }),
        Constraint::Match {
            scrutinee,
            branches_id,
            ..
        } => Some(Predicate::Match {
            scrutinee: *scrutinee,
            branches_id: *branches_id,
        }),
        Constraint::Instance {
            scheme_ty,
            instantiation_ty,
            ..
        } => Some(Predicate::Instance {
            scheme_ty: *scheme_ty,
            instantiation_ty: *instantiation_ty,
        }),
        Constraint::Let {
            def_constraint,
            body_constraint,
            ..
        } => Some(Predicate::Let {
            def: Box::new(constraint_to_solver_predicate(def_constraint)?),
            body: Box::new(constraint_to_solver_predicate(body_constraint)?),
        }),
        Constraint::Exists { .. }
        | Constraint::Forall { .. }
        | Constraint::ExitRegion { .. }
        | Constraint::LetBarrier { .. } => None,
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::traits::TraitEnv;
    use crate::hir::traits::solver::builtins::BuiltinTraitRegistry;
    use crate::hir::traits::solver::obligation::{ObligationCause, ObligationCauseCode, Predicate};
    use crate::hir::traits::solver::project::ProjectionCache;
    use crate::hir::types::{CrateId, DefId};

    #[test]
    fn test_discharge_match_uses_registered_branches() {
        use crate::hir::infer::{EqOrigin, MatchBranchSet, PrincipalShape};
        use std::sync::Arc;

        let mut ctx = TypeContext::new();
        let trait_env = TraitEnv::new();
        let symbols = crate::hir::symbol::SymbolTable::new(CrateId(DefId(0)));
        let builtin_registry = BuiltinTraitRegistry::new();
        let proj_cache = ProjectionCache::new();
        let caller_bounds: [Predicate; 0] = [];
        let int_ty = ctx.int(32, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let branches = vec![MatchBranchSet {
            shape_pattern: PrincipalShape::Integer,
            continuation: Arc::from(vec![Constraint::Eq(
                int_ty,
                int_ty,
                span,
                EqOrigin::Normal,
            )]),
            else_continuation: Arc::from(Vec::new() as Vec<Constraint>),
        }];

        let mut selcx = SelectionContext::new(
            &mut ctx,
            &trait_env,
            &symbols,
            &builtin_registry,
            &proj_cache,
            &caller_bounds,
        );
        selcx.match_branches = &branches;
        let out = <SelectionContext as SolverDelegate>::discharge_match(
            &mut selcx,
            int_ty,
            (0, 1),
        )
        .expect("matching branch must discharge");
        assert_eq!(out.len(), 1);
        assert!(matches!(
            out[0].predicate,
            Predicate::Eq { a, b } if a == int_ty && b == int_ty
        ));
        assert!(
            <SelectionContext as SolverDelegate>::discharge_match(&mut selcx, int_ty, (0, 0))
                .is_err(),
            "zero-count branch set must fail closed"
        );
    }

    #[test]
    fn test_overflow_at_max_depth() {
        let mut ctx = TypeContext::new();
        let trait_env = TraitEnv::new();
        let symbols = crate::hir::symbol::SymbolTable::new(CrateId(DefId(0)));
        let builtin_registry = BuiltinTraitRegistry::new();
        let proj_cache = ProjectionCache::new();
        let caller_bounds: [Predicate; 0] = [];

        // Create the type BEFORE passing &mut ctx to SelectionContext.
        let int_ty = ctx.int(32, true);

        let mut selcx = SelectionContext::new(
            &mut ctx,
            &trait_env,
            &symbols,
            &builtin_registry,
            &proj_cache,
            &caller_bounds,
        );

        // Obligation at exactly MAX_RECURSION_DEPTH: must overflow
        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: int_ty },
            recursion_depth: MAX_RECURSION_DEPTH,
        };

        let result = selcx.select(&obligation);
        match result {
            Err(SolveError::Overflow { depth, .. }) => {
                assert_eq!(depth, MAX_RECURSION_DEPTH);
            }
            other => {
                panic!(
                    "expected Overflow at depth {}, got {:?}",
                    MAX_RECURSION_DEPTH, other
                );
            }
        }
    }

    #[test]
    fn test_no_overflow_below_max_depth() {
        let mut ctx = TypeContext::new();
        let trait_env = TraitEnv::new();
        let symbols = crate::hir::symbol::SymbolTable::new(CrateId(DefId(0)));
        let builtin_registry = BuiltinTraitRegistry::new();
        let proj_cache = ProjectionCache::new();
        let caller_bounds: [Predicate; 0] = [];

        // Create the type BEFORE passing &mut ctx to SelectionContext.
        let int_ty = ctx.int(32, true);

        let mut selcx = SelectionContext::new(
            &mut ctx,
            &trait_env,
            &symbols,
            &builtin_registry,
            &proj_cache,
            &caller_bounds,
        );

        // Obligation at MAX_RECURSION_DEPTH - 1: must NOT overflow.
        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: int_ty },
            recursion_depth: MAX_RECURSION_DEPTH - 1,
        };

        let result = selcx.select(&obligation);
        match result {
            Err(SolveError::Overflow { .. }) => {
                panic!(
                    "should NOT overflow at depth {} < MAX_RECURSION_DEPTH ({})",
                    MAX_RECURSION_DEPTH - 1,
                    MAX_RECURSION_DEPTH
                );
            }
            _ => {
                // Any other result (NotFound, Ambiguous, Deferred, Ok) is fine —
                // the point is that it did NOT overflow.
            }
        }
    }

    #[test]
    fn test_deferred_stalled_on_populated() {
        let mut ctx = TypeContext::new();
        let trait_env = TraitEnv::new();
        let symbols = crate::hir::symbol::SymbolTable::new(CrateId(DefId(0)));
        let builtin_registry = BuiltinTraitRegistry::new();
        let proj_cache = ProjectionCache::new();
        let caller_bounds: [Predicate; 0] = [];

        // Create an inference variable as the self_ty — this guarantees
        // select() returns Deferred { stalled_on }.
        let infer_var = ctx.alloc_infer_var(999, 0);

        let mut selcx = SelectionContext::new(
            &mut ctx,
            &trait_env,
            &symbols,
            &builtin_registry,
            &proj_cache,
            &caller_bounds,
        );

        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: infer_var },
            recursion_depth: 0,
        };

        let result = selcx.select(&obligation);
        match result {
            Ok(ImplSource::Deferred { stalled_on }) => {
                // stalled_on must contain the inference variable that
                // was blocking resolution.
                assert!(!stalled_on.is_empty(), "stalled_on should not be empty");
                assert!(
                    stalled_on.contains(&infer_var),
                    "stalled_on should contain the blocking infer var (id=999), got {:?}",
                    stalled_on,
                );
            }
            other => {
                panic!(
                    "expected Deferred {{ stalled_on }} for infer var self_ty, got {:?}",
                    other
                );
            }
        }
    }

    #[test]
    fn test_forest_next_pending_skips_unresolved_deferred() {
        // Verify that next_pending skips a deferred node whose stalled_on
        // variables are still unresolved inference variables.
        let mut ctx = TypeContext::new();
        let mut forest = crate::hir::traits::solver::forest::ObligationForest::new();

        let infer_var = ctx.alloc_infer_var(1001, 0);
        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: infer_var },
            recursion_depth: 0,
        };

        let idx = forest.register(obligation);
        // Mark it as deferred — simulating what select() + mark_deferred does.
        forest.mark_deferred(idx, vec![infer_var]);

        // next_pending should skip this node because the infer var is unresolved.
        assert!(
            forest.next_pending().is_none(),
            "next_pending should skip deferred node with unresolved stalled_on"
        );
    }

    #[test]
    fn test_forest_next_pending_returns_resolved_deferred() {
        // Verify that next_pending returns a deferred node when at least one
        // stalled_on variable has been resolved (bound to a concrete type).
        let mut ctx = TypeContext::new();
        let mut forest = crate::hir::traits::solver::forest::ObligationForest::new();

        let infer_var = ctx.alloc_infer_var(1002, 0);
        let int_ty = ctx.int(32, true);
        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: infer_var },
            recursion_depth: 0,
        };

        let idx = forest.register(obligation);
        forest.mark_deferred(idx, vec![infer_var]);

        // Resolve the inference variable by binding it to Int<32>.
        ctx.set_binding(infer_var, int_ty);

        // Now next_pending should return the node because the stalled_on
        // variable is no longer an inference variable (it was recycled
        // to Pending by recycle_ready_deferred).
        forest.recycle_ready_deferred(&ctx);
        assert!(
            forest.next_pending().is_some(),
            "next_pending should return deferred node when stalled_on is resolved"
        );
    }

    #[test]
    fn test_forest_has_ready_deferred() {
        // Verify that has_ready_deferred correctly identifies whether any
        // deferred node has a resolved stalled_on variable.
        let mut ctx = TypeContext::new();
        let mut forest = crate::hir::traits::solver::forest::ObligationForest::new();

        let infer_var = ctx.alloc_infer_var(1003, 0);
        let obligation = Obligation {
            cause: ObligationCause {
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                code: ObligationCauseCode::Misc,
            },
            predicate: Predicate::Sized { ty: infer_var },
            recursion_depth: 0,
        };

        let idx = forest.register(obligation);
        forest.mark_deferred(idx, vec![infer_var]);

        // Before resolution: no ready deferred nodes.
        assert!(!forest.has_ready_deferred(&ctx));

        // Resolve the inference variable.
        let int_ty = ctx.int(32, true);
        ctx.set_binding(infer_var, int_ty);

        // After resolution: has_ready_deferred should return true.
        assert!(forest.has_ready_deferred(&ctx));
    }
}
