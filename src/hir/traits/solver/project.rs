use crate::hir::query::{DefaultCache as QueryCache, QueryCacheType};
use crate::hir::symbol::SymbolTable;
use crate::hir::traits::TraitEnv;
use crate::hir::traits::solver::obligation::ProjectionTy;
use crate::hir::types::{DefId, Subst, TypeContext, TypeData, TypeId};
use crate::symbol::Symbol;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Maximum number of entries in the projection cache.
/// When exceeded, the entire cache is cleared.  This is a simple safeguard
/// against unbounded memory growth; the `clear()` penalty is minimal
/// because cache misses only trigger a `TraitEnv` lookup, not a full
/// unification.
const MAX_CACHE_SIZE: usize = 1024;

/// Unique inference-variable id range for projection matching, disjoint from
/// the `GENERIC_MATCH_VAR_ID` range used by `TraitEnv::lookup_impl_generic`.
static PROJECTION_MATCH_VAR_ID: AtomicUsize = AtomicUsize::new(2_000_000);

/// Cache for normalized projection types.
///
/// Prevents infinite recursion and redundant work during
/// `<T as Trait>::Assoc` resolution.  Uses `QueryCache` for O(1) lookup
/// with capacity-limited eviction.
///
/// Migrated from `RefCell<HashMap>` to `QueryCache` — the query system's
/// generic cache provides the same functionality with built-in eviction
/// and a consistent API for all compiler caches.
pub struct ProjectionCache {
    cache: QueryCache<ProjectionKey, ProjectionCacheEntry>,
    /// For marking ambiguous entries — we need a separate tracking
    /// mechanism because `QueryCache` doesn't support the "ambiguous"
    /// state natively.  This is a temporary wrapper until the query
    /// system is extended to support multi-state entries.
    ambiguous: RefCell<rustc_hash::FxHashSet<ProjectionKey>>,
}

/// Key for the projection cache: `(trait_id, self_ty, trait_args, assoc_name)`.
///
/// All resolved inputs participate: two projections of the same trait on the
/// same self type but with different trait generic arguments denote distinct
/// associated types and must never share a cache entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProjectionKey {
    trait_id: DefId,
    self_ty: TypeId,
    args: Vec<TypeId>,
    assoc_name: Symbol,
}

impl ProjectionKey {
    fn new<'input>(
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: Symbol,
        ctx: &TypeContext<'input>,
    ) -> Self {
        ProjectionKey {
            trait_id,
            self_ty: ctx.resolve_binding(self_ty),
            args: args.iter().map(|&arg| ctx.resolve_binding(arg)).collect(),
            assoc_name,
        }
    }
}

#[derive(Clone, Debug)]
enum ProjectionCacheEntry {
    /// Successfully normalized to this type.
    Normalized(TypeId),
    /// Normalization failed (no impl found, etc.).
    Error,
}

impl ProjectionCache {
    pub fn new() -> Self {
        ProjectionCache {
            cache: QueryCache::with_capacity(MAX_CACHE_SIZE),
            ambiguous: RefCell::new(rustc_hash::FxHashSet::default()),
        }
    }

    /// Try to get a cached normalized type.
    pub fn get<'input>(
        &self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: &Symbol,
        ctx: &TypeContext<'input>,
    ) -> Option<TypeId> {
        let key = ProjectionKey::new(trait_id, self_ty, args, *assoc_name, ctx);

        // Check ambiguous set first.
        if self.ambiguous.borrow().contains(&key) {
            return None;
        }

        match self.cache.lookup(&key) {
            Some(ProjectionCacheEntry::Normalized(ty)) => Some(ty),
            Some(ProjectionCacheEntry::Error) => None,
            None => None,
        }
    }

    /// Insert a normalized type into the cache.
    /// If the cache exceeds MAX_CACHE_SIZE, it is fully cleared first.
    pub fn insert<'input>(
        &self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: Symbol,
        ty: TypeId,
        ctx: &TypeContext<'input>,
    ) {
        let key = ProjectionKey::new(trait_id, self_ty, args, assoc_name, ctx);
        self.cache.insert(key, ProjectionCacheEntry::Normalized(ty));
    }

    /// Mark a projection as ambiguous (should not be cached permanently).
    pub fn mark_ambiguous<'input>(
        &self,
        trait_id: DefId,
        self_ty: TypeId,
        args: &[TypeId],
        assoc_name: Symbol,
        ctx: &TypeContext<'input>,
    ) {
        let key = ProjectionKey::new(trait_id, self_ty, args, assoc_name, ctx);
        self.ambiguous.borrow_mut().insert(key);
    }

    /// Clear the cache. Called when new impls are added.
    pub fn clear(&self) {
        self.cache.clear();
        self.ambiguous.borrow_mut().clear();
    }
}

/// Resolve an associated type projection: `<SelfTy as Trait<Args>>::AssocName`.
///
/// Candidate impls are matched on both `for_type` and `trait_args`. An impl's
/// generic parameters are instantiated to fresh inference variables in a
/// transaction; a candidate is accepted only when both the self type and all
/// trait arguments unify. The transaction is committed on success so the
/// associated type value can be substituted through the same variables.
///
/// This is the solver's projection resolution function and does not commit
/// unrelated inference state on failed candidates.
pub fn resolve_projection<'input>(
    trait_env: &TraitEnv<'input>,
    trait_id: DefId,
    self_ty: TypeId,
    trait_args: &[TypeId],
    assoc_name: &Symbol,
    ctx: &mut TypeContext<'input>,
    _symbols: &SymbolTable<'input>,
) -> Option<TypeId> {
    let resolved_self = ctx.resolve_binding(self_ty);
    let resolved_args: Vec<TypeId> = trait_args
        .iter()
        .map(|&arg| ctx.resolve_binding(arg))
        .collect();

    for candidate in trait_env.all_impls() {
        if candidate.trait_id != trait_id {
            continue;
        }
        if candidate.trait_args.len() != resolved_args.len() {
            continue;
        }

        let mut subst = Subst::new();
        for index in 0..candidate.arity {
            let id = PROJECTION_MATCH_VAR_ID.fetch_add(1, Ordering::Relaxed);
            let fresh = ctx.alloc_infer_var(id, 0);
            subst.insert(index, fresh);
        }

        let candidate_for_ty = ctx.subst(candidate.for_type, &subst);
        let candidate_args: Vec<TypeId> = candidate
            .trait_args
            .iter()
            .map(|&arg| ctx.subst(arg, &subst))
            .collect();

        ctx.begin_transaction();
        let mut matched = ctx.unify(resolved_self, candidate_for_ty).is_ok();
        if matched {
            for (candidate_arg, projection_arg) in
                candidate_args.iter().zip(resolved_args.iter())
            {
                if ctx.unify(*candidate_arg, *projection_arg).is_err() {
                    matched = false;
                    break;
                }
            }
        }
        if !matched {
            ctx.rollback_transaction();
            continue;
        }

        let Some((_, assoc_ty)) = candidate
            .assoc_tys
            .iter()
            .find(|(name, _)| name.eq_str(&assoc_name.as_str()))
        else {
            ctx.rollback_transaction();
            continue;
        };

        ctx.commit_transaction();
        let resolved = ctx.subst(*assoc_ty, &subst);
        return Some(ctx.resolve_binding(resolved));
    }

    None
}

/// Result of a projection normalization attempt.
#[derive(Debug, Clone)]
pub enum ProjectionResult {
    /// Successfully normalized to this type.
    Normalized(TypeId),
    /// Normalization deferred — an input is an unresolved inference variable.
    /// The `stalled_on` is the blocking TypeId.
    Deferred(TypeId),
    /// Normalization failed (no impl found, etc.).
    Error,
}

/// Normalize a projection type to its concrete value.
///
/// This is the core normalization function. It resolves the projection
/// and then recursively normalizes the result. If the projection's
/// self_ty or one of its trait arguments is an inference variable,
/// normalization is deferred (returns `Deferred(stalled_on)`).
pub fn normalize_projection<'input>(
    proj: &ProjectionTy,
    trait_env: &TraitEnv<'input>,
    ctx: &mut TypeContext<'input>,
    cache: &ProjectionCache,
    symbols: &SymbolTable<'input>,
) -> ProjectionResult {
    let resolved_self = ctx.resolve_binding(proj.self_ty);
    let mut resolved_args = Vec::with_capacity(proj.args.len());
    for &arg in &proj.args {
        let resolved = ctx.resolve_binding(arg);
        if ctx.is_infer_var(resolved) {
            cache.mark_ambiguous(
                proj.trait_id,
                resolved_self,
                &proj.args,
                proj.assoc_name,
                ctx,
            );
            return ProjectionResult::Deferred(resolved);
        }
        resolved_args.push(resolved);
    }

    // If self_ty is an inference variable, we cannot resolve yet.
    if ctx.is_infer_var(resolved_self) {
        cache.mark_ambiguous(
            proj.trait_id,
            resolved_self,
            &resolved_args,
            proj.assoc_name,
            ctx,
        );
        return ProjectionResult::Deferred(resolved_self);
    }

    // Check cache first, keyed by all resolved inputs.
    if let Some(cached) = cache.get(
        proj.trait_id,
        resolved_self,
        &resolved_args,
        &proj.assoc_name,
        ctx,
    ) {
        return ProjectionResult::Normalized(cached);
    }

    // Resolve the projection using both the self type and trait arguments.
    let resolved = match resolve_projection(
        trait_env,
        proj.trait_id,
        resolved_self,
        &resolved_args,
        &proj.assoc_name,
        ctx,
        symbols,
    ) {
        Some(ty) => ty,
        None => return ProjectionResult::Error,
    };

    // Recursively normalize the result (in case it's itself a projection)
    let result = match ctx.get(resolved) {
        TypeData::AssociatedType {
            trait_id,
            name,
            self_ty,
            args,
        } => {
            let inner_proj = ProjectionTy {
                trait_id: *trait_id,
                self_ty: *self_ty,
                args: args.clone(),
                assoc_name: *name,
            };
            normalize_projection(&inner_proj, trait_env, ctx, cache, symbols)
        }
        _ => ProjectionResult::Normalized(resolved),
    };

    // Cache and return the result
    if let ProjectionResult::Normalized(ty) = &result {
        cache.insert(
            proj.trait_id,
            resolved_self,
            &resolved_args,
            proj.assoc_name,
            *ty,
            ctx,
        );
    }
    result
}
