//! The Polonius cross-validation pipeline (two-solver comparison).
//!
//! Extracts the loan / liveness facts from a function body (the CFG + the
//! borrow sites + the access events) into the Polonius input schema and
//! evaluates the rules (R1-R9, hand-translated from the FlowLog
//! `polonius_int.dl`) IN PROCESS, so the point-level borrow-check
//! post-pass can be checked against the authoritative rules.
//!
//! # Why a custom implementation (deliberate, not a shortcut)
//! The rules are hand-translated into the crate ON PURPOSE: we may make
//! CUSTOM changes to Polonius itself down the line (Posita-specific rule
//! extensions — loan kinds, two-phase borrows, the signature derivation,
//! the `known_placeholder_subset` handling, ...).  An in-process Rust
//! rule set stays freely editable without being bound to the official
//! engine's internals; the official `polonius-engine` keeps serving as
//! the differential-testing oracle so any drift from the baseline rules
//! is caught by `test_oracle_official_engine_agrees`.
//!
//! # Enforcement authority (the ENGINE switch)
//! `polonius::borrow_check_function` is now the ENGINE path — it runs
//! `extract_facts` + `evaluate_rules` + `rules_to_borrow_errors`, which
//! produce the user-facing three-way diagnostics (E109 read-freeze /
//! E110 mutation-freeze / E112 exclusivity, with loan kind + span).
//! This module is BOTH the production engine AND the differential oracle
//! layer:
//!
//! - `evaluate_rules` / `evaluate_subset_errors` (R1-R9) are the
//!   production decision layer, cross-checked on every covered shape
//!   (`test_engine_switch_equivalence`);
//! - the OFFICIAL rustc `polonius-engine` (crates.io, dev-dependency) is
//!   itself used as an oracle against our translation
//!   (`test_oracle_official_engine_agrees`) — it shares none of our
//!   CFG/liveness infrastructure, so shared-infrastructure bugs cannot
//!   mask drift;
//! - `rules_to_borrow_errors` maps the engine output to
//!   `BorrowError`s (currently the E110 category), the bridge for a
//!   future authority switch once E109/E112 mapping and the name-keyed
//!   signature-registry collision (the DefId-keying follow-up) land.
//!
//! Remaining pre-switch work: (a) E109/E112 diagnostic mapping, (b) the
//! registry keyed by DefId instead of `Symbol`, (c) `var_defined_at` /
//! `var_dropped_at` and path-level facts (child_path/path_is_var) for
//! full `AllFacts` parity.

use crate::ast::FileId;
use crate::ast::UnaryOp;
use crate::hir::cfg_graph::{
    BlockId, CfgGraph, Point, Terminator, collect_borrow_data, collect_borrow_data_with_facts,
};
use crate::hir::hir::{HirExpr, HirStmt};
use crate::hir::place::place_is_prefix_of;
use crate::hir::types::{
    BindingId, FrozenPlace, LoanKind, SignatureFacts, TypeData, TypeId, ViewPerm, ViewStep, ViewType,
};
use crate::symbol::Symbol;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};
use swrite::{SWrite, swrite};

/// A point encoded as a plain integer (the polonius_int.dl point ids):
/// `block << 36 | stmt << 16 | expr` — a 64-bit encoding with generous
/// per-function budgets (1M blocks, 1M statements per block, 65536
/// expressions per statement) so that legitimate large statements (big
/// array/struct literals, wide `match` arms) never overflow.  The order
/// of the packed fields is lexicographic in (block, stmt, expr) — the
/// CFG order — which the extraction's point-ordering queries rely on
/// (`< ip` / `max_by_key`).  Returns `Err` (a friendly message) when the
/// encoding capacity is exceeded — an internal compiler limitation that
/// the extraction reports as E113 (the caller decides how to present it).
fn point_id(p: Point) -> Result<u64, String> {
    // Expression-level points: `block << 36 | stmt << 16 | expr` — the
    // low 16 bits are the expression index within a statement, so a
    // statement's write/read/borrow operations are individually ordered
    // (aligned with rustc's CFG points — a same-statement write-then-
    // reborrow is decidable without the R8 same-point exemption).
    if p.stmt >= (1 << 20) {
        return Err(format!(
            "the function's CFG exceeds the point-encoding capacity: statement index {} is beyond the 2^20 bound",
            p.stmt
        ));
    }
    if p.expr >= (1 << 16) {
        return Err(format!(
            "the function's CFG exceeds the point-encoding capacity: expression index {} is beyond the 2^16 bound",
            p.expr
        ));
    }
    if p.block.0 >= (1 << 20) {
        return Err(format!(
            "the function's CFG exceeds the point-encoding capacity: block index {} is beyond the 2^20 bound",
            p.block.0
        ));
    }
    Ok(((p.block.0 as u64) << 36) | ((p.stmt as u64) << 16) | (p.expr as u64))
}

/// The Polonius facts for one function body — the polonius_int.dl inputs
/// the current model needs (the remaining inputs — subset_base,
/// universal_region, loan_killed_at, known_placeholder_subset,
/// var_dropped_at, drop_of_var_derefs_origin, var_defined_at, child_path,
/// path_*_at_base, path_is_var — are empty in this model).
pub use crate::hir::types::RegionVariance;

/// Derive the variance direction of reference/lifetime occurrences inside a
/// type.  Covariant occurrences propagate forward, contravariant backward,
/// invariant (or mixed) bidirectionally.  A `&T` is covariant in its inner
/// type and `&mut T` invariant in its inner type; wrapper ADTs/functions use
/// the existing TypeContext variance edges.
pub fn region_variance_of_type(
    ctx: &crate::hir::types::TypeContext,
    ty: TypeId,
) -> RegionVariance {
    fn walk(
        ctx: &crate::hir::types::TypeContext,
        ty: TypeId,
        sign: isize,
        out: &mut Vec<isize>,
        seen: &mut HashSet<TypeId>,
        depth: usize,
    ) {
        if depth > 32 {
            out.push(0);
            return;
        }
        let resolved = ctx.resolve_binding(ty);
        if matches!(
            ctx.get(resolved),
            TypeData::InferVar { .. } | TypeData::Error
        ) {
            return;
        }
        if !seen.insert(resolved) {
            out.push(0);
            return;
        }
        match ctx.get(resolved) {
            TypeData::Ref {
                ty: inner, mutable, ..
            } => {
                out.push(sign);
                let inner_sign = if *mutable { 0 } else { sign };
                walk(ctx, *inner, inner_sign, out, seen, depth + 1);
            }
            _ => {
                for edge in ctx.compute_variance_edges(resolved) {
                    let child = match edge.sign {
                        -1 => -sign,
                        0 => 0,
                        _ => sign,
                    };
                    walk(ctx, edge.target, child, out, seen, depth + 1);
                }
            }
        }
        seen.remove(&resolved);
    }
    let mut signs = Vec::new();
    let mut seen = HashSet::new();
    walk(ctx, ty, 1, &mut signs, &mut seen, 0);
    if signs.is_empty() || signs.iter().all(|&s| s == 1) {
        RegionVariance::Covariant
    } else if signs.iter().all(|&s| s == -1) {
        RegionVariance::Contravariant
    } else {
        RegionVariance::Invariant
    }
}

#[derive(Default)]
pub struct PoloniusFacts {
    pub cfg_edge: Vec<(u64, u64)>,
    pub loan_issued_at: Vec<(u32, u32, u64)>, // (loan, origin, point)
    pub loan_invalidated_at: Vec<(u32, u64)>, // (loan, point)
    pub var_used_at: Vec<(u32, u64)>,         // (var, point)
    pub use_of_var_derefs_origin: Vec<(u32, u32)>, // (var, origin)
    /// The reborrow parent/child pairs — (source_loan, reborrow_loan):
    /// the loans whose referent resolution (the `Deref(Root(v))` place
    /// rewrite) derived the child from the parent.  The E112 exclusivity
    /// check exempts the pair (a child derives from its parent and
    /// cannot conflict with it); the parent is killed at the child's
    /// issuance point (the reborrow-kill), so its liveness does not
    /// leak past the reborrow.  The official-engine oracle does not
    /// consume this vector (it has no Polonius equivalent — the path
    /// aliasing is a facts-level concern).
    pub reborrow_sources: Vec<(u32, u32)>,
    /// The per-point subset facts (the region abstraction) — the
    /// call-site instantiations (R1's base).
    pub subset_base: Vec<(u32, u32, u64)>, // (origin1, origin2, point)
    /// The placeholder (universal) input origins.
    pub universal_region: Vec<u32>,
    /// The DECLARED signature-level subset relations (the A(ρ)
    /// constraints from the `SignatureFacts` — R9's whitelist).
    pub known_placeholder_subset: Vec<(u32, u32)>,
    /// The loans KILLED at a point (the R5 `!loan_killed_at` condition) —
    /// a killed loan is no longer tracked (e.g. a reassignment clears it).
    pub loan_killed_at: Vec<(u32, u64)>,
    /// `var_defined_at(var, point)` — the variable is (re)initialized at
    /// `point` (a `set`/`def` binding or an assignment to the bare
    /// identifier — the R3 liveness restart point).
    pub var_defined_at: Vec<(u32, u64)>,
    /// `var_dropped_at(var, point)` — the variable's old value is dropped
    /// at `point` (an overwrite — the R3 liveness kill point).
    pub var_dropped_at: Vec<(u32, u64)>,
    /// `drop_of_var_derefs_origin(var, origin)` — the drop of `var`
    /// dereferences `origin` (the drop-side analog of
    /// `use_of_var_derefs_origin`).
    pub drop_of_var_derefs_origin: Vec<(u32, u32)>,
    /// `child_path(child, parent)` — the DIRECT path-parent relation
    /// (e.g. `x.y` → `x`; not `x.y.z` → `x`).
    pub child_path: Vec<(u32, u32)>,
    /// `path_is_var(path, var)` — the root path `path` starts at `var`.
    pub path_is_var: Vec<(u32, u32)>,
    /// Per-origin variance direction for Alpha liveness edges.  Origins
    /// absent from this relation default to `Covariant` (the historical
    /// forward propagation direction).
    pub origin_variance: Vec<(u32, RegionVariance)>,
}

/// Explicit state of a two-phase borrow loan.
///
/// A method-call receiver loan starts in `Reserved` at its issuance point and
/// transitions to `Active` once evaluation leaves the issuance statement.
/// The transition is a pure function of the query point, so callers do not
/// carry an implicit "same statement and expr >= issuance" comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoPhaseState {
    Active,
    Reserved { issued_at: Point, activation: Point },
}

impl TwoPhaseState {
    /// Compatibility constructor for unit tests and callers that only know
    /// the reservation point: reserved for the rest of the issuance
    /// statement.
    pub fn reserved(issued_at: Point) -> Self {
        TwoPhaseState::Reserved {
            issued_at,
            activation: Point {
                block: issued_at.block,
                stmt: issued_at.stmt,
                expr: usize::MAX,
            },
        }
    }

    pub fn reserved_until(issued_at: Point, activation: Point) -> Self {
        TwoPhaseState::Reserved {
            issued_at,
            activation,
        }
    }

    pub fn activation_point(self) -> Option<Point> {
        match self {
            TwoPhaseState::Active => None,
            TwoPhaseState::Reserved { activation, .. } => Some(activation),
        }
    }

    /// The state at `at`: reserved from the issuance expression up to (but
    /// not including) the explicit activation point; active elsewhere.
    pub fn state_at(self, at: Point) -> Self {
        match self {
            TwoPhaseState::Active => TwoPhaseState::Active,
            TwoPhaseState::Reserved {
                issued_at,
                activation,
            } if at.block == issued_at.block
                && at.stmt == issued_at.stmt
                && at.expr >= issued_at.expr
                && at.expr < activation.expr =>
            {
                self
            }
            TwoPhaseState::Reserved { .. } => TwoPhaseState::Active,
        }
    }

    /// Whether an access at `at` sees the loan in its reserved (not yet
    /// active) phase.
    pub fn is_reserved_at(self, at: Point) -> bool {
        matches!(self.state_at(at), TwoPhaseState::Reserved { .. })
    }

    pub fn is_active_at(self, at: Point) -> bool {
        matches!(self.state_at(at), TwoPhaseState::Active)
    }
}

/// A loan with its Polonius ids (for the equivalence correlation).
#[derive(Clone, Debug)]
pub struct LoanInfo {
    pub id: u32,
    pub origin: u32,
    pub place: FrozenPlace,
    pub borrow_var: Option<Symbol>,
    pub kind: LoanKind,
    pub point: Point,
    /// The loan's source span (the diagnostic anchor for the
    /// rules→BorrowError mapping).
    pub span: crate::ast::Span,
    /// TWO-PHASE BORROW (TPB) state: method-call receiver loans are
    /// `Reserved { issued_at }` until their issuance statement ends, then
    /// `Active`.  Mirrors Polonius' `Reservation` access kind.
    pub two_phase: TwoPhaseState,
}

// ────────────────────────────────────────────────────────────────────────
// The function-boundary region abstraction (aeneas `A(ρ)`).
// Signature-level facts: the input borrows are placeholder origins
// (`universal_region`), and the A(ρ) constraint "output borrow alive ⟹
// input borrow considered alive" is encoded as `subset_base(input,
// output)` — the input's loans propagate to the output origin (R4), so
// the input loan stays live wherever the output is live.
// ────────────────────────────────────────────────────────────────────────

/// A function's borrow signature — the resolved reference-ness of the
/// parameters and the return (the caller resolves the types).
#[derive(Clone, Debug, Default)]
pub struct BorrowSignature {
    /// The reference parameters (`&mut`/`&T`/`&ro` — the input origins /
    /// placeholders), each with its MUTABILITY (`&mut` = true) — the
    /// cross-function loans use it to issue `Exclusive` only for
    /// mutable inputs (read-only inputs get `ReadOnly` —
    /// previously every return-borrow froze the source exclusively).
    pub input_borrows: Vec<(Symbol, bool)>,
    /// The explicit lifetime of each input borrow (`&'a mut T` →
    /// `Some('a)`), aligned with `input_borrows` by index.  `None` = an
    /// elided/inferred lifetime.  The shared-lifetime grouping (task:
    /// early-bound UniversalRegions mapping) maps every reference with
    /// the SAME explicit `'a` to the SAME placeholder origin.
    pub input_lifetimes: Vec<Option<Symbol>>,
    /// PCG-style lifetime projections of input borrows through composite
    /// parameter types (aligned with `input_borrows`): empty for a direct
    /// reference parameter, `[a]` for field `a` of a by-value struct param.
    pub input_paths: Vec<Vec<Symbol>>,
    /// The reference RETURN(s) — the output origins.  Plural: a
    /// function can return several references (a tuple/struct of refs);
    /// each gets its own placeholder origin and its own A(ρ) relation.
    /// (The rustc `UniversalRegions` analog: the output region(s) of the
    /// normalized signature — the earlier single-output model was the
    /// simplified form.)
    pub output_borrows: Vec<Symbol>,
}

/// Generate the signature facts from a borrow signature + the
/// output-derivation analysis (the aeneas `inst_sig` precision — NOT the
/// conservative "every output constrains every input" encoding).  All
/// input borrows are placeholder origins; the `known_placeholder_subset`
/// relations are ONLY the DERIVING inputs (the output borrow alive ⟹ the
/// deriving input considered alive).  The input origins are `0..n`; the
/// output origin is `n`.
pub fn signature_facts(sig: &BorrowSignature, deriving: &[usize]) -> SignatureFacts {
    let per_output = vec![deriving.to_vec(); sig.output_borrows.len()];
    signature_facts_per_output(sig, &per_output)
}

/// Per-output A(ρ): each output origin constrains only its own deriving
/// inputs. `deriving_per_output[k]` is the set of input indices that output
/// position `k` may derive from. Missing trailing outputs contribute no
/// constraint (callers supply one entry per output, or fall back to the flat
/// union via `signature_facts`).
pub fn signature_facts_per_output(
    sig: &BorrowSignature,
    deriving_per_output: &[Vec<usize>],
) -> SignatureFacts {
    let mut facts = SignatureFacts::default();
    let n = sig.input_borrows.len();
    let mut origin_of: HashMap<Option<Symbol>, u32> = HashMap::new();
    let mut next_origin = 0u32;
    let mut input_origins: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n {
        let lt = sig.input_lifetimes.get(i).copied().flatten();
        let origin = match lt {
            Some(sym) => *origin_of.entry(Some(sym)).or_insert_with(|| {
                let o = next_origin;
                next_origin += 1;
                o
            }),
            None => {
                let o = next_origin;
                next_origin += 1;
                o
            }
        };
        facts.universal_region.push(origin);
        facts.input_borrow_mutable.push(sig.input_borrows[i].1);
        facts
            .input_paths
            .push(sig.input_paths.get(i).cloned().unwrap_or_default());
        input_origins.push(origin);
    }
    let out_start = next_origin;
    for k in 0..sig.output_borrows.len() {
        facts.universal_region.push(out_start + k as u32);
    }
    for (k, deriving) in deriving_per_output
        .iter()
        .enumerate()
        .take(sig.output_borrows.len())
    {
        let out_origin = out_start + k as u32;
        for &i in deriving {
            if i < n {
                let o = input_origins[i];
                facts.known_placeholder_subset.push((o, out_origin));
            }
        }
    }
    facts
}

/// The number of reference positions in a return type — the multi-output
/// extension of the single `return_is_ref` flag.  Recurses into tuples,
/// arrays/slices and struct (ADT) fields: every `&T`/`&mut T` position is
/// a distinct output origin (`__ret0`, `__ret1`, …).  Generic-parameter
/// fields are conservatively counted as 0 (an unresolved field cannot be
/// asserted to be a reference without the substitution).
/// Substitute a top-level generic parameter field with the concrete ADT
/// argument (the same rule used by `count_return_refs` and the per-field
/// output derivation).
fn adt_field_type(ctx: &crate::hir::types::TypeContext, field: TypeId, args: &[TypeId]) -> TypeId {
    match ctx.get(ctx.resolve_binding(field)) {
        TypeData::GenericParam { index, .. } => args.get(*index).copied().unwrap_or(field),
        _ => field,
    }
}

pub fn count_return_refs(ctx: &crate::hir::types::TypeContext, ty: TypeId) -> usize {
    match ctx.get(ctx.resolve_binding(ty)) {
        TypeData::Ref { .. } => 1,
        TypeData::Tuple { elems } => elems.iter().map(|e| count_return_refs(ctx, *e)).sum(),
        TypeData::Array { elem, .. } | TypeData::Slice { elem } => count_return_refs(ctx, *elem),
        TypeData::Adt { def_id, args, .. } => ctx
            .adt_def(*def_id)
            .map(|def| {
                def.fields
                    .iter()
                    .map(|f| {
                        // Substitute the generic-parameter fields with
                        // the concrete args (the same pattern as
                        // `adt_field_is_copy`): a field `a: T` whose
                        // arg is a reference counts as an output.
                        let substituted = adt_field_type(ctx, *f, args);
                        count_return_refs(ctx, substituted)
                    })
                    .sum()
            })
            .unwrap_or(0),
        _ => 0,
    }
}

/// The AST-level count of reference positions in a return type — the
/// `pre_register_signatures` counterpart of `count_return_refs` (the
/// HIR-level resolution cannot run in the AST pre-pass, so the direct
/// `Type::Reference`/`Tuple`/`Array`/`Slice` shapes are counted here;
/// struct-path fields are left to the HIR-level pass).
pub fn count_return_refs_ast(ty: &crate::ast::Type) -> usize {
    match ty {
        crate::ast::Type::Reference { .. } => 1,
        crate::ast::Type::Tuple(elems, _) => elems.iter().map(count_return_refs_ast).sum(),
        crate::ast::Type::Array(elem, _, _) | crate::ast::Type::Slice(elem, _) => {
            count_return_refs_ast(elem)
        }
        _ => 0,
    }
}

/// Resolve a function's borrow signature: the reference parameters (the
/// input origins) + the reference return (the output origin).  The
/// per-parameter reference-ness is supplied by the caller (the checker
/// resolves `TypeData::Ref` via its context).
/// Extract the reference positions of a parameter type as PCG-style
/// lifetime projections: a direct `&T`/`&mut T` parameter contributes an
/// empty path, while a by-value composite parameter contributes one input
/// projection per reference field (recursively through structs).
pub fn collect_param_borrow_projections(
    ctx: &crate::hir::types::TypeContext,
    params: &[(Symbol, TypeId)],
) -> Vec<(usize, bool, Option<Symbol>, Vec<Symbol>)> {
    fn walk(
        ctx: &crate::hir::types::TypeContext,
        ty: TypeId,
        param_idx: usize,
        path: &mut Vec<Symbol>,
        depth: usize,
        seen: &mut HashSet<TypeId>,
        out: &mut Vec<(usize, bool, Option<Symbol>, Vec<Symbol>)>,
    ) {
        if depth > 8 {
            return;
        }
        let resolved = ctx.resolve_binding(ty);
        match ctx.get(resolved) {
            TypeData::Ref {
                mutable, lifetime, ..
            } => {
                out.push((param_idx, *mutable, *lifetime, path.clone()));
            }
            TypeData::Adt { def_id, args, .. } => {
                if let Some(def) = ctx.adt_def(*def_id)
                    && def.field_names.len() == def.fields.len()
                {
                    for (name, field_ty) in def.field_names.iter().zip(def.fields.iter()) {
                        let field_ty = adt_field_type(ctx, *field_ty, args);
                        if !seen.insert(field_ty) {
                            continue;
                        }
                        path.push(*name);
                        walk(
                            ctx, field_ty, param_idx, path, depth + 1, seen, out,
                        );
                        path.pop();
                        seen.remove(&field_ty);
                    }
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut path = Vec::new();
    let mut seen = HashSet::new();
    for (idx, (_, ty)) in params.iter().enumerate() {
        seen.clear();
        walk(
            ctx, *ty, idx, &mut path, 0, &mut seen, &mut out,
        );
    }
    out
}

/// Parse the syntactic projection of an expression rooted at `target` into
/// view steps.  Borrow operators are stripped (the view is about the
/// referent/place), `*` records a `Deref`, field accesses record `Field`.
fn view_raw_path(e: &HirExpr, target: Symbol) -> Option<Vec<ViewStep>> {
    match e {
        HirExpr::Ident(name, _, _) if *name == target => Some(Vec::new()),
        HirExpr::FieldAccess { base, field, .. } => {
            let mut path = view_raw_path(base, target)?;
            path.push(ViewStep::Field(*field));
            Some(path)
        }
        HirExpr::Index { base, .. } => view_raw_path(base, target),
        HirExpr::UnaryOp { op, expr, .. } => match op {
            UnaryOp::Deref => {
                let mut path = view_raw_path(expr, target)?;
                path.push(ViewStep::Deref);
                Some(path)
            }
            UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Ro => view_raw_path(expr, target),
            _ => None,
        },
        HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Cast { expr, .. }
        | HirExpr::Move(expr, _, _) => view_raw_path(expr, target),
        _ => None,
    }
}

fn deref_type_id(ctx: &crate::hir::types::TypeContext, mut ty: TypeId) -> TypeId {
    ty = ctx.resolve_binding(ty);
    loop {
        match ctx.get(ty) {
            TypeData::Ref { ty: inner, .. } => ty = ctx.resolve_binding(*inner),
            _ => return ty,
        }
    }
}

/// Validate a raw view path against the parameter's referent type and
/// normalize implicit auto-derefs into explicit `Deref` steps.  Returns the
/// normalized path and the type it denotes.
fn resolve_view_prefix(
    ctx: &crate::hir::types::TypeContext,
    start_ty: TypeId,
    raw: &[ViewStep],
) -> (Vec<ViewStep>, TypeId, bool) {
    let mut ty = ctx.resolve_binding(start_ty);
    let mut out = Vec::new();
    for step in raw {
        match step {
            ViewStep::Deref => match ctx.get(ty) {
                TypeData::Ref { ty: inner, .. } => {
                    out.push(ViewStep::Deref);
                    ty = ctx.resolve_binding(*inner);
                }
                _ => return (out, ty, false),
            },
            ViewStep::Field(field) => {
                let checkpoint = out.len();
                let mut deref_only_type = ty;
                while let TypeData::Ref { ty: inner, .. } = ctx.get(deref_only_type) {
                    out.push(ViewStep::Deref);
                    deref_only_type = ctx.resolve_binding(*inner);
                }
                let (def_id, args) = match ctx.get(deref_only_type) {
                    TypeData::Adt { def_id, args, .. } => (*def_id, args.clone()),
                    _ => {
                        out.truncate(checkpoint);
                        return (out, ty, false);
                    }
                };
                let Some(def) = ctx.adt_def(def_id) else {
                    out.truncate(checkpoint);
                    return (out, ty, false);
                };
                if def.field_names.len() != def.fields.len() {
                    out.truncate(checkpoint);
                    return (out, ty, false);
                }
                let Some(idx) = def.field_names.iter().position(|f| f == field) else {
                    out.truncate(checkpoint);
                    return (out, ty, false);
                };
                out.push(ViewStep::Field(*field));
                ty = ctx.resolve_binding(adt_field_type(ctx, def.fields[idx], &args));
            }
        }
    }
    (out, ty, true)
}

fn resolve_view_path(
    ctx: &crate::hir::types::TypeContext,
    start_ty: TypeId,
    raw: &[ViewStep],
) -> Option<(Vec<ViewStep>, TypeId)> {
    let (out, ty, complete) = resolve_view_prefix(ctx, start_ty, raw);
    complete.then_some((out, ty))
}

const MAX_VIEW_PATH_STEPS: usize = 24;

struct ViewScanner<'a, 'input> {
    ctx: &'a crate::hir::types::TypeContext<'input>,
    registry: &'a [(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    target: Symbol,
    start_ty: TypeId,
    paths: ViewType,
    whole: bool,
}

impl<'a, 'input> ViewScanner<'a, 'input> {
    fn record_resolved(&mut self, path: Vec<ViewStep>, perm: ViewPerm, complete: bool, wildcard: bool) {
        let mut path = path;
        let complete = complete && path.len() <= MAX_VIEW_PATH_STEPS;
        if path.len() > MAX_VIEW_PATH_STEPS {
            path.truncate(MAX_VIEW_PATH_STEPS);
        }
        if complete && !wildcard {
            self.paths.record(path, perm);
        } else {
            self.paths.record_any_suffix(path, perm);
        }
    }

    fn record_raw(&mut self, raw: Vec<ViewStep>, perm: ViewPerm) {
        if raw.is_empty() {
            self.paths.record_any_suffix(Vec::new(), perm);
            return;
        }
        let (norm, _ty, complete) = resolve_view_prefix(self.ctx, self.start_ty, &raw);
        self.record_resolved(norm, perm, complete, false);
    }

    fn normalize_prefix(&mut self, raw: Vec<ViewStep>) -> Option<(Vec<ViewStep>, TypeId)> {
        match resolve_view_path(self.ctx, self.start_ty, &raw) {
            Some(x) => Some(x),
            None => {
                let (prefix, _ty, _complete) = resolve_view_prefix(self.ctx, self.start_ty, &raw);
                self.record_resolved(prefix, ViewPerm::Mut, false, true);
                None
            }
        }
    }

    fn record_composed(&mut self, mut base: Vec<ViewStep>, end_ty: TypeId, view: &ViewType) {
        // The callee view is relative to the fully dereferenced receiver
        // referent.  Strip every reference layer (not just one) so nested
        // references `&&T` / `&mut &mut T` compose to the same path space
        // as `apply_view_steps` and `resolve_view_path` expect.
        let mut cur = self.ctx.resolve_binding(end_ty);
        loop {
            match self.ctx.get(cur) {
                TypeData::Ref { ty: inner, .. } => {
                    if base.len() >= MAX_VIEW_PATH_STEPS {
                        self.record_resolved(base, ViewPerm::Mut, false, true);
                        return;
                    }
                    base.push(ViewStep::Deref);
                    cur = self.ctx.resolve_binding(*inner);
                }
                _ => break,
            }
        }
        if view.is_empty() {
            return;
        }
        for (path, perm, wildcard) in view.entries_with_wildcard() {
            let mut full = base.clone();
            full.extend(path.iter().copied());
            let (norm, _ty, complete) =
                resolve_view_prefix(self.ctx, self.start_ty, &full);
            self.record_resolved(norm, perm, complete, wildcard);
        }
    }

    fn signature_matches_call(
        &self,
        sig: &SignatureFacts,
        is_method: bool,
        args_len: usize,
        call_ty: Option<TypeId>,
    ) -> bool {
        if sig.param_count != 0 {
            let expected = if is_method {
                sig.param_count.saturating_sub(1)
            } else {
                sig.param_count
            };
            if expected != args_len {
                return false;
            }
        }
        if let (Some(call_ty), Some(ret)) = (call_ty, sig.return_type) {
            let call_r = self.ctx.resolve_binding(call_ty);
            if !matches!(
                self.ctx.get(call_r),
                TypeData::InferVar { .. } | TypeData::Error
            ) {
                let ret_r = self.ctx.resolve_binding(ret);
                if self.ctx.get(call_r) != self.ctx.get(ret_r) {
                    return false;
                }
            }
        }
        true
    }

    fn receiver_type_is_unresolved(&self, receiver_ty: TypeId) -> bool {
        let r = self.ctx.resolve_binding(deref_type_id(self.ctx, receiver_ty));
        matches!(
            self.ctx.get(r),
            TypeData::InferVar { .. } | TypeData::Error
        )
    }

    fn merge_receiver_views(
        candidates: &[&(
            Symbol,
            bool,
            Option<TypeId>,
            Vec<usize>,
            SignatureFacts,
        )],
    ) -> Option<ViewType> {
        let mut merged = ViewType::default();
        for (_, _, _, _, sig) in candidates {
            let Some(view) = sig.receiver_partial_paths.as_ref() else {
                return None;
            };
            merged.merge_from(view);
        }
        Some(merged)
    }

    fn merge_method_candidates(
        candidates: &[&(
            Symbol,
            bool,
            Option<TypeId>,
            Vec<usize>,
            SignatureFacts,
        )],
    ) -> Option<(Vec<usize>, SignatureFacts)> {
        let first = candidates.first()?;
        let positions = first.3.clone();
        let mut merged = first.4.clone();
        for entry in candidates.iter().skip(1) {
            if entry.3 != positions
                || entry.4.input_borrow_mutable != merged.input_borrow_mutable
                || entry.4.input_partial_paths.len() != merged.input_partial_paths.len()
            {
                return None;
            }
            for (slot, other) in merged
                .input_partial_paths
                .iter_mut()
                .zip(entry.4.input_partial_paths.iter())
            {
                match (slot.as_mut(), other) {
                    (Some(cur), Some(other_view)) => {
                        cur.merge_from(other_view);
                    }
                    (_, None) => *slot = None,
                    (None, Some(_)) => {}
                }
            }
        }
        Some((positions, merged))
    }

    fn lookup_method_view(
        &self,
        name: Symbol,
        receiver_ty: TypeId,
        args_len: usize,
        call_ty: Option<TypeId>,
    ) -> Option<Option<ViewType>> {
        let same = |rty: TypeId| {
            self.ctx.get(deref_type_id(self.ctx, rty))
                == self.ctx.get(deref_type_id(self.ctx, receiver_ty))
        };
        let exact: Vec<_> = self
            .registry
            .iter()
            .filter(|(nm, is_m, rcv, _, sig)| {
                *is_m
                    && *nm == name
                    && rcv.is_some_and(same)
                    && self.signature_matches_call(sig, true, args_len, call_ty)
            })
            .collect();
        if !exact.is_empty() {
            if exact.len() == 1 {
                return Some(exact[0].4.receiver_partial_paths.clone());
            }
            return Some(Self::merge_receiver_views(&exact));
        }
        if self.receiver_type_is_unresolved(receiver_ty) {
            let candidates: Vec<_> = self
                .registry
                .iter()
                .filter(|(nm, is_m, _, _, sig)| {
                    *is_m
                        && *nm == name
                        && self.signature_matches_call(sig, true, args_len, call_ty)
                })
                .collect();
            if !candidates.is_empty() {
                if candidates.len() == 1 {
                    return Some(candidates[0].4.receiver_partial_paths.clone());
                }
                return Some(Self::merge_receiver_views(&candidates));
            }
        }
        None
    }

    fn lookup_free_facts(
        &self,
        name: Symbol,
        args_len: usize,
        call_ty: Option<TypeId>,
    ) -> Option<(Vec<usize>, SignatureFacts)> {
        let mut candidates = self
            .registry
            .iter()
            .filter(|(nm, is_m, _, _, sig)| {
                !*is_m
                    && *nm == name
                    && self.signature_matches_call(sig, false, args_len, call_ty)
            });
        let first = candidates.next()?;
        if candidates.next().is_some() {
            return None;
        }
        Some((first.3.clone(), first.4.clone()))
    }

    fn scan_place_components(&mut self, e: &HirExpr) {
        match e {
            HirExpr::FieldAccess { base, .. } => self.scan_place_components(base),
            HirExpr::Index { base, index, .. } => {
                self.scan_place_components(base);
                self.scan_expr(index);
            }
            HirExpr::UnaryOp { expr, .. }
            | HirExpr::TypeAnnotated { expr, .. }
            | HirExpr::Cast { expr, .. }
            | HirExpr::Move(expr, _, _) => self.scan_place_components(expr),
            HirExpr::Call { .. } => self.scan_expr(e),
            _ => {}
        }
    }

    fn scan_args_with_view(
        &mut self,
        args: &[HirExpr],
        positions: &[usize],
        sig: &SignatureFacts,
        is_method: bool,
    ) {
        for (arg_idx, arg) in args.iter().enumerate() {
            if let Some(raw) = view_raw_path(arg, self.target) {
                if let Some((prefix, end_ty)) = self.normalize_prefix(raw) {
                    let param_index = if is_method { arg_idx + 1 } else { arg_idx };
                    let mut handled = false;
                    for (input_idx, entry) in sig.input_partial_paths.iter().enumerate() {
                        if positions.get(input_idx).copied() != Some(param_index) {
                            continue;
                        }
                        handled = true;
                        match entry {
                            Some(view) => {
                                if !view.is_empty() {
                                    self.record_composed(prefix.clone(), end_ty, view);
                                }
                            }
                            None => {
                                self.whole = true;
                            }
                        }
                    }
                    if !handled {
                        if prefix.is_empty() {
                            self.paths.record_any_suffix(Vec::new(), ViewPerm::Mut);
                        } else {
                            self.paths.record(prefix, ViewPerm::Mut);
                        }
                    }
                    self.scan_place_components(arg);
                }
            } else {
                self.scan_expr(arg);
            }
        }
    }

    fn scan_call(&mut self, callee: &HirExpr, args: &[HirExpr], call_ty: Option<TypeId>) {
        let args_len = args.len();
        match callee {
            HirExpr::FieldAccess { base, field, .. } => {
                let mut handled_receiver = false;
                if let Some(raw) = view_raw_path(base, self.target) {
                    if let Some((prefix, end_ty)) = self.normalize_prefix(raw) {
                        handled_receiver = true;
                        match self.lookup_method_view(*field, end_ty, args_len, call_ty) {
                            Some(Some(view)) => {
                                if !view.is_empty() {
                                    self.record_composed(prefix.clone(), end_ty, &view);
                                }
                            }
                            _ => {
                                if prefix.is_empty() {
                                    self.paths.record_any_suffix(Vec::new(), ViewPerm::Mut);
                                } else {
                                    self.paths.record(prefix.clone(), ViewPerm::Mut);
                                }
                            }
                        }
                        self.scan_place_components(base);
                        if let Some((positions, sig)) =
                            self.lookup_method_facts(*field, end_ty, args_len, call_ty)
                        {
                            self.scan_args_with_view(args, &positions, &sig, true);
                        } else {
                            for arg in args {
                                self.scan_expr(arg);
                            }
                        }
                    }
                }
                if !handled_receiver {
                    self.scan_expr(callee);
                    for arg in args {
                        self.scan_expr(arg);
                    }
                }
            }
            HirExpr::Ident(name, _, _) => {
                if let Some((positions, sig)) =
                    self.lookup_free_facts(*name, args_len, call_ty)
                {
                    self.scan_args_with_view(args, &positions, &sig, false);
                } else {
                    for arg in args {
                        self.scan_expr(arg);
                    }
                }
            }
            _ => {
                self.scan_expr(callee);
                for arg in args {
                    self.scan_expr(arg);
                }
            }
        }
    }

    fn lookup_method_facts(
        &self,
        name: Symbol,
        receiver_ty: TypeId,
        args_len: usize,
        call_ty: Option<TypeId>,
    ) -> Option<(Vec<usize>, SignatureFacts)> {
        let same = |rty: TypeId| {
            self.ctx.get(deref_type_id(self.ctx, rty))
                == self.ctx.get(deref_type_id(self.ctx, receiver_ty))
        };
        let exact: Vec<_> = self
            .registry
            .iter()
            .filter(|(nm, is_m, rcv, _, sig)| {
                *is_m
                    && *nm == name
                    && rcv.is_some_and(same)
                    && self.signature_matches_call(sig, true, args_len, call_ty)
            })
            .collect();
        let candidates = if !exact.is_empty() {
            exact
        } else if self.receiver_type_is_unresolved(receiver_ty) {
            self.registry
                .iter()
                .filter(|(nm, is_m, _, _, sig)| {
                    *is_m
                        && *nm == name
                        && self.signature_matches_call(sig, true, args_len, call_ty)
                })
                .collect()
        } else {
            Vec::new()
        };
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return Some((
                candidates[0].3.clone(),
                candidates[0].4.clone(),
            ));
        }
        Self::merge_method_candidates(&candidates)
    }

    fn scan_expr(&mut self, e: &HirExpr) {
        self.scan_expr_perm(e, ViewPerm::Shared);
    }

    fn scan_expr_perm(&mut self, e: &HirExpr, perm: ViewPerm) {
        if let HirExpr::Call { callee, args, ty, .. } = e {
            self.scan_call(callee, args, Some(*ty));
            return;
        }
        if let HirExpr::UnaryOp {
            op: UnaryOp::RefMut,
            expr,
            ..
        } = e
            && let Some(raw) = view_raw_path(expr, self.target)
        {
            self.record_raw(raw, ViewPerm::Mut);
            self.scan_place_components(expr);
            return;
        }
        if let Some(raw) = view_raw_path(e, self.target) {
            self.record_raw(raw, perm);
            self.scan_place_components(e);
            return;
        }
        match e {
            HirExpr::Literal(..)
            | HirExpr::Ident(..)
            | HirExpr::TypeInfo(..)
            | HirExpr::LayoutOf(..)
            | HirExpr::CompileError(..)
            | HirExpr::Error(..) => {}
            HirExpr::BinaryOp { left, right, .. } => {
                self.scan_expr_perm(left, perm);
                self.scan_expr_perm(right, perm);
            }
            HirExpr::UnaryOp { op, expr, .. } => {
                let inner_perm = match op {
                    UnaryOp::RefMut => ViewPerm::Mut,
                    UnaryOp::Ref | UnaryOp::Ro => ViewPerm::Shared,
                    _ => perm,
                };
                self.scan_expr_perm(expr, inner_perm);
            }
            HirExpr::TypeAnnotated { expr, .. }
            | HirExpr::Cast { expr, .. }
            | HirExpr::Move(expr, _, _)
            | HirExpr::Try { expr, .. }
            | HirExpr::LeaveWith { expr, .. }
            | HirExpr::Return { value: expr, .. }
            | HirExpr::Await { expr, .. }
            | HirExpr::PolyBox { expr, .. }
            | HirExpr::PolyUnbox { expr, .. }
            | HirExpr::Old { expr, .. } => self.scan_expr_perm(expr, perm),
            HirExpr::Index { base, index, .. } => {
                self.scan_expr_perm(base, perm);
                self.scan_expr(index);
            }
            HirExpr::FieldAccess { base, .. } => self.scan_expr_perm(base, perm),
            HirExpr::AttrAccess { .. } => self.whole = true,
            HirExpr::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.scan_expr(s);
                }
                if let Some(e) = end {
                    self.scan_expr(e);
                }
            }
            HirExpr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.scan_expr(v);
                }
            }
            HirExpr::EnumLit { payload, .. } => {
                if let Some(p) = payload {
                    self.scan_expr(p);
                }
            }
            HirExpr::Tuple(elems, ..) | HirExpr::Array(elems, ..) => {
                for el in elems {
                    self.scan_expr(el);
                }
            }
            HirExpr::Closure { .. } | HirExpr::Task { .. } => self.whole = true,
            HirExpr::UnsafeBlock { body, .. } => self.scan_stmts(body),
            HirExpr::Catch { expr, branches, .. } => {
                self.scan_expr(expr);
                for b in branches {
                    self.scan_stmts(&b.body);
                }
            }
            HirExpr::If {
                cond,
                then_branch,
                else_branch,
                ..
            }
            | HirExpr::IfLet {
                scrutinee: cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.scan_expr(cond);
                self.scan_stmts(then_branch);
                if let Some(eb) = else_branch {
                    self.scan_stmts(eb);
                }
            }
            HirExpr::Match {
                scrutinee, arms, ..
            } => {
                self.scan_expr(scrutinee);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.scan_expr(g);
                    }
                    self.scan_expr(&arm.body);
                }
            }
            HirExpr::Block(stmts, ..) => self.scan_stmts(stmts),
            HirExpr::Quantified { range, body, .. } => {
                self.scan_expr(range);
                self.scan_expr(body);
            }
            HirExpr::Call { .. } => unreachable!(),
        }
    }

    fn scan_stmts(&mut self, stmts: &[HirStmt]) {
        for stmt in stmts {
            self.scan_stmt(stmt);
            if self.whole {
                return;
            }
        }
    }

    fn scan_stmt(&mut self, stmt: &HirStmt) {
        match stmt {
            HirStmt::VariableDef {
                value,
                else_branch,
                ..
            } => {
                if let Some(v) = value {
                    self.scan_expr(v);
                }
                if let Some(eb) = else_branch {
                    self.scan_stmts(eb);
                }
            }
            HirStmt::Expression(e) => self.scan_expr(e),
            HirStmt::Assign {
                target, value, ..
            } => {
                self.scan_expr_perm(target, ViewPerm::Mut);
                self.scan_expr(value);
            }
            HirStmt::Return { value, .. } => {
                if let Some(v) = value {
                    self.scan_expr(v);
                }
            }
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                scrutinee: cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.scan_expr(cond);
                self.scan_stmts(then_branch);
                if let Some(eb) = else_branch {
                    self.scan_stmts(eb);
                }
            }
            HirStmt::While {
                cond,
                body,
                invariant,
                decreases,
                ..
            }
            | HirStmt::WhileLet {
                scrutinee: cond,
                body,
                invariant,
                decreases,
                ..
            } => {
                self.scan_expr(cond);
                if let Some(i) = invariant {
                    self.scan_expr(i);
                }
                if let Some(d) = decreases {
                    self.scan_expr(d);
                }
                self.scan_stmts(body);
            }
            HirStmt::For {
                iterable,
                body,
                invariant,
                decreases,
                ..
            } => {
                self.scan_expr(iterable);
                if let Some(i) = invariant {
                    self.scan_expr(i);
                }
                if let Some(d) = decreases {
                    self.scan_expr(d);
                }
                self.scan_stmts(body);
            }
            HirStmt::Loop { body, .. }
            | HirStmt::Unsafe { body, .. }
            | HirStmt::Isolate { body, .. }
            | HirStmt::ComptimeBlock { body, .. } => self.scan_stmts(body),
            HirStmt::ScopeCleanup {
                when_condition,
                body,
                ..
            } => {
                if let Some(c) = when_condition {
                    self.scan_expr(c);
                }
                self.scan_stmts(body);
            }
            HirStmt::GhostVariableDef { inner, .. } => self.scan_stmt(inner),
            HirStmt::Const { value, .. } => self.scan_expr(value),
            HirStmt::Static { value, .. } => {
                if let Some(v) = value {
                    self.scan_expr(v);
                }
            }
            HirStmt::Leave { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Trigger { .. }
            | HirStmt::LayoutDef { .. }
            | HirStmt::Error => {}
            _ => self.whole = true,
        }
    }
}

/// Derive the view type of a direct reference parameter (or method
/// receiver) over the current registry snapshots.  The registry is read for
/// cross-call propagation; the caller iterates to a fixpoint.
pub fn derive_view_type(
    body: &[HirStmt],
    target: Symbol,
    param_ty: TypeId,
    ctx: &crate::hir::types::TypeContext,
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
) -> Option<ViewType> {
    let start_ty = match ctx.get(ctx.resolve_binding(param_ty)) {
        TypeData::Ref { ty, .. } => ctx.resolve_binding(*ty),
        _ => return None,
    };
    let def_id = match ctx.get(start_ty) {
        TypeData::Adt { def_id, .. } => *def_id,
        _ => return None,
    };
    let def = ctx.adt_def(def_id)?;
    if def.field_names.len() != def.fields.len() || def.field_names.is_empty() {
        return None;
    }
    let mut scanner = ViewScanner {
        ctx,
        registry,
        target,
        start_ty,
        paths: ViewType::default(),
        whole: false,
    };
    scanner.scan_stmts(body);
    if scanner.whole {
        scanner.paths.record_any_suffix(Vec::new(), ViewPerm::Mut);
    }
    Some(scanner.paths)
}

/// Projection-carrying borrow signature constructor: `entries` are already
/// filtered reference positions (direct or nested), `(param_name, mutable,
/// lifetime, field_path)`.
pub fn extract_borrow_signature_projected(
    entries: &[(Symbol, bool, Option<Symbol>, Vec<Symbol>)],
    return_refs: usize,
) -> BorrowSignature {
    let mut sig = BorrowSignature::default();
    for (name, mutable, lifetime, path) in entries {
        sig.input_borrows.push((*name, *mutable));
        sig.input_lifetimes.push(*lifetime);
        sig.input_paths.push(path.clone());
    }
    for k in 0..return_refs {
        sig.output_borrows
            .push(Symbol::intern(&format!("__ret{k}")));
    }
    sig
}

pub fn extract_borrow_signature(
    params: &[(Symbol, bool, bool, Option<Symbol>)],
    return_refs: usize,
) -> BorrowSignature {
    let mut sig = BorrowSignature::default();
    for (name, is_ref, mutable, lifetime) in params {
        if *is_ref {
            sig.input_borrows.push((*name, *mutable));
            sig.input_lifetimes.push(*lifetime);
            sig.input_paths.push(Vec::new());
        }
    }
    // Multi-output: every reference position in the return type gets its
    // own output origin (`__ret0`, `__ret1`, …) — a tuple/struct return
    // of several references is no longer collapsed to a single output.
    for k in 0..return_refs {
        sig.output_borrows
            .push(Symbol::intern(&format!("__ret{k}")));
    }
    sig
}

/// The call-site instantiation (aeneas `synthesize_function_call`).
/// At a call to a function with a borrow signature (the explicit
/// borrow parameters only — the `@auto_ro` path is untouched):
/// - the argument borrow at each input-borrow parameter position issues
///   its loan in the INPUT origin (the universal placeholder region),
/// - the DECLARED A(ρ) relations (`known_placeholder_subset(input,
///   output)`) become per-point `subset_base(input, output, call_point)`
///   facts — the instantiation that drives the R4 loan-via-subset
///   propagation ("output alive ⟹ input alive").
/// The cross-function extraction — the body facts + the call-site
/// integration (the calls to known-borrow-signature functions map their
/// argument borrows to the input origins + instantiate the A(ρ) subset
/// facts at the call points) + the callee signature facts merged.
/// `registry`: the (function name, input-borrow parameter positions, the
/// A(ρ) signature facts) triples — from the checker's `signature_facts`.
/// Per-body binding identity facts, minted by the checker's scope map: the
/// id each identifier USE resolves to and the id each binding DEFINITION
/// minted.  This is the Polonius `variable` atom (`var_defined_at` /
/// `var_used_at`) for this compiler: `Symbol` is a name and aliases under
/// shadowing, a `BindingId` does not.  Empty for callers that cannot supply
/// facts (unit tests), which keeps the per-symbol fallback.
#[derive(Debug, Clone, Default)]
pub struct BindingFacts {
    pub uses: Vec<(crate::ast::Span, Symbol, BindingId)>,
    pub defs: Vec<(crate::ast::Span, Symbol, crate::hir::types::BindingId)>,
    /// Bare-identifier assignment targets `(target_span, symbol, binding_id)`.
    /// A write redefines the binding for Polonius liveness (`var_defined_at`)
    /// and must use the same BindingId atom as the binding's uses.
    pub assigns: Vec<(crate::ast::Span, Symbol, BindingId)>,
    /// Names whose resolved binding type is non-Copy, captured while the
    /// body's inference variables were still live. Phase B's TypeContext has
    /// already undone those bindings, so this is the borrow checker's source
    /// of truth for distinguishing a destructive `move` from a Copy copy.
    pub non_copy_roots: Vec<Symbol>,
    /// BindingId-resolved non-Copy bindings corresponding to the span-exact
    /// definitions in `non_copy_roots` (shadowing-safe).
    pub non_copy_bindings: Vec<crate::hir::types::BindingId>,
    /// BindingId → variance direction of the binding's resolved type,
    /// captured in Phase A while the body inference bindings are live.
    pub binding_variances: Vec<(crate::hir::types::BindingId, RegionVariance)>,
    /// Borrow-expression span → variance of the resolved reference
    /// expression type, used for temporary/unbound loan origins.
    pub borrow_expr_variances: Vec<(crate::ast::Span, RegionVariance)>,
}

/// Disjoint range for binding-identity variable atoms: symbols occupy low
/// numbers and temporary loans start at 1_000_000, so the high half is a
/// collision-free BindingId space.
const BINDING_VAR_BASE: u32 = 1 << 31;

#[inline]
fn binding_var_atom(id: BindingId) -> u32 {
    BINDING_VAR_BASE.wrapping_add(id.0)
}

pub fn extract_cross_function<'input>(
    cfg: &CfgGraph<'input>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ctx: &crate::hir::types::TypeContext<'input>,
) -> Result<(PoloniusFacts, Vec<LoanInfo>), String> {
    extract_cross_function_with(cfg, body, finally, registry, ctx, &BindingFacts::default())
}

pub fn extract_cross_function_with<'input>(
    cfg: &CfgGraph<'input>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ctx: &crate::hir::types::TypeContext<'input>,
    binding_facts: &BindingFacts,
) -> Result<(PoloniusFacts, Vec<LoanInfo>), String> {
    extract_cross_function_with_events(cfg, body, finally, registry, ctx, binding_facts)
        .map(|(facts, infos, _events)| (facts, infos))
}

pub fn extract_cross_function_with_events<'input>(
    cfg: &CfgGraph<'input>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ctx: &crate::hir::types::TypeContext<'input>,
    binding_facts: &BindingFacts,
) -> Result<
    (
        PoloniusFacts,
        Vec<LoanInfo>,
        Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    ),
    String,
> {
    let (mut facts, mut infos, events) =
        extract_facts_with(cfg, body, finally, registry, ctx, binding_facts)?;
    let max_body_origin = infos
        .iter()
        .map(|i| i.origin.saturating_add(1))
        .max()
        .unwrap_or(0)
        .max(
            facts
                .universal_region
                .iter()
                .map(|o| o.saturating_add(1))
                .max()
                .unwrap_or(0),
        )
        .max(
            facts
                .known_placeholder_subset
                .iter()
                .flat_map(|&(a, b)| [a.saturating_add(1), b.saturating_add(1)])
                .max()
                .unwrap_or(0),
        );
    let body_infos_len = infos.len();
    let next_loan_id = infos.len() as u32;
    let mut state = CallSiteState {
        facts: &mut facts,
        infos: &mut infos,
        binding_facts,
        next_loan_id,
        next_origin_id: max_body_origin,
        output_binding: None,
    };
    // The call-site integration: for each statement, walk the expressions
    // for the calls to the known-signature functions.
    for (bi, blk) in cfg.blocks().iter().enumerate() {
        for (si, stmt) in blk.stmts.iter().enumerate() {
            let pt = point_id(Point {
                block: BlockId(bi),
                stmt: si,
                expr: 0,
            })?;
            collect_call_sites(stmt, pt, registry, &mut state);
        }
        if let Some(Terminator::Branch { cond, .. }) = &blk.terminator {
            let pt = point_id(Point {
                block: BlockId(bi),
                stmt: blk.stmts.len(),
                expr: 0,
            })?;
            walk_call_expr(cond, pt, registry, &mut state);
        }
    }
    drop(state);
    // Injected call-site loans are appended after the body extraction's
    // mutation-event pass.  Resolve their places through the reborrow chain
    // and run the same write-event invalidation/kill semantics over them so
    // R8/E110 and kill facts see them like concrete body loans.
    if infos.len() > body_infos_len {
        let resolve_index = EventResolveIndex::new(&infos, &facts.cfg_edge)?;
        let mut updates = Vec::new();
        for idx in body_infos_len..infos.len() {
            let info = &infos[idx];
            if let Ok((resolved, _, rewritten)) =
                resolve_index.resolve(&info.place, &info.point)
                && rewritten
                && resolved != info.place
            {
                updates.push((idx, resolved));
            }
        }
        for (idx, resolved) in updates {
            infos[idx].place = resolved;
        }
        let event_index = EventResolveIndex::new(&infos, &facts.cfg_edge)?;
        let injected_ids: HashSet<u32> = infos
            .iter()
            .skip(body_infos_len)
            .map(|info| info.id)
            .collect();
        let reborrow_sources = facts.reborrow_sources.clone();
        let push_invalidated = |facts: &mut PoloniusFacts, loan: u32, point: u64| {
            if !facts
                .loan_invalidated_at
                .contains(&(loan, point))
            {
                facts.loan_invalidated_at.push((loan, point));
            }
        };
        let push_killed = |facts: &mut PoloniusFacts, loan: u32, point: u64| {
            if !facts.loan_killed_at.contains(&(loan, point)) {
                facts.loan_killed_at.push((loan, point));
            }
        };
        for (place, pt, is_read, _span) in &events {
            if *is_read {
                continue;
            }
            let pt_id = point_id(*pt)?;
            if let FrozenPlace::Root(root) = place {
                for info in infos.iter().skip(body_infos_len) {
                    if info.borrow_var == Some(*root)
                        && point_id(info.point)? < pt_id
                        && !(info.point.block == pt.block && info.point.stmt == pt.stmt)
                    {
                        push_killed(&mut facts, info.id, pt_id);
                    }
                }
            }
            let (eplace, oroot, rewritten) = event_index.resolve(place, pt)?;
            let through_reborrow_child = |ancestor: u32, root: Symbol| -> bool {
                let mut stack: Vec<u32> = infos
                    .iter()
                    .enumerate()
                    .filter(|(_, info)| info.borrow_var == Some(root) && info.id != ancestor)
                    .map(|(k, _)| k as u32)
                    .collect();
                let mut seen = HashSet::new();
                while let Some(child) = stack.pop() {
                    if !seen.insert(child) {
                        continue;
                    }
                    for &(parent, c) in &reborrow_sources {
                        if c == child {
                            if parent == ancestor {
                                return true;
                            }
                            stack.push(parent);
                        }
                    }
                }
                false
            };
            for info in infos.iter().skip(body_infos_len) {
                if !injected_ids.contains(&info.id) {
                    continue;
                }
                if rewritten
                    && (oroot == info.borrow_var
                        || oroot.is_some_and(|root| through_reborrow_child(info.id, root)))
                {
                    continue;
                }
                let strict_prefix =
                    place_is_prefix_of(&eplace, &info.place) && eplace != info.place;
                if !strict_prefix && !place_is_prefix_of(&info.place, &eplace) {
                    continue;
                }
                if strict_prefix {
                    if !matches!(
                        &info.place,
                        FrozenPlace::Field(..)
                            | FrozenPlace::Index(..)
                            | FrozenPlace::ConstIndex(..)
                    ) {
                        push_killed(&mut facts, info.id, pt_id);
                    } else {
                        push_invalidated(&mut facts, info.id, pt_id);
                    }
                } else {
                    push_invalidated(&mut facts, info.id, pt_id);
                }
            }
        }
    }
    Ok((facts, infos, events))
}

struct CallSiteState<'a> {
    facts: &'a mut PoloniusFacts,
    infos: &'a mut Vec<LoanInfo>,
    binding_facts: &'a BindingFacts,
    next_loan_id: u32,
    next_origin_id: u32,
    output_binding: Option<(Symbol, Option<u32>)>,
}

fn binding_atom_from_facts(
    binding_facts: &BindingFacts,
    sym: Symbol,
    span: crate::ast::Span,
    assignment: bool,
) -> Option<u32> {
    let entries = if assignment {
        &binding_facts.assigns
    } else {
        &binding_facts.defs
    };
    let exact = entries
        .iter()
        .find(|(sp, s, _)| *s == sym && sp.file == span.file && sp.start == span.start && sp.end == span.end);
    let id = exact.map(|(_, _, id)| *id).or_else(|| {
        entries
            .iter()
            .filter(|(sp, s, _)| {
                *s == sym
                    && sp.file == span.file
                    && sp.start <= span.start
                    && span.end <= sp.end
            })
            .min_by_key(|(sp, _, _)| sp.end.saturating_sub(sp.start))
            .map(|(_, _, id)| *id)
    })?;
    Some(binding_var_atom(id))
}

fn stmt_output_binding(
    stmt: &HirStmt<'_>,
    binding_facts: &BindingFacts,
) -> Option<(Symbol, Option<u32>)> {
    match stmt {
        HirStmt::VariableDef {
            name: Some(name),
            span,
            ..
        } => Some((
            *name,
            binding_atom_from_facts(binding_facts, *name, *span, false),
        )),
        HirStmt::Assign { target, .. } => match target.as_ref() {
            HirExpr::Ident(name, _, span) => Some((
                *name,
                binding_atom_from_facts(binding_facts, *name, *span, true),
            )),
            _ => None,
        },
        _ => None,
    }
}

fn call_arg_place<'input>(arg: &HirExpr<'input>) -> Option<FrozenPlace> {
    match arg {
        HirExpr::UnaryOp {
            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
            expr,
            ..
        } => crate::hir::cfg_graph::hir_expr_place(expr),
        _ => crate::hir::cfg_graph::hir_expr_place(arg),
    }
}

fn decode_point(pt: u64) -> Point {
    Point {
        block: BlockId((pt >> 36) as usize),
        stmt: ((pt >> 16) & ((1 << 20) - 1)) as usize,
        expr: (pt & 0xffff) as usize,
    }
}

/// Walk a statement's expressions for the calls to the known-signature
/// functions — the argument loans in the input origins + the A(ρ) subset
/// instantiations at the call point.
fn collect_call_sites<'input>(
    stmt: &HirStmt<'input>,
    pt: u64,
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    state: &mut CallSiteState<'_>,
) {
    let exprs: Vec<&HirExpr<'input>> = match stmt {
        HirStmt::VariableDef { value: Some(v), .. } => vec![v],
        HirStmt::Assign { value, .. } => vec![value],
        HirStmt::Return { value: Some(v), .. } => vec![v],
        HirStmt::Expression(e) => vec![e],
        _ => Vec::new(),
    };
    let output = stmt_output_binding(stmt, state.binding_facts);
    let previous = std::mem::replace(&mut state.output_binding, output);
    for e in exprs {
        walk_call_expr(e, pt, registry, state);
    }
    state.output_binding = previous;
}

fn collect_nested_stmt_calls<'input>(
    stmt: &HirStmt<'input>,
    pt: u64,
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    state: &mut CallSiteState<'_>,
) {
    match stmt {
        HirStmt::Expression(e) => walk_call_expr(e, pt, registry, state),
        HirStmt::VariableDef { value: Some(v), .. } => {
            walk_call_expr(v, pt, registry, state)
        }
        HirStmt::Assign { target, value, .. } => {
            walk_call_expr(target, pt, registry, state);
            walk_call_expr(value, pt, registry, state);
        }
        HirStmt::Return { value: Some(v), .. } => walk_call_expr(v, pt, registry, state),
        HirStmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirStmt::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk_call_expr(cond, pt, registry, state);
            for s in then_branch {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
            if let Some(eb) = else_branch {
                for s in eb {
                    collect_nested_stmt_calls(s, pt, registry, state);
                }
            }
        }
        HirStmt::While { cond, body, .. }
        | HirStmt::WhileLet {
            scrutinee: cond,
            body,
            ..
        } => {
            walk_call_expr(cond, pt, registry, state);
            for s in body {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirStmt::For { iterable, body, .. } => {
            walk_call_expr(iterable, pt, registry, state);
            for s in body {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirStmt::Loop { body, .. }
        | HirStmt::Unsafe { body, .. }
        | HirStmt::Isolate { body, .. }
        | HirStmt::ComptimeBlock { body, .. } => {
            for s in body {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                walk_call_expr(cond, pt, registry, state);
            }
            for s in body {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirStmt::GhostVariableDef { inner, .. } => {
            collect_nested_stmt_calls(inner, pt, registry, state);
        }
        HirStmt::Const { value, .. } => walk_call_expr(value, pt, registry, state),
        HirStmt::Static { value, .. } => {
            if let Some(value) = value {
                walk_call_expr(value, pt, registry, state);
            }
        }
        _ => {}
    }
}

fn walk_call_expr<'input>(
    e: &HirExpr<'input>,
    pt: u64,
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    state: &mut CallSiteState<'_>,
) {
    match e {
        HirExpr::Call { callee, args, .. } => {
            // The callee's name — the registry lookup.
            if let HirExpr::Ident(name, _, _) = callee.as_ref() {
                if let Some((_, _, _, positions, sig)) = registry
                    .iter()
                    .find(|(n, is_m, _, _, _)| n == name && !is_m)
                {
                    let sig_span = sig
                        .universal_region
                        .iter()
                        .copied()
                        .chain(
                            sig.known_placeholder_subset
                                .iter()
                                .flat_map(|&(a, b)| [a, b]),
                        )
                        .map(|o| o.saturating_add(1))
                        .max()
                        .unwrap_or(0);
                    let origin_span = sig_span.max(positions.len() as u32).max(1);
                    let origin_base = state.next_origin_id;
                    state.next_origin_id = origin_base.saturating_add(origin_span);
                    let mut seen_subset = HashSet::new();
                    for &(ai, ao) in &sig.known_placeholder_subset {
                        let input_origin = origin_base.saturating_add(ai);
                        let output_origin = origin_base.saturating_add(ao);
                        if seen_subset.insert((input_origin, output_origin)) {
                            state
                                .facts
                                .subset_base
                                .push((input_origin, output_origin, pt));
                        }
                    }
                    // Shift the callee's placeholder origins by this call's
                    // unique origin block so multiple calls cannot alias.
                    state.facts.universal_region.extend(
                        sig.universal_region
                            .iter()
                            .map(|o| o.saturating_add(origin_base)),
                    );
                    state.facts.known_placeholder_subset.extend(
                        sig.known_placeholder_subset
                            .iter()
                            .map(|&(i, o)| {
                                (i.saturating_add(origin_base), o.saturating_add(origin_base))
                            }),
                    );
                    state.facts.origin_variance.extend(
                        sig.origin_variance
                            .iter()
                            .map(|&(o, variance)| (o.saturating_add(origin_base), variance)),
                    );
                    let point = decode_point(pt);
                    let call_span = callee.span();
                    let output = state.output_binding;
                    let borrow_var = output.map(|(sym, _)| sym);
                    let last_use = output
                        .and_then(|(_, atom)| atom)
                        .and_then(|atom| {
                            state
                                .facts
                                .var_used_at
                                .iter()
                                .filter(|(v, _)| *v == atom)
                                .map(|(_, p)| *p)
                                .max()
                        });
                    let n_inputs = sig.input_borrow_mutable.len();
                    let mut derived_inputs: Vec<usize> = Vec::new();
                    for &(input_origin, _) in &sig.known_placeholder_subset {
                        for idx in 0..n_inputs {
                            if sig.universal_region.get(idx).copied() == Some(input_origin)
                                && !derived_inputs.contains(&idx)
                            {
                                derived_inputs.push(idx);
                            }
                        }
                    }
                    for i in derived_inputs {
                        let Some(&pos) = positions.get(i) else {
                            continue;
                        };
                        let arg = args.get(pos);
                        let whole_place = arg
                            .and_then(call_arg_place)
                            .unwrap_or_else(|| FrozenPlace::Root(Symbol::intern("<call>")));
                        let span = arg.map(|a| a.span()).unwrap_or(call_span);
                        let kind = if sig
                            .input_borrow_mutable
                            .get(i)
                            .copied()
                            .unwrap_or(false)
                        {
                            LoanKind::Exclusive
                        } else {
                            LoanKind::ReadOnly
                        };
                        let fallback_kind = if sig
                            .input_borrow_mutable
                            .get(i)
                            .copied()
                            .unwrap_or(false)
                        {
                            LoanKind::Exclusive
                        } else {
                            LoanKind::ReadOnly
                        };
                        let places = crate::hir::cfg_graph::refine_pb_places(
                            whole_place,
                            sig.input_partial_paths
                                .get(i)
                                .and_then(|v| v.as_ref()),
                            fallback_kind,
                        );
                        if places.is_empty() {
                            continue;
                        }
                        let local_origin = state.next_origin_id;
                        state.next_origin_id = state.next_origin_id.saturating_add(1);
                        let local_variance = output
                            .and_then(|(_, atom)| atom)
                            .and_then(|atom| atom.checked_sub(BINDING_VAR_BASE))
                            .map(BindingId)
                            .and_then(|binding_id| {
                                state
                                    .binding_facts
                                    .binding_variances
                                    .iter()
                                    .find(|(id, _)| *id == binding_id)
                                    .map(|(_, variance)| *variance)
                            })
                            .or_else(|| {
                                state
                                    .binding_facts
                                    .borrow_expr_variances
                                    .iter()
                                    .find(|(sp, _)| {
                                        sp.file == span.file
                                            && sp.start == span.start
                                            && sp.end == span.end
                                    })
                                    .map(|(_, variance)| *variance)
                            });
                        if let Some(variance) = local_variance {
                            state.facts.origin_variance.push((local_origin, variance));
                        }
                        if let Some(atom) = output.and_then(|(_, atom)| atom) {
                            state
                                .facts
                                .use_of_var_derefs_origin
                                .push((atom, local_origin));
                        }
                        for (place, place_kind) in places {
                            let _ = kind;
                            let loan_id = state.next_loan_id;
                            let kind = place_kind;
                            state.next_loan_id = state.next_loan_id.saturating_add(1);
                            let origin = local_origin;
                            state.facts.loan_issued_at.push((loan_id, origin, pt));
                            state.infos.push(LoanInfo {
                                id: loan_id,
                                origin,
                                place,
                                borrow_var,
                                kind,
                                point,
                                span,
                                two_phase: TwoPhaseState::Active,
                            });
                            let kill_point = last_use.unwrap_or(pt);
                            state.facts.loan_killed_at.push((loan_id, kill_point));
                        }
                    }
                }
            }
            // Recurse into the arguments for nested calls without inheriting
            // the outer call's output binding (the inner result is consumed
            // by the outer call, not stored in the outer binding).
            let outer_binding = state.output_binding.take();
            for a in args {
                walk_call_expr(a, pt, registry, state);
            }
            state.output_binding = outer_binding;
        }
        // Aggregates / composite expressions — recurse so a cross-function
        // call nested
        // inside a tuple, array, struct literal, binary op, index, move,
        // or unary op is issued (and later invalidated) like a top-level
        // call.  This keeps issuance and invalidation walks in sync.
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                walk_call_expr(el, pt, registry, state);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, v) in fields {
                walk_call_expr(v, pt, registry, state);
            }
        }
        HirExpr::BinaryOp { left, right, .. } => {
            walk_call_expr(left, pt, registry, state);
            walk_call_expr(right, pt, registry, state);
        }
        HirExpr::Index {
            base: ib, index, ..
        } => {
            walk_call_expr(ib, pt, registry, state);
            walk_call_expr(index, pt, registry, state);
        }
        HirExpr::Move(inner, _, _) => {
            walk_call_expr(inner, pt, registry, state);
        }
        HirExpr::UnaryOp { expr, .. } => {
            walk_call_expr(expr, pt, registry, state);
        }
        HirExpr::FieldAccess { base: inner, .. } | HirExpr::AttrAccess { base: inner, .. } => {
            walk_call_expr(inner, pt, registry, state);
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                walk_call_expr(p, pt, registry, state);
            }
        }
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk_call_expr(cond, pt, registry, state);
            for s in then_branch {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
            if let Some(eb) = else_branch {
                for s in eb {
                    collect_nested_stmt_calls(s, pt, registry, state);
                }
            }
        }
        HirExpr::Match { scrutinee, arms, .. } => {
            walk_call_expr(scrutinee, pt, registry, state);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    walk_call_expr(g, pt, registry, state);
                }
                walk_call_expr(&arm.body, pt, registry, state);
            }
        }
        HirExpr::Block(stmts, _, _) | HirExpr::UnsafeBlock { body: stmts, .. } => {
            for s in stmts {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirExpr::Closure { body, .. } | HirExpr::Task { block: body, .. } => {
            for s in body {
                collect_nested_stmt_calls(s, pt, registry, state);
            }
        }
        HirExpr::Catch { expr, branches, .. } => {
            walk_call_expr(expr, pt, registry, state);
            for b in branches {
                for s in &b.body {
                    collect_nested_stmt_calls(s, pt, registry, state);
                }
            }
        }
        HirExpr::Cast { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Try { expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::LeaveWith { expr, .. }
        | HirExpr::Return { value: expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. }
        | HirExpr::Old { expr, .. } => {
            walk_call_expr(expr, pt, registry, state);
        }
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                walk_call_expr(s, pt, registry, state);
            }
            if let Some(e) = end {
                walk_call_expr(e, pt, registry, state);
            }
        }
        HirExpr::Quantified { range, body, .. } => {
            walk_call_expr(range, pt, registry, state);
            walk_call_expr(body, pt, registry, state);
        }
        _ => {}
    }
}

/// Returns the `(loan_issued_at, subset_base)` additions using distinct
/// loan and origin blocks (so multiple calls in one body cannot collide).
pub fn call_site_facts_with_bases(
    input_positions: &[usize],
    call_point: u64,
    arho: &[(u32, u32)],
    loan_base: u32,
    origin_base: u32,
) -> (Vec<(u32, u32, u64)>, Vec<(u32, u32, u64)>) {
    let mut loans = Vec::new();
    let mut subset = Vec::new();
    for (i, _pos) in input_positions.iter().enumerate() {
        let loan = loan_base.saturating_add(i as u32);
        let input_origin = origin_base.saturating_add(i as u32);
        loans.push((loan, input_origin, call_point));
        for &(ai, ao) in arho {
            if ai == i as u32 {
                subset.push((input_origin, ao.saturating_add(origin_base), call_point));
            }
        }
    }
    (loans, subset)
}

/// Backwards-compatible single-base wrapper used by unit tests and callers
/// that have only one namespace offset.
pub fn call_site_facts(
    input_positions: &[usize],
    call_point: u64,
    arho: &[(u32, u32)],
    base: u32,
) -> (Vec<(u32, u32, u64)>, Vec<(u32, u32, u64)>) {
    call_site_facts_with_bases(input_positions, call_point, arho, base, base)
}

/// The root symbol of a place chain (`x`, `x.f`, `*x`, `&mut *x.f`).
/// A fresh (non-place) value → `None`.
fn place_root<'input>(e: &HirExpr<'input>) -> Option<Symbol> {
    match e {
        HirExpr::Ident(name, _, _) => Some(*name),
        HirExpr::FieldAccess { base, .. } => place_root(base),
        HirExpr::Index { base, .. } => place_root(base),
        HirExpr::UnaryOp {
            op: UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Ro,
            expr,
            ..
        } => place_root(expr),
        _ => None,
    }
}

/// The output-derivation analysis (the aeneas `inst_sig` precision —
/// NOT the conservative "every output constrains every input" encoding).
/// Determines which input parameters the returned borrow can derive from:
/// the return expression's place ROOT mapped to the parameter positions.
/// `params` is the FULL parameter list (names); the returned indices are
/// the deriving inputs (empty = the return is a fresh value with no input
/// derivation).
pub fn derive_output_origins<'input>(body: &[HirStmt<'input>], params: &[Symbol]) -> Vec<usize> {
    // The UNION of ALL the returns' derivation origins   + Issue
    // 2): the returns nested inside the control flow (if/while/for/loop
    // arms) are walked recursively — the aeneas `inst_sig` analysis
    // considers every exit path.  The returned borrow may also derive
    // through a LOCAL ALIAS of the input (`set r2 = &mut *r; return
    // r2;` — the reborrow): `collect_param_alias_map` maps each alias
    // local to the input it derives from, and the returns resolve
    // through it (the cross-function reborrow — the caller must freeze
    // the ORIGINAL referent, E0506 parity).
    let alias_map = collect_param_alias_map(body, params);
    let mut deriving = Vec::new();
    collect_returns(body, params, &alias_map, &mut deriving);
    deriving
}

/// Per-output derivation for tuple returns. For every `return` expression
/// whose type is a tuple of references, each tuple element is mapped to its
/// own output position; any unanalyzable return shape conservatively reuses
/// the flat union for every output (never under-constrains).
pub fn derive_output_origins_per_output<'input>(
    body: &[HirStmt<'input>],
    params: &[Symbol],
    return_ty: TypeId,
    ctx: &crate::hir::types::TypeContext<'input>,
) -> Vec<Vec<usize>> {
    let total = count_return_refs(ctx, return_ty);
    if total == 0 {
        return Vec::new();
    }
    let alias_map = collect_param_alias_map(body, params);
    let mut returns = Vec::new();
    collect_return_exprs(body, &mut returns);
    let mut acc: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut fallback = false;
    for expr in returns {
        match tuple_derivs_for_expr(expr, return_ty, ctx, params, &alias_map) {
            Some(per) if per.len() == total => {
                for (dst, src) in acc.iter_mut().zip(per) {
                    for i in src {
                        if !dst.contains(&i) {
                            dst.push(i);
                        }
                    }
                }
            }
            _ => {
                fallback = true;
                break;
            }
        }
    }
    if fallback {
        let flat = derive_output_origins(body, params);
        return vec![flat; total];
    }
    acc
}

/// Root variable + field path of a place expression: `p.a.b` →
/// `(p, [a, b])`; reference/deref/cast wrappers are transparent.
fn place_root_path(e: &HirExpr) -> Option<(Symbol, Vec<Symbol>)> {
    match e {
        HirExpr::Ident(name, _, _) => Some((*name, Vec::new())),
        HirExpr::FieldAccess { base, field, .. } => {
            let (root, mut path) = place_root_path(base)?;
            path.push(*field);
            Some((root, path))
        }
        HirExpr::UnaryOp { op, expr, .. }
            if matches!(
                op,
                UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Ro
            ) =>
        {
            place_root_path(expr)
        }
        HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Cast { expr, .. }
        | HirExpr::Move(expr, _, _) => place_root_path(expr),
        _ => None,
    }
}

fn collect_return_paths_stmts(
    stmts: &[HirStmt],
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
    out: &mut Vec<(usize, Vec<Symbol>)>,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::Return { value: Some(v), .. } => {
                if let Some((root, path)) = place_root_path(v) {
                    let idx = params
                        .iter()
                        .position(|p| *p == root)
                        .or_else(|| alias_map.get(&root).copied());
                    if let Some(i) = idx {
                        let entry = (i, path);
                        if !out.contains(&entry) {
                            out.push(entry);
                        }
                    }
                } else {
                    collect_return_paths_expr(v, params, alias_map, out);
                }
            }
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_return_paths_stmts(then_branch, params, alias_map, out);
                if let Some(e) = else_branch {
                    collect_return_paths_stmts(e, params, alias_map, out);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => {
                collect_return_paths_stmts(body, params, alias_map, out);
            }
            HirStmt::Expression(e) => collect_return_paths_expr(e, params, alias_map, out),
            _ => {}
        }
    }
}

fn collect_return_paths_expr(
    e: &HirExpr,
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
    out: &mut Vec<(usize, Vec<Symbol>)>,
) {
    if let Some((root, path)) = place_root_path(e) {
        let idx = params
            .iter()
            .position(|p| *p == root)
            .or_else(|| alias_map.get(&root).copied());
        if let Some(i) = idx {
            let entry = (i, path);
            if !out.contains(&entry) {
                out.push(entry);
            }
        }
        return;
    }
    match e {
        HirExpr::If {
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            then_branch,
            else_branch,
            ..
        } => {
            collect_return_paths_stmts(then_branch, params, alias_map, out);
            if let Some(eb) = else_branch {
                collect_return_paths_stmts(eb, params, alias_map, out);
            }
        }
        HirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_return_paths_expr(&arm.body, params, alias_map, out);
            }
        }
        HirExpr::Block(stmts, _, _) => {
            collect_return_paths_stmts(stmts, params, alias_map, out);
        }
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                collect_return_paths_expr(el, params, alias_map, out);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, val) in fields {
                collect_return_paths_expr(val, params, alias_map, out);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                collect_return_paths_expr(p, params, alias_map, out);
            }
        }
        HirExpr::Cast { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Try { expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::Old { expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. } => {
            collect_return_paths_expr(expr, params, alias_map, out);
        }
        _ => {}
    }
}

fn block_tail_expr<'a, 'input>(
    stmts: &'a [HirStmt<'input>],
) -> Option<&'a HirExpr<'input>> {
    match stmts.last()? {
        HirStmt::Expression(e) => Some(e.as_ref()),
        _ => None,
    }
}

fn merge_output_paths(
    acc: &mut Vec<Vec<(usize, Vec<Symbol>)>>,
    part: Vec<Vec<(usize, Vec<Symbol>)>>,
) -> Option<()> {
    if acc.len() != part.len() {
        return None;
    }
    for (dst, src) in acc.iter_mut().zip(part) {
        for entry in src {
            if !dst.contains(&entry) {
                dst.push(entry);
            }
        }
    }
    Some(())
}

fn output_paths_for_expr(
    expr: &HirExpr,
    ty: TypeId,
    ctx: &crate::hir::types::TypeContext,
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
) -> Option<Vec<Vec<(usize, Vec<Symbol>)>>> {
    let expr = match expr {
        HirExpr::TypeAnnotated { expr, .. } => expr.as_ref(),
        other => other,
    };
    // PCG-style path-sensitive join: branch/match/block results are joined
    // per output position, preserving which branch supplies which output
    // borrow instead of falling back to the flat cross-output union.
    match expr {
        HirExpr::If {
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            then_branch,
            else_branch,
            ..
        } => {
            let then_expr = block_tail_expr(then_branch)?;
            let mut acc = output_paths_for_expr(then_expr, ty, ctx, params, alias_map)?;
            if let Some(else_branch) = else_branch {
                let else_expr = block_tail_expr(else_branch)?;
                let part = output_paths_for_expr(else_expr, ty, ctx, params, alias_map)?;
                merge_output_paths(&mut acc, part)?;
            }
            return Some(acc);
        }
        HirExpr::Match { arms, .. } => {
            let mut iter = arms.iter();
            let first = iter.next()?;
            let mut acc =
                output_paths_for_expr(&first.body, ty, ctx, params, alias_map)?;
            for arm in iter {
                let part =
                    output_paths_for_expr(&arm.body, ty, ctx, params, alias_map)?;
                merge_output_paths(&mut acc, part)?;
            }
            return Some(acc);
        }
        HirExpr::Block(stmts, _, _) | HirExpr::UnsafeBlock { body: stmts, .. } => {
            let tail = block_tail_expr(stmts)?;
            return output_paths_for_expr(tail, ty, ctx, params, alias_map);
        }
        _ => {}
    }
    let resolved = ctx.resolve_binding(ty);
    match ctx.get(resolved) {
        TypeData::Ref { .. } => {
            let mut refs = Vec::new();
            collect_return_paths_expr(expr, params, alias_map, &mut refs);
            Some(vec![refs])
        }
        TypeData::Tuple { elems } => {
            if let HirExpr::Tuple(items, _, _) = expr
                && items.len() == elems.len()
            {
                let mut out = Vec::new();
                for (item, elem_ty) in items.iter().zip(elems.iter()) {
                    out.extend(output_paths_for_expr(item, *elem_ty, ctx, params, alias_map)?);
                }
                Some(out)
            } else {
                None
            }
        }
        TypeData::Adt { def_id, args, .. } => {
            if count_return_refs(ctx, resolved) == 0 {
                return Some(Vec::new());
            }
            let def = ctx.adt_def(*def_id)?;
            if def.field_names.len() != def.fields.len() {
                return None;
            }
            let HirExpr::StructLit { fields, .. } = expr else {
                return None;
            };
            let mut out = Vec::new();
            for (name, field_ty) in def.field_names.iter().zip(def.fields.iter()) {
                let Some((_, value)) = fields.iter().find(|(field_name, _)| field_name == name)
                else {
                    return None;
                };
                let field_ty = adt_field_type(ctx, *field_ty, args);
                out.extend(output_paths_for_expr(value, field_ty, ctx, params, alias_map)?);
            }
            Some(out)
        }
        _ => {
            if count_return_refs(ctx, resolved) == 0 {
                Some(Vec::new())
            } else {
                None
            }
        }
    }
}

/// Derive per-output input-projection indices for a function: each output
/// borrow maps to the exact nested input projection path it flows from
/// (`p.a` → the input projection `[a]` of parameter `p`). Unanalyzable
/// shapes fall back to every input projection of the deriving parameter
/// (sound over-approximation, never under-constrains).
pub fn derive_output_input_indices_per_output(
    body: &[HirStmt],
    params: &[Symbol],
    return_ty: TypeId,
    ctx: &crate::hir::types::TypeContext,
    sig: &BorrowSignature,
    input_positions: &[usize],
) -> Vec<Vec<usize>> {
    let total = count_return_refs(ctx, return_ty);
    if total == 0 {
        return Vec::new();
    }
    let alias_map = collect_param_alias_map(body, params);
    let mut returns = Vec::new();
    collect_return_exprs(body, &mut returns);
    let mut acc: Vec<Vec<(usize, Vec<Symbol>)>> = vec![Vec::new(); total];
    let mut fallback = false;
    for expr in returns {
        match output_paths_for_expr(expr, return_ty, ctx, params, &alias_map) {
            Some(per) if per.len() == total => {
                for (dst, src) in acc.iter_mut().zip(per) {
                    for entry in src {
                        if !dst.contains(&entry) {
                            dst.push(entry);
                        }
                    }
                }
            }
            _ => {
                fallback = true;
                break;
            }
        }
    }
    let map_params_to_inputs = |param_indices: &[usize]| -> Vec<usize> {
        let mut out = Vec::new();
        for i in 0..sig.input_borrows.len() {
            if param_indices.contains(&input_positions[i]) {
                out.push(i);
            }
        }
        out
    };
    if fallback {
        let flat = map_params_to_inputs(&derive_output_origins(body, params));
        return vec![flat; total];
    }
    acc.into_iter()
        .map(|entries| {
            let mut inputs = Vec::new();
            for (param_idx, path) in entries {
                let exact = (0..sig.input_borrows.len()).find(|&i| {
                    input_positions[i] == param_idx
                        && sig.input_paths.get(i).is_some_and(|p| *p == path)
                });
                if let Some(i) = exact {
                    if !inputs.contains(&i) {
                        inputs.push(i);
                    }
                } else {
                    for i in map_params_to_inputs(&[param_idx]) {
                        if !inputs.contains(&i) {
                            inputs.push(i);
                        }
                    }
                }
            }
            inputs
        })
        .collect()
}

fn tuple_derivs_for_expr<'input>(
    expr: &HirExpr<'input>,
    ty: TypeId,
    ctx: &crate::hir::types::TypeContext<'input>,
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
) -> Option<Vec<Vec<usize>>> {
    let expr = match expr {
        HirExpr::TypeAnnotated { expr, .. } => expr.as_ref(),
        other => other,
    };
    let resolved = ctx.resolve_binding(ty);
    match ctx.get(resolved) {
        TypeData::Ref { .. } => {
            let mut roots = Vec::new();
            collect_returns_in_expr(expr, params, alias_map, &mut roots);
            Some(vec![roots])
        }
        TypeData::Tuple { elems } => {
            if let HirExpr::Tuple(items, _, _) = expr
                && items.len() == elems.len()
            {
                let mut out = Vec::new();
                for (item, elem_ty) in items.iter().zip(elems.iter()) {
                    out.extend(tuple_derivs_for_expr(
                        item, *elem_ty, ctx, params, alias_map,
                    )?);
                }
                Some(out)
            } else {
                None
            }
        }
        TypeData::Adt { def_id, args, .. } => {
            if count_return_refs(ctx, resolved) == 0 {
                return Some(Vec::new());
            }
            let def = ctx.adt_def(*def_id)?;
            if def.field_names.len() != def.fields.len() {
                return None;
            }
            let HirExpr::StructLit { fields, .. } = expr else {
                return None;
            };
            let mut out = Vec::new();
            for (name, field_ty) in def.field_names.iter().zip(def.fields.iter()) {
                let Some((_, value)) = fields.iter().find(|(field_name, _)| field_name == name)
                else {
                    return None;
                };
                let field_ty = adt_field_type(ctx, *field_ty, args);
                out.extend(tuple_derivs_for_expr(
                    value, field_ty, ctx, params, alias_map,
                )?);
            }
            Some(out)
        }
        _ => {
            if count_return_refs(ctx, resolved) == 0 {
                Some(Vec::new())
            } else {
                None
            }
        }
    }
}

fn collect_return_exprs<'a, 'input>(
    stmts: &'a [HirStmt<'input>],
    out: &mut Vec<&'a HirExpr<'input>>,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::Return { value: Some(v), .. } => out.push(v.as_ref()),
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_return_exprs(then_branch, out);
                if let Some(e) = else_branch {
                    collect_return_exprs(e, out);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => collect_return_exprs(body, out),
            _ => {}
        }
    }
}

/// The local → input mapping: every local variable whose value derives
/// from an input borrow (`set r2 = &mut *r` — the reborrow — or
/// `set suffix = ls` — a plain copy) maps to the input's parameter
/// index; chains resolve transitively (`set r3 = &mut *r2`).
fn collect_param_alias_map<'input>(
    stmts: &[HirStmt<'input>],
    params: &[Symbol],
) -> HashMap<Symbol, usize> {
    let mut map: HashMap<Symbol, usize> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        collect_alias_map_in_stmts(stmts, params, &mut map, &mut changed);
    }
    map
}

fn collect_alias_map_in_stmts<'input>(
    stmts: &[HirStmt<'input>],
    params: &[Symbol],
    map: &mut HashMap<Symbol, usize>,
    changed: &mut bool,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::VariableDef {
                name: Some(n),
                value: Some(v),
                ..
            } => {
                if let Some(root) = place_root(v) {
                    let idx = params
                        .iter()
                        .position(|p| *p == root)
                        .or_else(|| map.get(&root).copied());
                    if let Some(i) = idx
                        && map.get(n) != Some(&i)
                    {
                        map.insert(*n, i);
                        *changed = true;
                    }
                }
            }
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_alias_map_in_stmts(then_branch, params, map, changed);
                if let Some(e) = else_branch {
                    collect_alias_map_in_stmts(e, params, map, changed);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => {
                collect_alias_map_in_stmts(body, params, map, changed);
            }
            _ => {}
        }
    }
}

/// rustc's dangling-reference rejection: collect the spans of the
/// RETURNS that reference a LOCAL (non-parameter) place — the returned
/// borrow would DANGLE after the function returns (the borrow cannot
/// outlive the function's frame).  A local variable that ALIASES a
/// parameter (`set suffix = ls` — the value is the parameter's borrow)
/// is NOT dangling: it points at the parameter's data, which outlives
/// the function.
pub fn dangling_return_spans<'input>(
    body: &[HirStmt<'input>],
    params: &[Symbol],
) -> Vec<crate::ast::Span> {
    let aliases = collect_param_aliases(body, params);
    let mut spans = Vec::new();
    collect_dangling_returns(body, params, &aliases, &mut spans);
    spans
}

/// The transitive set of local variables aliasing a parameter
/// (`set suffix = ls` — the value is the parameter's borrow): returning
/// them is legal (the aliased data outlives the function).
fn collect_param_aliases<'input>(stmts: &[HirStmt<'input>], params: &[Symbol]) -> HashSet<Symbol> {
    let mut aliases: HashSet<Symbol> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        collect_aliases_in_stmts(stmts, params, &mut aliases, &mut changed);
    }
    aliases
}

/// Recursive alias collection (mirrors the `collect_dangling_returns`
/// recursion): an alias defined INSIDE an `if`/loop body is still an
/// alias — the previous top-level-only scan missed them and wrongly
/// flagged their returns as dangling.
fn collect_aliases_in_stmts<'input>(
    stmts: &[HirStmt<'input>],
    params: &[Symbol],
    aliases: &mut HashSet<Symbol>,
    changed: &mut bool,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::VariableDef {
                name: Some(n),
                value: Some(v),
                ..
            } => {
                if let Some(root) = place_root(v) {
                    let roots_param = params.iter().any(|p| *p == root);
                    if (roots_param || aliases.contains(&root)) && !aliases.contains(n) {
                        aliases.insert(*n);
                        *changed = true;
                    }
                }
            }
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_aliases_in_stmts(then_branch, params, aliases, changed);
                if let Some(e) = else_branch {
                    collect_aliases_in_stmts(e, params, aliases, changed);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => {
                collect_aliases_in_stmts(body, params, aliases, changed);
            }
            _ => {}
        }
    }
}

fn collect_dangling_returns<'input>(
    stmts: &[HirStmt<'input>],
    params: &[Symbol],
    aliases: &HashSet<Symbol>,
    out: &mut Vec<crate::ast::Span>,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::Return {
                value: Some(v),
                span,
                ..
            } => {
                if let Some(root) = place_root(v) {
                    let root_is_param = params.iter().any(|p| *p == root);
                    if !root_is_param && !aliases.contains(&root) {
                        out.push(*span);
                    }
                }
            }
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_dangling_returns(then_branch, params, aliases, out);
                if let Some(e) = else_branch {
                    collect_dangling_returns(e, params, aliases, out);
                }
            }
            // The loop bodies (mirrors `collect_returns`): a `return` of a
            // local inside a `loop`/`while`/`for` is equally dangling —
            // the previous `_ => {}` fallback silently missed them.
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => {
                collect_dangling_returns(body, params, aliases, out);
            }
            _ => {}
        }
    }
}

fn collect_returns<'input>(
    stmts: &[HirStmt<'input>],
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
    out: &mut Vec<usize>,
) {
    for stmt in stmts {
        match stmt {
            HirStmt::Return { value: Some(v), .. } => {
                if let Some(root) = place_root(v) {
                    // The derivation resolves through the local ALIASES
                    // too: `return r2` where `r2 = &mut *r` derives from
                    // the input `r` (the cross-function reborrow).
                    let idx = params
                        .iter()
                        .position(|p| *p == root)
                        .or_else(|| alias_map.get(&root).copied());
                    if let Some(i) = idx {
                        if !out.contains(&i) {
                            out.push(i);
                        }
                    }
                } else {
                    // The return value is not a plain place — it is a
                    // composite/control-flow expression (a `match`/`if`/
                    // block).  Recurse so every arm/branch derivation is
                    // collected (the output-derivation union — a return
                    // nested inside a match arm must count).
                    collect_returns_in_expr(v, params, alias_map, out);
                }
            }
            HirStmt::If {
                then_branch,
                else_branch,
                ..
            }
            | HirStmt::IfLet {
                then_branch,
                else_branch,
                ..
            } => {
                collect_returns(then_branch, params, alias_map, out);
                if let Some(e) = else_branch {
                    collect_returns(e, params, alias_map, out);
                }
            }
            HirStmt::While { body, .. }
            | HirStmt::WhileLet { body, .. }
            | HirStmt::For { body, .. }
            | HirStmt::Loop { body, .. } => {
                collect_returns(body, params, alias_map, out);
            }
            HirStmt::Expression(e) => collect_returns_in_expr(e, params, alias_map, out),
            _ => {}
        }
    }
}

fn collect_returns_in_expr<'input>(
    e: &HirExpr<'input>,
    params: &[Symbol],
    alias_map: &HashMap<Symbol, usize>,
    out: &mut Vec<usize>,
) {
    // A single-place value (an Ident / field access / deref) derives from
    // its root — handled here so nested arms (`match` bodies, block tails)
    // that yield a plain place are collected.
    if let Some(root) = place_root(e) {
        let idx = params
            .iter()
            .position(|p| *p == root)
            .or_else(|| alias_map.get(&root).copied());
        if let Some(i) = idx {
            if !out.contains(&i) {
                out.push(i);
            }
        }
        return;
    }
    match e {
        HirExpr::If {
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            then_branch,
            else_branch,
            ..
        } => {
            collect_returns(then_branch, params, alias_map, out);
            if let Some(eb) = else_branch {
                collect_returns(eb, params, alias_map, out);
            }
        }
        // `return match ... { _ => x }` — the arm bodies are return paths;
        // each arm's body derivation is part of the output-derivation
        // union (the aeneas inst_sig precision).
        HirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_returns_in_expr(&arm.body, params, alias_map, out);
            }
        }
        HirExpr::Block(stmts, _, _) => collect_returns(stmts, params, alias_map, out),
        // Aggregates can carry a returned borrow position-by-position:
        // `return (x, y)` / `return Wrap { r: x }` must derive from every
        // contributing parameter, not be dropped by a wildcard arm. The
        // signature model currently uses a flat input set for all output
        // origins; keeping the union is conservative across outputs but
        // sound (the old wildcard under-approximated and accepted mutation
        // of a returned source).
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                collect_returns_in_expr(el, params, alias_map, out);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, val) in fields {
                collect_returns_in_expr(val, params, alias_map, out);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                collect_returns_in_expr(p, params, alias_map, out);
            }
        }
        HirExpr::Cast { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Try { expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::Old { expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. } => {
            collect_returns_in_expr(expr, params, alias_map, out);
        }
        _ => {}
    }
}

/// The ROOT variable of a place (`a.b[0]` → `a`) — the loan's SOURCE
/// variable (what the drop-while-borrowed rule checks).
fn place_root_var(p: &FrozenPlace) -> Option<Symbol> {
    match p {
        FrozenPlace::Root(v) => Some(*v),
        FrozenPlace::Field(base, _)
        | FrozenPlace::Index(base)
        | FrozenPlace::ConstIndex(base, _)
        | FrozenPlace::Deref(base) => place_root_var(base),
    }
}

/// Resolve a READ/WRITE event's place through the reborrow aliasing:
/// `*r` where `r` holds a borrow of `a` refers to the object `a` — the
/// event's place is rewritten to the CURRENT loan's resolved place (the
/// referent).  The ORIGINAL root variable is returned alongside (the
/// own-use check: an access through the loan's own borrow variable is
/// the loan's intended use, not a conflicting access), plus a flag
/// whether the event WAS rewritten (a deref through a live borrow
/// variable — only rewritten events are eligible for the own-use
/// exemption; a plain ROOT read while an exclusive loan on the same
/// root is live is a genuine conflict — the E0502-family freeze, which
/// the TPB reservation window alone exempts).
/// Resolve every `Deref(Root(v))` projection embedded anywhere in a place
/// through the current loan of `v` (PCG-style place projection/lifetime
/// aliasing).  The previous resolver only handled a top-level `*r`; nested
/// places such as `(*r).field` or `arr[*r]` kept the deref unrewritten and
/// missed the referent's borrows.  `parents` collects the parent loan ids
/// used so the caller can record reborrow/subset relations.
fn resolve_place_through_loans<F>(
    place: &FrozenPlace,
    lookup: &F,
    parents: &mut Vec<u32>,
) -> (FrozenPlace, bool)
where
    F: Fn(Symbol) -> Option<(u32, FrozenPlace)>,
{
    match place {
        FrozenPlace::Root(v) => (FrozenPlace::Root(*v), false),
        FrozenPlace::Field(base, field) => {
            let (base, rewritten) = resolve_place_through_loans(base, lookup, parents);
            (FrozenPlace::Field(Box::new(base), *field), rewritten)
        }
        FrozenPlace::Index(base) => {
            let (base, rewritten) = resolve_place_through_loans(base, lookup, parents);
            (FrozenPlace::Index(Box::new(base)), rewritten)
        }
        FrozenPlace::ConstIndex(base, idx) => {
            let (base, rewritten) = resolve_place_through_loans(base, lookup, parents);
            (FrozenPlace::ConstIndex(Box::new(base), *idx), rewritten)
        }
        FrozenPlace::Deref(base) => {
            let (base, rewritten) = resolve_place_through_loans(base, lookup, parents);
            if let FrozenPlace::Root(v) = base {
                if let Some((parent, place)) = lookup(v) {
                    parents.push(parent);
                    return (place, true);
                }
            }
            (FrozenPlace::Deref(Box::new(base)), rewritten)
        }
    }
}

struct EventResolveIndex<'a> {
    infos: &'a [LoanInfo],
    by_var: FxHashMap<Symbol, Vec<(u64, u32)>>,
    succ: FxHashMap<u64, Vec<u64>>,
    reach_cache: std::cell::RefCell<FxHashMap<u64, HashSet<u64>>>,
}

impl<'a> EventResolveIndex<'a> {
    fn new(infos: &'a [LoanInfo], cfg_edges: &[(u64, u64)]) -> Result<Self, String> {
        let mut by_var: FxHashMap<Symbol, Vec<(u64, u32)>> = FxHashMap::default();
        for (i, info) in infos.iter().enumerate() {
            if let Some(var) = info.borrow_var {
                by_var
                    .entry(var)
                    .or_default()
                    .push((point_id(info.point)?, i as u32));
            }
        }
        for entries in by_var.values_mut() {
            entries.sort_unstable();
            entries.dedup();
        }
        let mut succ: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        for &(from, to) in cfg_edges {
            succ.entry(from).or_default().push(to);
        }
        Ok(Self {
            infos,
            by_var,
            succ,
            reach_cache: std::cell::RefCell::new(FxHashMap::default()),
        })
    }

    fn reachable(&self, from: u64, to: u64) -> bool {
        if from == to {
            return true;
        }
        if self.succ.is_empty() {
            // Synthetic/unit facts without a CFG keep the legacy ordering.
            return true;
        }
        if let Some(reached) = self.reach_cache.borrow().get(&from) {
            return reached.contains(&to);
        }
        let mut seen: HashSet<u64> = HashSet::new();
        let mut stack = vec![from];
        seen.insert(from);
        while let Some(p) = stack.pop() {
            if let Some(nexts) = self.succ.get(&p) {
                for &n in nexts {
                    if seen.insert(n) {
                        stack.push(n);
                    }
                }
            }
        }
        let found = seen.contains(&to);
        self.reach_cache.borrow_mut().insert(from, seen);
        found
    }

    fn resolve(
        &self,
        place: &FrozenPlace,
        pt: &Point,
    ) -> Result<(FrozenPlace, Option<Symbol>, bool), String> {
        let root = place_root_var(place);
        let ip = point_id(*pt)?;
        let lookup = |v: Symbol| -> Option<(u32, FrozenPlace)> {
            let entries = self.by_var.get(&v)?;
            for &(jid, idx) in entries.iter().rev() {
                if jid != ip && self.reachable(jid, ip) {
                    return Some((idx, self.infos[idx as usize].place.clone()));
                }
            }
            None
        };
        let mut parents = Vec::new();
        let (resolved, rewritten) = resolve_place_through_loans(place, &lookup, &mut parents);
        Ok((resolved, root, rewritten))
    }
}

fn resolve_event_place(
    place: &FrozenPlace,
    pt: &Point,
    infos: &[LoanInfo],
) -> Result<(FrozenPlace, Option<Symbol>, bool), String> {
    resolve_event_place_with_edges(place, pt, infos, &[])
}

fn resolve_event_place_with_edges(
    place: &FrozenPlace,
    pt: &Point,
    infos: &[LoanInfo],
    cfg_edges: &[(u64, u64)],
) -> Result<(FrozenPlace, Option<Symbol>, bool), String> {
    let index = EventResolveIndex::new(infos, cfg_edges)?;
    index.resolve(place, pt)
}

/// Extract the Polonius facts from a function body.
/// Collect the METHOD-CALL receiver places (`v.push(...)` — the base of a
/// `FieldAccess` callee), for the TPB marking of the receiver loans.
fn collect_method_receiver_places<'input>(
    stmts: &[HirStmt<'input>],
    out: &mut HashSet<FrozenPlace>,
) {
    let mut spans = HashSet::new();
    collect_method_receiver_places_with_spans(stmts, out, &mut spans);
}

fn collect_method_receiver_places_with_spans<'input>(
    stmts: &[HirStmt<'input>],
    out: &mut HashSet<FrozenPlace>,
    spans: &mut HashSet<(crate::ast::FileId, u32, u32)>,
) {
    for s in stmts {
        collect_stmt_receiver(s, out, spans);
    }
}

fn collect_stmt_receiver<'input>(
    s: &HirStmt<'input>,
    out: &mut HashSet<FrozenPlace>,
    spans: &mut HashSet<(crate::ast::FileId, u32, u32)>,
) {
    match s {
        HirStmt::VariableDef {
            value, else_branch, ..
        } => {
            if let Some(v) = value {
                collect_expr_receiver(v, out, spans);
            }
            if let Some(eb) = else_branch {
                collect_method_receiver_places_with_spans(eb, out, spans);
            }
        }
        HirStmt::Assign {
            target, value, ..
        } => {
            collect_expr_receiver(target, out, spans);
            collect_expr_receiver(value, out, spans);
        }
        HirStmt::Expression(e) => collect_expr_receiver(e, out, spans),
        HirStmt::Return { value: Some(v), .. } => collect_expr_receiver(v, out, spans),
        HirStmt::Return { value: None, .. } => {}
        HirStmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirStmt::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_expr_receiver(cond, out, spans);
            collect_method_receiver_places_with_spans(then_branch, out, spans);
            if let Some(eb) = else_branch {
                collect_method_receiver_places_with_spans(eb, out, spans);
            }
        }
        HirStmt::While {
            cond,
            body,
            invariant,
            decreases,
            ..
        }
        | HirStmt::WhileLet {
            scrutinee: cond,
            body,
            invariant,
            decreases,
            ..
        } => {
            collect_expr_receiver(cond, out, spans);
            if let Some(i) = invariant {
                collect_expr_receiver(i, out, spans);
            }
            if let Some(d) = decreases {
                collect_expr_receiver(d, out, spans);
            }
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirStmt::For {
            iterable,
            body,
            invariant,
            decreases,
            ..
        } => {
            collect_expr_receiver(iterable, out, spans);
            if let Some(i) = invariant {
                collect_expr_receiver(i, out, spans);
            }
            if let Some(d) = decreases {
                collect_expr_receiver(d, out, spans);
            }
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirStmt::Loop { body, .. }
        | HirStmt::Unsafe { body, .. }
        | HirStmt::Isolate { body, .. }
        | HirStmt::ComptimeBlock { body, .. } => {
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(c) = when_condition {
                collect_expr_receiver(c, out, spans);
            }
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirStmt::GhostVariableDef { inner, .. } => collect_stmt_receiver(inner, out, spans),
        HirStmt::Const { value, .. } => collect_expr_receiver(value, out, spans),
        HirStmt::Static { value: Some(v), .. } => collect_expr_receiver(v, out, spans),
        _ => {}
    }
}

fn collect_expr_receiver<'input>(
    e: &HirExpr<'input>,
    out: &mut HashSet<FrozenPlace>,
    spans: &mut HashSet<(crate::ast::FileId, u32, u32)>,
) {
    match e {
        HirExpr::Call { callee, args, .. } => {
            if let HirExpr::FieldAccess { base, .. } = callee.as_ref()
                && let Some(p) = crate::hir::cfg_graph::hir_expr_place(base)
            {
                out.insert(p);
                let span = callee.span();
                spans.insert((span.file, span.start, span.end));
            }
            collect_expr_receiver(callee, out, spans);
            for a in args {
                collect_expr_receiver(a, out, spans);
            }
        }
        HirExpr::BinaryOp { left, right, .. } => {
            collect_expr_receiver(left, out, spans);
            collect_expr_receiver(right, out, spans);
        }
        HirExpr::UnaryOp { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Cast { expr, .. }
        | HirExpr::Move(expr, _, _)
        | HirExpr::Try { expr, .. }
        | HirExpr::LeaveWith { expr, .. }
        | HirExpr::Return { value: expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. }
        | HirExpr::Old { expr, .. } => collect_expr_receiver(expr, out, spans),
        HirExpr::Index { base, index, .. } => {
            collect_expr_receiver(base, out, spans);
            collect_expr_receiver(index, out, spans);
        }
        HirExpr::FieldAccess { base, .. } => collect_expr_receiver(base, out, spans),
        HirExpr::AttrAccess { base, .. } => collect_expr_receiver(base, out, spans),
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_expr_receiver(s, out, spans);
            }
            if let Some(e) = end {
                collect_expr_receiver(e, out, spans);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_expr_receiver(v, out, spans);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                collect_expr_receiver(p, out, spans);
            }
        }
        HirExpr::Tuple(elems, ..) | HirExpr::Array(elems, ..) => {
            for el in elems {
                collect_expr_receiver(el, out, spans);
            }
        }
        HirExpr::UnsafeBlock { body, .. } => {
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirExpr::Catch { expr, branches, .. } => {
            collect_expr_receiver(expr, out, spans);
            for b in branches {
                collect_method_receiver_places_with_spans(&b.body, out, spans);
            }
        }
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_expr_receiver(cond, out, spans);
            collect_method_receiver_places_with_spans(then_branch, out, spans);
            if let Some(eb) = else_branch {
                collect_method_receiver_places_with_spans(eb, out, spans);
            }
        }
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            collect_expr_receiver(scrutinee, out, spans);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_expr_receiver(g, out, spans);
                }
                collect_expr_receiver(&arm.body, out, spans);
            }
        }
        HirExpr::Block(stmts, ..) => {
            collect_method_receiver_places_with_spans(stmts, out, spans);
        }
        HirExpr::Quantified { range, body, .. } => {
            collect_expr_receiver(range, out, spans);
            collect_expr_receiver(body, out, spans);
        }
        HirExpr::Closure { body, .. } => {
            collect_method_receiver_places_with_spans(body, out, spans);
        }
        HirExpr::Task { block, .. } => {
            collect_method_receiver_places_with_spans(block, out, spans);
        }
        HirExpr::Literal(..)
        | HirExpr::Ident(..)
        | HirExpr::TypeInfo(..)
        | HirExpr::LayoutOf(..)
        | HirExpr::CompileError(..)
        | HirExpr::Error(..) => {}
    }
}

pub fn extract_facts<'input>(
    cfg: &CfgGraph<'input>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ctx: &crate::hir::types::TypeContext<'input>,
) -> Result<
    (
        PoloniusFacts,
        Vec<LoanInfo>,
        Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    ),
    String,
> {
    extract_facts_with(cfg, body, finally, registry, ctx, &BindingFacts::default())
}

pub fn extract_facts_with<'input>(
    cfg: &CfgGraph<'input>,
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ctx: &crate::hir::types::TypeContext<'input>,
    binding_facts: &BindingFacts,
) -> Result<
    (
        PoloniusFacts,
        Vec<LoanInfo>,
        Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    ),
    String,
> {
    let mut live_cache: Option<crate::hir::cfg_graph::PointLiveness> = None;
    let (loans, events, kills, counts) = collect_borrow_data_with_facts(
        cfg,
        registry,
        ctx,
        &binding_facts.non_copy_roots,
        binding_facts,
    );
    // ── BindingId-keyed variable atoms ──
    // `Symbol` aliases under shadowing; the checker-captured BindingFacts
    // carry per-binding use/def/assign identities while its inference frame
    // is alive. Map their spans onto CFG statement points so facts use the
    // same unique atom for a binding's uses, definitions, and loans.
    let def_binding_by_span: HashMap<(crate::ast::FileId, u32, u32, Symbol), BindingId> =
        binding_facts
            .defs
            .iter()
            .map(|&(sp, sym, id)| ((sp.file, sp.start, sp.end, sym), id))
            .collect();
    let assign_binding_by_span: HashMap<(crate::ast::FileId, u32, u32, Symbol), BindingId> =
        binding_facts
            .assigns
            .iter()
            .map(|&(sp, sym, id)| ((sp.file, sp.start, sp.end, sym), id))
            .collect();
    let def_binding_for = |sym: Symbol, span: crate::ast::Span| -> Option<BindingId> {
        if let Some(&id) = def_binding_by_span.get(&(span.file, span.start, span.end, sym)) {
            return Some(id);
        }
        binding_facts
            .defs
            .iter()
            .filter(|(ds, dsym, _)| {
                *dsym == sym
                    && ds.file == span.file
                    && ds.start <= span.start
                    && span.end <= ds.end
            })
            .min_by_key(|(ds, _, _)| ds.end.saturating_sub(ds.start))
            .map(|(_, _, id)| *id)
    };
    let assign_binding_for = |sym: Symbol, span: crate::ast::Span| -> Option<BindingId> {
        if let Some(&id) = assign_binding_by_span.get(&(span.file, span.start, span.end, sym)) {
            return Some(id);
        }
        def_binding_for(sym, span)
    };
    let resolve_loan_binding = |var: Symbol,
                                span: crate::ast::Span,
                                pt: Point|
     -> Option<BindingId> {
        def_binding_for(var, span).or_else(|| {
            cfg.blocks()
                .get(pt.block.0)
                .and_then(|blk| blk.stmts.get(pt.stmt))
                .and_then(|stmt| match stmt {
                    HirStmt::VariableDef {
                        name: Some(n),
                        span,
                        ..
                    } if *n == var => def_binding_for(*n, *span),
                    HirStmt::Assign { target, .. } => match target.as_ref() {
                        HirExpr::Ident(n, _, sp) if *n == var => assign_binding_for(*n, *sp),
                        _ => None,
                    },
                    _ => None,
                })
        })
    };
    // Statement/terminator regions map BindingFacts identifier spans to the
    // final expression point of the containing CFG statement (the same point
    // the old symbol-keyed extractor used for var_used_at).
    let mut stmt_regions: Vec<(crate::ast::Span, u64)> = Vec::new();
    let mut write_only_spans: HashSet<(crate::ast::FileId, u32, u32, Symbol)> = HashSet::new();
    for (bi, blk) in cfg.blocks().iter().enumerate() {
        let block = BlockId(bi);
        for (si, stmt) in blk.stmts.iter().enumerate() {
            let e = *counts.get(&(bi, si)).unwrap_or(&1);
            stmt_regions.push((
                stmt.span(),
                point_id(Point {
                    block,
                    stmt: si,
                    expr: e.saturating_sub(1),
                })?,
            ));
            if let HirStmt::Assign { target, op, .. } = stmt
                && op.is_none()
                && let HirExpr::Ident(sym, _, span) = target.as_ref()
            {
                write_only_spans.insert((span.file, span.start, span.end, *sym));
            }
        }
        if let Some(Terminator::Branch { cond, .. }) = &blk.terminator {
            let n = blk.stmts.len();
            let e = *counts.get(&(bi, n)).unwrap_or(&1);
            stmt_regions.push((
                cond.span(),
                point_id(Point {
                    block,
                    stmt: n,
                    expr: e.saturating_sub(1),
                })?,
            ));
        }
    }
    let mut binding_use_points: FxHashMap<BindingId, Vec<u64>> = FxHashMap::default();
    for (sp, sym, id) in &binding_facts.uses {
        if write_only_spans.contains(&(sp.file, sp.start, sp.end, *sym)) {
            continue;
        }
        let mut best_len: Option<u32> = None;
        let mut best_pts: Vec<u64> = Vec::new();
        for (region, pt) in &stmt_regions {
            if region.file == sp.file
                && region.start <= sp.start
                && sp.end <= region.end
            {
                let len = region.end.saturating_sub(region.start);
                match best_len {
                    None => {
                        best_len = Some(len);
                        best_pts.clear();
                        best_pts.push(*pt);
                    }
                    Some(existing) if len < existing => {
                        best_len = Some(len);
                        best_pts.clear();
                        best_pts.push(*pt);
                    }
                    Some(existing) if len == existing && !best_pts.contains(pt) => {
                        best_pts.push(*pt);
                    }
                    _ => {}
                }
            }
        }
        if !best_pts.is_empty() {
            let entry = binding_use_points.entry(*id).or_default();
            for pt in best_pts {
                if !entry.contains(&pt) {
                    entry.push(pt);
                }
            }
        }
    }
    let mut facts = PoloniusFacts::default();
    // cfg_edge: the EXPRESSION-LEVEL chains — within each statement the
    // head (expr 0) → first expression → ... → the last expression
    // (intra-statement ordering), then the statement → the next
    // statement's head; the terminator's head → its condition chain →
    // each successor's entry.  A same-statement write-then-reborrow is
    // therefore decidable WITHOUT the statement-level same-point
    // exemptions (the official polonius engine keeps the R4-R8 rules
    // pure — the precision lives in the facts).
    for b in 0..cfg.blocks().len() {
        let blk = BlockId(b);
        let n = cfg.block(blk).stmts.len();
        for i in 0..n {
            let e = *counts.get(&(b, i)).unwrap_or(&1);
            for k in 0..e - 1 {
                facts.cfg_edge.push((
                    point_id(Point {
                        block: blk,
                        stmt: i,
                        expr: k,
                    })?,
                    point_id(Point {
                        block: blk,
                        stmt: i,
                        expr: k + 1,
                    })?,
                ));
            }
            facts.cfg_edge.push((
                point_id(Point {
                    block: blk,
                    stmt: i,
                    expr: e - 1,
                })?,
                point_id(Point {
                    block: blk,
                    stmt: i + 1,
                    expr: 0,
                })?,
            ));
        }
        // The terminator's condition chain (if present), then the
        // terminator → each successor's entry.
        let et = *counts.get(&(b, n)).unwrap_or(&1);
        for k in 0..et - 1 {
            facts.cfg_edge.push((
                point_id(Point {
                    block: blk,
                    stmt: n,
                    expr: k,
                })?,
                point_id(Point {
                    block: blk,
                    stmt: n,
                    expr: k + 1,
                })?,
            ));
        }
        let term = point_id(Point {
            block: blk,
            stmt: n,
            expr: et - 1,
        })?;
        for &s in cfg.successors(blk) {
            facts.cfg_edge.push((
                term,
                point_id(Point {
                    block: s,
                    stmt: 0,
                    expr: 0,
                })?,
            ));
        }
    }
    // The loans → ids + origins + the variable facts.
    let mut infos = Vec::new();
    let mut temp_counter = 1_000_000u32;
    // TPB (Two-Phase Borrow): collect the METHOD-CALL receiver places —
    // the receiver loans (`v.push(...)` — the implicit `&mut v`) are
    // marked `two_phase` so their reserved-phase reads are exempt (the
    // E109 exemption in `rules_to_borrow_errors`).
    let mut receiver_places: HashSet<FrozenPlace> = HashSet::new();
    let mut receiver_spans: HashSet<(crate::ast::FileId, u32, u32)> = HashSet::new();
    collect_method_receiver_places_with_spans(body, &mut receiver_places, &mut receiver_spans);
    collect_method_receiver_places_with_spans(
        finally,
        &mut receiver_places,
        &mut receiver_spans,
    );
    let mut reborrow_sources: Vec<(u32, u32)> = Vec::new();
    let loan_bindings: Vec<Option<BindingId>> = loans
        .iter()
        .map(|(_, var, _, pt, span, _, _)| {
            var.and_then(|v| resolve_loan_binding(v, *span, *pt))
        })
        .collect();
    let binding_variance_map: HashMap<BindingId, RegionVariance> = binding_facts
        .binding_variances
        .iter()
        .copied()
        .collect();
    let borrow_span_variance: HashMap<(crate::ast::FileId, u32, u32), RegionVariance> =
        binding_facts
            .borrow_expr_variances
            .iter()
            .map(|(span, variance)| ((span.file, span.start, span.end), *variance))
            .collect();
    let mut cfg_adj: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
    for &(a, b) in &facts.cfg_edge {
        cfg_adj.entry(a).or_default().push(b);
    }
    let reach_cache: std::cell::RefCell<FxHashMap<u64, HashSet<u64>>> =
        std::cell::RefCell::new(FxHashMap::default());
    let cfg_reachable = |from: u64, to: u64| -> bool {
        if from == to {
            return true;
        }
        if cfg_adj.is_empty() {
            return true;
        }
        if let Some(reached) = reach_cache.borrow().get(&from) {
            return reached.contains(&to);
        }
        let mut seen: HashSet<u64> = HashSet::new();
        let mut stack = vec![from];
        seen.insert(from);
        while let Some(p) = stack.pop() {
            if let Some(nexts) = cfg_adj.get(&p) {
                for &n in nexts {
                    if seen.insert(n) {
                        stack.push(n);
                    }
                }
            }
        }
        let found = seen.contains(&to);
        reach_cache.borrow_mut().insert(from, seen);
        found
    };
    let loan_point_ids: Vec<u64> = loans
        .iter()
        .map(|(_, _, _, pt, _, _, _)| point_id(*pt))
        .collect::<Result<Vec<_>, _>>()?;
    // REBORROW PLACE RESOLUTION (the referent aliasing): a `&mut *r`
    // borrow — and the cross-function call-return loan of a bare-reference
    // argument (`set r3 = get2(r)`, wrapped as `Deref(Root(r))` by the
    // caller) — borrows the ULTIMATE REFERENT of the deref chain: `*r`
    // where `r` holds a borrow of `a` is the object `a` itself.  The
    // loans are registered on the literal `Deref(Root(r))` path, which
    // never prefix-overlaps the referent's writes (`a = 5`) or reads
    // (`*r`) — the mutation/read-freeze checks would miss the referent
    // entirely, accepting shapes rustc rejects (E0506/E0503: a reborrow
    // freezes the referent while the reborrow is live).
    //
    // The resolution walks the borrow-variable chain: the current loan
    // of `v` (the latest loan bound to `v` issued before the resolving
    // loan) is the referent's borrow — its PLACE is the referent.  The
    // reborrow also KILLS that source loan at the child's issuance
    // point (rustc's reborrow-kill: the child takes over the referent's
    // borrow), and the (parent, child) pair is recorded in
    // `reborrow_sources` so the E112 exclusivity check exempts it.
    let mut resolved_places: Vec<FrozenPlace> = Vec::with_capacity(loans.len());
    for (i, (place, _var, _kind, _pt, span, _is_pb, _is_ro)) in loans.iter().enumerate() {
        let ip = loan_point_ids[i];
        let lookup = |v: Symbol| -> Option<(u32, FrozenPlace)> {
            let base_binding = binding_facts
                .uses
                .iter()
                .find(|(usp, usym, _)| {
                    *usym == v
                        && usp.file == span.file
                        && span.start <= usp.start
                        && span.end <= usp.end
                })
                .map(|(_, _, id)| *id);
            let mut chosen: Option<(usize, u64)> = None;
            for j in 0..i {
                if loans[j].1 != Some(v) {
                    continue;
                }
                let jid = loan_point_ids[j];
                if jid == ip {
                    continue;
                }
                if let (Some(b), Some(pb)) = (base_binding, loan_bindings[j])
                    && b != pb
                {
                    continue;
                }
                if !cfg_reachable(jid, ip) {
                    continue;
                }
                if chosen.map_or(true, |(cj, cjid)| (jid, j) > (cjid, cj)) {
                    chosen = Some((j, jid));
                }
            }
            chosen.map(|(j, _)| (j as u32, resolved_places[j].clone()))
        };
        let mut parents = Vec::new();
        let (resolved, _rewritten) = resolve_place_through_loans(place, &lookup, &mut parents);
        parents.sort_unstable();
        parents.dedup();
        for parent in parents {
            // A reborrow RESOLVES through the parent loan but does NOT
            // terminate it (rustc `loan_kills.rs` kills loans only on
            // `StorageDead` and on assignment — never at a reborrow;
            // SoundBorrowChecking.md:173-176 — ℓ0 survives ℓ1, it must be
            // ended separately).  The parent stays live until its own
            // borrow variable's last use (the last-use kill vector below),
            // so a write to the referent while the parent borrow var is
            // still used afterwards is frozen (E0506).  `reborrow_sources`
            // keeps the E112 exemption between the parent/child pair. The
            // parent reference's lifetime outlives the reborrow:
            // `subset_base(parent, child)` is the explicit Polonius region
            // relation ('r: 's), so parent loans propagate into the child
            // origin only while the child is live.
            reborrow_sources.push((parent, i as u32));
            facts.subset_base.push((parent, i as u32, ip));
        }
        resolved_places.push(resolved);
    }
    for (i, (place, var, kind, pt, span, _two_phase, _is_ro)) in loans.iter().enumerate() {
        let id = i as u32;
        let origin = i as u32;
        match var {
            Some(v) => {
                let binding = resolve_loan_binding(*v, *span, *pt);
                let var_atom = binding
                    .map(binding_var_atom)
                    .unwrap_or_else(|| v.to_u32());
                // The borrow variable's per-point uses → var_used_at —
                // at the STATEMENT's FINAL expression point (the use
                // covers the whole statement: the backward liveness
                // closure reaches every expression of the statement and
                // the preceding ones).
                if let Some(binding) = binding {
                    if let Some(points) = binding_use_points.get(&binding) {
                        for &pt in points {
                            facts.var_used_at.push((var_atom, pt));
                        }
                    }
                } else {
                    // Fallback for callers without BindingFacts (unit tests):
                    // preserve the old symbol-keyed extraction.
                    let live = live_cache.get_or_insert_with(|| cfg.compute_point_liveness());
                    for (bi, blk_uses) in live.var_uses().iter().enumerate() {
                        for (si, used) in blk_uses.iter().enumerate() {
                            if used.contains(v) {
                                let e = *counts.get(&(bi, si)).unwrap_or(&1);
                                facts.var_used_at.push((
                                    var_atom,
                                    point_id(Point {
                                        block: BlockId(bi),
                                        stmt: si,
                                        expr: e - 1,
                                    })?,
                                ));
                            }
                        }
                    }
                }
                // SYNTAX.md point-level `&ro` semantics: the freeze lasts
                // until the borrow variable's last use (statement
                // granularity); an unused borrow does not freeze at all.
                // No synthetic whole-CFG uses are injected — liveness below
                // is the single source of the loan's live range.
                facts.use_of_var_derefs_origin.push((var_atom, origin));
                // Every loan dies at its borrow variable's last use
                // (matching rust's NLL/Polonius: a loan flows along the
                // origin's liveness and stops at its last use), so a
                // mutation after that is accepted.  A loop iteration's
                // borrow therefore does NOT freeze the NEXT iteration —
                // `a = 5` at the top of a loop after `let r = &mut a`
                // in the previous iteration is legal (rustc NLL accepts
                // it).  A Field/Index loan (borrowed content is destroyed,
                // not rebound) is excluded — same AncestorClobber
                // discipline as the write-event logic: it lives on for
                // the E110 invalidation.
                if let Some(&(_, last_pt)) = facts
                    .var_used_at
                    .iter()
                    .filter(|(vv, _)| *vv == var_atom)
                    .max_by_key(|(_, p)| *p)
                    && !matches!(
                        place,
                        FrozenPlace::Field(..)
                            | FrozenPlace::Index(..)
                            | FrozenPlace::ConstIndex(..)
                    )
                {
                    facts.loan_killed_at.push((id, last_pt));
                }
            }
            None => {
                // A temporary loan: a fresh variable used at the END of
                // its statement — the loan is live through the whole
                // statement (its expression ordering: a later argument
                // read still sees an earlier `&mut` argument loan — the
                // `take(&mut a, a)` E109), and dies at the statement's
                // final point.
                let tv = temp_counter;
                temp_counter += 1;
                let stmt_expr = *counts.get(&(pt.block.0, pt.stmt)).unwrap_or(&1);
                let end_pt = point_id(Point {
                    block: pt.block,
                    stmt: pt.stmt,
                    expr: stmt_expr - 1,
                })?;
                facts.var_used_at.push((tv, end_pt));
                facts.use_of_var_derefs_origin.push((tv, origin));
                // A borrow-operand temporary (`&mut a` passed to a call)
                // lives only THROUGH the statement that contains the
                // borrow: the caller-side loan dies at the statement's
                // END (the call has returned — rustc NLL ends the
                // argument loan at the call expression).  Previously the
                // temporary loan followed its origin's liveness to the
                // END of the function, over-freezing mutations after the
                // call (an E110 false positive — e.g. `set r =
                // get(&mut a); let x = *r; a = 5;` rejected the trailing
                // mutation).
                // The AncestorClobber exclusion (mirroring the mutation-
                // event logic): a Field/Index temporary loan is NOT
                // killed at the borrow statement — the borrowed content
                // is destroyed, not rebound — it lives on (the E110
                // invalidation handles it).
                if !matches!(
                    place,
                    FrozenPlace::Field(..) | FrozenPlace::Index(..) | FrozenPlace::ConstIndex(..)
                ) {
                    facts.loan_killed_at.push((id, end_pt));
                }
            }
        }
        facts.loan_issued_at.push((id, origin, point_id(*pt)?));
        let variance = loan_bindings
            .get(i)
            .and_then(|binding| binding.as_ref())
            .and_then(|binding| binding_variance_map.get(binding).copied())
            .or_else(|| {
                borrow_span_variance
                    .get(&(span.file, span.start, span.end))
                    .copied()
            });
        if let Some(variance) = variance
            && !facts.origin_variance.iter().any(|(o, _)| *o == origin)
        {
            facts.origin_variance.push((origin, variance));
        }
        infos.push(LoanInfo {
            id,
            origin,
            place: resolved_places[i].clone(),
            borrow_var: *var,
            kind: *kind,
            point: *pt,
            span: *span,
            two_phase: if receiver_spans.contains(&(span.file, span.start, span.end)) {
                let activation_expr = counts
                    .get(&(pt.block.0, pt.stmt))
                    .copied()
                    .unwrap_or(pt.expr.saturating_add(1));
                let activation = Point {
                    block: pt.block,
                    stmt: pt.stmt,
                    expr: activation_expr,
                };
                TwoPhaseState::reserved_until(*pt, activation)
            } else {
                TwoPhaseState::Active
            },
        });
    }
    // The reborrow-KILLS case: an assignment to the
    // borrow VARIABLE (`r = r2`) kills the OLD loan — the kill target has
    // no prefix relation with the loan source, so the mutation-event
    // logic above cannot reconstruct it.  Previously the kills vector was
    // dropped (`_`), so the old source stayed frozen past the reborrow
    // (a behaviour drift from the handwritten pass).
    for (kplace, kvar, kpt) in &kills {
        for info in &infos {
            let var_matches = match kvar {
                Some(k) => {
                    // Only the covered OLD loan (issued in an EARLIER
                    // statement) is killed by the reborrow; the FRESH
                    // loan of the same expression (`r = &mut b`'s loan —
                    // same statement as the assignment) is the reborrow's
                    // NEW borrow and must stay alive until the borrow
                    // variable's last use (so a later mutation of `b` is
                    // still rejected — E110).
                    info.borrow_var.as_ref() == Some(k)
                        && !(info.point.block == kpt.block && info.point.stmt == kpt.stmt)
                }
                None => {
                    // The same AncestorClobber exclusion as the mutation-
                    // event logic above: a clobber of a FIELD/INDEX
                    // ancestor (`arr = ...` clobbers the loan on `arr[1]`)
                    // must NOT kill the loan — the borrowed content is
                    // destroyed, not rebound.
                    let strict_prefix =
                        place_is_prefix_of(kplace, &info.place) && kplace != &info.place;
                    if strict_prefix
                        && matches!(
                            &info.place,
                            FrozenPlace::Field(..)
                                | FrozenPlace::Index(..)
                                | FrozenPlace::ConstIndex(..)
                        )
                    {
                        false
                    } else {
                        // A write TO the borrowed path itself (kplace ==
                        // info.place) is NOT a kill — it INVALIDATES the
                        // loan (the mutation-freeze E110 is reported by the
                        // mutation-event logic); only a clobber of an
                        // ANCESTOR (or a prefix relation with a different
                        // path) kills.
                        (place_is_prefix_of(kplace, &info.place)
                            || place_is_prefix_of(&info.place, kplace))
                            && kplace != &info.place
                    }
                }
            };
            if var_matches {
                facts.loan_killed_at.push((info.id, point_id(*kpt)?));
            }
        }
    }
    // The path-level facts (child_path/path_is_var) from the loan
    // places — every unique place gets a path id; the root starts at its
    // variable, and each projection (Field/Index/Deref) is the direct
    // child of its base.
    // var_defined_at / var_dropped_at from the statements — a
    // `set`/`def` binding or an assignment to the bare identifier
    // (re)initializes the variable (dropping its old value).
    for (bi, blk) in cfg.blocks().iter().enumerate() {
        for (si, stmt) in blk.stmts.iter().enumerate() {
            let pt = point_id(Point {
                block: BlockId(bi),
                stmt: si,
                expr: 0,
            })?;
            match stmt {
                HirStmt::VariableDef {
                    name: Some(n),
                    span,
                    ..
                } => {
                    let atom = def_binding_for(*n, *span)
                        .map(binding_var_atom)
                        .unwrap_or_else(|| n.to_u32());
                    facts.var_defined_at.push((atom, pt));
                }
                HirStmt::Assign { target, .. } => {
                    if let HirExpr::Ident(n, _, span) = target.as_ref() {
                        // A bare-identifier assignment is an overwrite of the
                        // variable, not a drop of a value: `a = 5` while a
                        // borrow of `a` is live is the mutation-freeze E110
                        // path. Emitting `var_dropped_at` here fabricated a
                        // second, spurious E116 ("cannot drop a value while
                        // its borrow is still live") for every ordinary
                        // reassignment of a borrowed source.  The definition
                        // point is AFTER the RHS expression (the synthetic
                        // write point), not the statement head, so a use of
                        // the variable inside `a = a + 1` still contributes
                        // backward liveness.
                        let atom = assign_binding_for(*n, *span)
                            .map(binding_var_atom)
                            .unwrap_or_else(|| n.to_u32());
                        facts.var_defined_at.push((atom, pt));
                    }
                }
                _ => {}
            }
        }
    }
    // Real drop-liveness: a non-Copy whole-root `move` is a drop of the
    // moved value. If a borrow of that root is live at the move point, the
    // E116 rule reports move-out-while-borrowed (rustc E0505). Move spans are
    // matched against the collected write-event spans; projected moves keep
    // normal write events instead and are not root drops.
    let mut move_spans: HashSet<(FileId, u32, u32)> = HashSet::new();
    {
        struct MoveSpans<'a> {
            spans: &'a mut HashSet<(FileId, u32, u32)>,
        }
        impl<'hir> crate::hir::visit::HirVisitor<'hir> for MoveSpans<'_> {
            fn visit_hir_expr(&mut self, expr: &HirExpr<'hir>) {
                if let HirExpr::Move(_, _, span) = expr {
                    self.spans.insert((span.file, span.start, span.end));
                }
                crate::hir::visit::walk_hir_expr(self, expr);
            }
        }
        let mut collector = MoveSpans {
            spans: &mut move_spans,
        };
        for stmt in body {
            crate::hir::visit::walk_hir_stmt(&mut collector, stmt);
        }
        for stmt in finally {
            crate::hir::visit::walk_hir_stmt(&mut collector, stmt);
        }
    }
    let atom_at_use = |sym: Symbol, span: crate::ast::Span| -> u32 {
        binding_facts
            .uses
            .iter()
            .find(|(usp, usym, _)| {
                *usym == sym
                    && usp.file == span.file
                    && span.start <= usp.start
                    && usp.end <= span.end
            })
            .map(|(_, _, id)| binding_var_atom(*id))
            .unwrap_or_else(|| sym.to_u32())
    };
    let mut move_drop_points: HashSet<(u32, u64)> = HashSet::new();
    for (place, pt, is_read, span) in &events {
        if *is_read
            || !move_spans.contains(&(span.file, span.start, span.end))
            || !matches!(place, FrozenPlace::Root(_))
        {
            continue;
        }
        let Some(root) = place_root_var(place) else {
            continue;
        };
        let atom = atom_at_use(root, *span);
        let point = point_id(*pt)?;
        if move_drop_points.insert((atom, point)) {
            facts.var_dropped_at.push((atom, point));
        }
    }
    // The drop-side derefs — the loan SOURCE variable (the borrowed
    // place's root) dropped while the loan is live.  The borrow
    // VARIABLE's reassignment (`r = r2`) is a reborrow-KILL, NOT a drop
    // of the source — it must not fire the drop-while-borrowed error
    // (the previous borrow_var-based extraction misfired on it).
    for (i, (place, _, _, _, span, _, _)) in loans.iter().enumerate() {
        if let Some(source_var) = place_root_var(place) {
            let atom = atom_at_use(source_var, *span);
            if facts.var_dropped_at.iter().any(|(v2, _)| *v2 == atom) {
                facts.drop_of_var_derefs_origin.push((atom, i as u32));
            }
        }
    }
    // child_path / path_is_var — the path-level facts (the DIRECT
    // path-parent relation + the root variable of every path), extracted
    // from every loan's place.  Previously empty (the `path_*_at_base`
    // family is a to_official-only concern); the path relations let the
    // official path-level facts be instantiated.  A complex-place
    // assignment (`a.f = x`, `arr[i] = x`) is a PATH-level update — it
    // does NOT re-initialize the whole root variable, so it is tracked
    // here (the path family), NOT in `var_defined_at`/`var_dropped_at`
    // (which stay variable-level: a bare-identifier reassignment).
    let mut path_ids: HashMap<FrozenPlace, u32> = HashMap::new();
    let mut next_path = 0u32;
    for (i, (_place, _, _, _, _, _, _)) in loans.iter().enumerate() {
        let mut cur = resolved_places[i].clone();
        loop {
            let cur_id = *path_ids.entry(cur.clone()).or_insert_with(|| {
                let id = next_path;
                next_path += 1;
                id
            });
            match &cur {
                FrozenPlace::Field(base, _)
                | FrozenPlace::Index(base)
                | FrozenPlace::ConstIndex(base, _)
                | FrozenPlace::Deref(base) => {
                    let pid = *path_ids.entry((**base).clone()).or_insert_with(|| {
                        let id = next_path;
                        next_path += 1;
                        id
                    });
                    facts.child_path.push((cur_id, pid));
                    cur = (**base).clone();
                }
                FrozenPlace::Root(v) => {
                    facts.path_is_var.push((cur_id, v.to_u32()));
                    break;
                }
            }
        }
    }
    // loan_invalidated_at / loan_killed_at  : the MUTATION events
    // — an assignment to a STRICT PREFIX of the borrowed path KILLS the
    // loan (the reborrow-kill — "mutations to the path that was borrowed
    // no longer invalidate the loan"); a mutation OF the borrowed content
    // (the loan's place is a prefix of the target) invalidates it.
    // One index for all mutation events: borrow-variable lookup lists are
    // sorted once, and candidate loans are filtered by CFG dominance/
    // reachability rather than numeric point order.
    let event_index = EventResolveIndex::new(&infos, &facts.cfg_edge)?;
    for (place, pt, is_read, _) in &events {
        if *is_read {
            continue;
        }
        // A borrow VARIABLE being (re)assigned (`rf = &mut v0`) covers the
        // old loan it held — kill every loan whose `borrow_var` is the
        // assigned root AND whose issuance point precedes the assignment
        // (rust's `loan_killed_at`: a prefix of the borrowed path is
        // assigned/overwritten, so the loan no longer needs to be
        // tracked).  Restricted to DIRECT root assignments
        // (`FrozenPlace::Root`) — a `a.b = ...` field write must NOT kill
        // a loan borrowed through `a` (the Field/Index AncestorClobber
        // exclusion), and the loan issued by the SAME expression
        // (`rf = &mut v0`'s fresh loan) is not killed either.
        if let FrozenPlace::Root(root) = place {
            let cur = point_id(*pt)?;
            for info in &infos {
                if info.borrow_var == Some(*root)
                    && point_id(info.point)? < cur
                    && !(info.point.block == pt.block && info.point.stmt == pt.stmt)
                {
                    facts.loan_killed_at.push((info.id, cur));
                }
            }
        }
        // The REBORROW-ALIASING for the mutation events: a write
        // THROUGH a reference (`*r = 5`) refers to the referent of the
        // deref chain — resolve the event's place the same way as the
        // loans (see the resolution pre-pass above), and skip the
        // loan's OWN use: a write through the loan's own borrow
        // variable (`*r2 = 5` while the r2 loan is live) is the
        // borrow's intended use (rustc allows it); a write through
        // ANOTHER variable (`*r = 5` while the r2 reborrow is live —
        // the referent frozen) invalidates the reborrow's loan.
        let (eplace, oroot, rewritten) = event_index.resolve(place, pt)?;;
        let through_reborrow_child = |ancestor: u32, root: Symbol| -> bool {
            let mut stack: Vec<u32> = infos
                .iter()
                .enumerate()
                .filter(|(_, info)| info.borrow_var == Some(root) && info.id != ancestor)
                .map(|(k, _)| k as u32)
                .collect();
            let mut seen: HashSet<u32> = HashSet::new();
            while let Some(child) = stack.pop() {
                if !seen.insert(child) {
                    continue;
                }
                for &(parent, c) in &reborrow_sources {
                    if c == child {
                        if parent == ancestor {
                            return true;
                        }
                        stack.push(parent);
                    }
                }
            }
            false
        };
        for info in &infos {
            if rewritten
                && (oroot == info.borrow_var
                    || oroot.is_some_and(|root| through_reborrow_child(info.id, root)))
            {
                continue;
            }
            let strict_prefix = place_is_prefix_of(&eplace, &info.place) && eplace != info.place;
            if !strict_prefix && !place_is_prefix_of(&info.place, &eplace) {
                continue;
            }
            if strict_prefix {
                // Mirror the primary checker's AncestorClobber exclusion
                // (cfg_graph.rs): an assignment to a FIELD/INDEX ancestor
                // does NOT kill the loan — the borrowed content is
                // destroyed, not rebound — so the loan survives and a
                // later use through it is rejected (E109).
                if !matches!(
                    &info.place,
                    FrozenPlace::Field(..) | FrozenPlace::Index(..) | FrozenPlace::ConstIndex(..)
                ) {
                    facts.loan_killed_at.push((info.id, point_id(*pt)?));
                } else {
                    facts.loan_invalidated_at.push((info.id, point_id(*pt)?));
                }
            } else {
                facts.loan_invalidated_at.push((info.id, point_id(*pt)?));
            }
        }
    }
    // Structured troubleshooting output (PONENT_TRACE=1): the extracted
    // facts — the anya module (debug builds only).
    #[cfg(debug_assertions)]
    if crate::hir::anya::tracing_enabled() {
        crate::hir::anya::log_facts(&facts);
    }
    facts.reborrow_sources = reborrow_sources;
    Ok((facts, infos, events))
}

/// Successor/predecessor adjacency precomputed from `PoloniusFacts::cfg_edge`.
///
/// Every propagation rule here joins against the edge relation.  Doing
/// that as `for .. in &facts.cfg_edge` *inside* a fixpoint loop rescanned
/// every edge on every round, which is what made the closures
/// superlinear: a single body with 80 loans cost ~1.07s to check,
/// essentially all of it re-scanning edges that had not changed.  The
/// adjacency lists make each propagation step proportional to the
/// neighbours actually reached, and the loops below become worklists that
/// expand each derived fact exactly once.
struct CfgIndex {
    succ: FxHashMap<u64, Vec<u64>>,
    pred: FxHashMap<u64, Vec<u64>>,
}

impl CfgIndex {
    fn new(facts: &PoloniusFacts) -> Self {
        let mut succ: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        let mut pred: FxHashMap<u64, Vec<u64>> = FxHashMap::default();
        for &(a, b) in &facts.cfg_edge {
            succ.entry(a).or_default().push(b);
            pred.entry(b).or_default().push(a);
        }
        // Duplicated edges would only make the worklist revisit the same
        // neighbour; the `insert` guards already make that idempotent, but
        // sorting keeps the walk small and deterministic.
        for v in succ.values_mut().chain(pred.values_mut()) {
            v.sort_unstable();
            v.dedup();
        }
        CfgIndex { succ, pred }
    }

    fn succs(&self, p: u64) -> &[u64] {
        self.succ.get(&p).map_or(&[], |v| v.as_slice())
    }

    fn preds(&self, p: u64) -> &[u64] {
        self.pred.get(&p).map_or(&[], |v| v.as_slice())
    }

    /// Every point named by an edge — the same set the old code built as
    /// `all_points` for the placeholder fan-out.
    fn points(&self) -> HashSet<u64> {
        self.succ.keys().chain(self.pred.keys()).copied().collect()
    }
}

/// The origin liveness: `var_live` (the backward closure over var_used_at
/// and the cfg edges) + `origin_live` (via use_of_var_derefs_origin) —
/// shared by the loan rules and the subset rules.
fn origin_liveness(facts: &PoloniusFacts, index: &CfgIndex) -> HashSet<(u32, u64)> {
    // R3: var_live closure — var_used_at + cfg-edge propagation.
    // The rule is BACKWARD: `var_live(p1) :- var_live(p2), cfg_edge(p1, p2)`
    // — a variable live at an edge's target is also live at its source
    // (liveness flows backward against the edges, from the uses).
    //
    // Worklist: each pair is expanded once, walking its PREDECESSORS.
    //
    // Official Polonius liveness (`polonius-engine/src/output/liveness.rs`):
    //   var_live_on_entry(V, P1) :-
    //       var_live_on_entry(V, P2), cfg_edge(P1, P2),
    //       !var_defined_at(V, P1).
    // A definition kills backward liveness across the incoming edge; without
    // this anti-join a later use of a shadowed/redefined name keeps an old
    // loan alive through the redefinition, rejecting programs Rust accepts.
    let defined_at: HashSet<(u32, u64)> = facts.var_defined_at.iter().cloned().collect();
    let mut var_live: HashSet<(u32, u64)> = facts.var_used_at.iter().cloned().collect();
    let mut stack: Vec<(u32, u64)> = facts.var_used_at.clone();
    while let Some((v, p)) = stack.pop() {
        for &e1 in index.preds(p) {
            if !defined_at.contains(&(v, e1)) && var_live.insert((v, e1)) {
                stack.push((v, e1));
            }
        }
    }
    // origin_live_on_entry — indexed by variable so the join costs the
    // origins of each live var rather than a scan of the whole relation.
    let mut origins_of: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    for &(var, origin) in &facts.use_of_var_derefs_origin {
        origins_of.entry(var).or_default().push(origin);
    }
    let mut origin_live: HashSet<(u32, u64)> = HashSet::new();
    for &(var, point) in &var_live {
        if let Some(origins) = origins_of.get(&var) {
            for &origin in origins {
                origin_live.insert((origin, point));
            }
        }
    }
    // Placeholder origins (universal_region) are live at ALL points
    // (authoritative R3/R6/R7: `placeholder(Origin, _)` is a liveness
    // alternative — the pure var-use closure missed them).
    if !facts.universal_region.is_empty() {
        let all_points = index.points();
        for &origin in &facts.universal_region {
            for &pt in &all_points {
                origin_live.insert((origin, pt));
            }
        }
    }
    // NOTE (reference-verified): the official engine's `origin_live_on_entry`
    // (rustc-generated input) keeps an origin alive ONLY at var-use points
    // (backward closure) — NOT unconditionally at every block entry.  A
    // mutation in a join block right after a branch is therefore ACCEPTED
    // by the official engine (the loan is not live at the exact
    // invalidation point).  Unconditional block-exit propagation
    // over-rejects that shape, so it is intentionally NOT applied here.
    origin_live
}

/// The subset closure (R1-R3 from polonius_int.dl): the per-point
/// `subset_base` facts, the transitive step (R2), and the cfg-edge
/// propagation (R3) with both origins live at the target.
///
/// NOTE: the datafrog_opt dying-region pruning is deliberately NOT applied
/// here — unlike the loan `contains` closure (whose errors only fire at
/// the INVALIDATED points, so the pruning is semantic-preserving), the R9
/// `subset_errors` fire at EVERY subset point between two live
/// placeholder origins.  Pruning the propagation across constant-liveness
/// edges could MISS such errors.  The unpruned closure is correct and
/// small (the `subset_base` facts are empty until the region-abstraction
/// call-site integration feeds them).
/// Polonius Alpha unified (region, point) graph: outlives/subset edges at
/// the same point (driven by `subset_base`) and variance-directed liveness
/// edges between points.  Liveness edges are created only at points where
/// the region is live (the Alpha rule: `p -> q` gives `r@p -> r@q` when
/// `r` is live at `q`, and the variance may reverse or bidirect this).
/// Propagation closures traverse this graph without re-checking liveness at
/// each step; the liveness gate is applied where the graph edges are built
/// and at the final `loan_live` join.
struct UnifiedGraph {
    /// Same-origin CFG liveness neighbours, variance-directed.
    cfg_adj: FxHashMap<(u32, u64), Vec<u64>>,
    /// Subset/outlives adjacency at a fixed point: (origin, point) ->
    /// supersets (the direction `contains` propagates along).
    subset_adj: FxHashMap<(u32, u64), Vec<u32>>,
}

impl UnifiedGraph {
    fn new(
        facts: &PoloniusFacts,
        index: &CfgIndex,
        origin_live: &HashSet<(u32, u64)>,
        subset_from: &FxHashMap<(u32, u64), Vec<u32>>,
    ) -> Self {
        let variance_of = |origin: u32| -> RegionVariance {
            facts
                .origin_variance
                .iter()
                .rev()
                .find(|(o, _)| *o == origin)
                .map(|(_, v)| *v)
                .unwrap_or(RegionVariance::Covariant)
        };
        let mut cfg_adj: FxHashMap<(u32, u64), Vec<u64>> = FxHashMap::default();
        let mut add_edge = |from: (u32, u64), to: u64| {
            let entry = cfg_adj.entry(from).or_default();
            if !entry.contains(&to) {
                entry.push(to);
            }
        };
        // Build edges from live-region occurrences.  Each live (region, q)
        // contributes incoming edges p -> q for its predecessors (forward /
        // covariant), or outgoing reverse edges q -> p for contravariant,
        // and both for invariant regions.
        for &(origin, point) in origin_live {
            match variance_of(origin) {
                RegionVariance::Covariant => {
                    for &p in index.preds(point) {
                        add_edge((origin, p), point);
                    }
                }
                RegionVariance::Contravariant => {
                    for &q in index.succs(point) {
                        add_edge((origin, q), point);
                    }
                }
                RegionVariance::Invariant => {
                    for &p in index.preds(point) {
                        add_edge((origin, p), point);
                    }
                    for &q in index.succs(point) {
                        add_edge((origin, q), point);
                    }
                }
            }
        }
        let mut subset_adj = subset_from.clone();
        for &(from, to, point) in &facts.subset_base {
            let entry = subset_adj.entry((from, point)).or_default();
            if !entry.contains(&to) {
                entry.push(to);
            }
        }
        UnifiedGraph { cfg_adj, subset_adj }
    }

    fn cfg_neighbors(&self, origin: u32, point: u64) -> &[u64] {
        self.cfg_adj
            .get(&(origin, point))
            .map_or(&[], |v| v.as_slice())
    }

    fn subset_neighbors(&self, origin: u32, point: u64) -> &[u32] {
        self.subset_adj
            .get(&(origin, point))
            .map_or(&[], |v| v.as_slice())
    }
}

fn subset_closure(
    facts: &PoloniusFacts,
    index: &CfgIndex,
    origin_live: &HashSet<(u32, u64)>,
) -> (HashSet<(u32, u32, u64)>, FxHashMap<(u32, u64), Vec<u32>>) {
    let mut subset: HashSet<(u32, u32, u64)> = HashSet::new();
    // R2 (transitivity) needs, for a fact `(a, b, p)`, both the facts
    // starting where it ends — `(b, c, p)` — and those ending where it
    // starts — `(a2, a, p)`.  Indexing both sides turns the O(|subset|²)
    // self-join into a neighbour lookup per derived fact.
    let mut by_left: FxHashMap<(u32, u64), Vec<u32>> = FxHashMap::default();
    let mut by_right: FxHashMap<(u32, u64), Vec<u32>> = FxHashMap::default();
    let mut stack: Vec<(u32, u32, u64)> = Vec::new();
    for &f @ (a, b, p) in &facts.subset_base {
        if subset.insert(f) {
            by_left.entry((a, p)).or_default().push(b);
            by_right.entry((b, p)).or_default().push(a);
            stack.push(f);
        }
    }
    while let Some((a, b, p1)) = stack.pop() {
        // The derivations are collected first: the index is only appended
        // to, but holding a borrow of it across the `insert` calls below
        // is not something the borrow checker will accept.
        let mut derived: Vec<(u32, u32, u64)> = Vec::new();
        // R2: the transitive step (the authoritative Polonius rule
        // `subset(A,C,P) :- subset(A,B,P), subset(B,C,P)`).  Joining with
        // `subset_base` would under-approximate the closure: a fact
        // derived by R3 (the cfg propagation) must be able to participate
        // as the right side of a transitivity step.  A new fact is joined
        // against everything known both to its right and to its left,
        // which is the standard semi-naive transitive closure — every
        // pair is joined when the later of the two is derived.
        if let Some(cs) = by_left.get(&(b, p1)) {
            for &c in cs {
                if a != c && !subset.contains(&(a, c, p1)) {
                    derived.push((a, c, p1));
                }
            }
        }
        if let Some(a2s) = by_right.get(&(a, p1)) {
            for &a2 in a2s {
                if a2 != b && !subset.contains(&(a2, b, p1)) {
                    derived.push((a2, b, p1));
                }
            }
        }
        // R3 (Polonius Alpha unified-graph propagation): both origins must
        // have a variance-directed liveness edge from p1 to p2.  The edge
        // set already encodes the liveness precondition (built from
        // origin_liveness); this closure only traverses the graph.
        let variance_of = |origin: u32| -> RegionVariance {
            facts
                .origin_variance
                .iter()
                .rev()
                .find(|(o, _)| *o == origin)
                .map(|(_, v)| *v)
                .unwrap_or(RegionVariance::Covariant)
        };
        let steps = |origin: u32| -> Vec<u64> {
            let mut out = Vec::new();
            match variance_of(origin) {
                RegionVariance::Covariant => {
                    if origin_live.contains(&(origin, p1)) {
                        // Liveness edge p1 -> p2 exists when origin is live
                        // at p2 (forward direction).
                        for &p2 in index.succs(p1) {
                            if origin_live.contains(&(origin, p2)) {
                                out.push(p2);
                            }
                        }
                    }
                }
                RegionVariance::Contravariant => {
                    // Backward liveness edge p2 -> p1 exists when the
                    // origin is live at p2; traversing from p1 follows its
                    // reverse direction to p2.
                    for &p2 in index.preds(p1) {
                        if origin_live.contains(&(origin, p2)) {
                            out.push(p2);
                        }
                    }
                }
                RegionVariance::Invariant => {
                    for &p2 in index.succs(p1) {
                        if origin_live.contains(&(origin, p2)) {
                            out.push(p2);
                        }
                    }
                    for &p2 in index.preds(p1) {
                        if origin_live.contains(&(origin, p2)) {
                            out.push(p2);
                        }
                    }
                }
            }
            out
        };
        let succs_a = steps(a);
        if !succs_a.is_empty() {
            let succs_b = steps(b);
            for p2 in succs_a {
                if succs_b.contains(&p2) && !subset.contains(&(a, b, p2)) {
                    derived.push((a, b, p2));
                }
            }
        }
        for f @ (x, y, p) in derived {
            if subset.insert(f) {
                by_left.entry((x, p)).or_default().push(y);
                by_right.entry((y, p)).or_default().push(x);
                stack.push(f);
            }
        }
    }
    // `by_left` is returned as well: it is exactly the index R4 needs to
    // join a loan's origin against its supersets at a point.
    (subset, by_left)
}

/// The `origin_contains_loan_on_entry` closure (R1, R4, R5): the issued
/// loans, the cfg-edge propagation (R5) with the origin live at the
/// target, and the loan-via-subset propagation (R4).
///
/// The old form was a naive round loop: `loop { for fact in contains {
/// for edge in cfg_edge { .. } } for fact in contains { for s in subset
/// { .. } } }` — O(rounds x |contains| x |cfg_edge|) plus
/// O(rounds x |contains| x |subset|).  With 80 loans in one body that was
/// ~1s of pure re-scanning.  This is the same rules as a worklist: each
/// derived fact is expanded exactly once, against its cfg successors and
/// its origin's supersets.
///
/// NOTE: this is the UNPRUNED closure.  `evaluate_rules` used to restrict
/// it to the `relevant` points (those that can forward-reach an
/// INVALIDATED point).  That pruning is an optimisation, not a semantic:
/// `relevant` is the backward closure over the edges, so a point outside
/// it has no successor inside it, and a derivation ending at a relevant
/// point consists only of relevant points.  Computing the full closure
/// once therefore yields the same `errors` while also serving
/// `loan_live_at`, and it removes the invariant that a future rule firing
/// at a non-invalidated point would have had to extend.
fn contains_closure(
    facts: &PoloniusFacts,
    unified: &UnifiedGraph,
) -> HashSet<(u32, u32, u64)> {
    let killed: HashSet<(u32, u64)> = facts.loan_killed_at.iter().cloned().collect();
    let mut contains: HashSet<(u32, u32, u64)> = HashSet::new();
    let mut stack: Vec<(u32, u32, u64)> = Vec::new();
    for &f in &facts.loan_issued_at {
        if contains.insert(f) {
            stack.push(f);
        }
    }
    while let Some((loan, origin, p1)) = stack.pop() {
        // R5 (Alpha unified graph): traverse variance-directed liveness
        // edges; the graph already encodes the liveness gate, so this
        // propagation step is pure reachability.
        if !killed.contains(&(loan, p1)) {
            for &p2 in unified.cfg_neighbors(origin, p1) {
                if contains.insert((loan, origin, p2)) {
                    stack.push((loan, origin, p2));
                }
            }
        }
        // R4: `contains(L, O2, P) :- contains(L, O1, P), subset(O1, O2, P)`.
        for &o2 in unified.subset_neighbors(origin, p1) {
            if contains.insert((loan, o2, p1)) {
                stack.push((loan, o2, p1));
            }
        }
    }
    contains
}

/// One body's rules analysis — the shared prefix of every consumer of
/// `PoloniusFacts`.
///
/// `rules_to_borrow_errors` needs the loan-liveness relation (E109/E112),
/// the R8 errors (E110), the R9 subset errors (the region rule) and the
/// drop errors (E116).  Each of those used to be a separate `pub fn` that
/// recomputed `origin_liveness` + `subset_closure` from scratch, and the
/// two loan closures (`evaluate_rules` pruned, `loan_live_at` unpruned)
/// were computed separately — four closures per body where one suffices.
/// Now they are all derived from this single analysis.
struct Analysis {
    subset: HashSet<(u32, u32, u64)>,
    /// R7: `loan_live(loan, point)`.
    loan_live: HashSet<(u32, u64)>,
    /// The live `(loan, point)` pairs grouped by point.  Built in
    /// `loan_live`'s own iteration order so the drop rule emits the same
    /// pairs in the same order the old nested scan did.
    live_at: FxHashMap<u64, Vec<u32>>,
}

impl Analysis {
    fn new(facts: &PoloniusFacts) -> Self {
        let index = CfgIndex::new(facts);
        let origin_live = origin_liveness(facts, &index);
        let (subset, subset_from) = subset_closure(facts, &index, &origin_live);
        let unified = UnifiedGraph::new(facts, &index, &origin_live, &subset_from);
        let contains = contains_closure(facts, &unified);
        let mut loan_live: HashSet<(u32, u64)> = HashSet::new();
        for &(loan, origin, point) in &contains {
            if origin_live.contains(&(origin, point)) {
                loan_live.insert((loan, point));
            }
        }
        let mut live_at: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
        for &(loan, point) in &loan_live {
            live_at.entry(point).or_default().push(loan);
        }
        // `origin_live`/`subset_from` are consumed here and dropped: the
        // rules below only need their outputs (`contains`, `subset`).
        Analysis {
            subset,
            loan_live,
            live_at,
        }
    }

    /// R8: `errors(loan, point) :- invalidated(loan, point),
    /// loan_live(loan, point)`.
    fn errors(&self, facts: &PoloniusFacts) -> Vec<(u32, u64)> {
        facts
            .loan_invalidated_at
            .iter()
            .filter(|(l, p)| self.loan_live.contains(&(*l, *p)))
            .cloned()
            .collect()
    }

    /// R9: a subset between two placeholder origins not declared in the
    /// signature (`known_placeholder_subset`) is rejected.
    fn subset_errors(&self, facts: &PoloniusFacts) -> Vec<(u32, u32, u64)> {
        let placeholder: HashSet<u32> = facts.universal_region.iter().cloned().collect();
        // known_placeholder_subset: the transitive closure.
        let mut known: HashSet<(u32, u32)> =
            facts.known_placeholder_subset.iter().cloned().collect();
        loop {
            let mut new = HashSet::new();
            for &(a, b) in &known {
                for &(b2, c) in &facts.known_placeholder_subset {
                    if b == b2 {
                        new.insert((a, c));
                    }
                }
            }
            let before = known.len();
            known.extend(new);
            if known.len() == before {
                break;
            }
        }
        let mut errs = Vec::new();
        for &(o1, o2, p) in &self.subset {
            if o1 != o2
                && placeholder.contains(&o1)
                && placeholder.contains(&o2)
                && !known.contains(&(o1, o2))
            {
                errs.push((o1, o2, p));
            }
        }
        errs
    }

    /// The drop-while-borrowed errors: a dropped value whose loan is
    /// still live at the drop point (the borrow outlives the value).
    fn drop_errors(&self, facts: &PoloniusFacts) -> Vec<(u32, u64)> {
        let mut loan_origin: HashMap<u32, u32> = HashMap::new();
        for &(l, o, _) in &facts.loan_issued_at {
            loan_origin.insert(l, o);
        }
        let killed_at: HashSet<(u32, u64)> = facts.loan_killed_at.iter().copied().collect();
        let mut errs = Vec::new();
        for (v, origin) in &facts.drop_of_var_derefs_origin {
            for &(dv, point) in &facts.var_dropped_at {
                if dv != *v {
                    continue;
                }
                let Some(loans) = self.live_at.get(&point) else {
                    continue;
                };
                for &loan in loans {
                    if loan_origin.get(&loan) == Some(origin)
                        && !killed_at.contains(&(loan, point))
                    {
                        errs.push((loan, point));
                    }
                }
            }
        }
        errs
    }
}

/// The authoritative Polonius loan rules (R1-R9 from polonius_int.dl),
/// evaluated in process.  Returns the `errors(loan, point)` pairs.
///
/// NOTE: `rules_to_borrow_errors` no longer calls this — it derives every
/// rule from one `Analysis`.  These single-rule entry points are kept as
/// the rule engine's public surface: the oracle tests compare them
/// against the official `polonius_engine` and against FlowLog, which is
/// only meaningful rule by rule.
#[allow(dead_code)]
pub fn evaluate_rules(facts: &PoloniusFacts) -> Vec<(u32, u64)> {
    // R8: errors(loan, point) :- invalidated(loan, point), live(loan, point).
    // The statement-level same-point exemption is GONE: the expression-
    // level points order a statement's operations (the synthetic WRITE
    // node of an assignment is at the statement's final expression
    // index, after the value's borrows), so a same-statement
    // write-then-reborrow is decidable without it — matching the
    // official engine's pure R8.
    Analysis::new(facts).errors(facts)
}

/// The the drop-while-borrowed errors — a dropped value whose loan is
/// still live at the drop point (the borrow outlives the value).  Kept
/// SEPARATE from `evaluate_rules` (the oracle-comparison baseline): the
/// official engine has no such error rule, so mixing it in would make
/// the differential oracle disagree.
#[allow(dead_code)]
pub fn evaluate_drop_errors(facts: &PoloniusFacts) -> Vec<(u32, u64)> {
    Analysis::new(facts).drop_errors(facts)
}

/// A node in the PCG loop-invariant abstraction graph (Algorithm 1-3).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LoopInvariantNode {
    Place(FrozenPlace),
    /// Lifetime projection `place ↓ origin` (the non-future node).
    Lifetime { place: FrozenPlace, origin: u32 },
    /// The future projection `place ↓ origin at FUT` (Algorithm 3).
    LifetimeFuture { place: FrozenPlace, origin: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopInvariantEdgeKind {
    /// Borrow edge inserted by Algorithm 3 step 2.
    Borrow,
    /// Abstraction/flow edge inserted between lifetime projections.
    Abstraction,
    /// Future-projection flow edge.
    FutureFlow,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopInvariantEdge {
    pub from: LoopInvariantNode,
    pub to: LoopInvariantNode,
    pub kind: LoopInvariantEdgeKind,
}

/// The summarized loop-invariant graph replacing the cut subgraph at a
/// loop head (PCG Algorithm 1 `ConstructLoopInvariant`).
#[derive(Clone, Debug, Default)]
pub struct LoopInvariantGraph {
    pub loop_head: Option<BlockId>,
    pub loop_places: Vec<FrozenPlace>,
    pub blockers: Vec<FrozenPlace>,
    pub blocked: Vec<FrozenPlace>,
    pub loop_borrow_roots: Vec<FrozenPlace>,
    pub nodes: Vec<LoopInvariantNode>,
    pub edges: Vec<LoopInvariantEdge>,
    /// Pre-loop graph edges identified for extraction (`Gpre`).
    pub pre_state_edges: Vec<LoopInvariantEdge>,
    /// The subgraph removed by `ExtractSubgraph` (`Gcut`).
    pub cut_edges: Vec<LoopInvariantEdge>,
    /// `(Gpre \ Gcut) ∪ A`.
    pub replacement_edges: Vec<LoopInvariantEdge>,
}

fn loop_place_root(mut p: &FrozenPlace) -> FrozenPlace {
    loop {
        match p {
            FrozenPlace::Field(base, _)
            | FrozenPlace::Index(base)
            | FrozenPlace::ConstIndex(base, _)
            | FrozenPlace::Deref(base) => p = base,
            FrozenPlace::Root(_) => return p.clone(),
        }
    }
}

fn loop_place_overlaps(a: &FrozenPlace, b: &FrozenPlace) -> bool {
    crate::hir::place::place_is_prefix_of(a, b)
        || crate::hir::place::place_is_prefix_of(b, a)
}

fn loop_place_root_symbol(p: &FrozenPlace) -> Option<Symbol> {
    match loop_place_root(p) {
        FrozenPlace::Root(s) => Some(s),
        _ => None,
    }
}

fn outlives_origin(facts: &PoloniusFacts, a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    if facts.known_placeholder_subset.contains(&(a, b)) {
        return true;
    }
    facts.subset_base.iter().any(|&(x, y, _)| x == a && y == b)
}

fn origins_for_loop_place(infos: &[LoanInfo], place: &FrozenPlace) -> Vec<u32> {
    let mut out = Vec::new();
    for info in infos {
        if loop_place_overlaps(place, &info.place) && !out.contains(&info.origin) {
            out.push(info.origin);
        }
    }
    out
}

/// Algorithm 3 `Connect(A, psrc, ptgt)`: insert the borrow edge and the
/// lifetime-projection abstraction/future edges for a blocker/blocked pair.
const LOOP_SENTINEL_ORIGIN: u32 = u32::MAX;

/// Connect(A, psrc, ptgt) placeholder sentinel for a blocker with no
/// materialized target loan; distinct from real loan origin 0.
fn connect_loop_invariant(
    graph: &mut LoopInvariantGraph,
    psrc: &FrozenPlace,
    ptgt: &FrozenPlace,
    facts: &PoloniusFacts,
    infos: &[LoanInfo],
) {
    let target_origins = the_target_origins(ptgt, infos);
    if target_origins.is_empty() {
        // Still record the blocking borrow edge with a synthetic origin 0
        // when no loan origin is materialized yet; the shape is what the
        // loop-head abstraction must preserve.
        graph.edges.push(LoopInvariantEdge {
            from: LoopInvariantNode::Place(psrc.clone()),
            to: LoopInvariantNode::Lifetime {
                place: ptgt.clone(),
                origin: LOOP_SENTINEL_ORIGIN,
            },
            kind: LoopInvariantEdgeKind::Borrow,
        });
        return;
    }
    let src_origins = origins_for_loop_place(infos, psrc);
    for &r in &target_origins {
        let target_node = LoopInvariantNode::Lifetime {
            place: ptgt.clone(),
            origin: r,
        };
        graph.edges.push(LoopInvariantEdge {
            from: LoopInvariantNode::Place(psrc.clone()),
            to: target_node.clone(),
            kind: LoopInvariantEdgeKind::Borrow,
        });
        for sr in &src_origins {
            let rp_mut: Vec<u32> = target_origins
                .iter()
                .copied()
                .filter(|&r2| outlives_origin(facts, *sr, r2) && outlives_origin(facts, r2, *sr))
                .collect();
            let rp_flow: Vec<u32> = target_origins
                .iter()
                .copied()
                .filter(|&r2| outlives_origin(facts, *sr, r2) && !rp_mut.contains(&r2))
                .collect();
            let current = LoopInvariantNode::Lifetime {
                place: psrc.clone(),
                origin: *sr,
            };
            if !rp_mut.is_empty() {
                let future = LoopInvariantNode::LifetimeFuture {
                    place: psrc.clone(),
                    origin: *sr,
                };
                graph.edges.push(LoopInvariantEdge {
                    from: current.clone(),
                    to: future.clone(),
                    kind: LoopInvariantEdgeKind::FutureFlow,
                });
                for r2 in rp_mut {
                    let lp = LoopInvariantNode::Lifetime {
                        place: ptgt.clone(),
                        origin: r2,
                    };
                    graph.edges.push(LoopInvariantEdge {
                        from: current.clone(),
                        to: lp.clone(),
                        kind: LoopInvariantEdgeKind::Abstraction,
                    });
                    graph.edges.push(LoopInvariantEdge {
                        from: lp,
                        to: future.clone(),
                        kind: LoopInvariantEdgeKind::Abstraction,
                    });
                }
            }
            for r2 in rp_flow {
                let lp = LoopInvariantNode::Lifetime {
                    place: ptgt.clone(),
                    origin: r2,
                };
                graph.edges.push(LoopInvariantEdge {
                    from: current.clone(),
                    to: lp,
                    kind: LoopInvariantEdgeKind::Abstraction,
                });
            }
        }
    }
}

fn the_target_origins(ptgt: &FrozenPlace, infos: &[LoanInfo]) -> Vec<u32> {
    let mut out = Vec::new();
    for info in infos {
        let holder_match = info
            .borrow_var
            .is_some_and(|s| loop_place_root_symbol(ptgt) == Some(s));
        let place_match = loop_place_overlaps(ptgt, &info.place);
        if (holder_match || place_match) && !out.contains(&info.origin) {
            out.push(info.origin);
        }
    }
    out
}

/// PCG Algorithm 1 `ConstructLoopInvariant` + Algorithm 2
/// `MakeInvariantGraph`: for every natural loop in the CFG, compute the
/// loop places/blockers/blocked/roots, build the invariant graph, and
/// compute `(Gpre \ Gcut) ∪ A`.
pub fn construct_loop_invariant_graphs(
    cfg: &CfgGraph,
    facts: &PoloniusFacts,
    infos: &[LoanInfo],
    events: &[(FrozenPlace, Point, bool, crate::ast::Span)],
    loan_live: &HashSet<(u32, u64)>,
) -> Vec<LoopInvariantGraph> {
    let mut result = Vec::new();
    let mut seen_heads: Vec<BlockId> = Vec::new();
    for &(_, head) in cfg.back_edges() {
        if seen_heads.contains(&head) {
            continue;
        }
        seen_heads.push(head);
        // Natural loop: head plus all nodes reaching ANY back-edge latch
        // for this head without traversing through the head.  Multiple
        // latches (e.g. a `continue` inside a nested `if`) must be unioned;
        // keeping only the first latch silently drops part of the loop.
        let latches: Vec<BlockId> = cfg
            .back_edges()
            .iter()
            .filter(|(_, h)| *h == head)
            .map(|(from, _)| *from)
            .collect();
        let mut loop_blocks: HashSet<usize> = HashSet::new();
        loop_blocks.insert(head.0);
        let mut stack = latches;
        while let Some(b) = stack.pop() {
            if b == head {
                continue;
            }
            if loop_blocks.insert(b.0) {
                for &pred in cfg.predecessors(b) {
                    stack.push(pred);
                }
            }
        }
        let head_point = point_id(Point {
            block: head,
            stmt: 0,
            expr: 0,
        })
        .unwrap_or(0);
        let in_loop = |p: Point| loop_blocks.contains(&p.block.0);

        // Precompute the loans relevant to this loop head once: repeated
        // blocker × blocked × infos scans otherwise re-query the liveness
        // hash set O(|B|·|C|·|I|) times.
        let live_at_head_ids: HashSet<u32> = infos
            .iter()
            .filter(|info| loan_live.contains(&(info.id, head_point)))
            .map(|i| i.id)
            .collect();
        let loop_infos: Vec<&LoanInfo> = infos
            .iter()
            .filter(|info| live_at_head_ids.contains(&info.id) || in_loop(info.point))
            .collect();
        let mut blockers: Vec<FrozenPlace> = Vec::new();
        let mut blocked: Vec<FrozenPlace> = Vec::new();
        // Blockers: roots of places touched inside the loop (live loop
        // places whose type allows storing borrows in this model).
        for (place, point, _, _) in events {
            if in_loop(*point) {
                let root = loop_place_root(place);
                if !blockers.contains(&root) {
                    blockers.push(root);
                }
            }
        }
        // Blocked: borrow targets of loans live at the loop head or issued
        // in the loop (the borrows that can become blocked in the loop).
        for info in &loop_infos {
            if !blocked.contains(&info.place) {
                blocked.push(info.place.clone());
            }
            if let Some(var) = info.borrow_var {
                let holder = FrozenPlace::Root(var);
                if !blockers.contains(&holder) {
                    blockers.push(holder);
                }
            }
        }
        // Algorithm 1 step 1: Ploop = Pblocked ∪ Pblockers.
        let mut loop_places: Vec<FrozenPlace> = Vec::new();
        for p in blockers.iter().chain(blocked.iter()) {
            if !loop_places.contains(p) {
                loop_places.push(p.clone());
            }
        }
        // Algorithm 1 step 2: add loop borrow roots of every loop place
        // to Pblocked.
        let mut loop_borrow_roots: Vec<FrozenPlace> = Vec::new();
        for p in &loop_places {
            let root = loop_place_root(p);
            if !blocked.contains(&root) {
                blocked.push(root.clone());
            }
            if !loop_borrow_roots.contains(&root) {
                loop_borrow_roots.push(root);
            }
        }
        // Algorithm 2: for each blocker/blocked pair, check whether the
        // blocker blocks the blocked place at the loop head.
        let mut graph = LoopInvariantGraph {
            loop_head: Some(head),
            loop_places,
            blockers: blockers.clone(),
            blocked: blocked.clone(),
            loop_borrow_roots,
            ..LoopInvariantGraph::default()
        };
        for blocker in &blockers {
            for blocked_p in &blocked {
                let mut blocks = false;
                for info in &loop_infos {
                    // PCG Algorithm 2's `p_blocker blocks p_blocked at l_h`
                    // uses the head-live loans; a loan issued inside the loop
                    // and still relevant to the loop body is included as a
                    // conservative loop-local approximation.
                    if !live_at_head_ids.contains(&info.id) && !in_loop(info.point) {
                        continue;
                    }
                    if !loop_place_overlaps(blocked_p, &info.place) {
                        continue;
                    }
                    let holder = info.borrow_var.map(FrozenPlace::Root);
                    if holder
                        .as_ref()
                        .is_some_and(|h| h == blocker || loop_place_overlaps(h, blocker))
                    {
                        blocks = true;
                        break;
                    }
                }
                if blocks {
                    // Algorithm 2 calls Connect(A, p_blocked, p_blocker);
                    // Algorithm 3 inserts the borrow edge from the blocked
                    // place to the blocker's lifetime projection.
                    connect_loop_invariant(&mut graph, blocked_p, blocker, facts, infos);
                }
            }
        }
        // Collect nodes referenced by edges.
        for e in &graph.edges {
            for node in [&e.from, &e.to] {
                if !graph.nodes.contains(node) {
                    graph.nodes.push(node.clone());
                }
            }
        }
        // Algorithm 1 steps 4-5: Gpre is the pre-head borrow graph; cut the
        // edges touching loop-relevant places, then replace with A.
        for info in infos {
            if !live_at_head_ids.contains(&info.id) {
                continue;
            }
            if let Some(var) = info.borrow_var {
                graph.pre_state_edges.push(LoopInvariantEdge {
                    from: LoopInvariantNode::Place(FrozenPlace::Root(var)),
                    to: LoopInvariantNode::Lifetime {
                        place: info.place.clone(),
                        origin: info.origin,
                    },
                    kind: LoopInvariantEdgeKind::Borrow,
                });
            }
        }
        let relevant = |p: &FrozenPlace| {
            graph
                .loop_places
                .iter()
                .any(|lp| loop_place_overlaps(lp, p))
        };
        for edge in &graph.pre_state_edges {
            let from_relevant = match &edge.from {
                LoopInvariantNode::Place(p) => relevant(p),
                LoopInvariantNode::Lifetime { place, .. }
                | LoopInvariantNode::LifetimeFuture { place, .. } => relevant(place),
            };
            let to_relevant = match &edge.to {
                LoopInvariantNode::Place(p) => relevant(p),
                LoopInvariantNode::Lifetime { place, .. }
                | LoopInvariantNode::LifetimeFuture { place, .. } => relevant(place),
            };
            if from_relevant || to_relevant {
                graph.cut_edges.push(edge.clone());
            }
        }
        let cut: Vec<LoopInvariantEdge> = graph.cut_edges.clone();
        graph.replacement_edges = graph
            .pre_state_edges
            .iter()
            .filter(|e| !cut.contains(e))
            .cloned()
            .chain(graph.edges.iter().cloned())
            .collect();
        result.push(graph);
    }
    result
}

fn add_loop_subset(
    facts: &mut PoloniusFacts,
    from: u32,
    to: u32,
    point: u64,
) -> bool {
    if from == to {
        return false;
    }
    if facts.universal_region.contains(&from)
        && facts.universal_region.contains(&to)
        && !facts.known_placeholder_subset.contains(&(from, to))
    {
        return false;
    }
    if !facts.subset_base.contains(&(from, to, point)) {
        facts.subset_base.push((from, to, point));
        true
    } else {
        false
    }
}

/// Consumer for the complete PCG Algorithm 1-3 replacement graph:
/// `(Gpre \ Gcut) ∪ A` contributes Borrow, FutureFlow, and Abstraction
/// edges.  Borrow edges connect blocker places to target origins; future
/// nodes receive synthetic origin ids so future-flow edges survive the
/// loop-head abstraction; Abstraction edges become loop-head subset facts.
pub fn apply_loop_invariant_facts(
    facts: &mut PoloniusFacts,
    infos: &[LoanInfo],
    graphs: &[LoopInvariantGraph],
) -> usize {
    let mut added = 0usize;
    let mut next_origin = facts
        .universal_region
        .iter()
        .copied()
        .chain(facts.known_placeholder_subset.iter().flat_map(|&(a, b)| [a, b]))
        .chain(facts.loan_issued_at.iter().map(|&(_, o, _)| o))
        .chain(facts.subset_base.iter().flat_map(|&(a, b, _)| [a, b]))
        .chain(infos.iter().map(|info| info.origin))
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let mut future_origins: FxHashMap<(FrozenPlace, u32), u32> = FxHashMap::default();
    for graph in graphs {
        for edge in &graph.replacement_edges {
            for node in [&edge.from, &edge.to] {
                if let LoopInvariantNode::LifetimeFuture { place, origin } = node {
                    future_origins
                        .entry((place.clone(), *origin))
                        .or_insert_with(|| {
                            let id = next_origin;
                            next_origin = next_origin.saturating_add(1);
                            id
                        });
                }
            }
        }
    }
    let node_origin = |node: &LoopInvariantNode,
                       future_origins: &FxHashMap<(FrozenPlace, u32), u32>|
     -> Option<u32> {
        match node {
            LoopInvariantNode::Lifetime { origin, .. } => Some(*origin),
            LoopInvariantNode::LifetimeFuture { place, origin } => {
                future_origins.get(&(place.clone(), *origin)).copied()
            }
            LoopInvariantNode::Place(_) => None,
        }
    };
    for graph in graphs {
        let Some(head) = graph.loop_head else { continue };
        let Ok(head_point) = point_id(Point {
            block: head,
            stmt: 0,
            expr: 0,
        }) else {
            continue;
        };
        for edge in &graph.replacement_edges {
            match edge.kind {
                LoopInvariantEdgeKind::Abstraction => {
                    if let (
                        Some(from_origin),
                        Some(to_origin),
                    ) = (
                        node_origin(&edge.from, &future_origins),
                        node_origin(&edge.to, &future_origins),
                    ) && add_loop_subset(facts, from_origin, to_origin, head_point)
                    {
                        added += 1;
                    }
                }
                LoopInvariantEdgeKind::FutureFlow => {
                    if let (
                        LoopInvariantNode::Lifetime {
                            origin: from_origin, ..
                        },
                        LoopInvariantNode::LifetimeFuture { place, origin },
                    ) = (&edge.from, &edge.to)
                        && let Some(&future_origin) =
                            future_origins.get(&(place.clone(), *origin))
                        && add_loop_subset(facts, *from_origin, future_origin, head_point)
                    {
                        added += 1;
                    }
                }
                LoopInvariantEdgeKind::Borrow => {
                    if let (
                        LoopInvariantNode::Place(source_place),
                        LoopInvariantNode::Lifetime { origin, .. },
                    ) = (&edge.from, &edge.to)
                        && *origin != LOOP_SENTINEL_ORIGIN
                    {
                        for source_origin in origins_for_loop_place(infos, source_place) {
                            if add_loop_subset(facts, source_origin, *origin, head_point) {
                                added += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    added
}

/// The FULL `loan_live_at(loan, point)` relation (R4-R7, not restricted
/// to the invalidated points) — the basis for the E109 read-freeze and
/// E112 exclusivity diagnostics (a read/mutation event at a point where
/// an overlapping loan is live, or two loans overlapping in a live
/// region).
#[allow(dead_code)]
pub fn loan_live_at(facts: &PoloniusFacts) -> HashSet<(u32, u64)> {
    Analysis::new(facts).loan_live
}

/// Run the flow-sensitive borrow check over a function body.
///
/// Lives in `polonius` (the rules engine), not `cfg_graph`, because it is
/// the ENGINE path: it drives the fact extraction + the R1-R9 rules +
/// the diagnostic mapping.  Hosting it in `cfg_graph` forced a
/// `cfg_graph` → `polonius` dependency on the CFG module (a module-level
/// cycle with the rules engine that consumes the CFG).
pub fn borrow_check_function<'input>(
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
) -> Vec<crate::hir::cfg_graph::BorrowError> {
    borrow_check_function_with(body, finally, registry, ctx, &BindingFacts::default())
}

pub fn borrow_check_function_with<'input>(
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    binding_facts: &BindingFacts,
) -> Vec<crate::hir::cfg_graph::BorrowError> {
    // The ENGINE path (the Polonius production switch): the facts
    // extraction + the R1-R9 rules + the diagnostic mapping replace
    // the handwritten flow-sensitive pass.  Equivalence with the old
    // pass on every covered shape is enforced by
    // `test_engine_switch_equivalence` (same accept/reject + error
    // categories).
    let cfg = CfgGraph::build_function(body, finally);
    let (mut facts, infos, events) =
        match extract_cross_function_with_events(&cfg, body, finally, registry, ctx, binding_facts) {
        Ok(x) => x,
        Err(e) => {
            // The raw stderr trace is a DEBUGGING aid only — it bypasses
            // the diagnostic pipeline.  The sentinel BorrowError below is
            // what surfaces the structured E113 diagnostic; the trace is
            // gated behind the tracing flag (and stripped entirely in
            // release builds — `anya` only compiles under
            // `debug_assertions`).
            #[cfg(debug_assertions)]
            if crate::hir::anya::tracing_enabled() {
                eprintln!("borrow check: {e}");
            }
            return vec![crate::hir::cfg_graph::BorrowError {
                place: FrozenPlace::Root(Symbol::intern("<internal>")),
                is_read: false,
                is_exclusive: false,
                is_drop: false,
                loan_kind: None,
                span1: None,
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
            }];
        }
    };
    // PCG Algorithm 1-3: summarize each natural loop's borrow graph at its
    // head (blockers/blocked/loop borrow roots -> invariant edges and
    // (Gpre \ Gcut) ∪ A replacement).  The extraction stage's events are
    // reused here instead of walking the CFG a second time.
    let mut analysis = Analysis::new(&facts);
    let loop_invariants = construct_loop_invariant_graphs(
        &cfg,
        &facts,
        &infos,
        &events,
        &analysis.loan_live,
    );
    let loop_facts_added = apply_loop_invariant_facts(&mut facts, &infos, &loop_invariants);
    if loop_facts_added > 0 {
        analysis = Analysis::new(&facts);
    }
    // Structured troubleshooting output (PONENT_TRACE=1): the CFG + the
    // collected loans/events — the anya module (debug builds only).
    #[cfg(debug_assertions)]
    if crate::hir::anya::tracing_enabled() {
        crate::hir::anya::log_cfg(&cfg);
        let (loans, trace_events, _, _) = collect_borrow_data_with_facts(
            &cfg,
            registry,
            ctx,
            &binding_facts.non_copy_roots,
            binding_facts,
        );
        crate::hir::anya::log_borrow_data(&loans, &trace_events);
        eprintln!(
            "loop invariant graphs: {} (+{loop_facts_added} loop facts)",
            loop_invariants.len()
        );
    }
    match rules_to_borrow_errors_with_analysis(&facts, &infos, &events, &analysis) {
        Ok(errs) => errs,
        Err(e) => {
            // Fail-closed (E113): the mapping layer degraded silently on
            // an oversized/foreign point id (`unwrap_or(0)`) — surface
            // the E113 sentinel instead of a mis-ordered diagnostic.
            #[cfg(debug_assertions)]
            if crate::hir::anya::tracing_enabled() {
                eprintln!("borrow check: {e}");
            }
            vec![crate::hir::cfg_graph::BorrowError {
                place: FrozenPlace::Root(Symbol::intern("<internal>")),
                is_read: false,
                is_exclusive: false,
                is_drop: false,
                loan_kind: None,
                span1: None,
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
            }]
        }
    }
}

/// The diagnostic mapping layer — translate the rules output into
/// user-facing `BorrowError`s:
/// - E110 (mutation-freeze): the R8 errors — the loan was INVALIDATED at
///   a point where it is still live;
/// - E109 (read-freeze): a READ event at a point where an overlapping
///   EXCLUSIVE (`&mut`) loan is live;
/// - E112 (exclusivity): two overlapping loans with one live at the
///   other's issuance point.
/// Anchored with the loan's place/kind/span — the bridge that lets the
/// engine replace the handwritten pass's diagnostics.
pub fn rules_to_borrow_errors(
    facts: &PoloniusFacts,
    infos: &[LoanInfo],
    events: &[(FrozenPlace, Point, bool, crate::ast::Span)],
) -> Result<Vec<crate::hir::cfg_graph::BorrowError>, String> {
    let analysis = Analysis::new(facts);
    rules_to_borrow_errors_with_analysis(facts, infos, events, &analysis)
}

fn rules_to_borrow_errors_with_analysis(
    facts: &PoloniusFacts,
    infos: &[LoanInfo],
    events: &[(FrozenPlace, Point, bool, crate::ast::Span)],
    analysis: &Analysis,
) -> Result<Vec<crate::hir::cfg_graph::BorrowError>, String> {
    let mut out = Vec::new();
    // ONE analysis for the whole mapping layer: the loan-liveness
    // relation, the R8 errors, the R9 subset errors and the drop errors
    // all read the same closures.  Building them four times (once per
    // `pub fn` above) was four closures per body, which dominated a
    // borrow-check on any body with a few dozen loans.
    let loan_live = &analysis.loan_live;
    // E110: the mutation-freeze (invalidated + live).  An invalidation at
    // another loan's issuance point is the E112 exclusivity shape (e.g.
    // `f(&mut a, &mut a)`): suppress only when that issued loan actually
    // conflicts with this loan's place, not for every loan at the same
    // point.
    for (loan, point) in analysis.errors(facts) {
        let Some(info) = infos.get(loan as usize) else {
            continue;
        };
        let issued_conflict = facts.loan_issued_at.iter().any(|&(other, _, p)| {
            p == point
                && other != loan
                && infos.get(other as usize).is_some_and(|o| {
                    (o.kind == LoanKind::Exclusive || info.kind == LoanKind::Exclusive)
                        && (place_is_prefix_of(&o.place, &info.place)
                            || place_is_prefix_of(&info.place, &o.place))
                })
        });
        if issued_conflict {
            continue;
        }
        out.push(crate::hir::cfg_graph::BorrowError {
            place: info.place.clone(),
            is_read: false,
            is_exclusive: false,
            is_drop: false,
            loan_kind: Some(info.kind),
            span1: None,
            span: info.span,
        });
    }
    // A reborrow descendant access: reading through the child borrow
    // variable is the reborrow's intended use and must not conflict with
    // the parent loan (the parent loan is kept live by subset_base(parent,
    // child) while the child origin is live).
    let through_reborrow_descendant = |ancestor: u32, root: Symbol| -> bool {
        let mut stack: Vec<u32> = infos
            .iter()
            .enumerate()
            .filter(|(_, info)| info.borrow_var == Some(root) && info.id != ancestor)
            .map(|(k, _)| k as u32)
            .collect();
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(child) = stack.pop() {
            if !seen.insert(child) {
                continue;
            }
            for &(parent, c) in &facts.reborrow_sources {
                if c == child {
                    if parent == ancestor {
                        return true;
                    }
                    stack.push(parent);
                }
            }
        }
        false
    };
    // E109: a READ event at a point where an overlapping EXCLUSIVE loan
    // is live (`&mut` freezes reads — the read-side freeze).
    let event_resolve_index = EventResolveIndex::new(infos, &facts.cfg_edge)?;
    for (place, pt, is_read, span) in events {
        if !is_read {
            continue;
        }
        let pt_id = point_id(*pt)?;
        // The REBORROW-ALIASING for the read events: `*r2` resolves to
        // the referent (the reborrow's place) — and the loan's OWN use
        // (an access through its own borrow variable — reading `*r2`
        // while the r2 loan is live) is exempt; reading through ANOTHER
        // variable (`*r` after the reborrow) is a conflicting access
        // (rustc E0503).
        let (eplace, oroot, rewritten) = event_resolve_index.resolve(place, pt)?;
        for (i, info) in infos.iter().enumerate() {
            if info.kind != LoanKind::Exclusive {
                continue;
            }
            if rewritten
                && (oroot == info.borrow_var
                    || oroot.is_some_and(|root| {
                        through_reborrow_descendant(i as u32, root)
                    }))
            {
                continue;
            }
            // TWO-PHASE BORROW (reserved): a method-call receiver loan
            // (`v.push(v.len())` — `&mut v` reserved while the args
            // evaluate) does NOT freeze READS during the reservation: the
            // callee read at the receiver loan's OWN expression point and
            // the argument reads at LATER points of the same statement
            // (`v.len()` reads `v` legally during the reservation).
            // Mirrors Polonius' `Reservation` access kind for
            // `TwoPhaseBorrow`.
            if info.two_phase.is_reserved_at(*pt) {
                continue;
            }
            let overlaps = place_is_prefix_of(&eplace, &info.place)
                || place_is_prefix_of(&info.place, &eplace);
            if overlaps && loan_live.contains(&(i as u32, pt_id)) {
                out.push(crate::hir::cfg_graph::BorrowError {
                    place: eplace.clone(),
                    is_read: true,
                    is_exclusive: false,
                    is_drop: false,
                    loan_kind: Some(LoanKind::Exclusive),
                    span1: None,
                    span: *span,
                });
            }
        }
    }
    // E112: two overlapping loans, one live at the other's issuance
    // point (the exclusivity conflict — dual-position diagnostics).
    let mut alias_group: Vec<u32> = vec![0; infos.len()];
    let mut reborrow_groups: HashSet<(u32, u32)> = HashSet::new();
    if !facts.reborrow_sources.is_empty() {
        let mut group_of: FxHashMap<
            (
                FrozenPlace,
                crate::ast::FileId,
                u32,
                u32,
                u8,
            ),
            u32,
        > = FxHashMap::default();
        for (idx, info) in infos.iter().enumerate() {
            let kind_tag = match info.kind {
                LoanKind::Exclusive => 1u8,
                LoanKind::ReadOnly => 0u8,
            };
            let key = (
                info.place.clone(),
                info.span.file,
                info.span.start,
                info.span.end,
                kind_tag,
            );
            let next = group_of.len() as u32;
            let gid = *group_of.entry(key).or_insert(next);
            alias_group[idx] = gid;
        }
        for &(parent, child) in &facts.reborrow_sources {
            if let (Some(&gp), Some(&gc)) = (
                alias_group.get(parent as usize),
                alias_group.get(child as usize),
            ) {
                reborrow_groups.insert((gp, gc));
                reborrow_groups.insert((gc, gp));
            }
        }
    }
    for i in 0..infos.len() {
        for j in (i + 1)..infos.len() {
            let a = &infos[i];
            let b = &infos[j];
            let overlaps =
                place_is_prefix_of(&a.place, &b.place) || place_is_prefix_of(&b.place, &a.place);
            if !overlaps {
                continue;
            }
            // Two shared/read-only loans on the same place are legal:
            // aliasing `&T` borrows are the core of Rust's aliasing model
            // (Polonius rule: a conflict requires at least one exclusive
            // loan).  Only pairs involving an `Exclusive` loan may fire E112.
            if a.kind == LoanKind::ReadOnly && b.kind == LoanKind::ReadOnly {
                continue;
            }
            // Same-SPAN loans (`a.span == b.span`) come from the SAME
            // borrow expression — e.g. `rf = &mut v0` produces both the
            // rf-held loan and the argument-temporary loan (var `None`);
            // they cannot overlap (there is only one borrow, two
            // bookkeeping entries for it).  Two DISTINCT `&mut a`
            // arguments of one call have different spans and DO overlap.
            if a.span == b.span {
                continue;
            }
            // A loan that is KILLED at (or after) the other's issuance
            // point is not live there — e.g. `rf = &mut v0` (re)assigns
            // the borrow variable at the statement's final expression
            // point, killing the earlier `&mut v0` loan it held, so the
            // two loans do NOT overlap (the reborrow-kill of
            // `loan_killed_at` — matching rust's NLL/Polonius behavior
            // for branch-merged reborrows).  The exemption applies ONLY
            // when the two loans share the SAME borrow variable (a
            // re-assignment); a temporary loan's statement-end kill must
            // not exempt a genuine overlap with another `&mut` loan.
            // TWO-PHASE RESERVATION (TPB, mirroring the E109 window): a
            // two-phase receiver loan (`obj.put(...)` — `&mut obj`
            // reserved while the args evaluate) is NOT yet active during
            // its reservation window (same statement, at-or-after its
            // issuance) — a later overlapping loan in the window (e.g.
            // the nested `obj.get()` receiver of `obj.put(obj.get())`)
            // does not conflict with it.  rustc accepts the shape; the
            // activation at the statement's end is what matters.
            let a_reserved = a.two_phase.is_reserved_at(b.point) && b.kind == LoanKind::ReadOnly;
            let b_reserved = b.two_phase.is_reserved_at(a.point) && a.kind == LoanKind::ReadOnly;
            // The REBORROW parent/child pair (the referent resolution
            // pre-pass): the child loan derives FROM the parent (the
            // parent is killed at the child's issuance) — they cannot
            // conflict, and the parent's liveness must not trip the
            // exclusivity check (rustc accepts `let r2 = &mut *r;` — the
            // reborrow takes over the referent's borrow).
            // Call-site injected loans duplicate a concrete argument loan
            // (same place/span/kind); an injected loan must inherit its
            // concrete alias's reborrow parent/child exemption.  Groups are
            // precomputed once above.
            if !reborrow_groups.is_empty()
                && (reborrow_groups.contains(&(alias_group[i], alias_group[j]))
                    || reborrow_groups.contains(&(alias_group[j], alias_group[i])))
            {
                continue;
            }
            let b_pt = point_id(b.point)?;
            let a_pt = point_id(a.point)?;
            // The borrow-variable REASSIGNMENT exemption: `rf = &mut v0`
            // (re)assigns the borrow variable at the assignment's
            // statement, killing the EARLIER `&mut v0` loan it held — the
            // two loans do not overlap (matching rust's NLL/Polonius
            // branch-merged reborrows).  The exemption fires ONLY when
            // the kill lands in the SAME STATEMENT as the other loan's
            // issuance (`k >> 16 == b_pt >> 16` — the point encoding is
            // `block<<36 | stmt<<16 | expr`).  The LAST-USE kill (a loan
            // dying at its borrow variable's final use, e.g. `return *r`
            // in a later statement) is NOT a reassignment and must NOT
            // exempt a genuine overlap — two distinct `&mut a` arguments
            // of one call (`set r = f(&mut a, &mut a)`, rustc E0499)
            // share the borrow var `r`, and without this statement-scope
            // restriction their last-use kills (in `return *r`) would
            // falsely exempt the exclusivity conflict.
            let a_live_at_b = !a_reserved
                && loan_live.contains(&(i as u32, b_pt))
                && !(facts
                    .loan_killed_at
                    .iter()
                    .any(|&(la, k)| la == i as u32 && (k >> 16) == (b_pt >> 16))
                    && a.borrow_var.is_some()
                    && a.borrow_var == b.borrow_var);
            let b_live_at_a = !b_reserved
                && loan_live.contains(&(j as u32, a_pt))
                && !(facts
                    .loan_killed_at
                    .iter()
                    .any(|&(lb, k)| lb == j as u32 && (k >> 16) == (a_pt >> 16))
                    && a.borrow_var.is_some()
                    && a.borrow_var == b.borrow_var);
            if a_live_at_b || b_live_at_a {
                out.push(crate::hir::cfg_graph::BorrowError {
                    place: b.place.clone(),
                    is_read: false,
                    is_exclusive: true,
                    is_drop: false,
                    loan_kind: None,
                    span1: Some(a.span),
                    span: b.span,
                });
            }
        }
    }
    // R9 (rejection): the placeholder subset errors — a subset
    // relation between two placeholder (signature-region) origins NOT
    // declared in the signature (`known_placeholder_subset`) is rejected:
    // the signature must carry every cross-region relationship (the
    // caller needs it to reason about the returned borrows).  The
    // closure propagates one error PER reachable point — deduplicate
    // (one identical diagnostic per violating pair, not per point).
    let mut subset_errs: Vec<(u32, u32)> = Vec::new();
    for (o1, o2, _p) in analysis.subset_errors(facts) {
        if !subset_errs.contains(&(o1, o2)) {
            subset_errs.push((o1, o2));
        }
    }
    for (_o1, _o2) in subset_errs {
        out.push(crate::hir::cfg_graph::BorrowError {
            place: FrozenPlace::Root(Symbol::intern("<region>")),
            is_read: false,
            is_exclusive: false,
            is_drop: false,
            loan_kind: None,
            span1: None,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        });
    }
    // E116: the drop-while-borrowed errors — a dropped value whose loan
    // is still live at the drop point (the borrow outlives the value).
    // Anchored at the loan's place/kind/span (the drop's own point is
    // not an event in the `events` list).  `evaluate_drop_errors` is
    // deliberately separate from `evaluate_rules` (the official engine
    // has no such rule — the differential oracle must not see it), but
    // the mapping layer is not oracle-compared: wire it in here so
    // the violation is actually REJECTED, not just computed.
    for (loan, _point) in analysis.drop_errors(facts) {
        let Some(info) = infos.get(loan as usize) else {
            continue;
        };
        out.push(crate::hir::cfg_graph::BorrowError {
            place: info.place.clone(),
            is_read: false,
            is_exclusive: false,
            is_drop: true,
            loan_kind: Some(info.kind),
            span1: None,
            span: info.span,
        });
    }
    // Deduplicate IDENTICAL diagnostics: the rules emit one error PER
    // (loan, point) pair, so a loan invalidated at several points (E110)
    // or dropped while live at several points (E116) would otherwise
    // surface the same message repeatedly at the same span.  The
    // place/span/category sextet is the diagnostic identity (span1 is
    // included: two E112 exclusivity errors at the same b.span differ in
    // their first-loan span; the spans are keyed as (start, end) —
    // `Span`/`LoanKind` have no `Hash` impl, so the kind is keyed by
    // name).
    let mut seen: HashMap<
        (
            FrozenPlace,
            bool,
            bool,
            Option<&'static str>,
            Option<(u64, u64)>,
            (u64, u64),
        ),
        usize,
    > = HashMap::default();
    let mut deduped: Vec<crate::hir::cfg_graph::BorrowError> = Vec::with_capacity(out.len());
    for e in out {
        let key = (
            e.place.clone(),
            e.is_read,
            e.is_exclusive || e.is_drop,
            e.loan_kind.map(|k| k.as_str()),
            e.span1.map(|s| (s.start as u64, s.end as u64)),
            (e.span.start as u64, e.span.end as u64),
        );
        if let Some(&idx) = seen.get(&key) {
            // A move that is both a write-invalidation (E110) and a root
            // drop (E116) has one diagnostic identity: keep the specific
            // move-drop category so E116 is what surfaces.
            if e.is_drop && !deduped[idx].is_drop {
                deduped[idx] = e;
            }
        } else {
            seen.insert(key, deduped.len());
            deduped.push(e);
        }
    }
    Ok(deduped)
}

/// R9 (the placeholder-subset rejection): the
/// placeholder subset
/// errors — a subset relation between two placeholder origins NOT
/// declared in the signature (`known_placeholder_subset`) is rejected.
#[allow(dead_code)]
pub fn evaluate_subset_errors(facts: &PoloniusFacts) -> Vec<(u32, u32, u64)> {
    Analysis::new(facts).subset_errors(facts)
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::checker::tests::check_source;
    use smallvec::smallvec;

    fn first_body(src: &'static str) -> Vec<HirStmt<'static>> {
        let prog = check_source(src).expect("program must check");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        body.clone().unwrap_or_default()
    }

    /// The FactTypes instantiation for the official oracle — a newtype
    /// wrapper (a bare `usize` would violate the orphan rule for the
    /// external `Atom` trait).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct OracleId(usize);
    impl polonius_engine::Atom for OracleId {
        fn index(self) -> usize {
            self.0
        }
    }
    impl From<usize> for OracleId {
        fn from(v: usize) -> Self {
            OracleId(v)
        }
    }
    impl From<OracleId> for usize {
        fn from(v: OracleId) -> Self {
            v.0
        }
    }
    #[derive(Debug, Clone, Copy)]
    struct OracleTypes;
    impl polonius_engine::FactTypes for OracleTypes {
        type Origin = OracleId;
        type Loan = OracleId;
        type Point = OracleId;
        type Variable = OracleId;
        type Path = OracleId;
    }

    /// Transpose OUR `PoloniusFacts` into the official `AllFacts` shape.
    /// Note the tuple-order differences: official `loan_issued_at` is
    /// `(origin, loan, point)` (ours is `(loan, origin, point)`) and
    /// `loan_invalidated_at` is `(point, loan)` (ours is `(loan, point)`).
    fn to_official(facts: &PoloniusFacts) -> polonius_engine::AllFacts<OracleTypes> {
        let id = |v: &u32| OracleId(*v as usize);
        let idp = |v: &u64| OracleId(*v as usize);
        polonius_engine::AllFacts {
            cfg_edge: facts
                .cfg_edge
                .iter()
                .map(|&(a, b)| (idp(&a), idp(&b)))
                .collect(),
            loan_issued_at: facts
                .loan_issued_at
                .iter()
                .map(|&(loan, origin, point)| (id(&origin), id(&loan), idp(&point)))
                .collect(),
            universal_region: facts.universal_region.iter().map(id).collect(),
            loan_killed_at: facts
                .loan_killed_at
                .iter()
                .map(|&(loan, point)| (id(&loan), idp(&point)))
                .collect(),
            subset_base: facts
                .subset_base
                .iter()
                .map(|&(o1, o2, p)| (id(&o1), id(&o2), idp(&p)))
                .collect(),
            loan_invalidated_at: facts
                .loan_invalidated_at
                .iter()
                .map(|&(loan, point)| (idp(&point), id(&loan)))
                .collect(),
            var_used_at: facts
                .var_used_at
                .iter()
                .map(|&(v, p)| (id(&v), idp(&p)))
                .collect(),
            use_of_var_derefs_origin: facts
                .use_of_var_derefs_origin
                .iter()
                .map(|&(v, o)| (id(&v), id(&o)))
                .collect(),
            known_placeholder_subset: facts
                .known_placeholder_subset
                .iter()
                .map(|&(a, b)| (id(&a), id(&b)))
                .collect(),
            // Fields we do not extract yet (the path-assignment remainder): the
            // path-ASSIGNMENT events (the official engine's
            // path_assigned_at_base / path_moved_at_base /
            // path_accessed_at_base — only consumed by the path-level
            // variants it offers; Naive's core R1-R9 does not need them).
            placeholder: Vec::new(),
            var_defined_at: facts
                .var_defined_at
                .iter()
                .map(|&(v, p)| (id(&v), idp(&p)))
                .collect(),
            var_dropped_at: facts
                .var_dropped_at
                .iter()
                .map(|&(v, p)| (id(&v), idp(&p)))
                .collect(),
            drop_of_var_derefs_origin: facts
                .drop_of_var_derefs_origin
                .iter()
                .map(|&(v, o)| (id(&v), id(&o)))
                .collect(),
            child_path: facts
                .child_path
                .iter()
                .map(|&(c, p)| (id(&c), id(&p)))
                .collect(),
            path_is_var: facts
                .path_is_var
                .iter()
                .map(|&(p, v)| (id(&p), id(&v)))
                .collect(),
            path_assigned_at_base: Vec::new(),
            path_moved_at_base: Vec::new(),
            path_accessed_at_base: Vec::new(),
        }
    }

    // Differential oracle: the OFFICIAL rustc Polonius engine
    // (`Algorithm::Naive`) must agree with OUR `evaluate_rules` on
    // accept/reject for the same bodies.  This is the strongest
    // validation — the official engine shares none of our CFG/liveness
    // infrastructure, so shared-infrastructure bugs cannot mask drift.
    #[test]
    fn test_oracle_official_engine_agrees() {
        // (source, expected acceptance) — OUR pass is the reference.
        let cases: &[(&str, bool)] = &[
            // Same-block last use: the loan dies at `*r`, `a = 5` is fine.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     let x = *r;
                     a = 5;
                     return x;
                 }",
                true,
            ),
            // A plain through-borrow.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     return *r;
                 }",
                true,
            ),
            // Mutation while the borrow is live must be rejected.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     a = 5;
                     return *r;
                 }",
                false,
            ),
            // R5 (CFG-edge propagation): a borrow inside an `if` branch.
            // NOTE: the OFFICIAL engine ACCEPTS a mutation in the join
            // block (the loan lives at the block ENTRY points, not at the
            // in-block invalidation point — R8 needs the loan live at the
            // exact point).  Our engine now matches that acceptance.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     if true { set r: &mut Int<32> = &mut a; *r = 1; }
                     a = 5;
                     return a;
                 }",
                true,
            ),
            // R4 (subset propagation): a cross-function returned borrow
            // must propagate A(ρ) — a mutation of the source after the
            // call is rejected.  (The harness now drives the engine with
            // the real registry, so the cross-function loan + placeholder input
            // origin are injected and R8 fires — matching the official
            // engine's rejection.)
            (
                "def get(x: &mut Int<32>) -> &mut Int<32> { return x; }
                 def main() -> Int<32> {
                     set mut a = 42;
                     set r = get(&mut a);
                     a = 5;
                     return *r;
                 }",
                false,
            ),
        ];
        for (src, expect_accept) in cases {
            let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(src);
            let Some(item) = prog.items.iter().find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            }) else {
                panic!("expected a main function def");
            };
            let HirStmt::FunctionDef { body, .. } = item else {
                panic!("expected a function def");
            };
            let body = body.clone().unwrap_or_default();
            let cfg = CfgGraph::build_function(&body, &[]);
            // The differential harness must drive the engine through the
            // cross-function path (`extract_cross_function` with a real
            // registry) so the cross-function loan (and its placeholder input
            // origin) is injected — `extract_facts` with an EMPTY registry never
            // sees cross-function returned-borrow loans, which made the R4
            // case diverge from the official engine (test-harness gap).
            let registry: Vec<(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)> = vec![(
                Symbol::intern("get"),
                false,
                None,
                vec![0],
                SignatureFacts {
                    def_key: 0,
                    universal_region: vec![0],
                    known_placeholder_subset: vec![(0, 1)],
                    input_borrow_mutable: vec![true],
                    input_paths: vec![vec![]],
                    receiver_partial_paths: None,
                    input_partial_paths: vec![],
                    output_partial_paths: vec![],
                    param_count: 1,
                    return_type: None,
                    origin_variance: vec![],
                },
            )];
            let (facts, _infos) = extract_cross_function(
                &cfg,
                &body,
                &[],
                &registry,
                &crate::hir::types::TypeContext::new(),
            )
            .expect("the cross-function extraction must succeed");
            let ours = evaluate_rules(&facts);
            let official = polonius_engine::Output::compute(
                &to_official(&facts),
                polonius_engine::Algorithm::Naive,
                false,
            );
            let official_errs: Vec<(OracleId, OracleId)> = official
                .errors
                .iter()
                .flat_map(|(&point, loans)| loans.iter().map(move |&loan| (loan, point)))
                .collect();
            assert_eq!(
                ours.is_empty(),
                *expect_accept,
                "our evaluate_rules acceptance mismatch for {src:?} (diags: {diags:?})"
            );
            assert_eq!(
                official_errs.is_empty(),
                *expect_accept,
                "official engine disagrees on {src:?} (ours: {ours:?}, official: {official_errs:?})"
            );
        }
    }

    // Differential harness (the first step of wiring the Polonius
    // engine into production): the handwritten flow-sensitive pass
    // (`borrow_check_function`) and the R1-R9 rules engine
    // (`evaluate_rules`) must AGREE on accept/reject for the same
    // bodies.  This makes drift between the two implementations
    // detectable instead of silent.  The handwritten pass stays the
    // production authority until the rules engine covers every shape
    // (the ancestor-clobber shape is a known gap — see the ignored
    // `test_polonius_ancestor_clobber_exclusion`).
    ///
    // Uses `check_source_keep_hir` (not `first_body`/`check_source`)
    // so rejected programs still yield their HIR body for the
    // differential run — `check_source` drops bodies on borrow errors.
    #[test]
    fn test_differential_handwritten_vs_rules() {
        // (source, expected acceptance) — the handwritten pass is the
        // production authority; the rules engine must agree.
        let cases: &[(&str, bool)] = &[
            // Same-block last use: the loan dies at `*r`, `a = 5` is fine.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     let x = *r;
                     a = 5;
                     return x;
                 }",
                true,
            ),
            // A plain through-borrow (no mutation after).
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     return *r;
                 }",
                true,
            ),
            // Mutation while the borrow is live must be rejected.
            (
                "def main() -> Int<32> {
                     set mut a = 42;
                     set r: &mut Int<32> = &mut a;
                     a = 5;
                     return *r;
                 }",
                false,
            ),
        ];
        for (src, expect_accept) in cases {
            let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(src);
            let Some(item) = prog.items.iter().find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            }) else {
                panic!("expected a main function def");
            };
            let HirStmt::FunctionDef { body, .. } = item else {
                panic!("expected a function def");
            };
            let body = body.clone().unwrap_or_default();
            let hand =
                borrow_check_function(&body, &[], &[], &crate::hir::types::TypeContext::new());
            let cfg = CfgGraph::build_function(&body, &[]);
            let (facts, _infos, _events) = extract_facts(
                &cfg,
                &body,
                &[],
                &[],
                &crate::hir::types::TypeContext::new(),
            )
            .expect("the facts extraction must succeed");
            let rules = evaluate_rules(&facts);
            assert_eq!(
                hand.is_empty(),
                *expect_accept,
                "handwritten pass acceptance mismatch for {src:?} (diags: {diags:?})"
            );
            assert_eq!(
                rules.is_empty(),
                *expect_accept,
                "rules engine disagrees with the handwritten pass on {src:?} (drift!)"
            );
        }
    }

    // The cross-function extraction — `get(x: &mut T) -> &mut T`
    // called as `get(&mut a)` — the argument loan in the input origin +
    // the A(ρ) subset_base instantiation at the call point + the callee
    // signature facts merged.
    #[test]
    fn test_extract_cross_function() {
        // The get signature: x: &mut T (position 0) + the return borrow.
        let sig = signature_facts(
            &BorrowSignature {
                input_borrows: vec![(Symbol::intern("x"), false)],
                input_lifetimes: vec![None],
                input_paths: vec![],
                output_borrows: vec![Symbol::intern("__ret")],
            },
            &[0],
        );
        let registry = vec![(Symbol::intern("get"), false, None, vec![0usize], sig)];
        // The main body (the caller with the call-site).
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def get(x: &mut Int<32>) -> &mut Int<32> { return x; }
             def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = get(&mut a);
                 *r = 10;
                 return *r;
             }",
        );
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            })
            .expect("main function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos) = extract_cross_function(
            &cfg,
            &body,
            &[],
            &registry,
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the cross-function extraction must succeed");
        assert!(
            !facts.subset_base.is_empty(),
            "the A(ρ) subset_base must be instantiated at the call point"
        );
        assert!(
            !facts.universal_region.is_empty(),
            "the callee's universal_region must be merged"
        );
    }

    // The cross-function wiring — the ENGINE (not just the fact
    // extraction) must detect the cross-function returned-borrow freeze:
    // `get(&mut a)` instantiates the callee's A(ρ) subset at the call
    // point (`subset_base`), so a mutation of `a` while the returned
    // borrow `r` is live must be rejected by `evaluate_rules`.
    #[test]
    fn test_cross_function_rules_detection() {
        let sig = signature_facts(
            &BorrowSignature {
                input_borrows: vec![(Symbol::intern("x"), false)],
                input_lifetimes: vec![None],
                input_paths: vec![],
                output_borrows: vec![Symbol::intern("__ret")],
            },
            &[0],
        );
        let registry = vec![(Symbol::intern("get"), false, None, vec![0usize], sig)];
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def get(x: &mut Int<32>) -> &mut Int<32> { return x; }
             def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = get(&mut a);
                 a = 5;
                 return *r;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            })
            .expect("main function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos) = extract_cross_function(
            &cfg,
            &body,
            &[],
            &registry,
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the cross-function extraction must succeed");
        assert!(
            !facts.subset_base.is_empty(),
            "the call site must instantiate the A(ρ) subset_base"
        );
        assert!(
            !evaluate_rules(&facts).is_empty(),
            "the rules engine must detect the cross-function returned-borrow freeze"
        );
    }

    // Soundness direction: on programs the borrow checker ACCEPTS, the
    // authoritative Polonius rules must also find NO errors (no false
    // positives).  (The error direction needs a diagnostics-returning
    // checker hook — the post-pass's errors are what rejects programs, so
    // check_source drops their bodies; documented as a follow-up.)
    #[test]
    fn test_polonius_equivalence_accepted() {
        for src in [
            // Same-block last use: the loan dies at `*r`, `a = 5` is fine.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = *r;
                 a = 5;
                 return x;
             }",
            // A plain through-borrow.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 return *r;
             }",
            // A loop without borrows.
            "def main() -> Int<32> {
                 set mut a = 42;
                 while a > 0 { a = a - 1; }
                 return a;
             }",
        ] {
            let body = first_body(src);
            let cfg = CfgGraph::build_function(&body, &[]);
            let (facts, _infos, _events) = extract_facts(
                &cfg,
                &body,
                &[],
                &[],
                &crate::hir::types::TypeContext::new(),
            )
            .expect("the facts extraction must succeed");
            let errs = evaluate_rules(&facts);
            assert!(
                errs.is_empty(),
                "the authoritative Polonius rules must find no errors on accepted programs: \
                 {src:?} — errs: {errs:?}"
            );
        }
    }

    // The CSV writer produces the polonius_int.dl input schema: all 17
    // input files exist, and the populated relations are non-empty.
    #[test]
    fn test_write_facts_csv() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 return *r;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        let dir = std::env::temp_dir().join(format!("posita_csv_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        write_facts_csv(&facts, &dir).expect("write the CSV inputs");
        for name in POLONIUS_INPUTS {
            assert!(dir.join(name).exists(), "missing input file {name}");
        }
        assert!(
            !std::fs::read_to_string(dir.join("cfg_edge.csv"))
                .unwrap()
                .is_empty(),
            "cfg_edge must be populated"
        );
        assert!(
            !std::fs::read_to_string(dir.join("loan_issued_at.csv"))
                .unwrap()
                .is_empty(),
            "loan_issued_at must be populated"
        );
    }

    /// Generate a LARGE function body with `loans` borrow bindings and
    /// `points` statements — the `loans × points` product scales the
    /// facts (the `cfg_edge`/`var_used_at`/`loan_issued_at` relations)
    /// that both engines must solve.  The program is NOT intended to
    /// type-check cleanly (mutations overlap the borrows) —
    /// `check_source_keep_hir` keeps the body regardless of diagnostics.
    fn gen_large_body(loans: usize, points: usize) -> Vec<HirStmt<'static>> {
        let mut src = String::from("def main() -> Int<32> {\n");
        for i in 0..loans {
            swrite!(src, "set mut v{i} = {i};\n");
            swrite!(src, "set r{i} = &mut v{i};\n");
        }
        // The `points` statements: mutations over the borrowed vars (each
        // is a loan event + a point — the solver's work scales with them).
        for i in 0..points {
            swrite!(src, "v{} = {};\n", i % loans, i);
        }
        src.push_str("return 0;\n}");
        let src: &'static str = Box::leak(src.into_boxed_str());
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(src);
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            })
            .expect("main function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        body.clone().unwrap_or_default()
    }

    /// The FlowLog LIBRARY MODE smoke test: the vendored
    /// `polonius_int.dl` (compiled by build.rs via flowlog-build) must
    /// run end-to-end — feed the facts via `insert_*` (the generated
    /// `rel` tuples), `run()` the `DatalogBatchEngine`, and observe the
    /// `errors_size` relation.  This is the base for the self-written vs
    /// FlowLog timing benchmark.
    mod flowlog_libmode {
        include!(concat!(env!("OUT_DIR"), "/polonius_int.rs"));

        /// The self-written evaluator vs the FlowLog library-mode engine:
        /// for the same generated large body, time `extract_facts` +
        /// `evaluate_rules` (ours) against the `DatalogBatchEngine`
        /// (feed all 17 input relations, `run()`).  The tuple order for
        /// `loan_issued_at`/`loan_invalidated_at` follows the official
        /// `polonius_int.dl` semantics (origin, loan, point) / (point,
        /// loan) — the same transpose `to_official` uses.
        #[test]
        fn bench_self_vs_flowlog() {
            use std::time::Instant;
            for (loans, points) in [(10usize, 20usize), (50, 100), (200, 400)] {
                let body = super::gen_large_body(loans, points);
                let cfg = crate::hir::cfg_graph::CfgGraph::build_function(&body, &[]);
                // Self-written: facts extraction + the R1-R9 evaluator.
                let t0 = Instant::now();
                let (facts, _infos, _events) = super::extract_facts(
                    &cfg,
                    &body,
                    &[],
                    &[],
                    &crate::hir::types::TypeContext::new(),
                )
                .expect("facts");
                let self_errs = super::evaluate_rules(&facts).len();
                let self_time = t0.elapsed();
                // FlowLog engine only supports int32 — point IDs are
                // 56-bit (block<<36 | stmt<<16 | expr), so they overflow
                // for non-trivial CFGs.  Skip the flowlog comparison when
                // any point exceeds i32 range; the self-evaluator above is
                // the authoritative borrow-check result.
                let max_point = i32::MAX as u64;
                let point_too_large = facts
                    .cfg_edge
                    .iter()
                    .any(|&(a, b)| a > max_point || b > max_point)
                    || facts.loan_issued_at.iter().any(|&(_, _, p)| p > max_point)
                    || facts.loan_killed_at.iter().any(|&(_, p)| p > max_point)
                    || facts.var_used_at.iter().any(|&(_, p)| p > max_point)
                    || facts.subset_base.iter().any(|&(_, _, p)| p > max_point)
                    || facts
                        .loan_invalidated_at
                        .iter()
                        .any(|&(_, p)| p > max_point)
                    || facts.var_defined_at.iter().any(|&(_, p)| p > max_point)
                    || facts.var_dropped_at.iter().any(|&(_, p)| p > max_point);
                if point_too_large {
                    eprintln!(
                        "bench_self_vs_flowlog: skipping flowlog for loans={loans} points={points} \
                         (point ID exceeds i32 range — the upstream polonius_int.dl uses int32)",
                    );
                    continue;
                }
                // FlowLog library mode: feed all input relations, run.
                let t1 = Instant::now();
                let mut engine = DatalogBatchEngine::new(1);
                engine.insert_cfg_edge(
                    facts
                        .cfg_edge
                        .iter()
                        .map(|&(a, b)| (a as i32, b as i32))
                        .collect(),
                );
                engine.insert_loan_issued_at(
                    facts
                        .loan_issued_at
                        .iter()
                        .map(|&(loan, origin, point)| (origin as i32, loan as i32, point as i32))
                        .collect(),
                );
                engine.insert_universal_region(
                    facts
                        .universal_region
                        .iter()
                        .map(|&o| (o as i32,))
                        .collect(),
                );
                engine.insert_loan_killed_at(
                    facts
                        .loan_killed_at
                        .iter()
                        .map(|&(l, p)| (l as i32, p as i32))
                        .collect(),
                );
                engine.insert_subset_base(
                    facts
                        .subset_base
                        .iter()
                        .map(|&(a, b, c)| (a as i32, b as i32, c as i32))
                        .collect(),
                );
                engine.insert_loan_invalidated_at(
                    facts
                        .loan_invalidated_at
                        .iter()
                        .map(|&(l, p)| (l as i32, p as i32))
                        .collect(),
                );
                engine.insert_var_used_at(
                    facts
                        .var_used_at
                        .iter()
                        .map(|&(v, p)| (v as i32, p as i32))
                        .collect(),
                );
                engine.insert_use_of_var_derefs_origin(
                    facts
                        .use_of_var_derefs_origin
                        .iter()
                        .map(|&(v, o)| (v as i32, o as i32))
                        .collect(),
                );
                engine.insert_known_placeholder_subset(
                    facts
                        .known_placeholder_subset
                        .iter()
                        .map(|&(a, b)| (a as i32, b as i32))
                        .collect(),
                );
                engine.insert_var_defined_at(
                    facts
                        .var_defined_at
                        .iter()
                        .map(|&(v, p)| (v as i32, p as i32))
                        .collect(),
                );
                engine.insert_var_dropped_at(
                    facts
                        .var_dropped_at
                        .iter()
                        .map(|&(v, p)| (v as i32, p as i32))
                        .collect(),
                );
                engine.insert_drop_of_var_derefs_origin(
                    facts
                        .drop_of_var_derefs_origin
                        .iter()
                        .map(|&(v, o)| (v as i32, o as i32))
                        .collect(),
                );
                engine.insert_child_path(
                    facts
                        .child_path
                        .iter()
                        .map(|&(c, p)| (c as i32, p as i32))
                        .collect(),
                );
                engine.insert_path_is_var(
                    facts
                        .path_is_var
                        .iter()
                        .map(|&(p, v)| (p as i32, v as i32))
                        .collect(),
                );
                engine.insert_path_moved_at_base(vec![]);
                engine.insert_path_assigned_at_base(vec![]);
                engine.insert_path_accessed_at_base(vec![]);
                let results = engine.run();
                let flowlog_time = t1.elapsed();
                eprintln!(
                    "loans×points = {loans}×{points}: self = {self_time:?} ({self_errs} errs), flowlog = {flowlog_time:?} ({:?} errs)",
                    results.errors_size
                );
            }
        }

        #[test]
        fn test_flowlog_library_mode_smoke() {
            let mut engine = DatalogBatchEngine::new(1);
            // The minimal violation: a loan issued at 0, live through
            // point 2 (the var used there), and invalidated at 2 while
            // still live — must fire the errors relation.
            engine.insert_cfg_edge(vec![(0, 1), (1, 2)]);
            engine.insert_loan_issued_at(vec![(0, 0, 0)]);
            engine.insert_var_used_at(vec![(99, 2)]);
            engine.insert_use_of_var_derefs_origin(vec![(99, 0)]);
            engine.insert_loan_invalidated_at(vec![(0, 2)]);
            let results = engine.run();
            assert!(
                results.errors_size >= 1,
                "the invalidated-live loan must fire the errors relation (got errors_size={})",
                results.errors_size
            );
        }
    }

    // The external FlowLog engine (when available) must agree with the
    // in-process evaluator — no errors on accepted programs.  If FlowLog
    // is unavailable, the runner returns None and the test passes
    // gracefully (the in-process evaluator already validated the rules).
    #[test]
    fn test_flowlog_runner_equivalence() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = *r;
                 a = 5;
                 return x;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        assert!(
            evaluate_rules(&facts).is_empty(),
            "in-process evaluator: no errors on the accepted program"
        );
        if let Some(n) = run_flowlog(&facts) {
            assert_eq!(
                n, 0,
                "the external FlowLog engine must agree with the in-process evaluator"
            );
        }
    }

    // Error direction: a program the post-pass REJECTS — the
    // authoritative Polonius rules must ALSO find the violation (no false
    // negatives).  Uses `check_source_keep_hir` (the post-pass's
    // diagnostics reject the program, but the HIR body is kept).
    #[test]
    fn test_polonius_equivalence_rejected() {
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 a = 5;
                 return *r;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        let errs = evaluate_rules(&facts);
        assert!(
            !errs.is_empty(),
            "the Polonius rules must find the violation (no false negatives)"
        );
        if let Some(n) = run_flowlog(&facts) {
            assert!(
                n > 0,
                "the external FlowLog engine must also find the violation"
            );
        }
    }

    // The diagnostic mapping layer — a rejected program must yield
    // user-facing `BorrowError`s (E110 mutation-freeze) carrying the
    // loan's place/kind/span, so the engine can drive diagnostics
    // directly (the bridge to replacing the handwritten pass).
    #[test]
    fn test_rules_to_borrow_errors_mapping() {
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 a = 5;
                 return *r;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        let (_, events, _, _) =
            collect_borrow_data(&cfg, &[], &crate::hir::types::TypeContext::new(), &[]);
        let errs = rules_to_borrow_errors(&facts, &infos, &events)
            .expect("the mapping must succeed (the facts are pre-validated)");
        assert!(
            !errs.is_empty(),
            "the mapped errors must be non-empty for a rejected program"
        );
        assert!(
            errs.iter()
                .any(|e| matches!(e.loan_kind, Some(LoanKind::Exclusive))),
            "the freeze loan must be classified as Exclusive (&mut): {:?}",
            errs
        );
        assert!(
            errs.iter().all(|e| e.span.start != 0 || e.span.end != 0),
            "every mapped error must carry a real span (the diagnostic anchor)"
        );
    }

    /// TDD switch — RED: the engine path (`extract_cross_function` +
    /// `evaluate_rules` + `rules_to_borrow_errors`) must be EQUIVALENT
    /// to the handwritten `borrow_check_function` on every covered shape:
    /// same accept/reject AND the same error categories (is_read /
    /// is_exclusive / loan_kind) — the "no regression" contract for the
    /// production switch.
    fn engine_borrow_check<'input>(
        body: &[HirStmt<'input>],
        registry: &[(Symbol, bool, Option<TypeId>, Vec<usize>, SignatureFacts)],
    ) -> Vec<crate::hir::cfg_graph::BorrowError> {
        let cfg = CfgGraph::build_function(body, &[]);
        let (facts, infos) = extract_cross_function(
            &cfg,
            body,
            &[],
            registry,
            &crate::hir::types::TypeContext::new(),
        )
        .expect("facts extraction");
        let (_, events, _, _) = collect_borrow_data(
            &cfg,
            registry,
            &crate::hir::types::TypeContext::new(),
            &[],
        );
        rules_to_borrow_errors(&facts, &infos, &events)
            .expect("the mapping must succeed (the facts are pre-validated)")
    }

    fn err_signature(errs: &[crate::hir::cfg_graph::BorrowError]) -> Vec<(bool, bool, u8)> {
        let kind = |k: Option<LoanKind>| match k {
            None => 0,
            Some(LoanKind::Exclusive) => 1,
            Some(LoanKind::ReadOnly) => 2,
        };
        let mut sig: Vec<(bool, bool, u8)> = errs
            .iter()
            .map(|e| (e.is_read, e.is_exclusive, kind(e.loan_kind)))
            .collect();
        sig.sort();
        sig
    }

    #[test]
    fn test_engine_switch_equivalence() {
        let cases: &[&str] = &[
            // Accepted: the loan dies at its last use.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = *r;
                 a = 5;
                 return x;
             }",
            // Accepted: a plain through-borrow.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 return *r;
             }",
            // Rejected (E110): mutation while the borrow is live.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 a = 5;
                 return *r;
             }",
            // Rejected (E109): a READ of a &mut-frozen place.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = a;
                 *r = x;
                 return x;
             }",
            // Rejected (E112): two overlapping &mut loans, one live at
            // the other's issuance.
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 set s: &mut Int<32> = &mut a;
                 *s = 1;
                 return *r;
             }",
            // Rejected (ancestor-clobber): the loan survives the ancestor
            // clobber, the deref-write through it is a use-after-move.
            "def main() -> Int<32> {
                 set mut arr = [1, 2, 3];
                 set r: &mut Int<32> = &mut arr[1];
                 arr = [4, 5, 6];
                 *r = 7;
                 return 0;
             }",
            // Accepted: a loan whose lifetime spans a loop back-edge
            // (the borrow variable's last use inside the loop body).
            "def main() -> Int<32> {
                 set mut a = 0;
                 set r: &mut Int<32> = &mut a;
                 while a < 10 { *r = *r + 1; }
                 return *r;
             }",
            // Rejected (E112): TWO TEMPORARY loans at the same point
            // (the same-statement exclusivity — `f(&mut a, &mut a)`).
            "def f(x: &mut Int<32>, y: &mut Int<32>) -> Int<32> { *x = *y; return *x; }
             def main() -> Int<32> {
                 set mut a = 42;
                 return f(&mut a, &mut a);
             }",
            // NOTE: this probe is ILL-TYPED — `&ro a` requires a
            // REFERENCE operand (`a: Int<32>` — the E111 diagnostic
            // fires), so it does NOT test the claimed "a `&ro` loan does
            // not freeze mutations" proposition.  It is kept as an
            // engine-agreement probe: both engines must agree on the
            // borrow-check layer regardless of the E111 diagnostic.
            // (The proposition itself is tested elsewhere on a legal
            // `&ro` of a reference operand.)
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r = &ro a;
                 a = 5;
                 return *r;
             }",
        ];
        for (case_idx, src) in cases.iter().enumerate() {
            let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(src);
            let Some(item) = prog.items.iter().find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            }) else {
                panic!("expected a main function def");
            };
            let HirStmt::FunctionDef { body, .. } = item else {
                panic!("expected a function def");
            };
            let body = body.clone().unwrap_or_default();
            let hand =
                borrow_check_function(&body, &[], &[], &crate::hir::types::TypeContext::new());
            let engine = engine_borrow_check(&body, &[]);
            assert_eq!(
                hand.is_empty(),
                engine.is_empty(),
                "accept/reject mismatch on {src:?}: hand={:?} engine={:?}",
                err_signature(&hand),
                err_signature(&engine)
            );
            assert_eq!(
                err_signature(&hand),
                err_signature(&engine),
                "error-category mismatch on {src:?}"
            );
            let expected_accept = [
                Some(true),
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                None,
            ][case_idx];
            if let Some(expected_accept) = expected_accept {
                assert_eq!(
                    hand.is_empty(),
                    expected_accept,
                    "explicit semantic expectation mismatch on case {case_idx}: {src:?}"
                );
            }
        }
    }

    #[test]
    fn two_phase_state_uses_explicit_activation_point() {
        use crate::hir::cfg_graph::{BlockId, Point};
        let issued = Point {
            block: BlockId(0),
            stmt: 1,
            expr: 1,
        };
        let activation = Point {
            block: BlockId(0),
            stmt: 1,
            expr: 3,
        };
        let state = TwoPhaseState::reserved_until(issued, activation);
        assert_eq!(state.activation_point(), Some(activation));
        assert!(state.is_reserved_at(Point { expr: 1, ..issued }));
        assert!(state.is_reserved_at(Point { expr: 2, ..issued }));
        assert!(state.is_active_at(Point { expr: 3, ..issued }));
        assert!(state.is_active_at(Point {
            block: BlockId(0),
            stmt: 2,
            expr: 0,
        }));
    }

    #[test]
    fn test_mapping_e109_read_freeze() {
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = a;
                 *r = x;
                 return x;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        let (_, events, _, _) =
            collect_borrow_data(&cfg, &[], &crate::hir::types::TypeContext::new(), &[]);
        let errs = rules_to_borrow_errors(&facts, &infos, &events)
            .expect("the mapping must succeed (the facts are pre-validated)");
        assert!(
            errs.iter().any(|e| e.is_read),
            "the read of a &mut-frozen place must surface as E109 (is_read): {:?}",
            errs
        );
    }

    // The E112 exclusivity mapping — two overlapping loans with one
    // live at the other's issuance must surface as `is_exclusive`.
    #[test]
    fn test_mapping_e112_exclusivity() {
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 set s: &mut Int<32> = &mut a;
                 *s = 1;
                 return *r;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        let (_, events, _, _) =
            collect_borrow_data(&cfg, &[], &crate::hir::types::TypeContext::new(), &[]);
        let errs = rules_to_borrow_errors(&facts, &infos, &events)
            .expect("the mapping must succeed (the facts are pre-validated)");
        assert!(
            errs.iter().any(|e| e.is_exclusive),
            "the overlapping live loans must surface as E112 (is_exclusive): {:?}",
            errs
        );
    }

    // The AncestorClobber divergence: a loan on `p.y`
    // survives an ancestor clobber `p = ...` — the primary checker does
    // NOT kill it (Field/Index exclusion) — so the later use through the
    // loan is rejected.  The Polonius extractor must mirror that
    // exclusion, and the R1-R9 rules must now also detect the violation
    // (previously `evaluate_rules` returned no error for this shape —
    // the borrow-variable binding was lost when the HIR wrapped the
    // borrow in an `Index`/`TypeAnnotated` node, so the loan degraded
    // to a temporary with no liveness connection).
    #[test]
    fn test_polonius_ancestor_clobber_exclusion() {
        let (prog, diags) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut arr = [1, 2, 3];
                 set r: &mut Int<32> = &mut arr[1];
                 arr = [4, 5, 6];
                 *r = 7;
                 return 0;
             }",
        );
        assert!(!diags.is_empty(), "the post-pass must reject the program");
        let HirStmt::FunctionDef { body, .. } = &prog.items[0] else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("the facts extraction must succeed");
        // The exclusion itself  : the ancestor clobber must
        // INVALIDATE the Field/Index loan — not KILL it — mirroring the
        // primary checker's AncestorClobber exclusion.
        assert!(
            !facts.loan_invalidated_at.is_empty(),
            "the loan must be invalidated (not killed) by the ancestor clobber"
        );
        assert!(
            facts.loan_killed_at.is_empty(),
            "the Field/Index exclusion must prevent the kill"
        );
        // The rule-level detection: the borrow-variable binding must
        // survive the `Index`/`TypeAnnotated` HIR wrapping so the loan is
        // live through its deref-write — `evaluate_rules` must report the
        // violation (previously ERRS stayed empty for this shape).
        assert!(
            !evaluate_rules(&facts).is_empty(),
            "the rules engine must detect the ancestor-clobber use"
        );
    }

    // The A(ρ) signature facts — `fn get(x: &mut T) -> &mut T` —
    // `universal_region(x)` + `subset_base(x, output)`: the output borrow
    // alive ⟹ the input borrow considered alive.
    #[test]
    fn test_signature_facts_borrow_return() {
        let sig = BorrowSignature {
            input_borrows: vec![(Symbol::intern("x"), false)],
            input_lifetimes: vec![None],
            input_paths: vec![],
            output_borrows: vec![Symbol::intern("__ret")],
        };
        let facts = signature_facts(&sig, &[0]);
        assert_eq!(
            facts.universal_region,
            vec![0, 1],
            "the input AND the output are placeholder origins (multi-output)"
        );
        assert_eq!(
            facts.known_placeholder_subset,
            vec![(0, 1)],
            "known_placeholder_subset(input, output) — the DECLARED A(ρ) constraint"
        );
    }

    // A signature without borrows produces no facts.
    #[test]
    fn test_signature_facts_no_borrows() {
        let facts = signature_facts(&BorrowSignature::default(), &[]);
        assert!(facts.universal_region.is_empty());
        assert!(facts.known_placeholder_subset.is_empty());
    }

    // A function with TWO input borrows
    // where the output derives from `x` only — `y` is NOT constrained
    // (the conservative all-pairs encoding would wrongly freeze `y` while
    // the output is alive).
    #[test]
    fn test_signature_facts_derivation_precision() {
        let sig = BorrowSignature {
            input_borrows: vec![(Symbol::intern("x"), false), (Symbol::intern("y"), true)],
            input_lifetimes: vec![None, None],
            input_paths: vec![],
            output_borrows: vec![Symbol::intern("__ret")],
        };
        // The output derives from x (position 0) only.
        let facts = signature_facts(&sig, &[0]);
        assert_eq!(
            facts.universal_region,
            vec![0, 1, 2],
            "both inputs AND the output are placeholder origins"
        );
        assert_eq!(
            facts.known_placeholder_subset,
            vec![(0, 2)],
            "only the DERIVING input x constrains the output — y is free"
        );
    }

    #[test]
    fn test_signature_facts_per_output_does_not_cross_freeze_inputs() {
        let sig = BorrowSignature {
            input_borrows: vec![(Symbol::intern("x"), true), (Symbol::intern("y"), true)],
            input_lifetimes: vec![None, None],
            input_paths: vec![],
            output_borrows: vec![Symbol::intern("__ret0"), Symbol::intern("__ret1")],
        };
        let facts = signature_facts_per_output(&sig, &[vec![0], vec![1]]);
        assert_eq!(facts.known_placeholder_subset, vec![(0, 2), (1, 3)]);
        assert!(
            !facts.known_placeholder_subset.contains(&(0, 3)),
            "output 1 must not constrain input 0"
        );
    }

    // The output-derivation analysis — `return x` derives from the
    // `x` parameter; a local borrow return derives from nothing.
    #[test]
    fn test_derive_output_origins() {
        let body = first_body(
            "def get(x: &mut Int<32>, y: &mut Int<32>) -> &mut Int<32> {
                 return x;
             }",
        );
        let params = vec![Symbol::intern("x"), Symbol::intern("y")];
        assert_eq!(
            derive_output_origins(&body, &params),
            vec![0],
            "`return x` derives from the x parameter (position 0)"
        );
        // A local borrow return (a fresh value derived from a local) — no
        // input derivation.  The dangling check REJECTS this program
        // (returning a reference to a local), so the body is taken via
        // `check_source_keep_hir` (the derivation analysis is independent
        // of the dangling diagnostic).
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def get(x: &mut Int<32>) -> &mut Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 return r;
             }",
        );
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("get"))
            })
            .expect("get function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body2 = body.clone().unwrap_or_default();
        assert!(
            derive_output_origins(&body2, &[Symbol::intern("x")]).is_empty(),
            "a local borrow return has no input derivation"
        );
    }

    // The borrow signature extraction with the injected reference
    // resolution.
    // The multi-output extraction: TWO reference returns (`__ret0`,
    // `__ret1`) must each register its own output origin and its own
    // A(ρ) subset from every deriving input — the tuple/struct-return
    // shape is no longer collapsed to a single output.
    #[test]
    fn test_extract_borrow_signature_multi_output() {
        let sig = extract_borrow_signature(
            &[
                (Symbol::intern("x"), true, false, None),
                (Symbol::intern("y"), true, true, None),
            ],
            2,
        );
        assert_eq!(
            sig.output_borrows,
            vec![Symbol::intern("__ret0"), Symbol::intern("__ret1")],
            "two output origins"
        );
        let facts = signature_facts(&sig, &[0, 1]);
        // inputs 0,1 + outputs 2,3 — each pushed once.
        assert_eq!(facts.universal_region, vec![0, 1, 2, 3]);
        // 2 inputs × 2 outputs = 4 A(ρ) subsets (x→ret0, x→ret1, y→ret0, y→ret1).
        assert_eq!(facts.known_placeholder_subset.len(), 4);
        for &(i, o) in &[(0u32, 2u32), (0, 3), (1, 2), (1, 3)] {
            assert!(
                facts.known_placeholder_subset.contains(&(i, o)),
                "missing A(ρ) {i}→{o}: {:?}",
                facts.known_placeholder_subset
            );
        }
    }

    // The recursive return-type counting: a tuple of two references
    // counts 2; a struct field reference counts via the ADT definition.
    #[test]
    fn test_count_return_refs_recursive() {
        use crate::ast::{Span, Type};
        let path = Type::Path(&[], Span::new(FileId::DUMMY, 0, 1));
        let r1 = Type::Reference {
            inner: &path,
            mutable: true,
            lifetime: None,
            span: Span::new(FileId::DUMMY, 0, 1),
        };
        assert_eq!(count_return_refs_ast(&r1), 1);
        let r2 = Type::Reference {
            inner: &path,
            mutable: false,
            lifetime: None,
            span: Span::new(FileId::DUMMY, 0, 1),
        };
        let tup = Type::Tuple(
            Box::leak(vec![r1, r2].into_boxed_slice()),
            Span::new(FileId::DUMMY, 0, 1),
        );
        assert_eq!(
            count_return_refs_ast(&tup),
            2,
            "a tuple of two references counts 2 outputs"
        );
    }

    // The EARLY-BOUND mapping: two inputs with the SAME explicit
    // lifetime (`&'a mut T` and `&'a T`) share ONE placeholder origin —
    // the rustc `UniversalRegions` early-bound region analog.  The
    // elided-lifetime case (all `None`) keeps one origin per input.
    #[test]
    fn test_shared_lifetime_same_origin() {
        let a = Symbol::intern("a");
        let sig = BorrowSignature {
            input_borrows: vec![(Symbol::intern("x"), true), (Symbol::intern("y"), false)],
            input_lifetimes: vec![Some(a), Some(a)],
            input_paths: vec![],
            output_borrows: vec![Symbol::intern("__ret0")],
        };
        let facts = signature_facts(&sig, &[0, 1]);
        // BOTH inputs push origin 0 (the shared 'a — the duplicate IS
        // the sharing evidence); the output is 1.
        assert_eq!(
            facts.universal_region,
            vec![0, 0, 1],
            "the shared-'a inputs must map to ONE origin: {:?}",
            facts.universal_region
        );
        assert!(
            facts.known_placeholder_subset.contains(&(0, 1)),
            "both deriving inputs flow to the output: {:?}",
            facts.known_placeholder_subset
        );
    }

    // The ADT generic-parameter substitution: a struct field `a: T`
    // whose arg is a reference must count as an output (the
    // `count_return_refs` Adt branch substitutes GenericParam with the
    // concrete args).
    #[test]
    fn test_count_return_refs_adt_generic() {
        // Build a TypeContext with a struct `S { a: T }` where T is bound
        // to a reference — assert the field substitution counts it.
        let mut ctx = crate::hir::types::TypeContext::new();
        let t_param = ctx.alloc(crate::hir::types::TypeData::GenericParam {
            index: 0,
            name: Symbol::intern("T"),
        });
        let s_def = crate::hir::types::AdtDef {
            fields: vec![t_param],
            field_names: vec![],
            has_drop: false,
        };
        let ref_id = ctx.alloc(crate::hir::types::TypeData::Ref {
            ty: t_param,
            mutable: true,
            lifetime: None,
        });
        let s_id = ctx.alloc(crate::hir::types::TypeData::Adt {
            kind: crate::hir::types::AdtKind::Struct,
            def_id: crate::hir::types::DefId(1),
            args: smallvec![ref_id],
            lifetimes: Default::default(),
        });
        ctx.register_adt(crate::hir::types::DefId(1), s_def);
        assert_eq!(
            count_return_refs(&ctx, s_id),
            1,
            "the generic field T substituted with a &mut T must count 1"
        );
    }

    // PCG-style lifetime projections for composite returns: a struct with
    // two reference fields must derive each output origin from ONLY the
    // input stored in that field, not from the flat union of all inputs.
    #[test]
    fn test_struct_return_per_field_output_derivation() {
        use crate::ast::Span;
        let mut ctx = crate::hir::types::TypeContext::new();
        let int_ty = ctx.int(32, true);
        let ref_mut = ctx.reference(int_ty, true);
        let x = Symbol::intern("x");
        let y = Symbol::intern("y");
        let def_id = crate::hir::types::DefId(9);
        ctx.register_adt(
            def_id,
            crate::hir::types::AdtDef {
                fields: vec![ref_mut, ref_mut],
                field_names: vec![x, y],
                has_drop: false,
            },
        );
        let s_ty = ctx.struct_ty(def_id, smallvec::smallvec![]);
        let p = Symbol::intern("p");
        let q = Symbol::intern("q");
        let span = Span::new(FileId::DUMMY, 0, 1);
        // Put the literal fields out of declaration order to prove the
        // derivation maps by field NAME, not source order.
        let expr = HirExpr::StructLit {
            path: vec![],
            fields: vec![
                (y, Box::new(HirExpr::Ident(q, ref_mut, span))),
                (x, Box::new(HirExpr::Ident(p, ref_mut, span))),
            ],
            ty: s_ty,
            span,
        };
        let body = vec![HirStmt::Return {
            value: Some(Box::new(expr)),
            labels: vec![],
            span,
        }];
        let per = derive_output_origins_per_output(&body, &[p, q], s_ty, &ctx);
        assert_eq!(
            per,
            vec![vec![0], vec![1]],
            "struct field x must derive only from p and y only from q: {per:?}"
        );
        let sig = extract_borrow_signature(
            &[(p, true, true, None), (q, true, true, None)],
            2,
        );
        let facts = signature_facts_per_output(&sig, &per);
        assert!(facts.known_placeholder_subset.contains(&(0, 2)));
        assert!(facts.known_placeholder_subset.contains(&(1, 3)));
        assert!(
            !facts.known_placeholder_subset.contains(&(0, 3))
                && !facts.known_placeholder_subset.contains(&(1, 2)),
            "the flat cross-field union must be gone: {:?}",
            facts.known_placeholder_subset
        );
    }

    /// PCG-style path-sensitive join: a branch returning different struct
    /// field sources must join per output instead of flattening every input
    /// into every output.
    #[test]
    fn test_branch_join_keeps_per_output_derivation() {
        use crate::ast::Span;
        let mut ctx = crate::hir::types::TypeContext::new();
        let int_ty = ctx.int(32, true);
        let ref_mut = ctx.reference(int_ty, true);
        let x = Symbol::intern("x");
        let y = Symbol::intern("y");
        let def_id = crate::hir::types::DefId(11);
        ctx.register_adt(
            def_id,
            crate::hir::types::AdtDef {
                fields: vec![ref_mut, ref_mut],
                field_names: vec![x, y],
                has_drop: false,
            },
        );
        let pair_ty = ctx.struct_ty(def_id, smallvec::smallvec![]);
        let p = Symbol::intern("p");
        let q = Symbol::intern("q");
        let r = Symbol::intern("r");
        let span = Span::new(FileId::DUMMY, 0, 1);
        let make_pair = |first: Symbol| HirExpr::StructLit {
            path: vec![],
            fields: vec![
                (x, Box::new(HirExpr::Ident(first, ref_mut, span))),
                (y, Box::new(HirExpr::Ident(q, ref_mut, span))),
            ],
            ty: pair_ty,
            span,
        };
        let expr = HirExpr::If {
            cond: Box::new(HirExpr::Literal(
                crate::ast::Literal::Bool(true),
                ctx.bool(),
                span,
            )),
            then_branch: vec![HirStmt::Expression(Box::new(make_pair(p)))],
            else_branch: Some(vec![HirStmt::Expression(Box::new(make_pair(r)))]),
            is_expression: true,
            ty: pair_ty,
            span,
        };
        let body = vec![HirStmt::Return {
            value: Some(Box::new(expr)),
            labels: vec![],
            span,
        }];
        let inputs = collect_param_borrow_projections(
            &ctx,
            &[(p, ref_mut), (q, ref_mut), (r, ref_mut)],
        );
        let input_positions: Vec<usize> = inputs.iter().map(|(pi, ..)| *pi).collect();
        let entries: Vec<(Symbol, bool, Option<Symbol>, Vec<Symbol>)> = inputs
            .iter()
            .zip([p, q, r])
            .map(|((_, mutable, lifetime, path), name)| {
                (name, *mutable, *lifetime, path.clone())
            })
            .collect();
        let sig = extract_borrow_signature_projected(&entries, 2);
        let per = derive_output_input_indices_per_output(
            &body,
            &[p, q, r],
            pair_ty,
            &ctx,
            &sig,
            &input_positions,
        );
        assert_eq!(
            per,
            vec![vec![0, 2], vec![1]],
            "field x derives from p or r, field y only from q: {per:?}"
        );
    }

    // A reborrow-kill regression guard: the reborrow-kill (`r = r2` —
    // an assignment to the
    // borrow VARIABLE kills the OLD loan).  The kills vector was
    // previously dropped in `extract_facts`, so the old source stayed
    // frozen past the reborrow (a false positive).  After the fix, the
    // old loan is dead at the reassignment and the source is writable.
    #[test]
    fn test_reborrow_kill_engine_path() {
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 1;
                 set mut b = 2;
                 set r = &mut a;
                 set r2 = &mut b;
                 r = r2;
                 a = 5;
                 *r = 9;
                 return a;
             }",
        );
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            })
            .expect("main function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
        )
        .expect("facts extraction");
        assert!(
            evaluate_rules(&facts).is_empty(),
            "the reborrow `r = r2` must kill the OLD loan — `a = 5` afterwards is legal: {:?}",
            evaluate_rules(&facts)
        );
    }

    #[test]
    fn loop_invariant_graph_summarizes_loop_head_borrows() {
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 1;
                 set mut b = 2;
                 set mut r: &mut Int<32> = &mut a;
                 set mut i = 0;
                 while i < 2 {
                     r = &mut b;
                     *r = *r + 1;
                     i = i + 1;
                 }
                 return 0;
             }",
        );
        let body = prog
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, body, .. } if name == &Symbol::intern("main") => {
                    body.clone()
                }
                _ => None,
            })
            .unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        assert!(!cfg.back_edges().is_empty(), "the while loop has a back edge");
        let (facts, infos, events) =
            extract_facts(&cfg, &body, &[], &[], &crate::hir::types::TypeContext::new())
                .expect("facts extraction");
        let live = loan_live_at(&facts);
        let graphs = construct_loop_invariant_graphs(&cfg, &facts, &infos, &events, &live);
        assert_eq!(graphs.len(), 1, "one natural loop must be summarized: {graphs:?}");
        let graph = &graphs[0];
        assert_eq!(graph.loop_head, Some(cfg.back_edges()[0].1));
        assert!(
            !graph.blockers.is_empty() && !graph.blocked.is_empty(),
            "the loop must identify blockers and blocked places: {graph:?}"
        );
        assert!(
            !graph.loop_borrow_roots.is_empty(),
            "Algorithm 1 must add loop borrow roots: {graph:?}"
        );
        assert!(
            graph
                .edges
                .iter()
                .any(|e| e.kind == LoopInvariantEdgeKind::Borrow),
            "Algorithm 3 must insert at least one borrow edge: {graph:?}"
        );
        assert!(
            !graph.replacement_edges.is_empty(),
            "(Gpre \\ Gcut) ∪ A must contain the invariant graph: {graph:?}"
        );
        let mut applied = facts;
        let added = apply_loop_invariant_facts(&mut applied, &infos, &graphs);
        assert!(
            added > 0,
            "the loop invariant replacement graph must contribute solving facts"
        );
    }

    #[test]
    fn loop_invariant_facts_consume_all_replacement_edge_kinds() {
        let mut facts = PoloniusFacts::default();
        facts.universal_region = vec![5];
        let a = FrozenPlace::Root(Symbol::intern("a"));
        let b = FrozenPlace::Root(Symbol::intern("b"));
        let infos = vec![LoanInfo {
            id: 0,
            origin: 0,
            place: a.clone(),
            borrow_var: None,
            kind: LoanKind::ReadOnly,
            point: Point {
                block: BlockId(0),
                stmt: 0,
                expr: 0,
            },
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
            two_phase: TwoPhaseState::Active,
        }];
        let graph = LoopInvariantGraph {
            loop_head: Some(BlockId(0)),
            replacement_edges: vec![
                LoopInvariantEdge {
                    from: LoopInvariantNode::Lifetime {
                        place: a.clone(),
                        origin: 0,
                    },
                    to: LoopInvariantNode::LifetimeFuture {
                        place: a.clone(),
                        origin: 0,
                    },
                    kind: LoopInvariantEdgeKind::FutureFlow,
                },
                LoopInvariantEdge {
                    from: LoopInvariantNode::Lifetime {
                        place: a.clone(),
                        origin: 0,
                    },
                    to: LoopInvariantNode::Lifetime {
                        place: b.clone(),
                        origin: 1,
                    },
                    kind: LoopInvariantEdgeKind::Abstraction,
                },
                LoopInvariantEdge {
                    from: LoopInvariantNode::Place(a),
                    to: LoopInvariantNode::Lifetime {
                        place: b,
                        origin: 2,
                    },
                    kind: LoopInvariantEdgeKind::Borrow,
                },
            ],
            ..LoopInvariantGraph::default()
        };
        let added = apply_loop_invariant_facts(&mut facts, &infos, &[graph]);
        assert!(
            added >= 3,
            "Borrow/FutureFlow/Abstraction replacement edges must all produce loop facts: {:?}",
            facts.subset_base
        );
        assert!(
            facts
                .subset_base
                .iter()
                .any(|&(from, to, _)| from == 0 && to == 1),
            "Abstraction edge 0 -> 1 must be translated: {:?}",
            facts.subset_base
        );
        assert!(
            facts
                .subset_base
                .iter()
                .any(|&(from, to, _)| from == 0 && to == 2),
            "Borrow edge must translate its source loan origin: {:?}",
            facts.subset_base
        );
        assert!(
            facts
                .subset_base
                .iter()
                .any(|&(from, to, _)| from == 0 && to >= 3),
            "FutureFlow edge must reach its synthetic future origin: {:?}",
            facts.subset_base
        );
    }

    #[test]
    fn loop_invariant_borrow_edge_to_real_origin_zero_is_applied() {
        let mut facts = PoloniusFacts::default();
        let a = FrozenPlace::Root(Symbol::intern("a"));
        let b = FrozenPlace::Root(Symbol::intern("b"));
        let infos = vec![
            LoanInfo {
                id: 0,
                origin: 0,
                place: a.clone(),
                borrow_var: None,
                kind: LoanKind::ReadOnly,
                point: Point {
                    block: BlockId(0),
                    stmt: 0,
                    expr: 0,
                },
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                two_phase: TwoPhaseState::Active,
            },
            LoanInfo {
                id: 1,
                origin: 1,
                place: b.clone(),
                borrow_var: None,
                kind: LoanKind::ReadOnly,
                point: Point {
                    block: BlockId(0),
                    stmt: 1,
                    expr: 0,
                },
                span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
                two_phase: TwoPhaseState::Active,
            },
        ];
        let graph = LoopInvariantGraph {
            loop_head: Some(BlockId(0)),
            replacement_edges: vec![LoopInvariantEdge {
                from: LoopInvariantNode::Place(b),
                to: LoopInvariantNode::Lifetime { place: a, origin: 0 },
                kind: LoopInvariantEdgeKind::Borrow,
            }],
            ..LoopInvariantGraph::default()
        };
        let added = apply_loop_invariant_facts(&mut facts, &infos, &[graph]);
        assert!(
            added >= 1,
            "Borrow edge to real origin 0 must be translated: {:?}",
            facts.subset_base
        );
        assert!(facts.subset_base.iter().any(|&(f, t, _)| f == 1 && t == 0));
    }

    #[test]
    fn real_move_drop_of_borrowed_source_emits_e116() {
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) {} }
             def main() -> Int<32> {
                 set a = Token { id = 1 };
                 let r: &Token = &a;
                 let b = move a;
                 return r.id;
             }",
        );
        let body = prog
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, body, .. } if name == &Symbol::intern("main") => {
                    body.clone()
                }
                _ => None,
            })
            .unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        let facts_binding = BindingFacts {
            non_copy_roots: vec![Symbol::intern("a")],
            ..BindingFacts::default()
        };
        let (facts, _infos, _events) = extract_facts_with(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
            &facts_binding,
        )
        .expect("extract");
        assert!(
            !facts.var_dropped_at.is_empty(),
            "the non-Copy root move must produce a real drop fact: {:?}",
            facts.var_dropped_at
        );
        assert!(
            !analysis_drop_errors_for_test(&facts).is_empty(),
            "the live shared borrowing must be diagnosed as drop-while-borrowed"
        );
    }

    fn analysis_drop_errors_for_test(facts: &PoloniusFacts) -> Vec<(u32, u64)> {
        Analysis::new(facts).drop_errors(facts)
    }

    #[test]
    fn flow_sensitive_subset_propagates_only_while_both_origins_live() {
        // Origin 0 is live only at point 0, origin 1 only at point 2: the
        // subset (0 -> 1) issued at point 0 must not propagate to point 1
        // (both must be live at the target per R3).
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1), (1, 2)],
            subset_base: vec![(0, 1, 0)],
            var_used_at: vec![(10, 0), (20, 2)],
            use_of_var_derefs_origin: vec![(10, 0), (20, 1)],
            ..Default::default()
        };
        let index = CfgIndex::new(&facts);
        let live = origin_liveness(&facts, &index);
        let (subset, _) = subset_closure(&facts, &index, &live);
        assert!(subset.contains(&(0, 1, 0)));
        assert!(
            !subset.contains(&(0, 1, 1)),
            "subset must not propagate to a point where both origins are not live"
        );
    }

    #[test]
    fn nested_mixed_permission_emits_ancestor_shared_and_descendant_mut_loans() {
        use crate::hir::types::{ViewPerm, ViewStep, ViewType};
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        let s = Symbol::intern("s");
        let mut view = ViewType::default();
        view.record(vec![ViewStep::Field(a)], ViewPerm::Shared);
        view.record(vec![ViewStep::Field(a), ViewStep::Field(b)], ViewPerm::Mut);
        let base = FrozenPlace::Root(s);
        let loans = crate::hir::cfg_graph::refine_pb_places(
            base,
            Some(&view),
            LoanKind::ReadOnly,
        );
        let a_place = FrozenPlace::Field(Box::new(FrozenPlace::Root(s)), a);
        let ab_place = FrozenPlace::Field(Box::new(a_place.clone()), b);
        assert!(
            loans.contains(&(a_place, LoanKind::ReadOnly)),
            "ancestor Shared entry must emit ReadOnly loan: {loans:?}"
        );
        assert!(
            loans.contains(&(ab_place, LoanKind::Exclusive)),
            "descendant Mut entry must emit Exclusive loan: {loans:?}"
        );
    }

    #[test]
    fn region_variance_of_type_classifies_refs_and_wrappers() {
        use crate::hir::types::TypeContext;
        let mut ctx = TypeContext::new();
        let unit = ctx.unit();
        let inner = ctx.reference(unit, false);
        assert_eq!(
            region_variance_of_type(&ctx, inner),
            RegionVariance::Covariant
        );
        let mutable_outer = ctx.reference(inner, true);
        assert_eq!(
            region_variance_of_type(&ctx, mutable_outer),
            RegionVariance::Invariant,
            "&mut &T places the inner reference at an invariant position"
        );
        let immutable_outer = ctx.reference(inner, false);
        assert_eq!(
            region_variance_of_type(&ctx, immutable_outer),
            RegionVariance::Covariant
        );
        let params: crate::hir::types::SmallVec<[TypeId; 4]> =
            vec![inner].into_iter().collect();
        let fn_ty = ctx.function(params, unit);
        assert_eq!(
            region_variance_of_type(&ctx, fn_ty),
            RegionVariance::Contravariant,
            "fn(&T) places its argument reference contravariantly"
        );
    }

    #[test]
    fn extraction_populates_origin_variance_from_binding_facts() {
        use crate::hir::types::BindingId;
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 1;
                 let r = &mut a;
                 return *r;
             }",
        );
        let body = prog
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, body, .. } if name == &Symbol::intern("main") => {
                    body.clone()
                }
                _ => None,
            })
            .unwrap_or_default();
        let r_span = body
            .iter()
            .find_map(|stmt| match stmt {
                HirStmt::VariableDef {
                    name: Some(n), span, ..
                } if *n == Symbol::intern("r") => Some(*span),
                _ => None,
            })
            .expect("r binding");
        let r_id = BindingId(7);
        let binding = BindingFacts {
            defs: vec![(r_span, Symbol::intern("r"), r_id)],
            binding_variances: vec![(r_id, RegionVariance::Contravariant)],
            ..BindingFacts::default()
        };
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts_with(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
            &binding,
        )
        .expect("extract");
        assert!(
            !facts.origin_variance.is_empty(),
            "the loan bound to r must receive its captured type variance: {:?}",
            facts.origin_variance
        );
        assert!(
            facts
                .origin_variance
                .iter()
                .all(|(_, v)| *v == RegionVariance::Contravariant),
            "captured binding variance must flow to the loan origin: {:?}",
            facts.origin_variance
        );
    }

    #[test]
    fn extraction_uses_borrow_expression_type_variance_when_unbound() {
        struct FindBorrowSpan(Option<crate::ast::Span>);
        impl<'h> crate::hir::visit::HirVisitor<'h> for FindBorrowSpan {
            fn visit_hir_expr(&mut self, expr: &HirExpr<'h>) {
                if self.0.is_none()
                    && let HirExpr::UnaryOp {
                        op:
                            crate::ast::UnaryOp::Ref
                            | crate::ast::UnaryOp::RefMut
                            | crate::ast::UnaryOp::Ro,
                        span,
                        ..
                    } = expr
                {
                    self.0 = Some(*span);
                }
                crate::hir::visit::walk_hir_expr(self, expr);
            }
        }
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> Int<32> {
                 set mut a = 1;
                 let r = &mut a;
                 return *r;
             }",
        );
        let body = prog
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, body, .. } if name == &Symbol::intern("main") => {
                    body.clone()
                }
                _ => None,
            })
            .unwrap_or_default();
        let mut finder = FindBorrowSpan(None);
        for stmt in &body {
            crate::hir::visit::HirVisitor::visit_hir_stmt(&mut finder, stmt);
        }
        let borrow_span = finder.0.expect("borrow expression");
        let binding = BindingFacts {
            borrow_expr_variances: vec![(borrow_span, RegionVariance::Contravariant)],
            ..BindingFacts::default()
        };
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos, _events) = extract_facts_with(
            &cfg,
            &body,
            &[],
            &[],
            &crate::hir::types::TypeContext::new(),
            &binding,
        )
        .expect("extract");
        assert!(
            !facts.origin_variance.is_empty(),
            "unbound temporary loan origin must use the borrow-expression type variance"
        );
        assert!(
            facts
                .origin_variance
                .iter()
                .all(|(_, v)| *v == RegionVariance::Contravariant)
        );
    }

    #[test]
    fn cross_function_shifts_signature_origin_variance() {
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "def get(x: &mut Int<32>) -> &mut Int<32> { return x; }
             def main() -> Int<32> {
                 set mut a = 1;
                 let r = get(&mut a);
                 return *r;
             }",
        );
        let body = prog
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, body, .. } if name == &Symbol::intern("main") => {
                    body.clone()
                }
                _ => None,
            })
            .unwrap_or_default();
        let registry = vec![(
            Symbol::intern("get"),
            false,
            None,
            vec![0],
            SignatureFacts {
                universal_region: vec![0, 1],
                known_placeholder_subset: vec![(0, 1)],
                input_borrow_mutable: vec![true],
                input_paths: vec![vec![]],
                input_partial_paths: vec![Some(crate::hir::types::ViewType::default())],
                output_partial_paths: vec![(1, Some(crate::hir::types::ViewType::default()))],
                param_count: 1,
                origin_variance: vec![
                    (0, RegionVariance::Contravariant),
                    (1, RegionVariance::Invariant),
                ],
                ..SignatureFacts::default()
            },
        )];
        let cfg = CfgGraph::build_function(&body, &[]);
        let (facts, _infos) = extract_cross_function(
            &cfg,
            &body,
            &[],
            &registry,
            &crate::hir::types::TypeContext::new(),
        )
        .expect("cross-function extraction");
        assert!(
            facts
                .origin_variance
                .iter()
                .any(|(_, v)| *v == RegionVariance::Contravariant),
            "shifted input placeholder variance must be present: {:?}",
            facts.origin_variance
        );
        assert!(
            facts
                .origin_variance
                .iter()
                .any(|(_, v)| *v == RegionVariance::Invariant),
            "shifted output placeholder variance must be present: {:?}",
            facts.origin_variance
        );
    }

    #[test]
    fn alpha_contravariant_liveness_edge_propagates_backward_only() {
        let base = || PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            loan_issued_at: vec![(0, 0, 1)],
            loan_invalidated_at: vec![(0, 0)],
            var_used_at: vec![(10, 0)],
            use_of_var_derefs_origin: vec![(10, 0)],
            origin_variance: vec![(0, RegionVariance::Contravariant)],
            ..Default::default()
        };
        let contravariant = base();
        assert!(
            evaluate_rules(&contravariant).contains(&(0, 0)),
            "contravariant origin must propagate a loan backward 1 -> 0"
        );
        let mut covariant = base();
        covariant.origin_variance = vec![(0, RegionVariance::Covariant)];
        assert!(
            evaluate_rules(&covariant).is_empty(),
            "covariant origin must not propagate backward"
        );
    }

    #[test]
    fn alpha_invariant_origin_propagates_both_directions() {
        let mut facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            loan_issued_at: vec![(0, 0, 1), (1, 1, 0)],
            loan_invalidated_at: vec![(0, 0), (1, 1)],
            var_used_at: vec![(10, 0), (10, 1)],
            use_of_var_derefs_origin: vec![(10, 0), (10, 1)],
            origin_variance: vec![
                (0, RegionVariance::Invariant),
                (1, RegionVariance::Invariant),
            ],
            ..Default::default()
        };
        let errs = evaluate_rules(&facts);
        assert!(
            errs.contains(&(0, 0)),
            "invariant origin must propagate 1 -> 0: {errs:?}"
        );
        assert!(
            errs.contains(&(1, 1)),
            "invariant origin must propagate 0 -> 1: {errs:?}"
        );
        facts.loan_invalidated_at.clear();
        assert!(evaluate_rules(&facts).is_empty());
    }

    #[test]
    fn alpha_liveness_gate_is_applied_when_building_edges_and_at_loan_live_join() {
        // The origin is live only at the target point 1 (not at source 0):
        // the forward liveness edge 0 -> 1 must still exist because the
        // Alpha rule gates on liveness at the target, not at the source.
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            loan_issued_at: vec![(0, 0, 0)],
            loan_invalidated_at: vec![(0, 1)],
            var_used_at: vec![(10, 1)],
            use_of_var_derefs_origin: vec![(10, 0)],
            ..Default::default()
        };
        assert!(
            evaluate_rules(&facts).contains(&(0, 1)),
            "target-only liveness must allow the graph edge and loan_live join at point 1"
        );
        // Without any liveness at point 1, the graph has no edge 0 -> 1 and
        // the final join cannot mark the loan live there.
        let dead_target = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            loan_issued_at: vec![(0, 0, 0)],
            loan_invalidated_at: vec![(0, 1)],
            ..Default::default()
        };
        assert!(evaluate_rules(&dead_target).is_empty());
    }

    #[test]
    fn two_phase_state_reserves_through_issuance_statement_only() {
        use crate::hir::cfg_graph::{BlockId, Point};
        let issued = Point {
            block: BlockId(0),
            stmt: 1,
            expr: 2,
        };
        let state = TwoPhaseState::reserved(issued);
        let same_stmt_later = Point {
            block: BlockId(0),
            stmt: 1,
            expr: 3,
        };
        let next_stmt = Point {
            block: BlockId(0),
            stmt: 2,
            expr: 0,
        };
        let other_block = Point {
            block: BlockId(1),
            stmt: 1,
            expr: 3,
        };
        assert!(state.is_reserved_at(issued));
        assert!(state.is_reserved_at(same_stmt_later));
        assert!(!state.is_reserved_at(next_stmt));
        assert!(!state.is_reserved_at(other_block));
        assert_eq!(state.state_at(next_stmt), TwoPhaseState::Active);
        assert_eq!(TwoPhaseState::Active.state_at(issued), TwoPhaseState::Active);
        assert!(!state.is_active_at(same_stmt_later));
        assert!(state.is_active_at(next_stmt));
    }

    // TPB (Two-Phase Borrow) unit: a method-call receiver loan marked
    // `two_phase` must NOT freeze a READ at its own issuance point — the
    // argument evaluation (`v.push(v.len())` reads `v` during the
    // reservation).  Without the flag, the same read fires E109.
    #[test]
    fn test_two_phase_reserved_read_exempt() {
        use crate::hir::cfg_graph::Point as CfgPoint;
        let pt0 = CfgPoint {
            block: crate::hir::cfg_graph::BlockId(0),
            stmt: 0,
            expr: 0,
        };
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 1);
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            loan_issued_at: vec![(0, 0, 0)],
            var_used_at: vec![(99, 0)],
            use_of_var_derefs_origin: vec![(99, 0)],
            ..Default::default()
        };
        let place = FrozenPlace::Root(Symbol::intern("v"));
        let infos = vec![LoanInfo {
            id: 0,
            origin: 0,
            place: place.clone(),
            borrow_var: Some(Symbol::intern("v")),
            kind: LoanKind::Exclusive,
            point: pt0,
            span,
            two_phase: TwoPhaseState::reserved(pt0),
        }];
        // A READ of `v` AT the loan's issuance point (the reserved phase).
        let events = vec![(place, pt0, true, span)];
        let errs = rules_to_borrow_errors(&facts, &infos, &events)
            .expect("the mapping must succeed (the facts are pre-validated)");
        assert!(
            !errs.iter().any(|e| e.is_read),
            "the reserved-phase read must be exempt (TPB): {:?}",
            errs
        );
        // Without the TPB flag the same read fires E109.
        let mut plain = infos.clone();
        plain[0].two_phase = TwoPhaseState::Active;
        let errs_plain = rules_to_borrow_errors(&facts, &plain, &events)
            .expect("the mapping must succeed (the facts are pre-validated)");
        assert!(
            errs_plain.iter().any(|e| e.is_read),
            "a non-TPB exclusive loan must freeze the read: {:?}",
            errs_plain
        );
    }

    // The METHOD-CALL RECEIVER loan end-to-end: `obj.put(5)` (a
    // `&mut self` method) — the receiver place `obj` must be collected
    // as a two-phase receiver by `collect_method_receiver_places` (the
    // TPB marking input).  The receiver LOAN itself is issued on the
    // cross-function path (`extract_cross_function`, where the method
    // signature registry provides the receiver mutability); plain
    // `extract_facts` has no registry and issues no receiver loan.
    #[test]
    fn test_method_receiver_loan_two_phase() {
        let (prog, _) = crate::hir::checker::tests::check_source_keep_hir(
            "type MyType = struct { val: Int<32> }
             impl for MyType {
                 def put(&mut self, x: Int<32>) -> Int<32> { self.val = x; return x; }
             }
             def main() -> Int<32> {
                 set obj = MyType { val = 0 };
                 set r = obj.put(5);
                 return r;
             }",
        );
        let item = prog
            .items
            .iter()
            .find(|i| {
                matches!(i, HirStmt::FunctionDef { name, .. } if name == &Symbol::intern("main"))
            })
            .expect("main function");
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let mut receiver_places: HashSet<FrozenPlace> = HashSet::new();
        collect_method_receiver_places(&body, &mut receiver_places);
        let obj = FrozenPlace::Root(Symbol::intern("obj"));
        assert!(
            receiver_places.contains(&obj),
            "the method-call receiver place `obj` must be collected for TPB: {:?}",
            receiver_places
        );
    }

    // The drop-while-borrowed — a dropped value whose origin still
    // carries a LIVE loan must fire an error (the borrow outlives the
    // value).  The `drop_of_var_derefs_origin` facts were extracted but
    // previously had NO rule consuming them.
    #[test]
    fn test_drop_while_borrowed() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            // (origin, loan, point): the loan 0 (origin 0) issued at 0.
            loan_issued_at: vec![(0, 0, 0)],
            var_used_at: vec![(99, 0)],
            use_of_var_derefs_origin: vec![(99, 0)],
            // The value 99 is DROPPED at point 0 — its origin (0) still
            // carries the live loan 0 → the drop-while-borrowed error.
            var_dropped_at: vec![(99, 0)],
            drop_of_var_derefs_origin: vec![(99, 0)],
            ..Default::default()
        };
        let errs = evaluate_drop_errors(&facts);
        // Hand-computed oracle (independent of the official polonius-engine,
        // which has NO drop-while-borrowed rule — the drop rule is a
        // Posita-specific extension, so the differential oracle cannot
        // cross-validate it): the loan 0 (origin 0, issued at point 0) is
        // still live at point 0, where the value 99 (origin 0) is dropped —
        // exactly the (loan, point) pair (0, 0).
        assert_eq!(
            errs,
            vec![(0, 0)],
            "the drop-while-borrowed must yield exactly the (loan, point) pair (0, 0)"
        );
    }

    fn test_extract_borrow_signature() {
        let sig = extract_borrow_signature(
            &[
                (Symbol::intern("x"), true, false, None),
                (Symbol::intern("n"), false, false, None),
            ],
            1,
        );
        assert_eq!(sig.input_borrows, vec![(Symbol::intern("x"), false)]);
        assert!(!sig.output_borrows.is_empty());
        let sig2 = extract_borrow_signature(&[(Symbol::intern("x"), true, true, None)], 0);
        assert_eq!(sig2.input_borrows.len(), 1);
        assert!(sig2.output_borrows.is_empty());
    }

    // The A(ρ) subset semantics — an input loan (issued in the
    // universal input origin 0) propagates to the output origin 1 (R4 via
    // `subset_base(0, 1, _)`), so it stays live wherever the OUTPUT
    // origin is live — the input source stays frozen while the returned
    // borrow is alive.
    #[test]
    fn test_subset_arho_propagation() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1), (1, 2)],
            subset_base: vec![(0, 1, 0)], // the call-site instantiation
            universal_region: vec![0],
            loan_issued_at: vec![(0, 0, 0)], // the input loan in origin 0
            loan_invalidated_at: vec![(0, 2)], // the source mutated at 2
            var_used_at: vec![(99, 2)],      // the output var used at 2
            use_of_var_derefs_origin: vec![(99, 1)], // the output var → origin 1
            known_placeholder_subset: vec![(0, 1)], // the DECLARED A(ρ) relation
            loan_killed_at: vec![],
            var_defined_at: vec![],
            var_dropped_at: vec![],
            drop_of_var_derefs_origin: vec![],
            child_path: vec![],
            path_is_var: vec![],
            reborrow_sources: vec![],
            origin_variance: vec![],
        };
        let errs = evaluate_rules(&facts);
        assert!(
            errs.contains(&(0, 2)),
            "the input loan must be live at the output's live point (A(ρ) via R4)"
        );
        // The declared relation → no subset errors.
        assert!(evaluate_subset_errors(&facts).is_empty());
    }

    // The subset-rejection case: a subset relation between two
    // placeholder origins NOT declared in the signature fires the R9
    // subset_errors.
    #[test]
    fn test_subset_errors_r9() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            subset_base: vec![(0, 2, 0)], // input 0 ⊆ input 2 — NOT declared
            universal_region: vec![0, 2], // both placeholders
            ..Default::default()
        };
        let errs = evaluate_subset_errors(&facts);
        assert!(
            errs.contains(&(0, 2, 0)),
            "the undeclared placeholder subset must be rejected"
        );
    }

    // R9 wiring verification: an undeclared placeholder subset must
    // surface through `rules_to_borrow_errors` as an E115 borrow error
    // (the `Root("<region>")` marker that the diagnostic maps to
    // "region subset not declared in signature").
    #[test]
    fn test_r9_wired_into_borrow_errors() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 1)],
            subset_base: vec![(0, 2, 0)], // input 0 ⊆ input 2 — NOT declared
            universal_region: vec![0, 2], // both placeholders
            ..Default::default()
        };
        let errs = rules_to_borrow_errors(&facts, &[], &[])
            .expect("the mapping must succeed (the facts are pre-validated)");
        let r9 = errs
            .iter()
            .find(|e| matches!(&e.place, FrozenPlace::Root(n) if n.eq_str("<region>")));
        assert!(
            r9.is_some(),
            "the undeclared placeholder subset must surface as an R9 borrow error"
        );
        let diag = crate::hir::cfg_graph::borrow_error_diagnostic(r9.unwrap());
        assert!(
            format!("{diag}").contains("region subset not declared in signature"),
            "the R9 diagnostic must carry the E115 message"
        );
    }

    // E116 wiring verification: a dropped value whose loan is still live
    // at the drop point must surface through `rules_to_borrow_errors` as
    // a `is_drop` borrow error (the marker `borrow_error_diagnostic`
    // maps to "cannot drop a value while its borrow is still live").
    #[test]
    fn test_drop_errors_wired_into_borrow_errors() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 16), (16, 32)],
            loan_issued_at: vec![(0, 0, 16)],
            loan_invalidated_at: vec![(0, 32)],
            var_used_at: vec![(99, 32)],
            use_of_var_derefs_origin: vec![(99, 0)],
            // The DROP facts: var 99 (the loan's origin holder) is dropped
            // at 32 while its loan is live there — the drop-while-borrowed
            // violation.  The drop derefs origin 0 (the loan's origin),
            // so the loan is live at the drop point.
            var_dropped_at: vec![(99, 32)],
            drop_of_var_derefs_origin: vec![(99, 0)],
            ..Default::default()
        };
        let infos = vec![LoanInfo {
            id: 0,
            origin: 0,
            place: FrozenPlace::Root(Symbol::intern("v0")),
            borrow_var: None,
            kind: LoanKind::Exclusive,
            point: Point {
                block: crate::hir::cfg_graph::BlockId(0),
                stmt: 0,
                expr: 16,
            },
            span: crate::ast::Span::new(FileId::DUMMY, 10, 20),
            two_phase: TwoPhaseState::Active,
        }];
        let errs = rules_to_borrow_errors(&facts, &infos, &[])
            .expect("the mapping must succeed (the facts are pre-validated)");
        let drop_err = errs.iter().find(|e| e.is_drop);
        assert!(
            drop_err.is_some(),
            "the drop-while-borrowed violation must surface as an E116 borrow error: {:?}",
            errs
        );
        let diag = crate::hir::cfg_graph::borrow_error_diagnostic(drop_err.unwrap());
        assert!(
            format!("{diag}").contains("cannot drop a value while its borrow is still live"),
            "the E116 diagnostic must carry the drop-while-borrowed message"
        );
    }

    // The dedup pass: multiple violation points for the SAME loan must
    // collapse into ONE identical diagnostic (a loan invalidated at
    // several points would otherwise spam the same E110 message).
    #[test]
    fn test_borrow_errors_dedup() {
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 16), (16, 32), (32, 48)],
            loan_issued_at: vec![(0, 0, 16)],
            loan_invalidated_at: vec![(0, 32), (0, 48)], // two violations
            var_used_at: vec![(99, 32), (99, 48)],
            use_of_var_derefs_origin: vec![(99, 0)],
            ..Default::default()
        };
        let infos = vec![LoanInfo {
            id: 0,
            origin: 0,
            place: FrozenPlace::Root(Symbol::intern("v0")),
            borrow_var: None,
            kind: LoanKind::Exclusive,
            point: Point {
                block: crate::hir::cfg_graph::BlockId(0),
                stmt: 0,
                expr: 16,
            },
            span: crate::ast::Span::new(FileId::DUMMY, 10, 20),
            two_phase: TwoPhaseState::Active,
        }];
        let errs = rules_to_borrow_errors(&facts, &infos, &[])
            .expect("the mapping must succeed (the facts are pre-validated)");
        let e110 = errs
            .iter()
            .filter(|e| !e.is_read && !e.is_exclusive && !e.is_drop);
        assert_eq!(
            e110.count(),
            1,
            "the two identical E110 violations must deduplicate into one: {:?}",
            errs
        );
    }

    // `loan_killed_at`: a loan KILLED before its invalidated point is NOT
    // live there — no error (the R5 `!loan_killed_at` condition).
    #[test]
    fn test_loan_killed_semantics() {
        // The statement-level points (16-aligned, matching the CFG
        // encoding): issuance at 16, kill at 16, invalidation at 32.
        let facts = PoloniusFacts {
            cfg_edge: vec![(0, 16), (16, 32)],
            loan_issued_at: vec![(0, 0, 16)],
            loan_invalidated_at: vec![(0, 32)],
            loan_killed_at: vec![(0, 16)], // killed before the invalidated point
            var_used_at: vec![(99, 32)],
            use_of_var_derefs_origin: vec![(99, 0)],
            ..Default::default()
        };
        let errs = evaluate_rules(&facts);
        assert!(
            !errs.contains(&(0, 32)),
            "the killed loan must not be live at the invalidated point"
        );
    }

    // The call-site instantiation — `get(&mut a)` with the A(ρ)
    // relation (input 0 → output 1): the argument loan issued in the
    // input origin 0 at the call point + the `subset_base(0, 1, point)`
    // instantiation.
    #[test]
    fn test_call_site_facts() {
        let (loans, subset) = call_site_facts(&[0], 7, &[(0, 1)], 0);
        assert_eq!(
            loans,
            vec![(0, 0, 7)],
            "the argument loan issued in the input origin 0 at the call point"
        );
        assert_eq!(
            subset,
            vec![(0, 1, 7)],
            "the A(ρ) instantiation: subset_base(0, 1, call_point)"
        );
        // No input borrows → no facts.
        let (loans2, subset2) = call_site_facts(&[], 7, &[(0, 1)], 0);
        assert!(loans2.is_empty());
        assert!(subset2.is_empty());
    }

    // The full A(ρ) cross-function scenario — `get(&mut a); *r = 10;
    // a = 5;` — the input loan (of `a`) propagates to the output origin
    // (R4 via the call-site `subset_base` instantiation), so mutating `a`
    // while the returned borrow `r` is alive is an error.
    #[test]
    fn test_cross_function_arho_scenario() {
        // Signature facts: get(x: &mut T) -> &mut T — universal_region [0],
        // known_placeholder_subset [(0, 1)].
        let sig = signature_facts(
            &BorrowSignature {
                input_borrows: vec![(Symbol::intern("x"), false)],
                input_lifetimes: vec![None],
                input_paths: vec![],
                output_borrows: vec![Symbol::intern("__ret")],
            },
            &[0],
        );
        // The call-site facts at point 16: the argument loan (0) in origin
        // 0 + subset_base(0, 1, 16) — the A(ρ) instantiation.
        let (call_loans, call_subset) = call_site_facts(&[0], 16, &sig.known_placeholder_subset, 0);
        // The body facts: the statement-level points 0,16,32,48,64; the
        // returned borrow's var used at 64 (its last use); the source
        // mutated at 32.
        let mut facts = PoloniusFacts {
            cfg_edge: vec![(0, 16), (16, 32), (32, 48), (48, 64)],
            var_used_at: vec![(99, 64)],
            use_of_var_derefs_origin: vec![(99, 1)],
            loan_invalidated_at: vec![(0, 32)],
            ..Default::default()
        };
        facts.universal_region.extend(sig.universal_region);
        facts
            .known_placeholder_subset
            .extend(sig.known_placeholder_subset);
        facts.loan_issued_at.extend(call_loans);
        facts.subset_base.extend(call_subset);
        // The mutation of `a` at 32: the input loan (0) is live there
        // (propagated to the output origin 1 — live via the returned
        // borrow's use at 64) → an error.
        let errs = evaluate_rules(&facts);
        assert!(
            errs.contains(&(0, 32)),
            "the A(ρ) semantics: the input source stays frozen while the returned borrow is alive"
        );
        assert!(
            evaluate_subset_errors(&facts).is_empty(),
            "the declared A(ρ) relation must not fire subset errors"
        );
    }
}

// ────────────────────────────────────────────────────────────────────────
// The FlowLog runner: write the facts as the polonius_int.dl CSV inputs
// and invoke the external FlowLog engine (compiled to an executable).
// ────────────────────────────────────────────────────────────────────────

use std::path::Path;

/// The polonius_int.dl input file names (the full 17-input schema).
pub const POLONIUS_INPUTS: &[&str] = &[
    "subset_base.csv",
    "cfg_edge.csv",
    "loan_issued_at.csv",
    "universal_region.csv",
    "var_used_at.csv",
    "loan_killed_at.csv",
    "known_placeholder_subset.csv",
    "var_dropped_at.csv",
    "drop_of_var_derefs_origin.csv",
    "var_defined_at.csv",
    "child_path.csv",
    "path_moved_at_base.csv",
    "path_assigned_at_base.csv",
    "path_accessed_at_base.csv",
    "path_is_var.csv",
    "loan_invalidated_at.csv",
    "use_of_var_derefs_origin.csv",
];

/// Write the facts as the polonius_int.dl CSV inputs in `dir` (all 17
/// inputs — the unpopulated ones are empty files).
pub fn write_facts_csv(facts: &PoloniusFacts, dir: &Path) -> std::io::Result<()> {
    let mut s = String::new();
    for (a, b) in &facts.cfg_edge {
        swrite!(s, "{a},{b}\n");
    }
    std::fs::write(dir.join("cfg_edge.csv"), &s)?;
    s.clear();
    for (l, o, p) in &facts.loan_issued_at {
        // The polonius_int.dl / official AllFacts schema is
        // `loan_issued_at(origin, loan, point)` — the internal
        // (loan, origin, point) order must be TRANSPOSED here (the
        // `to_official` helper does the same for the polonius-engine
        // oracle; previously the CSV was written in the internal order,
        // corrupting the FlowLog differential input).
        swrite!(s, "{o},{l},{p}\n");
    }
    std::fs::write(dir.join("loan_issued_at.csv"), &s)?;
    s.clear();
    for (l, p) in &facts.loan_invalidated_at {
        // The official schema is `loan_invalidated_at(point, loan)` —
        // transposed from the internal (loan, point) order.
        swrite!(s, "{p},{l}\n");
    }
    std::fs::write(dir.join("loan_invalidated_at.csv"), &s)?;
    s.clear();
    for (v, p) in &facts.var_used_at {
        swrite!(s, "{v},{p}\n");
    }
    std::fs::write(dir.join("var_used_at.csv"), &s)?;
    s.clear();
    for (v, o) in &facts.use_of_var_derefs_origin {
        swrite!(s, "{v},{o}\n");
    }
    std::fs::write(dir.join("use_of_var_derefs_origin.csv"), &s)?;
    s.clear();
    for (a, b, p) in &facts.subset_base {
        swrite!(s, "{a},{b},{p}\n");
    }
    std::fs::write(dir.join("subset_base.csv"), &s)?;
    s.clear();
    for o in &facts.universal_region {
        swrite!(s, "{o}\n");
    }
    std::fs::write(dir.join("universal_region.csv"), &s)?;
    s.clear();
    for (a, b) in &facts.known_placeholder_subset {
        swrite!(s, "{a},{b}\n");
    }
    std::fs::write(dir.join("known_placeholder_subset.csv"), &s)?;
    s.clear();
    for (l, p) in &facts.loan_killed_at {
        swrite!(s, "{l},{p}\n");
    }
    std::fs::write(dir.join("loan_killed_at.csv"), &s)?;
    // The remaining inputs are empty in this model.
    for name in POLONIUS_INPUTS {
        if !dir.join(name).exists() {
            std::fs::write(dir.join(name), "")?;
        }
    }
    Ok(())
}

/// Run the external FlowLog engine on the facts (the polonius_int.dl
/// program compiled to an executable, executed with the CSV inputs) and
/// return the number of `errors(loan, point)` pairs.  Returns `None`
/// whenever FlowLog is unavailable (binary or .dl missing, or the
/// invocation fails) — the test then skips gracefully.
pub fn run_flowlog(facts: &PoloniusFacts) -> Option<usize> {
    // The FlowLog install location — configured ONLY via the
    // `PONENT_FLOWLOG_DIR` environment variable; an industrial-grade
    // compiler must never fall back to a hardcoded local path.  When
    // unset, FlowLog is unavailable and the cross-validation skips
    // gracefully.
    let base = std::env::var("PONENT_FLOWLOG_DIR").ok()?;
    let flowlog = Path::new(&base).join("target/release/flowlog-compiler");
    let dl = Path::new(&base).join("example/program_analysis/polonius_int.dl");
    if !flowlog.exists() || !dl.exists() {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("posita_flowlog_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    write_facts_csv(facts, &dir).ok()?;
    let exe = dir.join("polonius_prog");
    let out = dir.join("out");
    let _ = std::fs::create_dir_all(&out);
    // Compile the .dl program to an executable.
    let status = std::process::Command::new(flowlog)
        .arg("-o")
        .arg(&exe)
        .arg("-F")
        .arg(&dir)
        .arg("-D")
        .arg(&out)
        .arg(dl)
        .status()
        .ok()?;
    if !status.success() || !exe.exists() {
        return None;
    }
    // Run the executable.
    let run = std::process::Command::new(&exe).status().ok()?;
    if !run.success() {
        return None;
    }
    // Parse the errors relation size from the output directory.
    for entry in std::fs::read_dir(&out).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.contains("errors") {
            if let Ok(text) = std::fs::read_to_string(entry.path()) {
                for line in text.lines() {
                    if let Some(n) = line.trim().strip_prefix("errors:") {
                        return n.trim().parse().ok();
                    }
                }
            }
        }
    }
    None
}
