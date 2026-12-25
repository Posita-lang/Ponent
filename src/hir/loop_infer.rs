//! The loop-invariant inference engine — extracted from
//! `type_eq.rs` to separate the abstract-domain substrate (`octagon`)
//! from the fixpoint iteration and the HIR translation.
//!
//! `LoopInstr` is the per-iteration intermediate representation; the
//! checker translates a HIR loop into it and the widened fixpoint
//! (`dbm_fixpoint`) converges to the loop-invariant CANDIDATE (a sound
//! over-approximation). The candidates are only `@hint`s for the SMT
//! solver — never a discharge by themselves.

use crate::ast::FileId;
use crate::hir::loop_ir::{Cond, ScalarExpr};
use crate::hir::octagon::{ClosureMode, DBM_INF, Dbm, DbmThresholds, sat_neg};
use crate::symbol::Symbol;
use num_bigint::BigInt;
use num_traits::ToPrimitive;

pub(crate) fn dbm_fixpoint(
    init: &Dbm,
    step: &dyn Fn(&Dbm) -> Dbm,
    max_iter: usize,
    widen_after: usize,
    thresholds: &DbmThresholds,
) -> Option<Dbm> {
    let mut cur = init.clone();
    for iter in 0..max_iter {
        let next = step(&cur);
        if next.eq(&cur) {
            return Some(cur); // a fixpoint — no need to widen.
        }
        // Miné's widening chain m_i = m_{i-1} ▽ (n_i)ᵇ (Thm 8.2): the
        // RIGHT operand is the CLOSED transfer result, the LEFT (the
        // chain state) stays deliberately UNCLOSED (closing it risks the
        // non-terminating chain of [Miné06] Figure 10). Joining `cur`
        // with `next` before widening is REDUNDANT — the widening keeps
        // `cur_ij` iff `next_ij ≤ cur_ij`, and max(cur_ij, next_ij) ≤
        // cur_ij reduces to the same condition, so the join never
        // changes widen's keep-or-∞ decision — hence we widen against
        // the closed transfer result directly. Before the widening
        // phase, `cur` is still closed (joins of closed operands), so
        // `join`'s closed-operand precondition holds. From the widening
        // phase on, `widen_with` thresholds are consulted before ∞: a
        // bound that crosses a threshold from the loop's own constants
        // and type bounds stabilizes AT the threshold instead of ∞
        // ([Miné06] §VI.D delayed thresholds), which preserves
        // termination (thresholds are finite and each is crossed at
        // most once) while keeping precision.
        let mut next_closed = next;
        let _ = next_closed.close(); // bottom stays bottom; the join/widen below handle it
        let widened = if iter >= widen_after {
            cur.widen_with(&next_closed, thresholds)
        } else {
            cur.join(&next_closed)
        };
        if widened.eq(&cur) {
            return Some(widened);
        }
        cur = widened;
    }
    // `max_iter` exhausted without convergence: fail closed. The last
    // matrix is NOT a fixpoint — its bounds are not loop invariants, so
    // the caller must not turn them into candidates.
    // (`infer_loop_invariant_exprs` honors this by returning `Vec::new()`
    // on `None` — no hint candidates are emitted.)
    None
}

/// One loop-body instruction of the intermediate representation —
/// produced by the checker when translating a HIR loop body; consumed by
/// `infer_loop_invariant_exprs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LoopInstr {
    AddVar(usize, i128),
    AddWrap(usize, i128),
    AddSat(usize, i128),
    MulVar(usize, i128),
    MulWrap(usize, i128),
    MulSat(usize, i128),
    ConstVar(usize, i128),
    CopyVar(usize, usize),
    CopyAddVar(usize, usize, i128),
    CopyAddSatVar(usize, usize, i128),
    CopyMulVar(usize, usize, i128),
    CopyMulSatVar(usize, usize, i128),
    TestLe(usize, i128),
    TestGe(usize, i128),
    TestDiffLe(usize, usize, i128),
    /// General boolean test (e.g. a guard involving `+`/`*`) that the
    /// specialized `Test*` forms cannot express. The DBM path treats it as
    /// an opaque over-approximating guard when outside the octagon fragment.
    TestCond(Box<Cond>),
    /// General scalar assignment `dst := expr` in the current SSA state.
    /// Covers arithmetic shapes outside the specialized constant forms
    /// (e.g. variable-variable multiplication `x := x * y`).
    AssignExpr(usize, Box<ScalarExpr>),
    If(Box<Cond>, Vec<LoopInstr>, Vec<LoopInstr>),
}

/// Apply a `Cond` as a DBM guard (octagonal fragment only).
/// Returns the guarded DBM, or the original DBM if the condition
/// is outside the octagonal fragment (sound over-approximation).
/// Clone `dbm` and close the copy: the guard functions' fall-through arms
/// hand an UNMODIFIED matrix onward (into `If`'s join, whose
/// closed-operand precondition is a debug tripwire) — when `dbm` is a
/// widening-phase step input it may be deliberately unclosed. Sound
/// regardless — the pointwise-max domain contains both operands — but
/// closing the copy keeps the closure invariant honest.
fn clone_closed(dbm: &Dbm) -> Dbm {
    let mut c = dbm.clone();
    let _ = c.close();
    c
}

fn apply_cond_as_guard(dbm: &Dbm, cond: &crate::hir::loop_ir::Cond) -> Dbm {
    use crate::hir::loop_ir::{CmpOp, Cond, ScalarExpr};
    match cond {
        Cond::True => clone_closed(dbm),
        Cond::False => Dbm::bottom(),
        Cond::Cmp { op, lhs, rhs, .. } => {
            // Only handle Var-vs-Const and Var-vs-Var (the shapes
            // produced by hir_cond_to_cond).
            match (lhs.as_ref(), rhs.as_ref()) {
                (ScalarExpr::Var(i), ScalarExpr::Const(c)) => {
                    let Some(c) = c.to_i128() else {
                        return dbm.clone();
                    };
                    match op {
                        CmpOp::Le => dbm.test_le_var(*i, c),
                        CmpOp::Lt => dbm.test_le_var(*i, c.saturating_sub(1)),
                        CmpOp::Ge => dbm.test_ge_var(*i, c),
                        CmpOp::Gt => dbm.test_ge_var(*i, c.saturating_add(1)),
                        CmpOp::Eq => dbm.test_var_eq(*i, c),
                        CmpOp::Neq => clone_closed(dbm), // non-convex, skip
                    }
                }
                (ScalarExpr::Var(i), ScalarExpr::Var(j)) => {
                    match op {
                        // i ≤ j ⟺ i − j ≤ 0
                        CmpOp::Le => dbm.test_diff_le(*i, *j, 0),
                        CmpOp::Lt => dbm.test_diff_le(*i, *j, -1),
                        CmpOp::Ge => dbm.test_diff_le(*j, *i, 0),
                        CmpOp::Gt => dbm.test_diff_le(*j, *i, -1),
                        CmpOp::Eq => dbm.test_diff_eq(*i, *j, 0),
                        CmpOp::Neq => clone_closed(dbm),
                    }
                }
                _ => clone_closed(dbm), // outside fragment
            }
        }
        Cond::And(a, b) => {
            let da = apply_cond_as_guard(dbm, a);
            if da.bottom {
                return Dbm::bottom();
            }
            let db = apply_cond_as_guard(dbm, b);
            if db.bottom {
                return Dbm::bottom();
            }
            da.guard_and(&db)
        }
        Cond::Or(a, b) => {
            let da = apply_cond_as_guard(dbm, a);
            let db = apply_cond_as_guard(dbm, b);
            if da.bottom {
                return db;
            }
            if db.bottom {
                return da;
            }
            da.guard_or(&db)
        }
        Cond::Not(inner) => apply_negated_guard(dbm, inner),
    }
}

/// Apply the NEGATION of a `Cond` as a DBM guard.
fn apply_negated_guard(dbm: &Dbm, cond: &crate::hir::loop_ir::Cond) -> Dbm {
    use crate::hir::loop_ir::{CmpOp, Cond, ScalarExpr};
    match cond {
        Cond::True => Dbm::bottom(),
        Cond::False => clone_closed(dbm),
        Cond::Cmp { op, lhs, rhs, .. } => {
            match (lhs.as_ref(), rhs.as_ref()) {
                (ScalarExpr::Var(i), ScalarExpr::Const(c)) => {
                    let Some(c) = c.to_i128() else {
                        return dbm.clone();
                    };
                    match op {
                        // ¬(X ≤ c) = X ≥ c+1
                        CmpOp::Le => dbm.guard_not_le_var(*i, c),
                        CmpOp::Lt => dbm.guard_not_le_var(*i, c.saturating_sub(1)),
                        CmpOp::Ge => dbm.guard_not_ge_var(*i, c),
                        CmpOp::Gt => dbm.guard_not_ge_var(*i, c.saturating_add(1)),
                        CmpOp::Eq => clone_closed(dbm), // ¬(X=c) is non-convex
                        // ¬(X ≠ c) ⟺ X = c — exact, and now reachable
                        // since hir_cond_to_cond emits Neq conds.
                        CmpOp::Neq => dbm.test_var_eq(*i, c),
                    }
                }
                (ScalarExpr::Var(i), ScalarExpr::Var(j)) => match op {
                    CmpOp::Le => dbm.guard_not_diff_le(*i, *j, 0),
                    CmpOp::Lt => dbm.guard_not_diff_le(*i, *j, -1),
                    CmpOp::Ge => dbm.guard_not_diff_le(*j, *i, 0),
                    CmpOp::Gt => dbm.guard_not_diff_le(*j, *i, -1),
                    // ¬(i ≠ j) ⟺ i = j — exact.
                    CmpOp::Neq => dbm.test_diff_eq(*i, *j, 0),
                    _ => clone_closed(dbm),
                },
                _ => clone_closed(dbm),
            }
        }
        // De Morgan: ¬(a∧b) = ¬a∨¬b; ¬(a∨b) = ¬a∧¬b
        Cond::And(a, b) => {
            let na = apply_negated_guard(dbm, a);
            let nb = apply_negated_guard(dbm, b);
            if na.bottom {
                return nb;
            }
            if nb.bottom {
                return na;
            }
            na.guard_or(&nb)
        }
        Cond::Or(a, b) => {
            let na = apply_negated_guard(dbm, a);
            if na.bottom {
                return Dbm::bottom();
            }
            let nb = apply_negated_guard(dbm, b);
            if nb.bottom {
                return Dbm::bottom();
            }
            na.guard_and(&nb)
        }
        Cond::Not(inner) => apply_cond_as_guard(dbm, inner),
    }
}

fn apply_loop_instr(
    dbm: &Dbm,
    instr: &LoopInstr,
    type_bounds: &[(Option<i128>, Option<i128>)],
) -> Dbm {
    match instr {
        LoopInstr::AddVar(i, c) => dbm.assign_add_var(*i, *c),
        LoopInstr::AddWrap(i, c) => {
            let (lo, hi) = type_bounds.get(*i).copied().unwrap_or((None, None));
            dbm.assign_add_wrap(*i, *c, lo, hi)
        }
        LoopInstr::AddSat(i, c) => dbm.assign_add_var(*i, *c),
        LoopInstr::MulVar(i, c) | LoopInstr::MulWrap(i, c) | LoopInstr::MulSat(i, c) => {
            // `x := c·x`: exact for the two trivial constants, otherwise the
            // octagon domain cannot express a scaling relation — forget the
            // variable (existential projection) for a sound over-approximation;
            // the SMT verifier remains the authority.
            if *c == 1 {
                clone_closed(dbm)
            } else if *c == 0 {
                dbm.assign_const_var(*i, 0)
            } else {
                dbm.forget_var(*i)
            }
        }
        LoopInstr::ConstVar(i, c) => dbm.assign_const_var(*i, *c),
        LoopInstr::CopyVar(i, j) => dbm.assign_copy_var(*i, *j),
        LoopInstr::CopyAddVar(i, j, c) => dbm.assign_copy_add_var(*i, *j, *c),
        LoopInstr::CopyAddSatVar(i, j, c) => dbm.assign_copy_add_var(*i, *j, *c),
        LoopInstr::CopyMulVar(i, j, c) | LoopInstr::CopyMulSatVar(i, j, c) => {
            if *c == 1 {
                dbm.assign_copy_var(*i, *j)
            } else if *c == 0 {
                dbm.assign_const_var(*i, 0)
            } else {
                dbm.forget_var(*i)
            }
        }
        LoopInstr::TestLe(i, c) => dbm.test_le_var(*i, *c),
        LoopInstr::TestGe(i, c) => dbm.test_ge_var(*i, *c),
        LoopInstr::TestDiffLe(i, j, c) => dbm.test_diff_le(*i, *j, *c),
        LoopInstr::TestCond(c) => apply_cond_as_guard(dbm, c),
        LoopInstr::AssignExpr(i, _) => dbm.forget_var(*i),
        LoopInstr::If(cond, then_arm, else_arm) => {
            let then_dbm = apply_cond_as_guard(dbm, cond);
            let else_dbm = apply_negated_guard(dbm, cond);
            let then_result = then_arm.iter().fold(then_dbm, |d, ins| {
                if d.bottom {
                    Dbm::bottom()
                } else {
                    apply_loop_instr(&d, ins, type_bounds)
                }
            });
            let else_result = else_arm.iter().fold(else_dbm, |d, ins| {
                if d.bottom {
                    Dbm::bottom()
                } else {
                    apply_loop_instr(&d, ins, type_bounds)
                }
            });
            if then_result.bottom {
                return else_result;
            }
            if else_result.bottom {
                return then_result;
            }
            then_result.join(&else_result)
        }
    }
}

/// Fuse adjacent `LoopInstr`s that can be combined to
/// reduce the number of transfer steps in the fixpoint iteration.
///
/// Currently only merges consecutive same-variant adds on the same
/// variable:
/// AddVar(i, c1); AddVar(i, c2) → AddVar(i, c1 + c2)
/// AddWrap(i, c1); AddWrap(i, c2) → AddWrap(i, c1 + c2)
///
/// CROSS-VARIANT fusion is UNSOUND and must not be done: `AddVar` models
/// an unbounded mathematical shift, `AddWrap` a shift clamped to the type
/// range (the wrap residue). A fused `AddVar(i, c1+c2)` after an `AddWrap`
/// drops the clamp, so the modeled transition excludes the true
/// wrap-residue successors (model-post ⊉ true-post breaks the fixpoint's
/// soundness argument); the reverse fusion mis-models the intermediate
/// state. Same-variant fusion is exact: `AddVar`+`AddVar` is ordinary
/// addition; two `AddWrap` results are congruent mod the type span and
/// both lie in `[lo, hi]`, hence equal.
///
/// Other fusion opportunities (e.g. CopyVar chains) are left for future work.
fn fuse_adjacent_instrs(instrs: &[LoopInstr]) -> Vec<LoopInstr> {
    let mut fused = Vec::with_capacity(instrs.len());
    let mut iter = instrs.iter().peekable();
    while let Some(instr) = iter.next() {
        match instr {
            LoopInstr::AddVar(i, c) => {
                let mut sum = *c;
                let mut dead = false;
                while let Some(next) = iter.peek() {
                    match next {
                        // Fold ONLY same-variant adds: AddVar (mathematical
                        // shift) and AddWrap (clamp to the type range) do not
                        // compose into either single fused shift — the wrap
                        // residue differs by the type span, so cross-variant
                        // fusion stops the transfer from over-approximating
                        // the composed semantics.
                        LoopInstr::AddVar(j, d) if *i == *j => match sum.checked_add(*d) {
                            Some(s) => {
                                sum = s;
                                iter.next();
                            }
                            None => {
                                iter.next();
                                fused.push(LoopInstr::AddVar(*i, sum));
                                sum = *d;
                            }
                        },
                        // Everything that overwrites i kills the pending add.
                        LoopInstr::ConstVar(j, _)
                        | LoopInstr::CopyVar(j, _)
                        | LoopInstr::AddSat(j, _)
                        | LoopInstr::CopyAddVar(j, _, _)
                        | LoopInstr::CopyAddSatVar(j, _, _)
                        | LoopInstr::MulVar(j, _)
                        | LoopInstr::MulWrap(j, _)
                        | LoopInstr::MulSat(j, _)
                        | LoopInstr::CopyMulVar(j, _, _)
                        | LoopInstr::CopyMulSatVar(j, _, _)
                        | LoopInstr::AssignExpr(j, _)
                            if *i == *j =>
                        {
                            dead = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if !dead {
                    fused.push(LoopInstr::AddVar(*i, sum));
                }
            }
            LoopInstr::AddWrap(i, c) => {
                let mut sum = *c;
                let mut dead = false;
                while let Some(next) = iter.peek() {
                    match next {
                        LoopInstr::AddWrap(j, d) if *i == *j => match sum.checked_add(*d) {
                            Some(s) => {
                                sum = s;
                                iter.next();
                            }
                            None => {
                                iter.next();
                                fused.push(LoopInstr::AddWrap(*i, sum));
                                sum = *d;
                            }
                        },
                        LoopInstr::ConstVar(j, _)
                        | LoopInstr::CopyVar(j, _)
                        | LoopInstr::AddSat(j, _)
                        | LoopInstr::CopyAddVar(j, _, _)
                        | LoopInstr::CopyAddSatVar(j, _, _)
                        | LoopInstr::MulVar(j, _)
                        | LoopInstr::MulWrap(j, _)
                        | LoopInstr::MulSat(j, _)
                        | LoopInstr::CopyMulVar(j, _, _)
                        | LoopInstr::CopyMulSatVar(j, _, _)
                        | LoopInstr::AssignExpr(j, _)
                            if *i == *j =>
                        {
                            dead = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if !dead {
                    fused.push(LoopInstr::AddWrap(*i, sum));
                }
            }
            _ => fused.push(instr.clone()),
        }
    }
    fused
}

/// Apply known type bounds (e.g. from `UInt<N>` or `Int<N>`) to the
/// initial DBM. Each bound is an optional `(min, max)` pair; if present,
/// we add `X ≥ min` and `X ≤ max` as single-variable constraints on the
/// SELF-DUAL edges (paper Figure 5 — there is no implicit zero node):
/// `X ≥ lb ⟺ −2X ≤ −2·lb` rides edge `(2i+1, 2i)` and
/// `X ≤ ub ⟺  2X ≤  2·ub` rides edge `(2i, 2i+1)`.
fn apply_type_bounds(m: &mut Dbm, bounds: &[(Option<i128>, Option<i128>)]) -> bool {
    for (i, (lb, ub)) in bounds.iter().enumerate() {
        // Saturating multiplication: an out-of-range bound (|2·c| would
        // overflow i128) saturates and is then REFUSED by
        // `sat_mul2_bound` inside `set_mirrored` (weakened to no bound)
        // — never a wrapped, wrong constraint. The `close()` verdict is
        // PROPAGATED: a contradictory bound set is bottom, and the
        // caller must fail closed instead of trusting a ⊥-shaped state.
        if let Some(l) = lb {
            m.set_mirrored(2 * i + 1, 2 * i, (-2_i128).saturating_mul(*l));
        }
        if let Some(u) = ub {
            m.set_mirrored(2 * i, 2 * i + 1, 2_i128.saturating_mul(*u));
        }
    }
    // Close to propagate transitive and octagonal implications.
    m.close()
}

/// The inference kernel of the `@hint(assertion)` injection pipeline —
/// the initial state and loop-body instructions drive the widened fixpoint,
/// and the converged matrix is turned into invariant candidate expressions.
/// The checker translates a HIR loop to `LoopInstr`s and submits the result
/// as a `@hint` (the candidates never discharge obligations by
/// themselves — the SMT solver stays the authority).
/// Guards (`TestLe`/`TestDiffLe`) are part of the body: the fixpoint absorbs
/// them, so the guard bound is NOT reported as an invariant (it only holds
/// inside the loop).
///
/// `type_bounds` is an optional slice of `(min, max)` pairs for each
/// variable, used to pre‑fill the initial DBM with compile‑time‑known
/// value ranges (e.g. from `UInt<N>` or `Int<N>`). This reduces the
/// number of fixpoint iterations.
pub(crate) fn infer_loop_invariant_exprs<'a>(
    arena: &'a crate::arena::SyncArena<'a>,
    vars: &[Symbol],
    init: &[LoopInstr],
    body: &[LoopInstr],
    max_iter: usize,
    widen_after: usize,
    type_bounds: Option<&[(Option<i128>, Option<i128>)]>,
) -> Vec<&'a crate::ast::Expr<'a>> {
    // 1. Fuse adjacent instructions in the body (semantics‑preserving).
    let fused_body = fuse_adjacent_instrs(body);

    // Empty fallback so `apply_loop_instr` always has a typed slice.
    let empty_bounds: Vec<(Option<i128>, Option<i128>)> = vec![(None, None); vars.len()];
    let tbs: &[(Option<i128>, Option<i128>)] = type_bounds.unwrap_or(&empty_bounds);

    // 2. Build the initial DBM.
    let mut m = Dbm::new(vars.len());

    // 3. Apply type bounds if provided (contradictory declared bounds →
    // fail closed: no candidates).
    if let Some(bounds) = type_bounds {
        if !apply_type_bounds(&mut m, bounds) {
            return Vec::new();
        }
    }

    // 4. Apply the initialisation instructions (they set up the pre‑state).
    for instr in init {
        m = apply_loop_instr(&m, instr, tbs);
    }

    // 5. Define the step function using the fused body.
    let step = |d: &Dbm| {
        let mut r = d.clone();
        for instr in &fused_body {
            r = apply_loop_instr(&r, instr, tbs);
        }
        r
    };

    // 6. Compute the widened fixpoint (fail closed).
    let mut consts: Vec<i128> = vec![0];
    for (lo, hi) in tbs {
        if let Some(v) = lo {
            consts.push(*v);
        }
        if let Some(v) = hi {
            consts.push(*v);
        }
    }
    for ins in init.iter().chain(body.iter()) {
        collect_thresholds(ins, &mut consts);
    }
    for i in 0..vars.len() {
        if let Some(v) = m.var_lb(i) {
            consts.push(v);
        }
        if let Some(v) = m.var_ub(i) {
            consts.push(v);
        }
    }
    let mut th = DbmThresholds::from_program(m.size, &consts);
    th.absorb(&m);

    // Auto-size the budget ([Miné06]): plain widening converges within
    // size²+1 iterations (each cell rises monotonically through a chain
    // of at most size² distinct values); threshold widening can need one
    // extra iteration PER THRESHOLD per edge, so the budget is scaled by
    // the largest per-edge threshold set. Exhaustion still returns None
    // (no hints) — the multiplication just makes that mean "genuinely
    // non-converging transfers" rather than "a magic number ran out".
    let th_max = th.per_edge.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let max_iter = max_iter.max(m.size * m.size + 8).saturating_mul(th_max);

    let Some(mut fp) = dbm_fixpoint(&m, &step, max_iter, widen_after, &th) else {
        return Vec::new();
    };

    // Integer-exact closure as the LAST step before extraction
    // ([BHZ07] Thm 2–3): Strong closure alone is one half-step weaker
    // on every relational row.
    if !fp.close_with(ClosureMode::IntegerExact) {
        return Vec::new();
    }

    // 7. Extract invariant expressions from the final DBM.
    dbm_to_invariant_exprs(arena, &fp, vars, type_bounds)
}

/// Collect thresholds from a sequence of loop instructions.
/// Includes constants from init/body and declared type bounds.
fn collect_thresholds(ins: &LoopInstr, out: &mut Vec<i128>) {
    match ins {
        LoopInstr::AddVar(_, c)
        | LoopInstr::AddWrap(_, c)
        | LoopInstr::AddSat(_, c)
        | LoopInstr::MulVar(_, c)
        | LoopInstr::MulWrap(_, c)
        | LoopInstr::MulSat(_, c)
        | LoopInstr::ConstVar(_, c)
        | LoopInstr::TestLe(_, c)
        | LoopInstr::TestGe(_, c) => {
            out.push(*c);
            out.push(c.saturating_add(1));
            out.push(c.saturating_sub(1));
        }
        LoopInstr::TestDiffLe(_, _, c) => out.push(*c),
        LoopInstr::CopyAddVar(_, _, c)
        | LoopInstr::CopyAddSatVar(_, _, c)
        | LoopInstr::CopyMulVar(_, _, c)
        | LoopInstr::CopyMulSatVar(_, _, c) => out.push(*c),
        LoopInstr::CopyVar(..) => {}
        LoopInstr::TestCond(_) => {}
        LoopInstr::AssignExpr(_, _) => {}
        LoopInstr::If(_, t, e) => {
            for i in t.iter().chain(e.iter()) {
                collect_thresholds(i, out);
            }
        }
    }
}

/// Infer a `decreases` candidate — a non-negative integer expression
/// that strictly decreases on each iteration. Two shapes are recognized
/// (the guard is the FIRST instruction, as produced by
/// `hir_loop_to_loop_instrs`):
///
/// - Increasing counter: `i := i + c` (c > 0), guard `i ≤ ub` (constant or
///   variable) → `ub - i`: each iteration adds `c`, so `ub - i` decreases
///   by `c` and stays non-negative while `i ≤ ub` holds.
/// - Decreasing counter: `i := i - c` (c > 0, i.e. `AddVar(i, -c)`), guard
///   `i ≥ lb` (constant lower bound) → `i - lb + 1`: the guard guarantees
///   ≥ 1, decreasing by `c` each iteration.
///
/// `None` when no decreasing measure is recognized (fail-closed — the
/// caller then keeps the explicit `decreases` requirement).
/// Whether any instruction in `instrs` (recursively through `If` arms)
/// writes variable `v` — used to require the `decreases` reference
/// bound to be loop-invariant (a body like `while i < j { i += 1;
/// j += 1 }` must not yield the non-decreasing measure `j - i`).
fn writes_var(instrs: &[LoopInstr], v: usize) -> bool {
    instrs.iter().any(|ins| match ins {
        LoopInstr::AddVar(i, _)
        | LoopInstr::AddWrap(i, _)
        | LoopInstr::AddSat(i, _)
        | LoopInstr::MulVar(i, _)
        | LoopInstr::MulWrap(i, _)
        | LoopInstr::MulSat(i, _)
        | LoopInstr::ConstVar(i, _)
        | LoopInstr::CopyVar(i, _)
        | LoopInstr::CopyAddVar(i, _, _)
        | LoopInstr::CopyAddSatVar(i, _, _)
        | LoopInstr::CopyMulVar(i, _, _)
        | LoopInstr::CopyMulSatVar(i, _, _)
        | LoopInstr::AssignExpr(i, _) => *i == v,
        LoopInstr::TestLe(..)
        | LoopInstr::TestGe(..)
        | LoopInstr::TestDiffLe(..)
        | LoopInstr::TestCond(..) => false,
        LoopInstr::If(_, t, e) => writes_var(t, v) || writes_var(e, v),
    })
}

pub(crate) fn infer_loop_decreases_expr<'a>(
    arena: &'a crate::arena::SyncArena<'a>,
    vars: &[Symbol],
    instrs: &[LoopInstr],
) -> Option<&'a crate::ast::Expr<'a>> {
    // 1. Increasing counter: `i := i + c` (c > 0), guard `i ≤ ub` → `ub - i`.
    if let Some((i, _c)) = instrs.iter().find_map(|ins| match ins {
        LoopInstr::AddVar(i, c) if *c > 0 => Some((*i, *c)),
        _ => None,
    }) {
        let ub_expr: &'a crate::ast::Expr<'a> = match instrs.first()? {
            LoopInstr::TestLe(j, ub) if *j == i => arena.alloc(crate::ast::Expr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(*ub)),
                crate::ast::Span::new(FileId::DUMMY, 0, 0),
            )),
            // `i <= j` (`TestDiffLe(i, j, 0)`) and `i < j` (`TestDiffLe(i, j,
            // -1)`, translated as `i - j <= -1`) both give the decreasing
            // measure `j - i`: the measure is ≥ 1 (resp. ≥ 0) while the
            // guard holds and strictly decreases by `c` each iteration —
            // but only while `j` is LOOP-INVARIANT, so a body that writes
            // `j` disqualifies the shape (the checker re-verifies the
            // candidate anyway; this keeps the inference honest).
            LoopInstr::TestDiffLe(j, k, _) if *j == i && !writes_var(instrs, *k) => arena.alloc(
                crate::ast::Expr::Ident(vars[*k], crate::ast::Span::new(FileId::DUMMY, 0, 0)),
            ),
            _ => return None,
        };
        let i_expr = arena.alloc(crate::ast::Expr::Ident(
            vars[i],
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ));
        return Some(arena.alloc(crate::ast::Expr::BinaryOp {
            left: ub_expr,
            op: crate::ast::BinOp::Sub,
            right: i_expr,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        }));
    }

    // 2. Decreasing counter: `i := i - c` (c > 0), guard `i ≥ lb` → `i - lb + 1`.
    if let Some((i, _c)) = instrs.iter().find_map(|ins| match ins {
        LoopInstr::AddVar(i, c) if *c < 0 => Some((*i, *c)),
        _ => None,
    }) {
        let lb_expr: &'a crate::ast::Expr<'a> = match instrs.first()? {
            LoopInstr::TestGe(j, lb) if *j == i => arena.alloc(crate::ast::Expr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(*lb)),
                crate::ast::Span::new(FileId::DUMMY, 0, 0),
            )),
            _ => return None,
        };
        let i_expr = arena.alloc(crate::ast::Expr::Ident(
            vars[i],
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ));
        let diff = arena.alloc(crate::ast::Expr::BinaryOp {
            left: i_expr,
            op: crate::ast::BinOp::Sub,
            right: lb_expr,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        });
        let one = arena.alloc(crate::ast::Expr::Literal(
            crate::ast::Literal::Int(crate::ast::IntLit::Small(1)),
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ));
        return Some(arena.alloc(crate::ast::Expr::BinaryOp {
            left: diff,
            op: crate::ast::BinOp::Add,
            right: one,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        }));
    }
    None
}

/// Translate a HIR loop (guard `cond` + `body`) into the
/// `LoopInstr` intermediate representation, collecting the integer
/// variables it mentions. Returns `(vars, instrs)` — the variable table
/// and the per-iteration instructions with the GUARD FIRST (each iteration
/// tests the guard, then executes the body assignments). Recognized body
/// shapes: `i := i + c` (→ `AddVar`), `i := c` (→ `ConstVar`),
/// `i := j` (→ `CopyVar`); recognized guards: `i < c` / `i <= c` /
/// `i < j` / `i <= j`. `None` for any other construct (calls, arrays,
/// unknown operators) — the caller skips inference for that loop
/// (fail-closed). The pre-loop initial values are NOT part of this —
/// the caller provides them as `init` to `infer_loop_invariant_exprs`.
pub(crate) fn hir_loop_to_loop_instrs<'input>(
    cond: &crate::hir::hir::HirExpr<'input>,
    body: &[crate::hir::hir::HirStmt<'input>],
    policy_of: &dyn Fn(Symbol) -> Option<crate::ast::OverflowPolicy>,
) -> Option<(Vec<Symbol>, Vec<LoopInstr>)> {
    use crate::hir::hir::{HirExpr, HirStmt};

    // 1. Collect the variables mentioned anywhere in the loop.
    fn collect_expr<'a>(e: &HirExpr<'a>, out: &mut Vec<Symbol>) {
        match e {
            HirExpr::Ident(s, _, _) => out.push(*s),
            HirExpr::Literal(..) => {}
            HirExpr::BinaryOp { left, right, .. } => {
                collect_expr(left, out);
                collect_expr(right, out);
            }
            HirExpr::UnaryOp { expr, .. } => collect_expr(expr, out),
            _ => {}
        }
    }
    fn collect_stmt<'a>(s: &HirStmt<'a>, out: &mut Vec<Symbol>) {
        match s {
            HirStmt::VariableDef { value: Some(v), .. } => collect_expr(v, out),
            // Plain assignments (`i = i + 1`) name the loop-carried
            // variable only in the target/value — collect them too, or
            // `idx()` fails for a variable that appears only in an
            // assignment body and the WHOLE loop is declared
            // untranslatable (every declared `decreases`/`invariant` on
            // such a loop then fails closed, even when the measure is
            // genuine — the BV pipeline stayed inert for the plain
            // syntax).
            HirStmt::Assign { target, value, .. } => {
                collect_expr(target, out);
                collect_expr(value, out);
            }
            // `if` branches mention loop variables too — collect them so
            // `idx()` works for a variable appearing only inside a branch.
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                collect_expr(cond, out);
                for s in then_branch {
                    collect_stmt(s, out);
                }
                if let Some(b) = else_branch {
                    for s in b {
                        collect_stmt(s, out);
                    }
                }
            }
            _ => {}
        }
    }

    let mut vars: Vec<Symbol> = Vec::new();
    collect_expr(cond, &mut vars);
    for s in body {
        collect_stmt(s, &mut vars);
    }
    vars.sort_unstable();
    vars.dedup();

    let idx = |s: Symbol| -> Option<usize> { vars.iter().position(|v| *v == s) };

    let mut instrs = hir_loop_guard_to_instrs(cond, &idx)?;

    // 3. The body assignments.
    for s in body {
        match s {
            HirStmt::VariableDef {
                name: Some(n),
                value: Some(v),
                ..
            } => {
                instrs.push(lower_simple_assignment(*n, None, v.as_ref(), &idx, policy_of)?);
            }
            HirStmt::Assign {
                target, op, value, ..
            } => {
                let HirExpr::Ident(n, _, _) = target.as_ref() else {
                    return None;
                };
                instrs.push(lower_simple_assignment(*n, *op, value.as_ref(), &idx, policy_of)?);
            }
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let c = hir_cond_to_cond(cond.as_ref(), &idx)?;
                let then = translate_assign_block(then_branch, &idx, policy_of)?;
                let else_ = match else_branch {
                    Some(b) => translate_assign_block(b, &idx, policy_of)?,
                    None => Vec::new(),
                };
                instrs.push(LoopInstr::If(Box::new(c), then, else_));
            }
            _ => return None,
        }
    }

    Some((vars, instrs))
}

/// Flip a comparison operator for `Literal op Ident` → `Ident op' Literal`
/// normalization. Non-ordering operators return `None` (the caller bails).
fn flip_cmp_op(op: crate::ast::BinOp) -> Option<crate::ast::BinOp> {
    use crate::ast::BinOp;
    Some(match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        BinOp::Eq => BinOp::Eq,
        BinOp::Neq => BinOp::Neq,
        _ => return None,
    })
}

/// Translate the loop-header guard. The specialized `TestLe`/`TestGe`/
/// `TestDiffLe` forms are tried first (they stay in the DBM fragment); when
/// the guard is a general boolean expression (e.g. involving `*`/`+` arithmetic
/// or boolean connectives), fall back to `TestCond` carrying the structured
/// `Cond`. Untranslatable guards still fail closed.
fn hir_loop_guard_to_instrs<'input, F>(
    cond: &crate::hir::hir::HirExpr<'input>,
    idx: &F,
) -> Option<Vec<LoopInstr>>
where
    F: Fn(Symbol) -> Option<usize>,
{
    use crate::hir::hir::HirExpr;

    let specialized = (|| -> Option<Vec<LoopInstr>> {
        let mut instrs = Vec::new();
        let HirExpr::BinaryOp {
            op, left, right, ..
        } = cond
        else {
            return None;
        };
        // Normalize `Literal op Ident` to `Ident op' Literal` so `10 > i`
        // follows the same path as `i < 10` (mirrors `hir_cond_to_cond`).
        let (op, left, right) = if matches!(
            left.as_ref(),
            HirExpr::Literal(crate::ast::Literal::Int(_), _, _)
        ) && matches!(right.as_ref(), HirExpr::Ident(_, _, _))
        {
            (flip_cmp_op(*op)?, right.as_ref(), left.as_ref())
        } else {
            (*op, left.as_ref(), right.as_ref())
        };
        let (i, j, c) = match (left, right) {
            (
                HirExpr::Ident(i, _, _),
                HirExpr::Literal(crate::ast::Literal::Int(c), _, _),
            ) => (i, None, Some(c.clone())),
            (HirExpr::Ident(i, _, _), HirExpr::Ident(j, _, _)) => (i, Some(j), None),
            // Wrap expressions in conditions (`i +% 0 < j`): only the
            // IDENTITY wrap (`+% 0`) is faithful to the diff-guard
            // abstraction — a non-zero wrap makes the condition a
            // modular relation that `i − j ≤ c` cannot express
            // without wrap drift (the guard would model a different
            // loop). Fail closed (untranslatable) on non-identity
            // wraps rather than verify the wrong loop.
            (
                HirExpr::BinaryOp {
                    op: crate::ast::BinOp::AddWrap,
                    left,
                    right,
                    ..
                },
                HirExpr::Ident(j, _, _),
            ) => {
                let (
                    HirExpr::Ident(i, _, _),
                    HirExpr::Literal(crate::ast::Literal::Int(c), _, _),
                ) = (left.as_ref(), right.as_ref())
                else {
                    return None;
                };
                if *c != 0 {
                    return None;
                }
                (i, Some(j), None)
            }
            // Mirror: `j > i +% 0` / `j >= i +% 0` — the wrap is on the
            // RIGHT operand. SOURCE order (lhs = outer, rhs =
            // inner): the op arms below handle the direction
            // (`<`/`<=` keep the pair, `>`/`>=` swap), so every
            // operator is correct for both wrap shapes.
            (
                HirExpr::Ident(outer, _, _),
                HirExpr::BinaryOp {
                    op: crate::ast::BinOp::AddWrap,
                    left,
                    right,
                    ..
                },
            ) => {
                let (
                    HirExpr::Ident(inner, _, _),
                    HirExpr::Literal(crate::ast::Literal::Int(c), _, _),
                ) = (left.as_ref(), right.as_ref())
                else {
                    return None;
                };
                if *c != 0 {
                    return None;
                }
                (outer, Some(inner), None)
            }
            _ => return None,
        };

        match (op, j, c) {
            (crate::ast::BinOp::Lt, None, Some(c)) => {
                // `i < c` ⟺ `i ≤ c-1`; `c = i128::MIN` cannot decrement —
                // the guard `i < MIN` is always false, so the loop is
                // untranslatable (fail-closed, no panic/wrap).
                instrs.push(LoopInstr::TestLe(idx(*i)?, c.checked_sub(1)?));
            }
            (crate::ast::BinOp::Le, None, Some(c)) => {
                instrs.push(LoopInstr::TestLe(idx(*i)?, c.to_i128()?));
            }
            // Constant lower bound: `i > c` ⟺ `i ≥ c+1`; `c =
            // i128::MAX` cannot increment — `i > MAX` is always false
            // (i is i128), the loop never runs, untranslatable
            // (fail-closed, symmetric with `i < MIN`).
            (crate::ast::BinOp::Gt, None, Some(c)) => {
                instrs.push(LoopInstr::TestGe(idx(*i)?, c.checked_add(1)?));
            }
            (crate::ast::BinOp::Ge, None, Some(c)) => {
                instrs.push(LoopInstr::TestGe(idx(*i)?, c.to_i128()?));
            }
            // `i == c` is the conjunction `i ≤ c ∧ i ≥ c`; keeping both
            // inequalities preserves the DBM representation.
            (crate::ast::BinOp::Eq, None, Some(c)) => {
                let i_idx = idx(*i)?;
                let v = c.to_i128()?;
                instrs.push(LoopInstr::TestLe(i_idx, v));
                instrs.push(LoopInstr::TestGe(i_idx, v));
            }
            (crate::ast::BinOp::Lt, Some(j), None) => {
                instrs.push(LoopInstr::TestDiffLe(idx(*i)?, idx(*j)?, -1));
            }
            (crate::ast::BinOp::Le, Some(j), None) => {
                instrs.push(LoopInstr::TestDiffLe(idx(*i)?, idx(*j)?, 0));
            }
            // `i > j` ⟺ `j − i ≤ −1` — the pair (i, j) is SOURCE order,
            // so `>`/`>=` must swap the operands (unlike `<`/`<=`).
            // This covers the plain `j > i` shape AND the wrap mirrors
            // `j > i +% 0` / `i > j +% 0`, all with source order (i, j).
            (crate::ast::BinOp::Gt, Some(j), None) => {
                instrs.push(LoopInstr::TestDiffLe(idx(*j)?, idx(*i)?, -1));
            }
            (crate::ast::BinOp::Ge, Some(j), None) => {
                instrs.push(LoopInstr::TestDiffLe(idx(*j)?, idx(*i)?, 0));
            }
            // `i == j` is `i − j ≤ 0 ∧ j − i ≤ 0`.
            (crate::ast::BinOp::Eq, Some(j), None) => {
                let i_idx = idx(*i)?;
                let j_idx = idx(*j)?;
                instrs.push(LoopInstr::TestDiffLe(i_idx, j_idx, 0));
                instrs.push(LoopInstr::TestDiffLe(j_idx, i_idx, 0));
            }
            _ => return None,
        }
        Some(instrs)
    })();

    if let Some(instrs) = specialized {
        return Some(instrs);
    }
    let c = hir_cond_to_cond(cond, idx)?;
    Some(vec![LoopInstr::TestCond(Box::new(c))])
}

/// Translate a HIR arithmetic expression into a `ScalarExpr`.
///
/// `plain_sem` is the semantic attached to unsuffixed `+`/`-`/`*`: guards use
/// `ArithSem::Wrap` (comparisons operate on mathematical integers), while
/// general assignment lowering uses `ArithSem::Trap` so the lowering can emit
/// the stay-in-range definedness conditions. Explicit wrap/trap suffixes use
/// their own semantics; saturating arithmetic is rejected here (the
/// specialized constant lowering handles it, and the general SMT encoder
/// fails closed on raw `Saturate`).
fn hir_expr_to_scalar_with<'input, F>(
    e: &crate::hir::hir::HirExpr<'input>,
    idx: &F,
    plain_sem: crate::hir::loop_ir::ArithSem,
) -> Option<crate::hir::loop_ir::ScalarExpr>
where
    F: Fn(Symbol) -> Option<usize>,
{
    use crate::hir::hir::HirExpr;
    use crate::hir::loop_ir::{ArithSem, ScalarExpr as E};

    match e {
        HirExpr::Ident(s, _, _) => Some(E::Var(idx(*s)?)),
        HirExpr::Literal(crate::ast::Literal::Int(c), _, _) => {
            Some(E::Const(num_bigint::BigInt::from(c.to_i128()?)))
        }
        HirExpr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            expr,
            ..
        } => {
            let inner = hir_expr_to_scalar_with(expr, idx, plain_sem)?;
            Some(E::Sub(
                Box::new(E::Const(BigInt::from(0))),
                Box::new(inner),
                plain_sem,
            ))
        }
        HirExpr::TypeAnnotated { expr, .. } => {
            hir_expr_to_scalar_with(expr, idx, plain_sem)
        }
        HirExpr::BinaryOp {
            op, left, right, ..
        } => {
            let l = hir_expr_to_scalar_with(left, idx, plain_sem)?;
            let r = hir_expr_to_scalar_with(right, idx, plain_sem)?;
            let mk = |sem: ArithSem| match op {
                crate::ast::BinOp::Add
                | crate::ast::BinOp::AddWrap
                | crate::ast::BinOp::AddTrap
                | crate::ast::BinOp::AddSaturate => Some(E::Add(Box::new(l.clone()), Box::new(r.clone()), sem)),
                crate::ast::BinOp::Sub
                | crate::ast::BinOp::SubWrap
                | crate::ast::BinOp::SubTrap
                | crate::ast::BinOp::SubSaturate => Some(E::Sub(Box::new(l.clone()), Box::new(r.clone()), sem)),
                crate::ast::BinOp::Mul
                | crate::ast::BinOp::MulWrap
                | crate::ast::BinOp::MulTrap
                | crate::ast::BinOp::MulSaturate => Some(E::Mul(Box::new(l.clone()), Box::new(r.clone()), sem)),
                _ => None,
            };
            match op {
                crate::ast::BinOp::Add
                | crate::ast::BinOp::Sub
                | crate::ast::BinOp::Mul => mk(plain_sem),
                crate::ast::BinOp::AddWrap
                | crate::ast::BinOp::SubWrap
                | crate::ast::BinOp::MulWrap => mk(ArithSem::Wrap),
                crate::ast::BinOp::AddTrap
                | crate::ast::BinOp::SubTrap
                | crate::ast::BinOp::MulTrap => mk(ArithSem::Trap),
                crate::ast::BinOp::AddSaturate
                | crate::ast::BinOp::SubSaturate
                | crate::ast::BinOp::MulSaturate => None,
                _ => None,
            }
        }
        _ => None,
    }
}

/// Guard/condition scalar conversion uses mathematical `Wrap` semantics.
fn hir_expr_to_scalar<'input, F>(
    e: &crate::hir::hir::HirExpr<'input>,
    idx: &F,
) -> Option<crate::hir::loop_ir::ScalarExpr>
where
    F: Fn(Symbol) -> Option<usize>,
{
    hir_expr_to_scalar_with(e, idx, crate::hir::loop_ir::ArithSem::Wrap)
}

/// Assignment fallback conversion uses `Trap` for unsuffixed arithmetic so
/// the lowering emits the matching definedness conditions.
fn hir_expr_to_assign_scalar<'input, F>(
    e: &crate::hir::hir::HirExpr<'input>,
    idx: &F,
) -> Option<crate::hir::loop_ir::ScalarExpr>
where
    F: Fn(Symbol) -> Option<usize>,
{
    hir_expr_to_scalar_with(e, idx, crate::hir::loop_ir::ArithSem::Trap)
}

fn scalar_contains_mul(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Var(_) | ScalarExpr::Const(_) => false,
        ScalarExpr::Add(l, r, _) | ScalarExpr::Sub(l, r, _) => {
            scalar_contains_mul(l) || scalar_contains_mul(r)
        }
        ScalarExpr::Mul(..) => true,
        ScalarExpr::Ite(_, t, f) => scalar_contains_mul(t) || scalar_contains_mul(f),
    }
}

/// Translate a HIR boolean expression into a `Cond`. Signedness is filled by
/// the lowering (`fix_signed`), which has the per-variable types.
fn hir_cond_to_cond<'input, F>(e: &crate::hir::hir::HirExpr<'input>, idx: &F) -> Option<Cond>
where
    F: Fn(Symbol) -> Option<usize>,
{
    use crate::hir::hir::HirExpr;
    use crate::hir::loop_ir::{CmpOp as O, Cond as C};

    match e {
        HirExpr::Literal(crate::ast::Literal::Bool(true), _, _) => Some(C::True),
        HirExpr::Literal(crate::ast::Literal::Bool(false), _, _) => Some(C::False),
        HirExpr::UnaryOp {
            op: crate::ast::UnaryOp::Not,
            expr,
            ..
        } => Some(C::Not(Box::new(hir_cond_to_cond(expr, idx)?))),
        HirExpr::TypeAnnotated { expr, .. } => hir_cond_to_cond(expr, idx),
        HirExpr::BinaryOp {
            op, left, right, ..
        } => match op {
            crate::ast::BinOp::And => Some(C::And(
                Box::new(hir_cond_to_cond(left, idx)?),
                Box::new(hir_cond_to_cond(right, idx)?),
            )),
            crate::ast::BinOp::Or => Some(C::Or(
                Box::new(hir_cond_to_cond(left, idx)?),
                Box::new(hir_cond_to_cond(right, idx)?),
            )),
            crate::ast::BinOp::Lt
            | crate::ast::BinOp::Le
            | crate::ast::BinOp::Gt
            | crate::ast::BinOp::Ge
            | crate::ast::BinOp::Eq
            | crate::ast::BinOp::Neq => {
                // Preserve the established canonical form: `Literal op Ident`
                // is flipped to `Ident op' Literal` (`10 > i` ⟺ `i < 10`).
                let (op, left, right) = match (left.as_ref(), right.as_ref()) {
                    (HirExpr::Literal(..), HirExpr::Ident(..)) => match flip_cmp_op(*op) {
                        Some(flipped) => (flipped, right.as_ref(), left.as_ref()),
                        None => return None,
                    },
                    _ => (*op, left.as_ref(), right.as_ref()),
                };
                let op_c = match op {
                    crate::ast::BinOp::Lt => O::Lt,
                    crate::ast::BinOp::Le => O::Le,
                    crate::ast::BinOp::Gt => O::Gt,
                    crate::ast::BinOp::Ge => O::Ge,
                    crate::ast::BinOp::Eq => O::Eq,
                    crate::ast::BinOp::Neq => O::Neq,
                    _ => unreachable!(),
                };
                Some(C::Cmp {
                    op: op_c,
                    lhs: Box::new(hir_expr_to_scalar(left, idx)?),
                    rhs: Box::new(hir_expr_to_scalar(right, idx)?),
                    signed: false, // filled by the lowering (`fix_signed`).
                })
            }
            _ => None,
        },
        _ => None,
    }
}

/// Lower one scalar assignment (`n := rhs` or `n op= rhs`) to a
/// `LoopInstr`. Shared by the loop body and nested `if` blocks so the two
/// paths cannot drift on saturating arithmetic, wrap suffixes, or
/// `CopyAddVar` (`i := j + c`) shapes. Unsupported forms fail closed.
fn lower_simple_assignment<'input, F>(
    n: Symbol,
    op: Option<crate::ast::BinOp>,
    value: &crate::hir::hir::HirExpr<'input>,
    idx: &F,
    policy_of: &dyn Fn(Symbol) -> Option<crate::ast::OverflowPolicy>,
) -> Option<LoopInstr>
where
    F: Fn(Symbol) -> Option<usize>,
{
    use crate::ast::BinOp;
    use crate::hir::hir::HirExpr;

    let n_idx = idx(n)?;
    let saturating_policy = policy_of(n) == Some(crate::ast::OverflowPolicy::Saturate);

    if let Some(op) = op {
        let HirExpr::Literal(crate::ast::Literal::Int(c), _, _) = value else {
            return None;
        };
        let c = c.to_i128()?;
        let mul_saturating = match op {
            BinOp::MulSaturate => Some(true),
            BinOp::Mul if saturating_policy => Some(true),
            BinOp::Mul | BinOp::MulWrap | BinOp::MulTrap => Some(false),
            _ => None,
        };
        if let Some(saturating) = mul_saturating {
            return Some(if saturating {
                LoopInstr::MulSat(n_idx, c)
            } else {
                LoopInstr::MulVar(n_idx, c)
            });
        }
        let (saturating, delta) = match op {
            BinOp::AddSaturate => (true, c),
            BinOp::SubSaturate => (true, c.checked_neg()?),
            BinOp::Sub | BinOp::SubWrap => (false, c.checked_neg()?),
            BinOp::Add if saturating_policy => (true, c),
            BinOp::Add | BinOp::AddWrap => (false, c),
            _ => return None,
        };
        return Some(if saturating {
            LoopInstr::AddSat(n_idx, delta)
        } else {
            LoopInstr::AddVar(n_idx, delta)
        });
    }

    let simple = (|| -> Option<LoopInstr> {
        match value {
            HirExpr::Literal(crate::ast::Literal::Int(c), _, _) => {
                Some(LoopInstr::ConstVar(n_idx, c.to_i128()?))
            }
            HirExpr::Ident(j, _, _) => Some(LoopInstr::CopyVar(n_idx, idx(*j)?)),
        HirExpr::BinaryOp {
            op, left, right, ..
        } => {
            // Multiplication forms are commutative and accept a constant on
            // either side (`x * 2`, `2 * x`, `x *% 2`, `x *? 2`, ...).
            if matches!(
                op,
                BinOp::Mul | BinOp::MulWrap | BinOp::MulSaturate | BinOp::MulTrap
            ) {
                let (lhs_ident, c) = match (left.as_ref(), right.as_ref()) {
                    (
                        HirExpr::Ident(x, _, _),
                        HirExpr::Literal(crate::ast::Literal::Int(c), _, _),
                    ) => (x, c.to_i128()?),
                    (
                        HirExpr::Literal(crate::ast::Literal::Int(c), _, _),
                        HirExpr::Ident(x, _, _),
                    ) => (x, c.to_i128()?),
                    _ => return None,
                };
                let saturating = *op == BinOp::MulSaturate
                    || (*op == BinOp::Mul && saturating_policy);
                if *lhs_ident == n {
                    Some(if saturating {
                        LoopInstr::MulSat(n_idx, c)
                    } else {
                        LoopInstr::MulVar(n_idx, c)
                    })
                } else {
                    let src = idx(*lhs_ident)?;
                    Some(if saturating {
                        LoopInstr::CopyMulSatVar(n_idx, src, c)
                    } else {
                        LoopInstr::CopyMulVar(n_idx, src, c)
                    })
                }
            } else {
                let HirExpr::Literal(crate::ast::Literal::Int(c), _, _) = right.as_ref() else {
                    return None;
                };
                let c = c.to_i128()?;
                let HirExpr::Ident(lhs, _, _) = left.as_ref() else {
                    return None;
                };
                if *lhs == n {
                    let (saturating, delta) = match op {
                        BinOp::AddSaturate => (true, c),
                        BinOp::Add if saturating_policy => (true, c),
                        BinOp::Add | BinOp::AddWrap => (false, c),
                        BinOp::SubSaturate => (true, c.checked_neg()?),
                        BinOp::Sub if saturating_policy => (true, c.checked_neg()?),
                        BinOp::Sub | BinOp::SubWrap => (false, c.checked_neg()?),
                        _ => return None,
                    };
                    Some(if saturating {
                        LoopInstr::AddSat(n_idx, delta)
                    } else {
                        LoopInstr::AddVar(n_idx, delta)
                    })
                } else {
                    // `n := j + c` / `n := j - c` — copy with constant offset.
                    // The saturating forms (`+?`/`-?`, or plain `+`/`-` on a
                    // saturating type) keep the clamp via CopyAddSatVar.
                    let (saturating, delta) = match op {
                        BinOp::AddSaturate => (true, c),
                        BinOp::SubSaturate => (true, c.checked_neg()?),
                        BinOp::AddWrap | BinOp::SubWrap => {
                            (false, if *op == BinOp::AddWrap { c } else { c.checked_neg()? })
                        }
                        BinOp::Add if saturating_policy => (true, c),
                        BinOp::Sub if saturating_policy => (true, c.checked_neg()?),
                        BinOp::Add => (false, c),
                        BinOp::Sub => (false, c.checked_neg()?),
                        _ => return None,
                    };
                    Some(if saturating {
                        LoopInstr::CopyAddSatVar(n_idx, idx(*lhs)?, delta)
                    } else {
                        LoopInstr::CopyAddVar(n_idx, idx(*lhs)?, delta)
                    })
                }
            }
        }
        _ => None,
        }
    })();
    if simple.is_some() {
        return simple;
    }
    // General fallback for expressions outside the specialized constant
    // forms — currently expressions containing `Mul` (e.g. `x := x * y`,
    // `x := (x + y) * z`). Saturating policy would require piecewise
    // expansion that this general path does not implement: fail closed.
    // Trap/wrap semantics carry `ArithSem::Trap` nodes whose definedness
    // conditions are emitted by `loop_instrs_to_loop_problem`.
    if saturating_policy {
        return None;
    }
    let parsed = hir_expr_to_assign_scalar(value, idx)?;
    scalar_contains_mul(&parsed).then(|| LoopInstr::AssignExpr(n_idx, Box::new(parsed)))
}

/// Translate a straight-line statement block (assignment forms and
/// nested `if`) into loop instructions. Guard
/// translations (`Test*`) come only from the loop-header condition.
fn translate_assign_block<'input, F>(
    stmts: &[crate::hir::hir::HirStmt<'input>],
    idx: &F,
    policy_of: &dyn Fn(Symbol) -> Option<crate::ast::OverflowPolicy>,
) -> Option<Vec<LoopInstr>>
where
    F: Fn(Symbol) -> Option<usize>,
{
    use crate::hir::hir::{HirExpr, HirStmt};
    let mut out = Vec::new();
    for s in stmts {
        match s {
            HirStmt::VariableDef {
                name: Some(n),
                value: Some(v),
                ..
            } => {
                out.push(lower_simple_assignment(*n, None, v.as_ref(), idx, policy_of)?);
            }
            HirStmt::Assign {
                target, op, value, ..
            } => {
                let HirExpr::Ident(n, _, _) = target.as_ref() else {
                    return None;
                };
                out.push(lower_simple_assignment(*n, *op, value.as_ref(), idx, policy_of)?);
            }
            // Nested `if` — recursively translated.
            HirStmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let c = hir_cond_to_cond(cond.as_ref(), idx)?;
                let then = translate_assign_block(then_branch, idx, policy_of)?;
                let else_ = match else_branch {
                    Some(b) => translate_assign_block(b, idx, policy_of)?,
                    None => Vec::new(),
                };
                out.push(LoopInstr::If(Box::new(c), then, else_));
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Read the inferred facts out of a closed DBM as Posita invariant
/// expressions. Every finite bound `node_a − node_b ≤ c` becomes a
/// comparison expression (`X ≤ c`, `X ≥ c`, `X − Y ≤ c`, `X + Y ≤ c`), so
/// the result is the loop-invariant candidate list. Only the tightest
/// bounds survive the closure, so redundant facts are already eliminated.
/// The candidate is a sound over-approximation — it is only a `@hint`
/// for the SMT solver, never a discharge by itself.
///
/// 2N node numbering (paper §IV.C): `Xᵢ⁺ = 2i`, `Xᵢ⁻ = 2i+1` — there is
/// NO implicit zero node. Single-variable bounds ride the SELF-DUAL
/// edges (paper Figure 5: `v ≤ c` ⟺ `v⁺ − v⁻ ≤ 2c`), so their emission
/// folds the extra factor of 2 back out (`X ≤ floor(c/2)` on the
/// `(2i, 2i+1)` edge; `X ≥ −floor(c/2)` on the mirror). All other edges
/// are plain differences of ±nodes and emit their `node_bound` constant
/// verbatim (`node_bound` already halves the doubled storage once).
/// The mirror of edge `(i, j)` is `(j⊕1, i⊕1)` — both store the SAME
/// bound (coherence) and encode the SAME logical constraint
/// (`node_i − node_j ≤ c` is identical to `node_{j⊕1} − node_{i⊕1} ≤ c`
/// because `node_{k⊕1} = −node_k`). Emitting both would double the
/// candidate list for the SMT solver, so only the CANONICAL
/// representative of each mirror pair is emitted:
/// - the diagonal `(i, i)` is skipped entirely (always 0 after closure);
/// - a self-dual edge `(i, i⊕1)` is its own mirror — emitted once
///   (both `(2i, 2i+1)` and `(2i+1, 2i)` emit, as the upper/lower
///   single-variable bounds are DIFFERENT constraints);
/// - otherwise emit the lexicographically smaller of `(i, j)` and its
///   mirror (the mirror involution is perfect, so exactly one of each
///   pair qualifies).
#[inline]
fn is_canonical(i: usize, j: usize) -> bool {
    if i == j {
        return false; // diagonal — always 0 after closure
    }
    let j_bar = j ^ 1;
    let i_bar = i ^ 1;
    if j == i_bar {
        return true; // self-dual edge: its own mirror
    }
    (i, j) <= (j_bar, i_bar)
}

/// Emit invariant candidate expressions from a CLOSED DBM (the loop
/// fixpoint): single-variable bounds ride the self-dual edges, all
/// other edges are plain differences of ±nodes. Only the canonical
/// representative of each mirror pair is emitted (see `is_canonical`) —
/// coherence makes the mirror a duplicate of the same logical
/// constraint, so emitting it too would double the SMT candidate list.
pub(crate) fn dbm_to_invariant_exprs<'a>(
    arena: &'a crate::arena::SyncArena<'a>,
    dbm: &Dbm,
    vars: &[Symbol],
    type_bounds: Option<&[(Option<i128>, Option<i128>)]>,
) -> Vec<&'a crate::ast::Expr<'a>> {
    // Fail-closed on a shape mismatch (a caller passing a matrix built
    // over a different variable table): emitting from mismatched nodes
    // would index `vars` out of bounds — return no candidates instead.
    if dbm.size != 2 * vars.len() {
        return Vec::new();
    }
    let ident = |s: Symbol| -> &'a crate::ast::Expr<'a> {
        arena.alloc(crate::ast::Expr::Ident(
            s,
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ))
    };
    let lit = |c: i128| -> &'a crate::ast::Expr<'a> {
        arena.alloc(crate::ast::Expr::Literal(
            crate::ast::Literal::Int(crate::ast::IntLit::Small(c)),
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ))
    };
    let bin = |op: crate::ast::BinOp,
               l: &'a crate::ast::Expr<'a>,
               r: &'a crate::ast::Expr<'a>|
     -> &'a crate::ast::Expr<'a> {
        arena.alloc(crate::ast::Expr::BinaryOp {
            left: l,
            op,
            right: r,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        })
    };
    // Decode a node into its ±X form: even `2i` ⟹ `+Xᵢ`; odd `2i+1` ⟹
    // `−Xᵢ` (the negation is spelled `0 − Xᵢ` in the AST, so downstream
    // consumers (`expr_entails_typed`'s `linear_of`) see a grammar they
    // already accept).
    let node = |n: usize| -> &'a crate::ast::Expr<'a> {
        if n % 2 == 0 {
            ident(vars[n / 2]) // Xᵢ⁺ = +Xᵢ
        } else {
            bin(crate::ast::BinOp::Sub, lit(0), ident(vars[(n - 1) / 2])) // Xᵢ⁻ = −Xᵢ
        }
    };
    let mut out = Vec::new();
    for a in 0..dbm.size {
        for b in 0..dbm.size {
            // Only the canonical representative of each mirror pair —
            // the mirror `(b⊕1, a⊕1)` stores the same bound (coherence)
            // and encodes the same logical constraint, so emitting it
            // too would duplicate the candidate.
            if !is_canonical(a, b) {
                continue;
            }
            // `node_bound` halves the doubled storage ONCE — `c` below is
            // the EDGE constant of `node_a − node_b ≤ c`.
            let Some(c) = dbm.node_bound(a, b) else {
                continue;
            };
            // Self-dual pair (a and b are each other's mirror, the same
            // variable): node_a − node_b = ±2Xᵢ, so the variable bound
            // needs ONE more halving (paper Figure 5).
            if (a ^ 1) == b {
                if a % 2 == 0 {
                    // X⁺ − X⁻ ≤ c ⟺ 2X ≤ c ⟹ X ≤ floor(c/2).
                    let ub = c >> 1;
                    // Hint hygiene (BiiRow::is_trivial on the BII side):
                    // a bound at or beyond the declared type range carries
                    // no information the solver doesn't already have —
                    // skip it instead of feeding the SMT query noise.
                    if let Some(Some(declared)) =
                        type_bounds.and_then(|tb| tb.get(a / 2)).map(|(_, u)| *u)
                    {
                        if ub >= declared {
                            continue;
                        }
                    }
                    out.push(bin(crate::ast::BinOp::Le, ident(vars[a / 2]), lit(ub)));
                } else {
                    // X⁻ − X⁺ ≤ c ⟺ −2X ≤ c ⟹ X ≥ ceil(−c/2) = −floor(c/2).
                    let lb = sat_neg(c >> 1);
                    if let Some(Some(declared)) =
                        type_bounds.and_then(|tb| tb.get(b / 2)).map(|(l, _)| *l)
                    {
                        if lb <= declared {
                            continue;
                        }
                    }
                    out.push(bin(crate::ast::BinOp::Ge, ident(vars[b / 2]), lit(lb)));
                }
            } else {
                // Two distinct nodes: `(±Xᵢ) − (±Xⱼ) ≤ c` — covers the
                // difference (`X−Y ≤ c`, edge (2i, 2j)), the sum
                // (`X+Y ≤ c`, edge (2i, 2j+1)), and their negated mirrors.
                // Trivially-wide rows (no real information) are skipped —
                // same hygiene as the interval arms above.
                if c >= DBM_INF >> 2 || c <= -(DBM_INF >> 2) {
                    continue;
                }
                out.push(bin(
                    crate::ast::BinOp::Le,
                    bin(crate::ast::BinOp::Sub, node(a), node(b)),
                    lit(c),
                ));
            }
        }
    }
    out
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::type_eq::expr_eq_ignoring_spans;

    /// Type-level overflow policy (suffix > type
    /// policy > default trap): a PLAIN `+` on a saturating type lowers
    /// to `AddSat`; `+%` (explicit wrap) OVERRIDES the policy
    /// (`AddVar`); the default (no policy) is trap (`AddVar`).
    #[test]
    fn test_hir_loop_to_loop_instrs_type_policy() {
        use crate::hir::hir::{HirExpr, HirStmt};
        use crate::hir::types::TypeContext;

        let mut ctx = TypeContext::new();
        let ty = ctx.int(8, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let i = Symbol::intern("i");

        // `i < 255`
        let cond = HirExpr::BinaryOp {
            left: Box::new(HirExpr::Ident(i, ty, span)),
            op: crate::ast::BinOp::Lt,
            right: Box::new(HirExpr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(255)),
                ty,
                span,
            )),
            ty,
            span,
        };

        // `i = i + 10` (plain add) and `i = i +% 10` (wrap suffix).
        let plain = HirStmt::Assign {
            target: Box::new(HirExpr::Ident(i, ty, span)),
            op: None,
            value: Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::Add,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(10)),
                    ty,
                    span,
                )),
                ty,
                span,
            }),
            span,
        };
        let wrap = HirStmt::Assign {
            target: Box::new(HirExpr::Ident(i, ty, span)),
            op: None,
            value: Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::AddWrap,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(10)),
                    ty,
                    span,
                )),
                ty,
                span,
            }),
            span,
        };
        let plain_stmt = [plain];
        let wrap_stmt = [wrap];

        // Saturating policy + plain `+` → AddSat.
        let (_, instrs) = hir_loop_to_loop_instrs(&cond, &plain_stmt, &|_| {
            Some(crate::ast::OverflowPolicy::Saturate)
        })
        .expect("must lower");
        assert!(instrs.iter().any(|i| matches!(i, LoopInstr::AddSat(0, 10))));

        // Wrap suffix overrides the saturating policy → AddVar.
        let (_, instrs) = hir_loop_to_loop_instrs(&cond, &wrap_stmt, &|_| {
            Some(crate::ast::OverflowPolicy::Saturate)
        })
        .expect("must lower");
        assert!(instrs.iter().any(|i| matches!(i, LoopInstr::AddVar(0, 10))));

        // Default (no policy → trap) + plain `+` → AddVar.
        let (_, instrs) =
            hir_loop_to_loop_instrs(&cond, &plain_stmt, &|_| None).expect("must lower");
        assert!(instrs.iter().any(|i| matches!(i, LoopInstr::AddVar(0, 10))));
    }

    #[test]
    fn test_hir_loop_to_loop_instrs_copy_add_and_if_saturate() {
        use crate::hir::hir::{HirExpr, HirStmt};
        use crate::hir::types::TypeContext;

        let mut ctx = TypeContext::new();
        let ty = ctx.int(8, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let i = Symbol::intern("i");
        let j = Symbol::intern("j");
        let cond = HirExpr::BinaryOp {
            left: Box::new(HirExpr::Ident(i, ty, span)),
            op: crate::ast::BinOp::Lt,
            right: Box::new(HirExpr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(10)),
                ty,
                span,
            )),
            ty,
            span,
        };
        let copy_add = HirStmt::Assign {
            target: Box::new(HirExpr::Ident(j, ty, span)),
            op: None,
            value: Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::Add,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(3)),
                    ty,
                    span,
                )),
                ty,
                span,
            }),
            span,
        };
        let copy_sat = HirStmt::Assign {
            target: Box::new(HirExpr::Ident(j, ty, span)),
            op: None,
            value: Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::AddSaturate,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(2)),
                    ty,
                    span,
                )),
                ty,
                span,
            }),
            span,
        };
        let sat_stmt = HirStmt::VariableDef {
            kind: crate::ast::VariableKind::Set,
            mutable: true,
            type_captures: Vec::new(),
            name: Some(i),
            value: Some(Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::AddSaturate,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(1)),
                    ty,
                    span,
                )),
                ty,
                span,
            })),
            ty,
            pattern: None,
            else_branch: None,
            span,
        };
        let if_stmt = HirStmt::If {
            cond: Box::new(HirExpr::BinaryOp {
                left: Box::new(HirExpr::Ident(i, ty, span)),
                op: crate::ast::BinOp::Lt,
                right: Box::new(HirExpr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(5)),
                    ty,
                    span,
                )),
                ty,
                span,
            }),
            then_branch: vec![sat_stmt],
            else_branch: None,
            span,
        };
        let body = [copy_add, copy_sat, if_stmt];
        let (vars, instrs) =
            hir_loop_to_loop_instrs(&cond, &body, &|_| None).expect("must lower");
        let i_idx = vars.iter().position(|s| *s == i).unwrap();
        let j_idx = vars.iter().position(|s| *s == j).unwrap();
        assert!(
            instrs
                .iter()
                .any(|ins| matches!(ins, LoopInstr::CopyAddVar(a, b, 3) if *a == j_idx && *b == i_idx)),
            "j := i + 3 must lower to CopyAddVar; got {instrs:?}"
        );
        assert!(
            instrs.iter().any(|ins| matches!(
                ins,
                LoopInstr::CopyAddSatVar(a, b, 2) if *a == j_idx && *b == i_idx
            )),
            "j := i +? 2 must lower to CopyAddSatVar; got {instrs:?}"
        );
        assert!(
            instrs.iter().any(|ins| matches!(
                ins,
                LoopInstr::If(_, then, _)
                    if then.iter().any(|t| matches!(t, LoopInstr::AddSat(a, 1) if *a == i_idx))
            )),
            "saturating assignment inside if must lower to AddSat; got {instrs:?}"
        );
    }

    #[test]
    fn test_hir_loop_to_loop_instrs_guard_normalization_and_eq() {
        use crate::hir::hir::{HirExpr, HirStmt};
        use crate::hir::types::TypeContext;

        let mut ctx = TypeContext::new();
        let ty = ctx.int(8, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let i = Symbol::intern("i");
        let lit = |n: i128| {
            HirExpr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(n)),
                ty,
                span,
            )
        };
        let ident = || HirExpr::Ident(i, ty, span);
        let body = [HirStmt::Assign {
            target: Box::new(ident()),
            op: None,
            value: Box::new(HirExpr::BinaryOp {
                left: Box::new(ident()),
                op: crate::ast::BinOp::Add,
                right: Box::new(lit(1)),
                ty,
                span,
            }),
            span,
        }];

        // `10 > i` normalizes to `i < 10` -> TestLe(0, 9).
        let cond = HirExpr::BinaryOp {
            left: Box::new(lit(10)),
            op: crate::ast::BinOp::Gt,
            right: Box::new(ident()),
            ty,
            span,
        };
        let (_, instrs) =
            hir_loop_to_loop_instrs(&cond, &body, &|_| None).expect("literal-left guard must lower");
        assert!(instrs.iter().any(|x| matches!(x, LoopInstr::TestLe(0, 9))));

        // `i == 3` -> TestLe(0,3) and TestGe(0,3).
        let cond = HirExpr::BinaryOp {
            left: Box::new(ident()),
            op: crate::ast::BinOp::Eq,
            right: Box::new(lit(3)),
            ty,
            span,
        };
        let (_, instrs) =
            hir_loop_to_loop_instrs(&cond, &body, &|_| None).expect("Eq guard must lower");
        assert!(instrs.iter().any(|x| matches!(x, LoopInstr::TestLe(0, 3))));
        assert!(instrs.iter().any(|x| matches!(x, LoopInstr::TestGe(0, 3))));
    }

    /// Regression: `apply_type_bounds` lower bounds must encode
    /// `X ≥ lb` on the SELF-DUAL edge (paper Figure 5:
    /// `X ≥ lb ⟺ X⁻ − X⁺ ≤ −2·lb`) WITHOUT the spurious mirrored
    /// constraint (which read `X ≤ −lb` and made `lb = 0` pin the
    /// variable to 0, or `lb > 0` unsatisfiable — the historical
    /// mixed-representation bug this test pins).
    #[test]
    fn test_apply_type_bounds_positive_lb() {
        let mut m = Dbm::new(1);
        apply_type_bounds(&mut m, &[(Some(5), Some(10))]);
        assert!(m.close(), "X ∈ [5, 10] must be satisfiable");
        assert_eq!(m.var_ub(0), Some(10), "X ≤ 10");
        assert_eq!(m.var_lb(0), Some(5), "X ≥ 5");
    }

    /// `lb = 0` (UInt-style lower bound) must NOT pin X to 0.
    #[test]
    fn test_apply_type_bounds_zero_lb() {
        let mut m = Dbm::new(1);
        apply_type_bounds(&mut m, &[(Some(0), Some(255))]);
        assert!(m.close());
        assert_eq!(m.var_ub(0), Some(255), "X ≤ 255 must survive");
        assert_eq!(m.var_lb(0), Some(0), "X ≥ 0");
    }

    /// `lb = None` (only an upper bound) is unaffected.
    #[test]
    fn test_apply_type_bounds_ub_only() {
        let mut m = Dbm::new(1);
        apply_type_bounds(&mut m, &[(None, Some(10))]);
        assert!(m.close());
        assert_eq!(m.var_ub(0), Some(10), "X ≤ 10");
        assert_eq!(m.var_lb(0), None, "no lower bound");
    }

    /// Lower-bound guard `i ≥ 5` DBM encoding (paper Figure 5): the
    /// self-dual edge `(X⁻, X⁺)` carries `−2X ≤ −10`; the upper bound
    /// `i ≤ 5` rides `(X⁺, X⁻)` with `2X ≤ 10`. The semantic projections
    /// fold the extra factor of 2 back out.
    #[test]
    fn test_ge_var_encoding() {
        let r = Dbm::new(1).test_ge_var(0, 5);
        assert_eq!(r.var_lb(0), Some(5), "X ≥ 5");
        // Mirrors the upper bound: `i ≤ 5` encodes as 2X ≤ 10.
        let l = Dbm::new(1).test_le_var(0, 5);
        assert_eq!(l.var_ub(0), Some(5), "X ≤ 5");
        // NB: on ⊥, the semantic projections return None rather than
        // panicking out of bounds — the old test's "index out of bounds:
        // len is 0" panic class is gone.
    }

    /// End-to-end: descending counter loop `i := 5; while i > 0 {
    /// i := i - 1 }` (guard lowers to `TestGe(i, 1)`, body
    /// `AddVar(i, -1)`) — the fixpoint converges and yields candidates
    /// (regression: TestGe is consumed by the DBM fixpoint correctly).
    #[test]
    fn test_ge_end_to_end_descending_loop() {
        let arena: &'static crate::arena::SyncArena<'static> = Box::leak(Box::new(
            crate::arena::SyncArena::new(Box::leak(Box::new(bumpalo::Bump::new()))),
        ));
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 5)];
        let body = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let exprs = infer_loop_invariant_exprs(arena, &vars, &init, &body, 100, 2, None);
        assert!(
            !exprs.is_empty(),
            "descending loop must produce candidates (i ∈ [1, 5])"
        );
        // Head semantics (fp = (−∞, 5], C-2 decided): must include i ≤ 5;
        // must NOT include the guard bound i ≥ 1. No substring assertions
        // — '1' would be polluted by redundant facts.
        let (mut has_le_5, mut has_ge_1) = (false, false);
        for e in &exprs {
            if let crate::ast::Expr::BinaryOp {
                op, left, right, ..
            } = e
            {
                if matches!(**left, crate::ast::Expr::Ident(s, ..) if s == Symbol::intern("i")) {
                    if let crate::ast::Expr::Literal(
                        crate::ast::Literal::Int(crate::ast::IntLit::Small(n)),
                        ..,
                    ) = &**right
                    {
                        match (op, *n) {
                            (crate::ast::BinOp::Le, 5) => has_le_5 = true,
                            (crate::ast::BinOp::Ge, 1) => has_ge_1 = true,
                            _ => {}
                        }
                    }
                }
            }
        }
        assert!(has_le_5, "head invariant must include i ≤ 5: {exprs:?}");
        assert!(
            !has_ge_1,
            "guard bound i ≥ 1 must NOT be reported: {exprs:?}"
        );
    }

    /// Decreasing counter decreases candidate: `while i > 0 { i := i - 1 }`
    /// (guard `i ≥ 1`, body `AddVar(i, -1)`) → candidate `(i - 1) + 1`.
    #[test]
    fn test_decreases_descending_counter() {
        let arena: &'static crate::arena::SyncArena<'static> = Box::leak(Box::new(
            crate::arena::SyncArena::new(Box::leak(Box::new(bumpalo::Bump::new()))),
        ));
        let vars = vec![Symbol::intern("i")];
        let instrs = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let dec = infer_loop_decreases_expr(arena, &vars, &instrs)
            .expect("descending counter must yield a decreases candidate");
        // Shape `(i - lb) + 1`.
        match dec {
            crate::ast::Expr::BinaryOp {
                op: crate::ast::BinOp::Add,
                left,
                ..
            } => match left {
                crate::ast::Expr::BinaryOp {
                    op: crate::ast::BinOp::Sub,
                    ..
                } => {}
                other => panic!("expected (i - lb) + 1, got {other:?}"),
            },
            other => panic!("expected (i - lb) + 1, got {other:?}"),
        }
    }

    /// Increasing counter decreases candidate regression: `while i < 6 {
    /// i := i + 1 }` → candidate `5 - i` (guard `i ≤ 5`).
    #[test]
    fn test_decreases_increasing_counter() {
        let arena: &'static crate::arena::SyncArena<'static> = Box::leak(Box::new(
            crate::arena::SyncArena::new(Box::leak(Box::new(bumpalo::Bump::new()))),
        ));
        let vars = vec![Symbol::intern("i")];
        let instrs = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let dec = infer_loop_decreases_expr(arena, &vars, &instrs)
            .expect("increasing counter must yield a decreases candidate");
        // Shape `ub - i`.
        match dec {
            crate::ast::Expr::BinaryOp {
                op: crate::ast::BinOp::Sub,
                left,
                ..
            } => match left {
                crate::ast::Expr::Literal(
                    crate::ast::Literal::Int(crate::ast::IntLit::Small(5)),
                    _,
                ) => {}
                other => panic!("expected 5 - i, got {other:?}"),
            },
            other => panic!("expected 5 - i, got {other:?}"),
        }
    }

    /// A6 normalization: `Literal op Ident` (e.g. `10 > i`) must translate
    /// like the flipped `i < 10` — previously this shape returned `None`
    /// and the guard was stranded.
    #[test]
    fn test_hir_cond_literal_first_normalization() {
        use crate::hir::hir::HirExpr;
        use crate::hir::loop_ir::{CmpOp, Cond, ScalarExpr};

        let ty = crate::hir::types::TypeContext::new().int(8, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let i = Symbol::intern("i");
        let idx = |s: Symbol| (s == i).then_some(0usize);
        let ident = || HirExpr::Ident(i, ty, span);
        let lit = |n: i128| {
            HirExpr::Literal(
                crate::ast::Literal::Int(crate::ast::IntLit::Small(n)),
                ty,
                span,
            )
        };
        let bin = |op, l, r| HirExpr::BinaryOp {
            left: Box::new(l),
            op,
            right: Box::new(r),
            ty,
            span,
        };

        // `10 > i` normalizes to i < 10.
        let got = hir_cond_to_cond(&bin(crate::ast::BinOp::Gt, lit(10), ident()), &idx)
            .expect("Literal-op-Ident must normalize");
        assert_eq!(
            got,
            Cond::Cmp {
                op: CmpOp::Lt,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(num_bigint::BigInt::from(10))),
                signed: false,
            }
        );

        // `5 <= i` normalizes to i >= 5.
        let got = hir_cond_to_cond(&bin(crate::ast::BinOp::Le, lit(5), ident()), &idx)
            .expect("Literal-op-Ident must normalize");
        assert!(
            matches!(got, Cond::Cmp { op: CmpOp::Ge, .. }),
            "5 <= i must normalize to i >= 5, got {got:?}"
        );

        // `i != 3` passes through unchanged.
        let got = hir_cond_to_cond(&bin(crate::ast::BinOp::Neq, ident(), lit(3)), &idx)
            .expect("Ident-op-Literal direct form");
        assert!(
            matches!(got, Cond::Cmp { op: CmpOp::Neq, .. }),
            "i != 3 must keep its shape, got {got:?}"
        );
    }

    /// Var-vs-var Eq/Neq guards: `i == j` and `i != j` previously bailed
    /// (no hints at all); now Eq applies exactly (`test_diff_eq`) and the
    /// negation of Neq (`apply_negated_guard`) also lands on i = j.
    #[test]
    fn test_var_var_eq_neq_guards() {
        use crate::hir::hir::HirExpr;
        use crate::hir::loop_ir::Cond;

        let ty = crate::hir::types::TypeContext::new().int(8, true);
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let (i, j) = (Symbol::intern("i"), Symbol::intern("j"));
        let idx = |s: Symbol| match s {
            _ if s == i => Some(0usize),
            _ if s == j => Some(1usize),
            _ => None,
        };
        let bin = |op| HirExpr::BinaryOp {
            left: Box::new(HirExpr::Ident(i, ty, span)),
            op,
            right: Box::new(HirExpr::Ident(j, ty, span)),
            ty,
            span,
        };

        let eq =
            hir_cond_to_cond(&bin(crate::ast::BinOp::Eq), &idx).expect("var-var Eq must translate");
        let neq = hir_cond_to_cond(&bin(crate::ast::BinOp::Neq), &idx)
            .expect("var-var Neq must translate");

        // Both directions of `i == j` are now enforced in the DBM:
        // i - j ≤ 0 and j - i ≤ 0.
        let guarded = apply_cond_as_guard(&Dbm::new(2), &eq);
        assert!(!guarded.bottom, "i == j is satisfiable in a fresh DBM");
        // The negation of `i != j` is exactly `i == j` (not a clone of top).
        let not_neq = apply_negated_guard(&Dbm::new(2), &neq);
        let not_neq_direct = apply_cond_as_guard(&Dbm::new(2), &eq);
        assert_eq!(
            not_neq.m, not_neq_direct.m,
            "¬(i ≠ j) must equal the i == j guard, not fall back to top"
        );
    }

    /// Budget auto-scaling: a caller-supplied budget too small to converge
    /// (here 1, far below size²+8) must no longer starve the fixpoint —
    /// `infer_loop_invariant_exprs` floors `max_iter` at size²+8, so the
    /// classic counter still yields its invariant instead of the fail-
    /// closed empty result.
    #[test]
    fn test_budget_autoscale_recovers_tiny_budget() {
        let arena: &'static crate::arena::SyncArena<'static> = Box::leak(Box::new(
            crate::arena::SyncArena::new(Box::leak(Box::new(bumpalo::Bump::new()))),
        ));
        let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let vars = vec![Symbol::intern("i"), Symbol::intern("j")];
        // i = 0; j = 0; while i < 100 { i := i + 1; j := j + 1 } — a two-
        // variable monotone chain whose bound-raising needs several
        // fixpoint rounds; a raw budget of 1 cannot converge.
        let exprs = infer_loop_invariant_exprs(
            arena,
            &vars,
            &[LoopInstr::ConstVar(0, 0), LoopInstr::ConstVar(1, 0)],
            &[
                LoopInstr::TestLe(0, 99),
                LoopInstr::AddVar(0, 1),
                LoopInstr::AddVar(1, 1),
            ],
            1, // deliberately starved budget — the size²+8 floor rescues it
            2,
            None,
        );
        let i = bump.alloc(crate::ast::Expr::Ident(
            Symbol::intern("i"),
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ));
        let zero = bump.alloc(crate::ast::Expr::Literal(
            crate::ast::Literal::Int(crate::ast::IntLit::Small(0)),
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        ));
        let ge0 = bump.alloc(crate::ast::Expr::BinaryOp {
            left: i,
            op: crate::ast::BinOp::Ge,
            right: zero,
            span: crate::ast::Span::new(FileId::DUMMY, 0, 0),
        });
        assert!(
            exprs.iter().any(|e| expr_eq_ignoring_spans(e, ge0)),
            "the starved budget must not drop the i ≥ 0 invariant (autoscaling floor)"
        );
    }
}
