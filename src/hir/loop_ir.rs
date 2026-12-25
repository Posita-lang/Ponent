//! Edge-based loop transition IR .
//!
//! IR types (this file); the `LoopInstr → BiiLoopProblem`
//! lowering and the independent template verifier live here.
//! The synthesis driver (candidates/limits/leap) lives in `bii.rs`; this
//! module owns the "loop problem representation and transition encoding".

use crate::hir::loop_infer::LoopInstr;
use crate::symbol::Symbol;
use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};

/// A scalar variable participating in BII synthesis (aligned with Posita's
/// bit-width and signedness).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiiVar {
    pub symbol: Symbol,
    /// Bit width (1..=64; 128 requires the experimental feature).
    pub bw: u8,
    /// true = Int<N>, false = UInt<N>/unknown.
    pub signed: bool,
}

/// Arithmetic semantics (per-expression; operator suffix > type policy >
/// default trap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithSem {
    /// `+%` / `-%` or type-level `with overflow = wrap`: total modular
    /// arithmetic (BV).
    Wrap,
    /// `+?` / `-?`: clamp, piecewise — lowered to Clamp template rows
    /// and piecewise iterator transfers.
    Saturate,
    /// Default and `+!`: partial, requires definedness.
    Trap,
}

/// Scalar expression (affine + constant-multiplication subset; bit ops left
/// as extension points). `Mul` is general at the IR level: transition and
/// guard lowering produces the constant-operand form, while the SMT encoder
/// also supports the general form (NIA/BV).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScalarExpr {
    Var(usize),
    Const(BigInt),
    Add(Box<ScalarExpr>, Box<ScalarExpr>, ArithSem),
    Sub(Box<ScalarExpr>, Box<ScalarExpr>, ArithSem),
    Mul(Box<ScalarExpr>, Box<ScalarExpr>, ArithSem),
    /// Conditional choice (for the if-merge route).
    Ite(Box<Cond>, Box<ScalarExpr>, Box<ScalarExpr>),
}

/// Comparison operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Neq,
}

/// Boolean condition (for guards / loop_guard / definedness; separated from
/// `ScalarExpr`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cond {
    True,
    False,
    Cmp {
        op: CmpOp,
        lhs: Box<ScalarExpr>,
        rhs: Box<ScalarExpr>,
        /// Signedness of the comparison: `bvslt`/`bvsle` vs `bvult`/`bvule`
        /// under BV; fixed by lowering from the operand types.
        signed: bool,
    },
    And(Box<Cond>, Box<Cond>),
    Or(Box<Cond>, Box<Cond>),
    Not(Box<Cond>),
}

/// Transition edge kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    /// Back to the current loop header (participates in inductiveness).
    Back,
    /// Exits the loop (not part of inductiveness; for postcondition
    /// verification).
    Exit,
}

/// One transition: path condition + trap precondition + per-variable next
/// state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionEdge {
    pub kind: EdgeKind,
    /// Path condition (if-branch / continue condition etc.); None = always
    /// true.
    pub guard: Option<Cond>,
    /// Definedness under Trap semantics: no trap arithmetic on this edge
    /// overflows. None for Wrap edges. BII synthesizes under definedness;
    /// trap absence is a separate verification obligation.
    pub definedness: Option<Cond>,
    /// Next-state expression per variable; `next_values[i] = Var(i)` means
    /// unchanged.
    pub next_values: Vec<ScalarExpr>,
}

/// The complete BII synthesis problem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiiLoopProblem {
    /// Loop variables (transitions update their next_values).
    pub vars: Vec<BiiVar>,
    /// External symbolic variables (read-only: enter the template domain,
    /// unchanged by transitions, universally quantified in queries).
    pub params: Vec<BiiVar>,
    /// Pre-loop initial values of the loop variables (constants only for
    /// now; params need no initial constraint).
    pub init: Vec<ScalarExpr>,
    /// Loop-header guard (`while cond`), separated from body path
    /// conditions.
    pub loop_guard: Cond,
    /// All edges back to the loop header (inductiveness only over these).
    pub back_edges: Vec<TransitionEdge>,
    /// Exit edges (optional for BII synthesis; needed for postcondition
    /// verification).
    pub exit_edges: Vec<TransitionEdge>,
    /// Saturating assignments `x_i := x_i +? c` — the template domain
    /// adds Clamp rows for these.
    pub saturates: Vec<(usize, i128)>,
    /// Postcondition (the `Post` of ϕ₃). `None` = no postcondition
    /// (ϕ₃ is vacuously true). Filled by the checker after
    /// `loop_instrs_to_loop_problem` and before
    /// `synthesize_problem_bii`.
    pub post: Option<Cond>,
}

/// Lowering: translate a whitelisted `LoopInstr` sequence
/// (guard-first, produced by `hir_loop_to_loop_instrs`) into a single
/// back-edge `BiiLoopProblem`.
///
/// Semantics are equivalent to `encode_sequential_transition` (SSA
/// read-after-write): all `Test*` go into `loop_guard` (matching
/// `build_refine_query`'s guard collection), and assignments are applied in
/// order to an expression state machine (`values[i]` is variable `i`'s
/// latest-value expression), so `next_values` is the final state machine
/// state. Conservative subset:
///
/// - `init` accepts only `ConstVar` (the checker generates only those;
///   untouched variables stay `Var(i)`, which is the tautology `x_i = x_i`
///   in the Init formula = unconstrained, matching the existing
///   "unknown value omitted" behavior)
/// - `params` are external symbols (read-only variables: enter the template
///   domain, unchanged by transitions, universally quantified in queries).
///   `LoopInstr` variable indices still refer to `vars`; if a guard needs
///   to reference `n` in `i < n`, the caller keeps `n` in `vars` (existing
///   behavior); `params` declares additional read-only variables
/// - `exit_edges` is empty; `definedness` is derived from the trap
///   arithmetic when `trap` is set (stay-in-range
///   conditions for `AddVar`); wrap loops (`use_bv`) pass `trap: false`
///   and carry no definedness
/// - assignment arithmetic is uniformly marked `ArithSem::Wrap` (consistent
///   with the existing synthesis: `bvadd` under BV, mathematical integers
///   under LIA, interpreted by `use_bv` at encoding time)
///
/// Returns `None` for shapes not yet supported (fail-closed).
pub(crate) fn loop_instrs_to_loop_problem(
    vars: &[Symbol],
    init: &[LoopInstr],
    body: &[LoopInstr],
    bit_widths: &[u8],
    signed: &[bool],
    params: &[BiiVar],
    trap: bool,
) -> Option<BiiLoopProblem> {
    // 1. Variable table (all loop variables, no external symbols
    //    beyond the caller-provided `params`).
    let bvars: Vec<BiiVar> = vars
        .iter()
        .enumerate()
        .map(|(i, sym)| BiiVar {
            symbol: *sym,
            bw: bit_widths.get(i).copied().unwrap_or(64),
            signed: signed.get(i).copied().unwrap_or(false),
        })
        .collect();

    // 2. init: accepts constants only; untouched variables stay
    //    `Var(i)` (tautology = unconstrained).
    let mut init_exprs: Vec<ScalarExpr> = (0..vars.len()).map(ScalarExpr::Var).collect();
    for instr in init {
        match instr {
            LoopInstr::ConstVar(i, c) => {
                init_exprs[*i] = ScalarExpr::Const(BigInt::from(*c));
            }
            _ => return None, // non-ConstVar init → fail-closed.
        }
    }

    // 3. loop_guard: conjunction of every `Test*` in body (same as
    //    build_refine_query's guard collection).
    let mut guard_parts: Vec<Cond> = Vec::new();
    // 5. definedness: per-instruction trap conditions —
    //    under the default TRAP overflow semantics, `i := i + c` is
    //    partial (it panics when the result leaves [MIN, MAX]); the edge
    //    carries the stay-in-range condition as a quantified antecedent,
    //    and the verifier's trap-absence check (`A ∧ G ∧ guard ⇒ def`)
    //    discharges it (the loop guard usually implies it).
    let mut def_parts: Vec<Cond> = Vec::new();
    // Saturating assignments: `x_i := x_i +? c`.
    let mut saturates: Vec<(usize, i128)> = Vec::new();
    // 4. next_values: expression state machine (SSA read-after-write).
    let mut values: Vec<ScalarExpr> = (0..vars.len()).map(ScalarExpr::Var).collect();
    for instr in body {
        match instr {
            LoopInstr::TestLe(i, c) => guard_parts.push(Cond::Cmp {
                op: CmpOp::Le,
                lhs: Box::new(ScalarExpr::Var(*i)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(*c))),
                signed: signed.get(*i).copied().unwrap_or(false),
            }),
            LoopInstr::TestGe(i, c) => guard_parts.push(Cond::Cmp {
                op: CmpOp::Ge,
                lhs: Box::new(ScalarExpr::Var(*i)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(*c))),
                signed: signed.get(*i).copied().unwrap_or(false),
            }),
            LoopInstr::TestDiffLe(i, j, c) => guard_parts.push(Cond::Cmp {
                op: CmpOp::Le,
                lhs: Box::new(ScalarExpr::Sub(
                    Box::new(ScalarExpr::Var(*i)),
                    Box::new(ScalarExpr::Var(*j)),
                    ArithSem::Wrap, // the guard difference is syntactic; the comparison gives the semantics
                )),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(*c))),
                signed: signed.get(*i).copied().unwrap_or(false)
                    || signed.get(*j).copied().unwrap_or(false),
            }),
            LoopInstr::TestCond(cond) => {
                guard_parts.push(fix_signed(cond, signed, vars.len()));
            }
            LoopInstr::AddVar(i, c) => {
                // Capture the SSA value BEFORE this AddVar — the def
                // condition uses the PRE-update value (for a chained
                // `i := i+1; i := i+1` the second def is `(i+1) ≤ max−1`,
                // not `i ≤ max−1`).
                let pre = values[*i].clone();
                values[*i] = ScalarExpr::Add(
                    Box::new(pre.clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
                if trap && *c != 0 {
                    // Stay-in-range condition for `i := i + c`, at the
                    // variable's OWN signedness (see push_no_trap_def for
                    // the signed/unsigned range rationale).
                    push_no_trap_def(pre, *i, *c, bit_widths, signed, &mut def_parts);
                }
            }
            LoopInstr::AddWrap(i, c) => {
                // Same successor formula as AddVar, but WRAP semantics —
                // no trap definedness is emitted (there is no trap).
                values[*i] = ScalarExpr::Add(
                    Box::new(values[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::AddSat(i, c) => {
                // The template layer still needs Clamp rows — collect them into `saturates` to drive
                // `BiiTemplate::with_saturates`. No trap definedness
                // (saturate is total — never panics).
                saturates.push((*i, *c));
                // SSA expansion into an Ite, ensuring `values[i]` does not carry Saturate into
                // subsequent instructions (in `i := i +? 5; j := i + 1`, `values[j]`
                // reads the clamped piecewise value).
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                values[*i] = expand_sat_to_ite(values[*i].clone(), *c, bw, is_signed);
            }
            LoopInstr::MulVar(i, c) => {
                // `x_i := x_i * c` — total under BV; under trap semantics the
                // stay-in-range condition is emitted below (c ∈ {0, 1} cannot
                // overflow). The multiplication node preserves the pre-update
                // SSA value for chained assignments.
                let pre = values[*i].clone();
                values[*i] = ScalarExpr::Mul(
                    Box::new(pre.clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
                if trap && *c != 0 && *c != 1 {
                    push_no_trap_mul_def(pre, *i, *c, bit_widths, signed, &mut def_parts);
                }
            }
            LoopInstr::MulWrap(i, c) => {
                // Same successor expression, no trap definedness (`*%` is total).
                values[*i] = ScalarExpr::Mul(
                    Box::new(values[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::MulSat(i, c) => {
                // Saturating multiplication is total; expand to a piecewise
                // Ite so subsequent SSA reads see the clamped value. There is
                // no Clamp template row form for multiplicative saturation, so
                // no row is registered (sound interval synthesis still applies).
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                values[*i] = expand_sat_mul_to_ite(values[*i].clone(), *c, bw, is_signed);
            }
            LoopInstr::ConstVar(i, c) => {
                values[*i] = ScalarExpr::Const(BigInt::from(*c));
            }
            LoopInstr::CopyVar(i, j) => {
                // The source may be a separated param (external symbol) —
                // reference it directly instead of indexing `values`
                // (which is sized to the loop variables only).
                values[*i] = if *j < vars.len() {
                    values[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
            }
            LoopInstr::CopyAddVar(i, j, c) => {
                // `i := j + c` — copy with constant offset. Source may be
                // a separated param (`j >= vars.len()`).
                let src = if *j < vars.len() {
                    values[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                // This traps exactly like AddVar when the read value is
                // out of range after the shift (wrap semantics only make
                // the *encoding* total; the machine add still panics).
                // The def is evaluated on the SOURCE's pre-update value.
                if trap && *c != 0 {
                    push_no_trap_def(src.clone(), *i, *c, bit_widths, signed, &mut def_parts);
                }
                values[*i] = ScalarExpr::Add(
                    Box::new(src),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::CopyAddSatVar(i, j, c) => {
                // `i := clamp(j + c)` — saturating is total (no trap def),
                // and the source may be a separated param.
                let src = if *j < vars.len() {
                    values[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                values[*i] = expand_sat_to_ite(src, *c, bw, is_signed);
            }
            LoopInstr::CopyMulVar(i, j, c) => {
                // `x_i := x_j * c` (source may be a separated param). Same trap
                // definedness policy as AddVar/CopyAddVar.
                let src = if *j < vars.len() {
                    values[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                if trap && *c != 0 && *c != 1 {
                    push_no_trap_mul_def(src.clone(), *i, *c, bit_widths, signed, &mut def_parts);
                }
                values[*i] = ScalarExpr::Mul(
                    Box::new(src),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::CopyMulSatVar(i, j, c) => {
                let src = if *j < vars.len() {
                    values[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                values[*i] = expand_sat_mul_to_ite(src, *c, bw, is_signed);
            }
            LoopInstr::AssignExpr(i, expr) => {
                let eval = subst_scalar_expr(expr, &values);
                if trap {
                    push_expr_def(&eval, *i, bit_widths, signed, &mut def_parts);
                }
                values[*i] = eval;
            }
            LoopInstr::If(cond, then, else_) => {
                let cond = fix_signed(cond, signed, vars.len());

                // Unified walker: SSA advancement + def collection, handling
                // nested If internally. Each arm's no-trap condition is
                // refined by the branch condition:
                // `(cond ⇒ then_defs) ∧ (¬cond ⇒ else_defs)`.
                let mut then_defs = Vec::new();
                let then_vals = apply_block_with_defs(
                    &values,
                    then,
                    bit_widths,
                    signed,
                    vars.len(),
                    trap,
                    &mut then_defs,
                )?;
                let mut else_defs = Vec::new();
                let else_vals = apply_block_with_defs(
                    &values,
                    else_,
                    bit_widths,
                    signed,
                    vars.len(),
                    trap,
                    &mut else_defs,
                )?;
                push_conditional_defs(&cond, then_defs, else_defs, &mut def_parts);
                for i in 0..vars.len() {
                    if then_vals[i] != else_vals[i] {
                        values[i] = ScalarExpr::Ite(
                            Box::new(cond.clone()),
                            Box::new(then_vals[i].clone()),
                            Box::new(else_vals[i].clone()),
                        );
                    }
                }
                // Recursively collect AddSat at any depth in both arms (the old code only scanned
                // the top level; an AddSat inside a nested if would make the primed Interval row
                // fall back to `xp_i`, losing clamp semantics — a precision loss, not a soundness issue).
                collect_saturates(then, &mut saturates);
                collect_saturates(else_, &mut saturates);
            }
        }
    }
    let loop_guard = guard_parts.into_iter().fold(Cond::True, |acc, c| {
        if matches!(acc, Cond::True) {
            c
        } else {
            Cond::And(Box::new(acc), Box::new(c))
        }
    });
    let definedness = if def_parts.is_empty() {
        None
    } else if def_parts.len() == 1 {
        Some(def_parts.into_iter().next().unwrap())
    } else {
        Some(def_parts.into_iter().fold(Cond::True, |acc, c| {
            if matches!(acc, Cond::True) {
                c
            } else {
                Cond::And(Box::new(acc), Box::new(c))
            }
        }))
    };

    Some(BiiLoopProblem {
        vars: bvars,
        params: params.to_vec(),
        init: init_exprs,
        loop_guard,
        back_edges: vec![TransitionEdge {
            kind: EdgeKind::Back,
            guard: None,
            definedness,
            next_values: values,
        }],
        exit_edges: vec![TransitionEdge {
            kind: EdgeKind::Exit,
            guard: None, // the exit condition is ¬loop_guard, handled by ϕ₃
            definedness: None,
            next_values: (0..vars.len()).map(ScalarExpr::Var).collect(), // identity transition
        }],
        saturates,
        post: None,
    })
}

/// Split the loop's UNMODIFIED variables (external
/// symbols such as `n` in `while i < n`) out of `vars` into `params`, so
/// the `BiiLoopProblem` path treats them as read-only parameters (their
/// type-range conditions are spliced into the quantified antecedents —
/// and `template_to_invariant_exprs` skips rows that
/// reference them).
///
/// The instruction indices are remapped from the original `vars` order
/// (which `hir_loop_to_loop_instrs` sorts) to the new template-domain
/// order: loop variables first (preserving their original relative
/// order), then params. Returns `None` when every variable is modified —
/// nothing to separate; the caller then uses the original inputs
/// unchanged.
pub(crate) struct SeparatedLoop {
    /// Loop variables only (the modified ones).
    pub vars: Vec<Symbol>,
    /// Remapped init instructions (indices in template-domain order).
    pub init: Vec<LoopInstr>,
    /// Remapped body instructions (same index space as `init`).
    pub body: Vec<LoopInstr>,
    /// Widths in template-domain order (loop vars first, then params).
    pub bit_widths: Vec<u8>,
    /// Signedness in the same order as `bit_widths`.
    pub signed: Vec<bool>,
    /// The separated external-symbol params.
    pub params: Vec<BiiVar>,
}

pub(crate) fn separate_loop_params(
    vars: &[Symbol],
    init: &[LoopInstr],
    body: &[LoopInstr],
    bit_widths: &[u8],
    signed: &[bool],
) -> Option<SeparatedLoop> {
    // 1. Which variables does the body modify? Plus: which have a literal
    //    init (local loop-related variables like `set j = 5`)? Separation
    //    targets only unmodified variables WITHOUT an init — genuine
    //    external symbols (`n` in `while i < n`). An unmodified variable
    //    with a literal init stays in `vars`: its compile-time value is
    //    known and keeps the synthesis tight (discarding it would
    //    degenerate the BII and can break `decreases` verification).
    let mut assigned = vec![false; vars.len()];
    // Recursive: assignments inside `if` arms also mark the variable as
    // loop-carried.
    fn mark_assigned(ins: &LoopInstr, assigned: &mut [bool]) {
        match ins {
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
            | LoopInstr::AssignExpr(i, _) => {
                if *i < assigned.len() {
                    assigned[*i] = true;
                }
            }
            LoopInstr::If(_, then, else_) => {
                for t in then.iter().chain(else_.iter()) {
                    mark_assigned(t, assigned);
                }
            }
            LoopInstr::TestLe(..)
            | LoopInstr::TestGe(..)
            | LoopInstr::TestDiffLe(..)
            | LoopInstr::TestCond(..) => {}
        }
    }
    for ins in body {
        mark_assigned(ins, &mut assigned);
    }
    let mut has_init = vec![false; vars.len()];
    for ins in init {
        if let LoopInstr::ConstVar(i, _) = ins {
            if *i < vars.len() {
                has_init[*i] = true;
            }
        }
    }
    let mut loop_marked = vec![false; vars.len()];
    let mut n_loop = 0usize;
    for i in 0..vars.len() {
        loop_marked[i] = assigned[i] || has_init[i];
        if loop_marked[i] {
            n_loop += 1;
        }
    }
    if n_loop == vars.len() {
        return None; // nothing to separate — caller uses the original inputs.
    }

    // 2. Remap: original index → template-domain index (loop vars first,
    //    preserving original relative order, then params).
    let mut remap = vec![0usize; vars.len()];
    let mut loop_idxs = Vec::new();
    let mut param_idxs = Vec::new();
    for (i, m) in loop_marked.iter().enumerate() {
        if *m {
            loop_idxs.push(i);
        } else {
            param_idxs.push(i);
        }
    }
    for (new, old) in loop_idxs.iter().enumerate() {
        remap[*old] = new;
    }
    for (j, old) in param_idxs.iter().enumerate() {
        remap[*old] = n_loop + j;
    }

    // 3. Rewrite instruction indices to the template-domain order.
    fn remap_scalar(e: &ScalarExpr, remap: &[usize]) -> ScalarExpr {
        match e {
            ScalarExpr::Var(i) => ScalarExpr::Var(remap[*i]),
            ScalarExpr::Const(c) => ScalarExpr::Const(c.clone()),
            ScalarExpr::Add(l, r, s) => ScalarExpr::Add(
                Box::new(remap_scalar(l, remap)),
                Box::new(remap_scalar(r, remap)),
                *s,
            ),
            ScalarExpr::Sub(l, r, s) => ScalarExpr::Sub(
                Box::new(remap_scalar(l, remap)),
                Box::new(remap_scalar(r, remap)),
                *s,
            ),
            ScalarExpr::Mul(l, r, s) => ScalarExpr::Mul(
                Box::new(remap_scalar(l, remap)),
                Box::new(remap_scalar(r, remap)),
                *s,
            ),
            ScalarExpr::Ite(c, t, f) => ScalarExpr::Ite(
                Box::new(remap_cond(c, remap)),
                Box::new(remap_scalar(t, remap)),
                Box::new(remap_scalar(f, remap)),
            ),
        }
    }
    fn remap_cond(c: &Cond, remap: &[usize]) -> Cond {
        match c {
            Cond::True => Cond::True,
            Cond::False => Cond::False,
            Cond::Cmp {
                op,
                lhs,
                rhs,
                signed,
            } => Cond::Cmp {
                op: *op,
                lhs: Box::new(remap_scalar(lhs, remap)),
                rhs: Box::new(remap_scalar(rhs, remap)),
                signed: *signed,
            },
            Cond::And(a, b) => Cond::And(
                Box::new(remap_cond(a, remap)),
                Box::new(remap_cond(b, remap)),
            ),
            Cond::Or(a, b) => Cond::Or(
                Box::new(remap_cond(a, remap)),
                Box::new(remap_cond(b, remap)),
            ),
            Cond::Not(a) => Cond::Not(Box::new(remap_cond(a, remap))),
        }
    }
    fn remap_ins(ins: &LoopInstr, remap: &[usize]) -> LoopInstr {
        match ins {
            LoopInstr::TestLe(i, c) => LoopInstr::TestLe(remap[*i], *c),
            LoopInstr::TestGe(i, c) => LoopInstr::TestGe(remap[*i], *c),
            LoopInstr::TestDiffLe(i, j, c) => LoopInstr::TestDiffLe(remap[*i], remap[*j], *c),
            LoopInstr::TestCond(c) => LoopInstr::TestCond(Box::new(remap_cond(c, remap))),
            LoopInstr::AddVar(i, c) => LoopInstr::AddVar(remap[*i], *c),
            LoopInstr::AddWrap(i, c) => LoopInstr::AddWrap(remap[*i], *c),
            LoopInstr::AddSat(i, c) => LoopInstr::AddSat(remap[*i], *c),
            LoopInstr::MulVar(i, c) => LoopInstr::MulVar(remap[*i], *c),
            LoopInstr::MulWrap(i, c) => LoopInstr::MulWrap(remap[*i], *c),
            LoopInstr::MulSat(i, c) => LoopInstr::MulSat(remap[*i], *c),
            LoopInstr::ConstVar(i, c) => LoopInstr::ConstVar(remap[*i], *c),
            LoopInstr::CopyVar(i, j) => LoopInstr::CopyVar(remap[*i], remap[*j]),
            LoopInstr::CopyAddVar(i, j, c) => LoopInstr::CopyAddVar(remap[*i], remap[*j], *c),
            LoopInstr::CopyAddSatVar(i, j, c) => {
                LoopInstr::CopyAddSatVar(remap[*i], remap[*j], *c)
            }
            LoopInstr::CopyMulVar(i, j, c) => LoopInstr::CopyMulVar(remap[*i], remap[*j], *c),
            LoopInstr::CopyMulSatVar(i, j, c) => {
                LoopInstr::CopyMulSatVar(remap[*i], remap[*j], *c)
            }
            LoopInstr::AssignExpr(i, e) => {
                LoopInstr::AssignExpr(remap[*i], Box::new(remap_scalar(e, remap)))
            }
            // `if` blocks are remapped recursively (condition and both arms).
            LoopInstr::If(c, then, else_) => LoopInstr::If(
                Box::new(remap_cond(c, remap)),
                then.iter().map(|i| remap_ins(i, remap)).collect(),
                else_.iter().map(|i| remap_ins(i, remap)).collect(),
            ),
        }
    }
    // Init for a separated param is dropped: params have no initial
    // constraint (they are provided by the caller's state). Without this,
    // a `ConstVar` whose index was remapped into the params region would
    // index past `init_exprs` (which is sized to the loop variables) and
    // panic in `loop_instrs_to_loop_problem`.
    let new_init: Vec<LoopInstr> = init
        .iter()
        .filter_map(|ins| match remap_ins(ins, &remap) {
            LoopInstr::ConstVar(i, _) if i >= n_loop => None,
            other => Some(other),
        })
        .collect();
    let new_body: Vec<LoopInstr> = body.iter().map(|ins| remap_ins(ins, &remap)).collect();

    // 4. Template-domain-ordered widths/signedness and the param list.
    let mut new_bws = vec![0u8; vars.len()];
    let mut new_signed = vec![false; vars.len()];
    for (old, &new) in remap.iter().enumerate() {
        new_bws[new] = bit_widths.get(old).copied().unwrap_or(64);
        new_signed[new] = signed.get(old).copied().unwrap_or(false);
    }
    let new_vars: Vec<Symbol> = loop_idxs.iter().map(|i| vars[*i]).collect();
    let params: Vec<BiiVar> = param_idxs
        .iter()
        .map(|i| BiiVar {
            symbol: vars[*i],
            bw: bit_widths.get(*i).copied().unwrap_or(64),
            signed: signed.get(*i).copied().unwrap_or(false),
        })
        .collect();

    Some(SeparatedLoop {
        vars: new_vars,
        init: new_init,
        body: new_body,
        bit_widths: new_bws,
        signed: new_signed,
        params,
    })
}

/// Advance the SSA and collect stay-in-range trap defs. Returns the instruction block's exit SSA.
///
/// The SSA is advanced for **every** assignment form (`AddVar`, `AddWrap`, `AddSat`,
/// `ConstVar`, `CopyVar`, `CopyAddVar`, `CopyAddSatVar`), so the pre-value used by a subsequent `AddVar`'s def
/// and the SSA consumed by the transition are consistent by construction — SSA advancement
/// and def generation have this single source; the two walkers cannot drift.
///
/// `AddSat` advances as `expand_sat_to_ite` (without `ArithSem::Saturate`),
/// so `pre` never contains Saturate; `expr_to_smt_bw`'s `E::Ite` /
/// `E::Add(Wrap)` branches handle it directly.
///
/// Only `AddVar` / `CopyAddVar` push a def (saturate / wrap are
/// total, not trapping), and only when `trap = true` — with trap disabled there is no
/// trap obligation; treating the stay-in-range condition as a check 2 antecedent would weaken the obligation
/// and **lose soundness**.
///
/// `if` blocks merge both arms into `Ite` expressions per assigned
/// variable; nested `if`s recurse (also collecting defs).
fn apply_block_with_defs(
    base: &[ScalarExpr],
    stmts: &[LoopInstr],
    bit_widths: &[u8],
    signed: &[bool],
    vars_len: usize,
    trap: bool,
    def_parts: &mut Vec<Cond>,
) -> Option<Vec<ScalarExpr>> {
    let mut v = base.to_vec();
    for ins in stmts {
        match ins {
            LoopInstr::AddVar(i, c) => {
                if trap && *c != 0 {
                    push_no_trap_def(v[*i].clone(), *i, *c, bit_widths, signed, def_parts);
                }
                v[*i] = ScalarExpr::Add(
                    Box::new(v[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::AddWrap(i, c) => {
                // Wrap inside an `if` arm — no trap (wrap is total),
                // but the SSA MUST advance.
                v[*i] = ScalarExpr::Add(
                    Box::new(v[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::CopyAddVar(i, j, c) => {
                // `i := j + c` — source may be a separated param.
                let src = if *j < vars_len {
                    v[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                if trap && *c != 0 {
                    push_no_trap_def(src.clone(), *i, *c, bit_widths, signed, def_parts);
                }
                v[*i] = ScalarExpr::Add(
                    Box::new(src),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::AddSat(i, c) => {
                // No def (saturate is total); expand to Ite to advance the SSA,
                // so a subsequent `AddVar` reading `v[*i]` uses the true
                // post-clamp value. (saturates are collected by the caller's scan.)
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                v[*i] = expand_sat_to_ite(v[*i].clone(), *c, bw, is_signed);
            }
            LoopInstr::CopyAddSatVar(i, j, c) => {
                // `i := clamp(j + c)` — source may be a separated param.
                // Saturate is total (no def); expand so the SSA uses the
                // clamped value. Do not add a Clamp template row: Clamp rows
                // encode `clamp(x_i + c)` for the destination's own current
                // value, which is only valid when the source is `x_i`.
                let src = if *j < vars_len {
                    v[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                v[*i] = expand_sat_to_ite(src, *c, bw, is_signed);
            }
            LoopInstr::MulVar(i, c) => {
                if trap && *c != 0 && *c != 1 {
                    push_no_trap_mul_def(v[*i].clone(), *i, *c, bit_widths, signed, def_parts);
                }
                v[*i] = ScalarExpr::Mul(
                    Box::new(v[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::MulWrap(i, c) => {
                v[*i] = ScalarExpr::Mul(
                    Box::new(v[*i].clone()),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::MulSat(i, c) => {
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                v[*i] = expand_sat_mul_to_ite(v[*i].clone(), *c, bw, is_signed);
            }
            LoopInstr::CopyMulVar(i, j, c) => {
                let src = if *j < vars_len {
                    v[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                if trap && *c != 0 && *c != 1 {
                    push_no_trap_mul_def(src.clone(), *i, *c, bit_widths, signed, def_parts);
                }
                v[*i] = ScalarExpr::Mul(
                    Box::new(src),
                    Box::new(ScalarExpr::Const(BigInt::from(*c))),
                    ArithSem::Wrap,
                );
            }
            LoopInstr::CopyMulSatVar(i, j, c) => {
                let src = if *j < vars_len {
                    v[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
                let bw = bit_widths.get(*i).copied().unwrap_or(64);
                let is_signed = signed.get(*i).copied().unwrap_or(false);
                v[*i] = expand_sat_mul_to_ite(src, *c, bw, is_signed);
            }
            LoopInstr::AssignExpr(i, expr) => {
                let eval = subst_scalar_expr(expr, &v);
                if trap {
                    push_expr_def(&eval, *i, bit_widths, signed, def_parts);
                }
                v[*i] = eval;
            }
            LoopInstr::ConstVar(i, c) => {
                v[*i] = ScalarExpr::Const(BigInt::from(*c));
            }
            LoopInstr::CopyVar(i, j) => {
                v[*i] = if *j < vars_len {
                    v[*j].clone()
                } else {
                    ScalarExpr::Var(*j)
                };
            }
            LoopInstr::If(cond, then, else_) => {
                let cond = fix_signed(cond, signed, vars_len);
                let mut then_defs = Vec::new();
                let then_vals =
                    apply_block_with_defs(&v, then, bit_widths, signed, vars_len, trap, &mut then_defs)?;
                let mut else_defs = Vec::new();
                let else_vals = apply_block_with_defs(
                    &v, else_, bit_widths, signed, vars_len, trap, &mut else_defs,
                )?;
                push_conditional_defs(&cond, then_defs, else_defs, def_parts);
                for k in 0..v.len() {
                    if then_vals[k] != else_vals[k] {
                        v[k] = ScalarExpr::Ite(
                            Box::new(cond.clone()),
                            Box::new(then_vals[k].clone()),
                            Box::new(else_vals[k].clone()),
                        );
                    }
                }
            }
            LoopInstr::TestLe(..)
            | LoopInstr::TestGe(..)
            | LoopInstr::TestDiffLe(..)
            | LoopInstr::TestCond(..) => {}
        }
    }
    Some(v)
}

/// Recursively collect all saturating assignments `(i, c)` in the instruction tree (including `if` branches at any depth).
///
/// The template layer's `BiiTemplate::with_saturates` requires one `Clamp` row per distinct `(i, c)`
/// so that the primed Interval row encodes the true
/// `clamp(x_i + c)` successor. Missing a nested `AddSat` would make the primed row fall back to
/// `xp_i`, making the SMT-side `xp_i = clamp(x_i + c)` inconsistent with `A(xp)`'s Interval
/// row ⇒ the synthesis objective becomes looser (a precision loss, not a soundness issue).
///
/// The same `(i, c)` appearing in multiple branches is recorded only once — `clamp_of(i)` takes only the first
/// matching `(c, signed)`; duplicate Clamp rows would only redundantly enlarge the query.
fn collect_saturates(instrs: &[LoopInstr], out: &mut Vec<(usize, i128)>) {
    for ins in instrs {
        match ins {
            LoopInstr::AddSat(i, c) => {
                if !out.contains(&(*i, *c)) {
                    out.push((*i, *c));
                }
            }
            LoopInstr::If(_, then, else_) => {
                collect_saturates(then, out);
                collect_saturates(else_, out);
            }
            _ => {}
        }
    }
}

/// Expand `x := clamp(x + c)` into a piecewise `Ite`. The parameter `pre` is the assignment's
/// **read** SSA expression (not `Var(i)`), so in the chained
/// `i := i +? 5; i := i +? 10`, the second expansion's `pre` is the first expansion's
/// Ite result; nested Ites are handled recursively by `expr_to_smt_bw`'s `E::Ite` branch.
///
/// Semantics (for `c > 0`): `pre + c > max` → `max`; `c < 0`:
/// `pre + c < min` → `min`; otherwise `pre + c` (Wrap-semantics addition, because
/// `pre + c` is already within `[min, max]` and will not actually wrap).
///
/// When `|c| > span`, the entire saturated addition degenerates to the constant `max` / `min` — this step avoids
/// `max - c` or `min - c` falling outside `[min, max]` (in BV mode
/// `bv_const` would mod-truncate and cause comparison misalignment).
fn expand_sat_to_ite(pre: ScalarExpr, c: i128, bw: u8, signed: bool) -> ScalarExpr {
    if c == 0 {
        return pre; // clamp(x + 0) = x
    }
    let (min, max) = if signed {
        let half = BigInt::one() << (bw as usize - 1);
        (-half.clone(), half - 1)
    } else {
        (BigInt::zero(), (BigInt::one() << bw as usize) - 1)
    };
    let c_big = BigInt::from(c);
    let span = &max - &min;
    if c_big.abs() > span {
        // c exceeds the entire value range: the saturated add degenerates to a constant (the Wrap branch is unreachable).
        return ScalarExpr::Const(if c > 0 { max } else { min });
    }
    let clamp_up = Cond::Cmp {
        op: CmpOp::Gt,
        lhs: Box::new(pre.clone()),
        rhs: Box::new(ScalarExpr::Const(&max - &c_big)),
        signed,
    };
    let clamp_down = Cond::Cmp {
        op: CmpOp::Lt,
        lhs: Box::new(pre.clone()),
        rhs: Box::new(ScalarExpr::Const(&min - &c_big)),
        signed,
    };
    ScalarExpr::Ite(
        Box::new(clamp_up),
        Box::new(ScalarExpr::Const(max)),
        Box::new(ScalarExpr::Ite(
            Box::new(clamp_down),
            Box::new(ScalarExpr::Const(min)),
            Box::new(ScalarExpr::Add(
                Box::new(pre),
                Box::new(ScalarExpr::Const(c_big)),
                ArithSem::Wrap,
            )),
        )),
    )
}

/// Mathematical floor division `⌊a / b⌋` for `b != 0` (BigInt `/` truncates
/// toward zero, so adjust when the remainder and divisor have opposite signs).
fn floor_div_big(a: &BigInt, b: &BigInt) -> BigInt {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && ((r.is_negative()) != (b.is_negative())) {
        q - BigInt::one()
    } else {
        q
    }
}

/// Mathematical ceiling division `⌈a / b⌉` for `b != 0`.
fn ceil_div_big(a: &BigInt, b: &BigInt) -> BigInt {
    -floor_div_big(&(-a.clone()), b)
}

/// Substitute loop-variable reads with their current SSA expressions;
/// parameter indices (`>= values.len()`) stay as read-only `Var`.
fn subst_scalar_expr(e: &ScalarExpr, values: &[ScalarExpr]) -> ScalarExpr {
    match e {
        ScalarExpr::Var(i) if *i < values.len() => values[*i].clone(),
        ScalarExpr::Var(i) => ScalarExpr::Var(*i),
        ScalarExpr::Const(c) => ScalarExpr::Const(c.clone()),
        ScalarExpr::Add(l, r, s) => ScalarExpr::Add(
            Box::new(subst_scalar_expr(l, values)),
            Box::new(subst_scalar_expr(r, values)),
            *s,
        ),
        ScalarExpr::Sub(l, r, s) => ScalarExpr::Sub(
            Box::new(subst_scalar_expr(l, values)),
            Box::new(subst_scalar_expr(r, values)),
            *s,
        ),
        ScalarExpr::Mul(l, r, s) => ScalarExpr::Mul(
            Box::new(subst_scalar_expr(l, values)),
            Box::new(subst_scalar_expr(r, values)),
            *s,
        ),
        ScalarExpr::Ite(c, t, f) => ScalarExpr::Ite(
            Box::new(subst_cond_expr(c, values)),
            Box::new(subst_scalar_expr(t, values)),
            Box::new(subst_scalar_expr(f, values)),
        ),
    }
}

fn subst_cond_expr(c: &Cond, values: &[ScalarExpr]) -> Cond {
    match c {
        Cond::True => Cond::True,
        Cond::False => Cond::False,
        Cond::Cmp {
            op,
            lhs,
            rhs,
            signed,
        } => Cond::Cmp {
            op: *op,
            lhs: Box::new(subst_scalar_expr(lhs, values)),
            rhs: Box::new(subst_scalar_expr(rhs, values)),
            signed: *signed,
        },
        Cond::And(a, b) => Cond::And(
            Box::new(subst_cond_expr(a, values)),
            Box::new(subst_cond_expr(b, values)),
        ),
        Cond::Or(a, b) => Cond::Or(
            Box::new(subst_cond_expr(a, values)),
            Box::new(subst_cond_expr(b, values)),
        ),
        Cond::Not(a) => Cond::Not(Box::new(subst_cond_expr(a, values))),
    }
}

/// Emit the stay-in-range trap conditions for every `ArithSem::Trap`
/// arithmetic node in an assignment expression. Each node is checked
/// against the destination variable's type bounds (all arithmetic in the
/// lowered expression shares that type).
fn push_expr_def(
    e: &ScalarExpr,
    i: usize,
    bit_widths: &[u8],
    signed: &[bool],
    def_parts: &mut Vec<Cond>,
) {
    match e {
        ScalarExpr::Var(_) | ScalarExpr::Const(_) => {}
        ScalarExpr::Add(l, r, sem)
        | ScalarExpr::Sub(l, r, sem)
        | ScalarExpr::Mul(l, r, sem) => {
            push_expr_def(l, i, bit_widths, signed, def_parts);
            push_expr_def(r, i, bit_widths, signed, def_parts);
            if *sem == ArithSem::Trap {
                let bw = bit_widths.get(i).copied().unwrap_or(64) as u32;
                let is_signed = signed.get(i).copied().unwrap_or(false);
                let (min, max) = if is_signed {
                    let half = BigInt::one() << (bw as usize - 1);
                    (-half.clone(), half - 1)
                } else {
                    (BigInt::zero(), (BigInt::one() << bw as usize) - 1)
                };
                def_parts.push(Cond::And(
                    Box::new(Cond::Cmp {
                        op: CmpOp::Ge,
                        lhs: Box::new(e.clone()),
                        rhs: Box::new(ScalarExpr::Const(min)),
                        signed: is_signed,
                    }),
                    Box::new(Cond::Cmp {
                        op: CmpOp::Le,
                        lhs: Box::new(e.clone()),
                        rhs: Box::new(ScalarExpr::Const(max)),
                        signed: is_signed,
                    }),
                ));
            }
        }
        ScalarExpr::Ite(c, t, f) => {
            push_cond_expr_def(c, i, bit_widths, signed, def_parts);
            push_expr_def(t, i, bit_widths, signed, def_parts);
            push_expr_def(f, i, bit_widths, signed, def_parts);
        }
    }
}

fn push_cond_expr_def(
    c: &Cond,
    i: usize,
    bit_widths: &[u8],
    signed: &[bool],
    def_parts: &mut Vec<Cond>,
) {
    match c {
        Cond::True | Cond::False => {}
        Cond::Cmp { lhs, rhs, .. } => {
            push_expr_def(lhs, i, bit_widths, signed, def_parts);
            push_expr_def(rhs, i, bit_widths, signed, def_parts);
        }
        Cond::And(a, b) | Cond::Or(a, b) => {
            push_cond_expr_def(a, i, bit_widths, signed, def_parts);
            push_cond_expr_def(b, i, bit_widths, signed, def_parts);
        }
        Cond::Not(a) => push_cond_expr_def(a, i, bit_widths, signed, def_parts),
    }
}

/// Expand `x := clamp(x * c)` into a piecewise `Ite` whose overflow /
/// underflow comparisons happen on the READ value `pre` before multiplying
/// (the `expand_sat_to_ite` rationale): under BV a wrapped `bvmul` would make
/// the clamp compare the wrong value. In the in-range branch `pre * c` is
/// provably inside `[min, max]`, so the Wrap-multiplication is exact.
fn expand_sat_mul_to_ite(pre: ScalarExpr, c: i128, bw: u8, signed: bool) -> ScalarExpr {
    if c == 0 {
        return ScalarExpr::Const(BigInt::zero());
    }
    let (min, max) = if signed {
        let half = BigInt::one() << (bw as usize - 1);
        (-half.clone(), half - 1)
    } else {
        (BigInt::zero(), (BigInt::one() << bw as usize) - 1)
    };
    let c_big = BigInt::from(c);
    let product = ScalarExpr::Mul(
        Box::new(pre.clone()),
        Box::new(ScalarExpr::Const(c_big.clone())),
        ArithSem::Wrap,
    );
    // Overflow / underflow thresholds derived from the mathematical product:
    //   c > 0: overflow iff pre > ⌊max/c⌋; underflow iff pre < ⌈min/c⌉
    //   c < 0: overflow iff pre < ⌈max/c⌉; underflow iff pre > ⌊min/c⌋
    // (strict comparisons match the integer lattice; the multiplication branch
    // is reached only when the product is inside [min, max]).
    let (overflow, underflow) = if c > 0 {
        (
            Cond::Cmp {
                op: CmpOp::Gt,
                lhs: Box::new(pre.clone()),
                rhs: Box::new(ScalarExpr::Const(floor_div_big(&max, &c_big))),
                signed,
            },
            Cond::Cmp {
                op: CmpOp::Lt,
                lhs: Box::new(pre),
                rhs: Box::new(ScalarExpr::Const(ceil_div_big(&min, &c_big))),
                signed,
            },
        )
    } else {
        (
            Cond::Cmp {
                op: CmpOp::Lt,
                lhs: Box::new(pre.clone()),
                rhs: Box::new(ScalarExpr::Const(ceil_div_big(&max, &c_big))),
                signed,
            },
            Cond::Cmp {
                op: CmpOp::Gt,
                lhs: Box::new(pre),
                rhs: Box::new(ScalarExpr::Const(floor_div_big(&min, &c_big))),
                signed,
            },
        )
    };
    ScalarExpr::Ite(
        Box::new(overflow),
        Box::new(ScalarExpr::Const(max)),
        Box::new(ScalarExpr::Ite(
            Box::new(underflow),
            Box::new(ScalarExpr::Const(min)),
            Box::new(product),
        )),
    )
}

/// Whether the expression contains `ArithSem::Saturate` (defensive check).
fn contains_saturate(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Var(_) | ScalarExpr::Const(_) => false,
        ScalarExpr::Add(l, r, sem)
        | ScalarExpr::Sub(l, r, sem)
        | ScalarExpr::Mul(l, r, sem) => {
            *sem == ArithSem::Saturate || contains_saturate(l) || contains_saturate(r)
        }
        ScalarExpr::Ite(_, t, f) => contains_saturate(t) || contains_saturate(f),
    }
}

/// Conjunction of a block's trap conditions (empty = no trap obligation).
fn and_conds(parts: Vec<Cond>) -> Cond {
    parts.into_iter().fold(Cond::True, |acc, c| {
        if matches!(acc, Cond::True) {
            c
        } else {
            Cond::And(Box::new(acc), Box::new(c))
        }
    })
}

/// Refine branch trap obligations: `(cond ⇒ then_defs) ∧ (¬cond ⇒ else_defs)`.
/// Disjunctions intentionally fall back from the DBM fast path to the SMT
/// verifier (`cond_to_edges` cannot encode a positive disjunction), while
/// avoiding the stronger unconditional both-arms over-approximation.
fn push_conditional_defs(
    cond: &Cond,
    then_defs: Vec<Cond>,
    else_defs: Vec<Cond>,
    def_parts: &mut Vec<Cond>,
) {
    let then_cond = and_conds(then_defs);
    let else_cond = and_conds(else_defs);
    if !matches!(then_cond, Cond::True) {
        def_parts.push(Cond::Or(
            Box::new(Cond::Not(Box::new(cond.clone()))),
            Box::new(then_cond),
        ));
    }
    if !matches!(else_cond, Cond::True) {
        def_parts.push(Cond::Or(
            Box::new(cond.clone()),
            Box::new(else_cond),
        ));
    }
}

/// Emit the stay-in-range trap definedness for one additive instruction
/// (`i := i + c` or `i := j + c`), evaluated on `pre` — the SSA value
/// the instruction READS. Shared by the top-level walker and the if-arm
/// def walk so their def generation can never drift.
fn push_no_trap_def(
    pre: ScalarExpr,
    i: usize,
    c: i128,
    bit_widths: &[u8],
    signed: &[bool],
    def_parts: &mut Vec<Cond>,
) {
    if contains_saturate(&pre) {
        // Defensive: with Saturate in `pre` it cannot be encoded as a plain Cmp's lhs.
        // Fail closed explicitly (Cond::False makes check 3 SAT → TrapUnproven),
        // rather than letting cond_to_smt implicitly return None and sink the entire synthesis.
        // The normal path never reaches here — `AddSat` is already expanded to Ite.
        def_parts.push(Cond::False);
        return;
    }
    let bw = bit_widths.get(i).copied().unwrap_or(64) as u32;
    let is_signed = signed.get(i).copied().unwrap_or(false);
    let c_big = BigInt::from(c);
    let (min, max) = if is_signed {
        let half = BigInt::one() << (bw as usize - 1);
        (-half.clone(), half - 1)
    } else {
        (BigInt::zero(), (BigInt::one() << bw as usize) - 1)
    };
    let no_trap = if c > 0 {
        // no-trap ⟺ pre + c ≤ max ⟺ pre ≤ max − c
        Cond::Cmp {
            op: CmpOp::Le,
            lhs: Box::new(pre),
            rhs: Box::new(ScalarExpr::Const(max - &c_big)),
            signed: is_signed,
        }
    } else {
        // no-trap ⟺ pre + c ≥ min ⟺ pre ≥ min − c
        Cond::Cmp {
            op: CmpOp::Ge,
            lhs: Box::new(pre),
            rhs: Box::new(ScalarExpr::Const(min - &c_big)),
            signed: is_signed,
        }
    };
    def_parts.push(no_trap);
}

/// Fill the comparison signedness of a `Cond` from the per-variable
/// signedness (the if-condition translator has no type information).
fn fix_signed(c: &Cond, signed: &[bool], vars_len: usize) -> Cond {
    match c {
        Cond::Cmp { op, lhs, rhs, .. } => {
            let s = var_signed(lhs, signed, vars_len)
                .or_else(|| var_signed(rhs, signed, vars_len))
                .unwrap_or(false);
            Cond::Cmp {
                op: *op,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                signed: s,
            }
        }
        Cond::And(a, b) => Cond::And(
            Box::new(fix_signed(a, signed, vars_len)),
            Box::new(fix_signed(b, signed, vars_len)),
        ),
        Cond::Or(a, b) => Cond::Or(
            Box::new(fix_signed(a, signed, vars_len)),
            Box::new(fix_signed(b, signed, vars_len)),
        ),
        Cond::Not(a) => Cond::Not(Box::new(fix_signed(a, signed, vars_len))),
        Cond::True | Cond::False => c.clone(),
    }
}

/// Emit the stay-in-range trap definedness for one multiplicative
/// instruction (`i := i * c` or `i := j * c`), evaluated on the pre-state
/// expression. Mirrors `push_no_trap_def`'s fail-closed behavior.
fn push_no_trap_mul_def(
    pre: ScalarExpr,
    i: usize,
    c: i128,
    bit_widths: &[u8],
    signed: &[bool],
    def_parts: &mut Vec<Cond>,
) {
    if contains_saturate(&pre) {
        def_parts.push(Cond::False);
        return;
    }
    let bw = bit_widths.get(i).copied().unwrap_or(64) as u32;
    let is_signed = signed.get(i).copied().unwrap_or(false);
    let (min, max) = if is_signed {
        let half = BigInt::one() << (bw as usize - 1);
        (-half.clone(), half - 1)
    } else {
        (BigInt::zero(), (BigInt::one() << bw as usize) - 1)
    };
    let product = ScalarExpr::Mul(
        Box::new(pre),
        Box::new(ScalarExpr::Const(BigInt::from(c))),
        ArithSem::Wrap,
    );
    def_parts.push(Cond::And(
        Box::new(Cond::Cmp {
            op: CmpOp::Ge,
            lhs: Box::new(product.clone()),
            rhs: Box::new(ScalarExpr::Const(min)),
            signed: is_signed,
        }),
        Box::new(Cond::Cmp {
            op: CmpOp::Le,
            lhs: Box::new(product),
            rhs: Box::new(ScalarExpr::Const(max)),
            signed: is_signed,
        }),
    ));
}

fn var_signed(e: &ScalarExpr, signed: &[bool], vars_len: usize) -> Option<bool> {
    match e {
        ScalarExpr::Var(i) if *i < vars_len => signed.get(*i).copied(),
        ScalarExpr::Var(_) | ScalarExpr::Const(_) => None,
        ScalarExpr::Add(l, r, _) | ScalarExpr::Sub(l, r, _) | ScalarExpr::Mul(l, r, _) => {
            combine_signed(
                var_signed(l, signed, vars_len),
                var_signed(r, signed, vars_len),
            )
        }
        ScalarExpr::Ite(_, t, f) => combine_signed(
            var_signed(t, signed, vars_len),
            var_signed(f, signed, vars_len),
        ),
    }
}

fn combine_signed(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), _) | (_, Some(false)) => Some(false),
        _ => None,
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::bii::OptionBiiOutcomeExt as _;

    /// Separate the unmodified variable (`n` in
    /// `while i < n { i := i + 1 }`) out of vars into params.
    #[test]
    fn test_separate_loop_params_basic() {
        let vars = vec![Symbol::intern("i"), Symbol::intern("n")]; // sorted
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![
            LoopInstr::TestDiffLe(0, 1, -1), // i - n ≤ -1  ⟺  i < n
            LoopInstr::AddVar(0, 1),
        ];
        let sep = separate_loop_params(&vars, &init, &body, &[8, 8], &[false, false])
            .expect("must separate");
        assert_eq!(sep.vars, vec![Symbol::intern("i")]);
        assert_eq!(sep.params.len(), 1);
        assert_eq!(sep.params[0].symbol, Symbol::intern("n"));
        assert_eq!(sep.params[0].bw, 8);
        // Original order was already loop-first, so indices are stable.
        assert_eq!(sep.body, body);
        assert_eq!(sep.init, init);
        assert_eq!(sep.bit_widths, vec![8, 8]);
        assert_eq!(sep.signed, vec![false, false]);
        // The separated problem lowers with params.
        let problem = loop_instrs_to_loop_problem(
            &sep.vars,
            &sep.init,
            &sep.body,
            &sep.bit_widths,
            &sep.signed,
            &sep.params,
            true,
        )
        .expect("must lower with separated params");
        assert_eq!(problem.vars.len(), 1);
        assert_eq!(problem.params.len(), 1);
        assert_eq!(problem.params[0].symbol, Symbol::intern("n"));
    }

    /// Remap check: when the unmodified variable sorts first (vars =
    /// [n, i]), indices must be rewritten to template-domain order.
    #[test]
    fn test_separate_loop_params_remap() {
        let vars = vec![Symbol::intern("n"), Symbol::intern("i")]; // reversed
        let init = vec![LoopInstr::ConstVar(1, 0)]; // i = 0
        let body = vec![
            LoopInstr::TestDiffLe(1, 0, -1), // i - n ≤ -1
            LoopInstr::AddVar(1, 1),         // i := i + 1
        ];
        let sep = separate_loop_params(&vars, &init, &body, &[8, 8], &[false, false])
            .expect("must separate");
        assert_eq!(sep.vars, vec![Symbol::intern("i")]);
        assert_eq!(sep.params[0].symbol, Symbol::intern("n"));
        assert_eq!(sep.init, vec![LoopInstr::ConstVar(0, 0)]);
        assert_eq!(
            sep.body,
            vec![LoopInstr::TestDiffLe(0, 1, -1), LoopInstr::AddVar(0, 1),]
        );
        assert_eq!(sep.bit_widths, vec![8, 8]); // template-domain order
    }

    /// No unmodified variables → None (caller keeps the original inputs).
    #[test]
    fn test_separate_loop_params_none() {
        let vars = vec![Symbol::intern("i")];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        assert!(separate_loop_params(&vars, &[], &body, &[8], &[false]).is_none());
    }

    /// Basic construction: an `i := 0; while i < 6 { i := i + 1 }` problem.
    #[test]
    fn test_problem_construction() {
        let problem = BiiLoopProblem {
            vars: vec![BiiVar {
                symbol: Symbol::intern("i"),
                bw: 8,
                signed: false,
            }],
            params: vec![],
            init: vec![ScalarExpr::Const(BigInt::from(0))],
            loop_guard: Cond::Cmp {
                op: CmpOp::Lt,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(6))),
                signed: false,
            },
            back_edges: vec![TransitionEdge {
                kind: EdgeKind::Back,
                guard: None,
                definedness: None,
                next_values: vec![ScalarExpr::Add(
                    Box::new(ScalarExpr::Var(0)),
                    Box::new(ScalarExpr::Const(BigInt::from(1))),
                    ArithSem::Wrap,
                )],
            }],
            exit_edges: vec![TransitionEdge {
                kind: EdgeKind::Exit,
                guard: None,
                definedness: None,
                next_values: vec![ScalarExpr::Var(0)],
            }],
            saturates: vec![],
            post: None,
        };
        assert_eq!(problem.vars.len(), 1);
        assert_eq!(problem.back_edges.len(), 1);
        assert_eq!(problem.back_edges[0].kind, EdgeKind::Back);
        assert!(problem.params.is_empty() && problem.post.is_none());
        assert_eq!(problem.exit_edges.len(), 1);
        assert_eq!(problem.exit_edges[0].kind, EdgeKind::Exit);
    }

    /// Cond combination and signedness annotation.
    #[test]
    fn test_cond_combination() {
        let c = Cond::Cmp {
            op: CmpOp::Ge,
            lhs: Box::new(ScalarExpr::Var(0)),
            rhs: Box::new(ScalarExpr::Const(BigInt::from(0))),
            signed: true,
        };
        let combo = Cond::And(Box::new(c.clone()), Box::new(Cond::Not(Box::new(c))));
        match &combo {
            Cond::And(a, b) => {
                assert!(matches!(**a, Cond::Cmp { .. }));
                assert!(matches!(**b, Cond::Not(_)));
            }
            _ => panic!("expected And"),
        }
        assert_ne!(combo, Cond::True);
    }

    /// Lowering: `i := 0; while i < 6 { i := i + 1 }` → single
    /// back edge; guard = i ≤ 5; next = i + 1 (Wrap).
    #[test]
    fn test_loop_instrs_to_loop_problem_basic() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("basic loop must lower");
        assert_eq!(problem.vars.len(), 1);
        assert_eq!(problem.vars[0].bw, 8);
        assert_eq!(problem.vars[0].signed, false);
        assert_eq!(problem.init, vec![ScalarExpr::Const(BigInt::from(0))]);
        assert_eq!(
            problem.loop_guard,
            Cond::Cmp {
                op: CmpOp::Le,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(5))),
                signed: false,
            }
        );
        assert_eq!(problem.back_edges.len(), 1);
        assert_eq!(problem.back_edges[0].kind, EdgeKind::Back);
        assert_eq!(
            problem.back_edges[0].next_values,
            vec![ScalarExpr::Add(
                Box::new(ScalarExpr::Var(0)),
                Box::new(ScalarExpr::Const(BigInt::from(1))),
                ArithSem::Wrap,
            )]
        );
    }

    /// Sequential assignments read the latest value (SSA equivalence):
    /// `i = i + 1; j = i` → j's new value is `i + 1`; untouched variables
    /// stay themselves.
    #[test]
    fn test_loop_instrs_to_loop_problem_ssa() {
        let vars = vec![Symbol::intern("i"), Symbol::intern("j")];
        let init = vec![LoopInstr::ConstVar(0, 0), LoopInstr::ConstVar(1, 0)];
        let body = vec![LoopInstr::AddVar(0, 1), LoopInstr::CopyVar(1, 0)];
        let problem =
            loop_instrs_to_loop_problem(&vars, &init, &body, &[8, 8], &[false, false], &[], true)
                .expect("ssa loop must lower");
        assert_eq!(
            problem.back_edges[0].next_values,
            vec![
                ScalarExpr::Add(
                    Box::new(ScalarExpr::Var(0)),
                    Box::new(ScalarExpr::Const(BigInt::from(1))),
                    ArithSem::Wrap,
                ),
                ScalarExpr::Add(
                    Box::new(ScalarExpr::Var(0)),
                    Box::new(ScalarExpr::Const(BigInt::from(1))),
                    ArithSem::Wrap,
                ),
            ],
            "j must read the incremented i (SSA read-after-write)"
        );
    }

    /// Non-ConstVar init → fail-closed (None).
    #[test]
    fn test_loop_instrs_to_loop_problem_init_fail_closed() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::AddVar(0, 1)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        assert!(
            loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true).is_none()
        );
    }

    /// Constant lower-bound guard (TestGe, from `i > 0`) lowers to
    /// `Cond::Ge`.
    #[test]
    fn test_loop_instrs_to_loop_problem_testge() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 5)];
        let body = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("descending loop must lower");
        assert_eq!(
            problem.loop_guard,
            Cond::Cmp {
                op: CmpOp::Ge,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(1))),
                signed: false,
            }
        );
        assert_eq!(
            problem.back_edges[0].next_values,
            vec![ScalarExpr::Add(
                Box::new(ScalarExpr::Var(0)),
                Box::new(ScalarExpr::Const(BigInt::from(-1))),
                ArithSem::Wrap,
            )]
        );
    }

    /// params pass-through: external symbols land in problem.params and
    /// synthesis no longer fails closed (the template domain covers loop
    /// variables + parameter variables).
    #[test]
    fn test_loop_instrs_to_loop_problem_params() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let params = vec![BiiVar {
            symbol: Symbol::intern("n"),
            bw: 8,
            signed: false,
        }];
        let problem =
            loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &params, true)
                .expect("must lower with params");
        assert_eq!(problem.params.len(), 1);
        assert_eq!(problem.params[0].symbol, Symbol::intern("n"));
        assert_eq!(problem.params[0].bw, 8);
        assert_eq!(problem.vars.len(), 1);

        // Synthesis (template domain includes params) no longer fails
        // closed on non-empty params. Under LIA, params are now
        // constrained to their type range, so rows
        // referencing them converge and the loop variable's BII is
        // computed normally.
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if solver.check_version() {
            for use_bv in [false, true] {
                let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                    .expect_proven("synthesis with params must not fail closed");
                // Loop variable i's BII is [0, 6] in both modes.
                assert_eq!(tpl.rows[0].ub, BigInt::from(6));
            }
        }
    }

    /// Trap arithmetic emits a definedness condition
    /// (`i := i + 1` on UInt<8> → `i ≤ 254`; `i := i − 1` → `i ≥ 1`);
    /// wrap loops (`trap: false`) carry none.
    #[test]
    fn test_definedness_trap_vs_wrap() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let inc_body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let trap = loop_instrs_to_loop_problem(&vars, &init, &inc_body, &[8], &[false], &[], true)
            .expect("must lower");
        assert_eq!(
            trap.back_edges[0].definedness,
            Some(Cond::Cmp {
                op: CmpOp::Le,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(254))),
                signed: false,
            })
        );
        let wrap = loop_instrs_to_loop_problem(&vars, &init, &inc_body, &[8], &[false], &[], false)
            .expect("must lower");
        assert_eq!(wrap.back_edges[0].definedness, None);
        // Decreasing trap: i := i − 1 on UInt<8> → def = i ≥ 1 (MIN = 0).
        let dec_body = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let dec = loop_instrs_to_loop_problem(&vars, &init, &dec_body, &[8], &[false], &[], true)
            .expect("must lower");
        assert_eq!(
            dec.back_edges[0].definedness,
            Some(Cond::Cmp {
                op: CmpOp::Ge,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(1))),
                signed: false,
            })
        );
    }

    /// A `CopyAddSatVar` lowers to a piecewise `Ite` and must not add a
    /// destination-keyed Clamp template row (the source may be another var).
    #[test]
    fn test_copy_add_sat_var_lowers_to_ite_without_clamp_row() {
        let vars = vec![Symbol::intern("i"), Symbol::intern("j")];
        let init = vec![LoopInstr::ConstVar(0, 0), LoopInstr::ConstVar(1, 0)];
        let body = vec![
            LoopInstr::TestLe(0, 5),
            LoopInstr::CopyAddSatVar(1, 0, 120),
            LoopInstr::AddVar(0, 1),
        ];
        let problem = loop_instrs_to_loop_problem(
            &vars,
            &init,
            &body,
            &[8, 8],
            &[false, false],
            &[],
            false,
        )
        .expect("must lower");
        assert!(
            problem.saturates.is_empty(),
            "CopyAddSatVar must not emit a destination-keyed Clamp row"
        );
        assert!(
            matches!(
                problem.back_edges[0].next_values[1],
                ScalarExpr::Ite(..)
            ),
            "CopyAddSatVar must lower to piecewise Ite"
        );
    }

    /// A trapping instruction inside an `if` arm must contribute a
    /// branch-refined obligation `(cond ⇒ then_def) ∧ (¬cond ⇒ else_def)`,
    /// not an unconditional both-arms conjunction.
    #[test]
    fn test_definedness_if_branch_refined() {
        let vars = vec![Symbol::intern("i")];
        let cond = Cond::Cmp {
            op: CmpOp::Le,
            lhs: Box::new(ScalarExpr::Var(0)),
            rhs: Box::new(ScalarExpr::Const(BigInt::from(0))),
            signed: false,
        };
        let body = vec![
            LoopInstr::TestLe(0, 5),
            LoopInstr::If(
                Box::new(cond),
                vec![LoopInstr::AddVar(0, 1)],
                vec![LoopInstr::ConstVar(0, 0)],
            ),
        ];
        let problem = loop_instrs_to_loop_problem(&vars, &[], &body, &[8], &[false], &[], true)
            .expect("must lower");
        let def = problem.back_edges[0]
            .definedness
            .as_ref()
            .expect("then-arm trap must yield a definedness condition");
        match def {
            Cond::Or(not_cond, _) => assert!(
                matches!(**not_cond, Cond::Not(_)),
                "expected (¬cond ∨ then_def), got {def:?}"
            ),
            other => panic!("expected branch-refined Or, got {other:?}"),
        }
    }

    /// The trap stay-in-range def follows the variable's OWN
    /// signedness. Int<8>: `i := i + 1` → def = i ≤ 126 (MAX−1);
    /// `i := i − 1` → def = i ≥ −127 (MIN+1). The old unsigned-range
    /// def (i ≤ 254 / i ≥ 1) was sound only for c > 0; `i ≥ 1` on a
    /// signed variable EXCLUDED executing states (the BII-collapse
    /// unsoundness exposed by a signed-pair test). Unsigned vars
    /// keep the old constants exactly (pinned by
    /// test_definedness_trap_vs_wrap).
    #[test]
    fn test_definedness_signed_range() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let inc = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let p = loop_instrs_to_loop_problem(&vars, &init, &inc, &[8], &[true], &[], true)
            .expect("must lower");
        assert_eq!(
            p.back_edges[0].definedness,
            Some(Cond::Cmp {
                op: CmpOp::Le,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(126))),
                signed: true,
            })
        );
        let dec = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let p = loop_instrs_to_loop_problem(&vars, &init, &dec, &[8], &[true], &[], true)
            .expect("must lower");
        assert_eq!(
            p.back_edges[0].definedness,
            Some(Cond::Cmp {
                op: CmpOp::Ge,
                lhs: Box::new(ScalarExpr::Var(0)),
                rhs: Box::new(ScalarExpr::Const(BigInt::from(-127))),
                signed: true,
            })
        );
    }

    /// `if` blocks merge both arms into `Ite` next
    /// values.
    #[test]
    fn test_loop_instrs_to_loop_problem_if_ite() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        // while i < 6 { if i < 3 { i = i + 1 } else { i = i + 2 } }
        let body = vec![
            LoopInstr::TestLe(0, 5),
            LoopInstr::If(
                Box::new(Cond::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(ScalarExpr::Var(0)),
                    rhs: Box::new(ScalarExpr::Const(BigInt::from(3))),
                    signed: false,
                }),
                vec![LoopInstr::AddVar(0, 1)],
                vec![LoopInstr::AddVar(0, 2)],
            ),
        ];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower with if");
        assert_eq!(
            problem.back_edges[0].next_values,
            vec![ScalarExpr::Ite(
                Box::new(Cond::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(ScalarExpr::Var(0)),
                    rhs: Box::new(ScalarExpr::Const(BigInt::from(3))),
                    signed: false,
                }),
                Box::new(ScalarExpr::Add(
                    Box::new(ScalarExpr::Var(0)),
                    Box::new(ScalarExpr::Const(BigInt::from(1))),
                    ArithSem::Wrap,
                )),
                Box::new(ScalarExpr::Add(
                    Box::new(ScalarExpr::Var(0)),
                    Box::new(ScalarExpr::Const(BigInt::from(2))),
                    ArithSem::Wrap,
                )),
            )]
        );
    }

    /// An `if`-merged loop synthesizes and verifies
    /// (the `Ite` next value is an inductive transition).
    #[test]
    fn test_loop_if_synthesize_verify() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_loop_if_synthesize_verify");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![
            LoopInstr::TestLe(0, 5),
            LoopInstr::If(
                Box::new(Cond::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(ScalarExpr::Var(0)),
                    rhs: Box::new(ScalarExpr::Const(BigInt::from(3))),
                    signed: false,
                }),
                vec![LoopInstr::AddVar(0, 1)],
                vec![LoopInstr::AddVar(0, 2)],
            ),
        ];
        let bw = vec![8u8];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "if-merged template must verify (use_bv={use_bv})"
            );
        }
    }

    /// Signed variables get TRUE signed Interval
    /// bounds — `i := 5; while i > 0 { i := i - 1 }` on `Int<8>` (signed)
    /// synthesizes and verifies under both modes (the signed top is
    /// `[−128, 127]`, and the converged row carries signed bounds).
    #[test]
    fn test_signed_interval_synthesize_verify() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_signed_interval_synthesize_verify");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 5)];
        let body = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let bw = vec![8u8];
        // Int<8> signed.
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[true], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "signed-interval template must verify (use_bv={use_bv})"
            );
            // The signed Interval row carries the true signed bounds
            // (init 5, guard i ≥ 1, exit successor 0 → [0, 5]).
            assert_eq!(tpl.rows[0].lb, BigInt::from(0));
            assert_eq!(tpl.rows[0].ub, BigInt::from(5));
        }
    }

    /// `AddSat` expands to a piecewise `Ite` (the SSA no longer contains `ArithSem::Saturate`)
    /// and records the saturate spec; no trap definedness (saturate is total).
    #[test]
    fn test_loop_instrs_to_loop_problem_addsat() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddSat(0, 1)];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower");
        // The template layer still needs Clamp rows.
        assert_eq!(problem.saturates, vec![(0, 1)]);
        // saturate is total: no trap def.
        assert_eq!(problem.back_edges[0].definedness, None);
        // The SSA expands to an Ite: the outer arm is clamp_up (`i > 254`), the inner is
        // clamp_down (`i < 255`… for c=1 no underflow branch triggers), and the final arm is
        // `i + 1` (Wrap). init is Const(0), so the condition holds the constant 0.
        let nv = &problem.back_edges[0].next_values[0];
        let ScalarExpr::Ite(up_cond, up_val, els) = nv else {
            panic!("AddSat must expand to Ite, got {nv:?}");
        };
        assert!(matches!(**up_cond, Cond::Cmp { op: CmpOp::Gt, .. }));
        assert!(matches!(**up_val, ScalarExpr::Const(_)));
        let ScalarExpr::Ite(down_cond, down_val, add_wrap) = &**els else {
            panic!("inner arm must be Ite");
        };
        assert!(matches!(**down_cond, Cond::Cmp { op: CmpOp::Lt, .. }));
        assert!(matches!(**down_val, ScalarExpr::Const(_)));
        assert!(matches!(&**add_wrap, ScalarExpr::Add(_, _, ArithSem::Wrap)));
    }

    /// Regression: `if c { i := 100; i := i + 200 }` on UInt<8> — the second addition
    /// unconditionally traps (100 + 200 > 255). A stale-SSA def would read the entry `i`
    /// (yielding a satisfiable `i ≤ 55`); the correct def must be the constant-constant `false`
    /// obligation. After the stale-SSA fix, terms of the form `Var(i) ≤ Const(55)` must not appear.
    #[test]
    fn test_definedness_stale_ssa_after_constvar() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![
            LoopInstr::TestLe(0, 100),
            LoopInstr::If(
                Box::new(Cond::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(ScalarExpr::Var(0)),
                    rhs: Box::new(ScalarExpr::Const(BigInt::from(1))),
                    signed: false,
                }),
                vec![LoopInstr::ConstVar(0, 100), LoopInstr::AddVar(0, 200)],
                vec![],
            ),
        ];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower");
        let def = problem.back_edges[0]
            .definedness
            .as_ref()
            .expect("def present (the add unconditionally traps)");
        let mut conjuncts = Vec::new();
        split_and_for_test(def, &mut conjuncts);
        for c in &conjuncts {
            if let Cond::Cmp {
                op: CmpOp::Le,
                lhs,
                rhs,
                ..
            } = c
            {
                // The stale-SSA def is `i ≤ 55` (Var-vs-Const); the correct term is
                // `Const(100) ≤ Const(55)` (constant-constant, identically false).
                assert!(
                    !matches!(**lhs, ScalarExpr::Var(_)) || !matches!(**rhs, ScalarExpr::Const(_)),
                    "stale-SSA def `i ≤ 55` must not appear; got {c:?}",
                );
            }
        }
        // z3-gated end-to-end: A = `i ≤ 50` must not report Verified.
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if solver.check_version() {
            let mut tpl = crate::hir::bii::BiiTemplate::new(1, &[8], &[false]);
            tpl.rows[0].lb = BigInt::zero();
            tpl.rows[0].ub = BigInt::from(50);
            assert!(
                !matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl, false
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "stale-SSA def would let `i ≤ 50` be Verified; correct \
                 behaviour is TrapUnproven or Counterexample",
            );
        }
    }

    #[test]
    fn test_mul_lowering_guard_and_transition() {
        let vars = vec![Symbol::intern("x")];
        let cond = Cond::Cmp {
            op: CmpOp::Le,
            lhs: Box::new(ScalarExpr::Mul(
                Box::new(ScalarExpr::Var(0)),
                Box::new(ScalarExpr::Const(BigInt::from(2))),
                ArithSem::Wrap,
            )),
            rhs: Box::new(ScalarExpr::Const(BigInt::from(10))),
            signed: false,
        };
        let body = vec![
            LoopInstr::TestCond(Box::new(cond.clone())),
            LoopInstr::MulVar(0, 2),
        ];
        let problem = loop_instrs_to_loop_problem(
            &vars,
            &[LoopInstr::ConstVar(0, 1)],
            &body,
            &[8],
            &[false],
            &[],
            true,
        )
        .expect("mul loop must lower");
        assert_eq!(problem.loop_guard, cond);
        assert_eq!(
            problem.back_edges[0].next_values[0],
            ScalarExpr::Mul(
                Box::new(ScalarExpr::Var(0)),
                Box::new(ScalarExpr::Const(BigInt::from(2))),
                ArithSem::Wrap,
            )
        );
        assert!(
            problem.back_edges[0].definedness.is_some(),
            "trap semantics must emit the multiplicative stay-in-range condition"
        );
    }

    #[test]
    fn test_mul_sat_expands_to_clamped_ite() {
        let vars = vec![Symbol::intern("x")];
        let body = vec![LoopInstr::TestLe(0, 200), LoopInstr::MulSat(0, 2)];
        let problem = loop_instrs_to_loop_problem(
            &vars,
            &[LoopInstr::ConstVar(0, 100)],
            &body,
            &[8],
            &[false],
            &[],
            true,
        )
        .expect("must lower");
        let next = &problem.back_edges[0].next_values[0];
        assert!(matches!(next, ScalarExpr::Ite(..)));
        assert_eq!(eval_expr(next, &[100]), Some(200));
        assert_eq!(eval_expr(next, &[200]), Some(255));
    }

    #[test]
    fn test_assign_expr_mul_lowering_and_param_remap() {
        let vars = vec![Symbol::intern("x"), Symbol::intern("y")];
        let expr = ScalarExpr::Mul(
            Box::new(ScalarExpr::Var(0)),
            Box::new(ScalarExpr::Var(1)),
            ArithSem::Trap,
        );
        // Trap lowering emits the stay-in-range definedness obligation for
        // the multiplication node.
        let body = vec![LoopInstr::TestLe(0, 100), LoopInstr::AssignExpr(0, Box::new(expr.clone()))];
        let problem = loop_instrs_to_loop_problem(
            &vars,
            &[LoopInstr::ConstVar(0, 2)],
            &body,
            &[8, 8],
            &[false, false],
            &[],
            true,
        )
        .expect("general Mul assign must lower");
        assert_eq!(problem.back_edges[0].next_values[0], expr);
        assert!(
            problem.back_edges[0].definedness.is_some(),
            "Trap arithmetic in AssignExpr must emit definedness"
        );
        // Wrap semantics carries no trap obligation.
        let wrap_problem = loop_instrs_to_loop_problem(
            &vars,
            &[LoopInstr::ConstVar(0, 2)],
            &body,
            &[8, 8],
            &[false, false],
            &[],
            false,
        )
        .expect("wrap lowering must succeed");
        assert!(wrap_problem.back_edges[0].definedness.is_none());

        // `y` is unmodified without an init → separated into a parameter,
        // and both `Var` occurrences in AssignExpr must be remapped.
        let sep = separate_loop_params(
            &vars,
            &[LoopInstr::ConstVar(0, 2)],
            &body,
            &[8, 8],
            &[false, false],
        )
        .expect("y must separate into params");
        assert_eq!(sep.vars, vec![Symbol::intern("x")]);
        assert_eq!(sep.params.len(), 1);
        assert!(matches!(
            &sep.body[1],
            LoopInstr::AssignExpr(0, e)
                if *e.as_ref()
                    == ScalarExpr::Mul(
                        Box::new(ScalarExpr::Var(0)),
                        Box::new(ScalarExpr::Var(1)),
                        ArithSem::Trap
                    )
        ));
    }

    /// Precision value of the Ite expansion: for `i := i +? 5; i := i + 1` the def is
    /// `clamp(i + 5) ≤ 254` (a Cmp whose lhs is a nested Ite). With the
    /// `Cond::False` fallback, check 3 would always be SAT → the whole loop degrades to
    /// TrapUnproven; after the Ite expansion, z3 can prove def under `A ∧ G`, yielding
    /// end-to-end Verified.
    #[test]
    fn test_sat_chained_def_is_provable() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        // while i < 250 { i := i +? 5; i := i + 1 }
        let body = vec![
            LoopInstr::TestLe(0, 249),
            LoopInstr::AddSat(0, 5),
            LoopInstr::AddVar(0, 1),
        ];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower");
        // A def exists (j's AddVar's def), contains no Saturate, and is not the
        // `Cond::False` fallback — the lhs must be the clamp's Ite expansion.
        let def = problem.back_edges[0]
            .definedness
            .as_ref()
            .expect("def present");
        assert!(!contains_saturate_expr_in_cond(def));
        assert!(
            !matches!(def, Cond::False),
            "def must not degenerate to Cond::False"
        );
        let mut conjuncts = Vec::new();
        split_and_for_test(def, &mut conjuncts);
        assert!(
            conjuncts.iter().any(|c| matches!(
                c,
                Cond::Cmp { lhs, .. } if matches!(**lhs, ScalarExpr::Ite(..))
            )),
            "def lhs must be the clamp Ite expansion; got {conjuncts:?}"
        );
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_sat_chained_def_is_provable");
            return;
        }
        let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, false)
            .expect_proven("must synthesize");
        // BII: interval A must contain the reachable successor 251 (from 245, i′=251), hence
        // contains 249; from 249, i′=255 must belong to A — i's row ub is 255 (within G
        // def is always provable, the obligation is not further tightened; the key is that it did not degrade to TrapUnproven).
        assert_eq!(tpl.rows[0].ub, BigInt::from(255));
        // End-to-end Verified (not TrapUnproven).
        assert!(matches!(
            crate::hir::bii::verify_template_against_problem(&solver, &problem, &tpl, false),
            crate::hir::bii::VerifyOutcome::Verified
        ));
    }

    /// Regression: `if c { i := i +% 100; i := i + 200 }` /
    /// `if c { j := 100; i := j; i := i + 200 }` — `AddWrap` / `CopyVar`
    /// must also advance the SSA, otherwise a subsequent `AddVar`'s def reads the entry `i`.
    #[test]
    fn test_definedness_stale_ssa_after_addwrap_and_copyvar() {
        for (name, arm) in [
            (
                "addwrap",
                vec![LoopInstr::AddWrap(0, 100), LoopInstr::AddVar(0, 200)],
            ),
            (
                "copyvar",
                vec![
                    LoopInstr::ConstVar(1, 100),
                    LoopInstr::CopyVar(0, 1),
                    LoopInstr::AddVar(0, 200),
                ],
            ),
        ] {
            // vars: i = 0, j = 0 (copyvar uses j)
            let vars = vec![Symbol::intern("i"), Symbol::intern("j")];
            let init = vec![LoopInstr::ConstVar(0, 0), LoopInstr::ConstVar(1, 0)];
            let body = vec![
                LoopInstr::TestLe(0, 100),
                LoopInstr::If(
                    Box::new(Cond::Cmp {
                        op: CmpOp::Lt,
                        lhs: Box::new(ScalarExpr::Var(0)),
                        rhs: Box::new(ScalarExpr::Const(BigInt::from(1))),
                        signed: false,
                    }),
                    arm,
                    vec![],
                ),
            ];
            let problem = loop_instrs_to_loop_problem(
                &vars,
                &init,
                &body,
                &[8, 8],
                &[false, false],
                &[],
                true,
            )
            .expect("must lower");
            let def = problem.back_edges[0]
                .definedness
                .as_ref()
                .unwrap_or_else(|| panic!("{name}: def present"));
            let mut conjuncts = Vec::new();
            split_and_for_test(def, &mut conjuncts);
            for c in &conjuncts {
                if let Cond::Cmp {
                    op: CmpOp::Le,
                    lhs,
                    rhs,
                    ..
                } = c
                {
                    // The stale-SSA def is `i ≤ 55` (Var-vs-Const); the correct term's
                    // lhs is the post-wrap/copy expression (containing constants or nested
                    // Add), not a bare `Var(0)`.
                    assert!(
                        !matches!(**lhs, ScalarExpr::Var(0))
                            || !matches!(**rhs, ScalarExpr::Const(_)),
                        "{name}: stale-SSA def `i ≤ 55` must not appear; got {c:?}",
                    );
                }
            }
        }
    }

    /// Regression: an `AddSat` inside a nested `if` must be recursively collected into `saturates`,
    /// otherwise the primed Interval row falls back to `xp_i` (no clamp) and the BII becomes looser.
    #[test]
    fn test_nested_if_addsat_saturates_collected() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        // while i < 255 {
        //   if i < 250 { if i < 245 { i := i +? 10 } else { i := i +? 5 } }
        // }
        let body = vec![
            LoopInstr::TestLe(0, 254),
            LoopInstr::If(
                Box::new(Cond::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(ScalarExpr::Var(0)),
                    rhs: Box::new(ScalarExpr::Const(BigInt::from(250))),
                    signed: false,
                }),
                vec![LoopInstr::If(
                    Box::new(Cond::Cmp {
                        op: CmpOp::Lt,
                        lhs: Box::new(ScalarExpr::Var(0)),
                        rhs: Box::new(ScalarExpr::Const(BigInt::from(245))),
                        signed: false,
                    }),
                    vec![LoopInstr::AddSat(0, 10)],
                    vec![LoopInstr::AddSat(0, 5)],
                )],
                vec![],
            ),
        ];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower");
        // Both nested AddSats must enter saturates (empty before the fix).
        assert!(
            problem.saturates.contains(&(0, 10)),
            "nested AddSat(0, 10) must be collected; got {:?}",
            problem.saturates
        );
        assert!(
            problem.saturates.contains(&(0, 5)),
            "nested AddSat(0, 5) must be collected; got {:?}",
            problem.saturates
        );
        // No duplicates (collect_saturates deduplicates).
        assert_eq!(
            problem
                .saturates
                .iter()
                .filter(|(i, c)| *i == 0 && *c == 10)
                .count(),
            1,
            "duplicate (0, 10) entries"
        );

        // End-to-end z3: the template must generate Clamp rows (BiiTemplate::with_saturates
        // driven by problem.saturates).
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_nested_if_addsat_saturates_collected");
            return;
        }
        let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, false)
            .expect_proven("must synthesize");
        let has_clamp = tpl
            .rows
            .iter()
            .any(|r| matches!(r.kind, crate::hir::bii::RowKind::Clamp(_, _)));
        assert!(
            has_clamp,
            "nested AddSat must produce at least one Clamp row in the template"
        );
    }

    /// Test helper: split an And chain (not depending on the private split_and).
    fn split_and_for_test(c: &Cond, out: &mut Vec<Cond>) {
        match c {
            Cond::And(a, b) => {
                split_and_for_test(a, out);
                split_and_for_test(b, out);
            }
            _ => out.push(c.clone()),
        }
    }

    /// Test helper: whether a Cond contains a Saturate expression.
    fn contains_saturate_expr_in_cond(c: &Cond) -> bool {
        match c {
            Cond::Cmp { lhs, rhs, .. } => contains_saturate(lhs) || contains_saturate(rhs),
            Cond::And(a, b) | Cond::Or(a, b) => {
                contains_saturate_expr_in_cond(a) || contains_saturate_expr_in_cond(b)
            }
            Cond::Not(a) => contains_saturate_expr_in_cond(a),
            Cond::True | Cond::False => false,
        }
    }

    /// A saturating loop synthesizes and verifies —
    /// `i := 0; while i < 6 { i := i +? 1 }` (never clamps on this
    /// range; the Interval row converges to [0, 6]).
    #[test]
    fn test_saturate_synthesize_verify() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_saturate_synthesize_verify");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddSat(0, 1)];
        let bw = vec![8u8];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "saturate template must verify (use_bv={use_bv})"
            );
            // The loop variable's Interval row is [0, 6] (never clamps).
            assert_eq!(tpl.rows[0].ub, BigInt::from(6));
        }
    }

    /// A loop that CLAMPS — `i := 250; while i < 255 {
    /// i := i +? 10 }` — the successor clamps to 255 (UInt<8> MAX), so
    /// the BII must include the clamped value.
    #[test]
    fn test_saturate_clamp_boundary() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_saturate_clamp_boundary");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 250)];
        let body = vec![LoopInstr::TestLe(0, 254), LoopInstr::AddSat(0, 10)];
        let bw = vec![8u8];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "clamp-boundary template must verify (use_bv={use_bv})"
            );
            // i=250 → clamp(260) = 255: the Interval row includes 255.
            assert_eq!(tpl.rows[0].ub, BigInt::from(255));
        }
    }

    /// Oracle — a saturating loop's synthesized
    /// template passes enumeration (the Clamp row evaluates the clamped
    /// successor).
    #[test]
    fn test_oracle_saturate() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_oracle_saturate");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        // UInt<4> — never clamps on this range (the oracle's `next`
        // evaluation is the mathematical addition, equal to the clamp
        // here): i := 0; while i < 6 { i := i +? 1 }.
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddSat(0, 1)];
        let bw = vec![4u8]; // small width: 16 states per variable.
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, false)
            .expect_proven("must synthesize");
        assert!(
            enumerate_verify(&problem, &tpl),
            "saturating-loop template must pass enumeration"
        );
    }

    /// Differential test: the old LoopInstr path (`synthesize_bitwise_bii`)
    /// vs the new BiiLoopProblem path (`synthesize_problem_bii`) synthesize
    /// the same BII. LIA and BV modes; `BiiTemplate` is `PartialEq`, so
    /// compare directly.
    #[test]
    fn test_differential_old_vs_problem_path() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_differential_old_vs_problem_path");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        // Guard `i < 6` → `i ≤ 5`; body `i := i + 1`.
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let bw = vec![8u8];
        for use_bv in [false, true] {
            let tpl_old = crate::hir::bii::synthesize_bitwise_bii(
                &solver,
                &vars,
                &init,
                &body,
                &bw,
                &[false],
                512,
                use_bv,
            )
            .expect_proven("old path must synthesize");
            let problem =
                loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
                    .expect("must lower");
            let tpl_new = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("problem path must synthesize");
            assert_eq!(
                tpl_old, tpl_new,
                "old and problem paths must agree (use_bv={use_bv})"
            );
            assert_eq!(tpl_new.rows[0].ub, BigInt::from(6));
        }
    }

    /// Differential test (BV wrap): `x := 255; while x ≤ 255 { x := x + 1 }`.
    #[test]
    fn test_differential_wrap_bv() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_differential_wrap_bv");
            return;
        }
        let vars = vec![Symbol::intern("x")];
        let init = vec![LoopInstr::ConstVar(0, 255)];
        let body = vec![LoopInstr::TestLe(0, 255), LoopInstr::AddVar(0, 1)];
        let bw = vec![8u8];
        let tpl_old = crate::hir::bii::synthesize_bitwise_bii(
            &solver,
            &vars,
            &init,
            &body,
            &bw,
            &[false],
            512,
            true,
        )
        .expect_proven("old path must synthesize");
        // Wrap loop: arithmetic is total (`+%`) — no trap definedness.
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], false)
            .expect("must lower");
        let tpl_new = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, true)
            .expect_proven("problem path must synthesize");
        assert_eq!(tpl_old, tpl_new, "wrap BV paths must agree");
    }

    /// Independent verifier: synthesized results (good templates)
    /// verify; templates with injected bad bounds must be rejected.
    #[test]
    fn test_verify_template_against_problem() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_verify_template_against_problem");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let bw = vec![8u8];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            // Good template: the synthesis result (BII [0, 6]) must verify.
            let tpl_good = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl_good, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Verified
                ),
                "synthesized template must verify (use_bv={use_bv})"
            );
            // Bad template: upper bound 3 ([0,3] is not inductive: i=3 →
            // i'=4 escapes).
            let mut tpl_bad = tpl_good.clone();
            tpl_bad.rows[0].ub = BigInt::from(3);
            assert!(
                matches!(
                    crate::hir::bii::verify_template_against_problem(
                        &solver, &problem, &tpl_bad, use_bv
                    ),
                    crate::hir::bii::VerifyOutcome::Counterexample
                ),
                "broken template must yield a counterexample (use_bv={use_bv})"
            );
        }
    }

    // ── oracle: small-width enumeration (finite-state oracle) ──────────

    use num_traits::ToPrimitive as _;

    /// Evaluate a `ScalarExpr` (mathematical integers; supported shapes).
    fn eval_expr(e: &ScalarExpr, state: &[i128]) -> Option<i128> {
        match e {
            ScalarExpr::Var(i) => state.get(*i).copied(),
            ScalarExpr::Const(c) => c.to_i128(),
            ScalarExpr::Add(l, r, sem) => {
                let lv = eval_expr(l, state)?;
                let rv = eval_expr(r, state)?;
                Some(match sem {
                    crate::hir::loop_ir::ArithSem::Saturate => {
                        // Clamp to i128 range (oracle uses mathematical
                        // integers; the actual clamp bounds come from the
                        // row's bw/signed).
                        lv.saturating_add(rv)
                    }
                    _ => lv + rv,
                })
            }
            ScalarExpr::Sub(l, r, sem) => {
                let lv = eval_expr(l, state)?;
                let rv = eval_expr(r, state)?;
                Some(match sem {
                    crate::hir::loop_ir::ArithSem::Saturate => lv.saturating_sub(rv),
                    _ => lv - rv,
                })
            }
            ScalarExpr::Mul(l, r, sem) => {
                let lv = eval_expr(l, state)?;
                let rv = eval_expr(r, state)?;
                Some(match sem {
                    crate::hir::loop_ir::ArithSem::Saturate => lv.saturating_mul(rv),
                    _ => lv * rv,
                })
            }
            ScalarExpr::Ite(c, t, f) => {
                if eval_cond(c, state)? {
                    eval_expr(t, state)
                } else {
                    eval_expr(f, state)
                }
            }
        }
    }

    /// Evaluate a `Cond`.
    fn eval_cond(c: &Cond, state: &[i128]) -> Option<bool> {
        match c {
            Cond::True => Some(true),
            Cond::False => Some(false),
            Cond::Cmp { op, lhs, rhs, .. } => {
                let l = eval_expr(lhs, state)?;
                let r = eval_expr(rhs, state)?;
                Some(match op {
                    CmpOp::Lt => l < r,
                    CmpOp::Le => l <= r,
                    CmpOp::Gt => l > r,
                    CmpOp::Ge => l >= r,
                    CmpOp::Eq => l == r,
                    CmpOp::Neq => l != r,
                })
            }
            Cond::And(a, b) => Some(eval_cond(a, state)? && eval_cond(b, state)?),
            Cond::Or(a, b) => Some(eval_cond(a, state)? || eval_cond(b, state)?),
            Cond::Not(a) => Some(!eval_cond(a, state)?),
        }
    }

    /// Template-row expression value `f_r(X)` (mathematical integers).
    fn eval_row(row: &crate::hir::bii::BiiRow, state: &[i128]) -> Option<i128> {
        use crate::hir::bii::RowKind;
        match row.kind {
            RowKind::Interval(i) => state.get(i).copied(),
            RowKind::Diff(i, j) => Some(state.get(i)? - state.get(j)?),
            RowKind::Sum(i, j) => Some(state.get(i)? + state.get(j)?),
            RowKind::Support3(i, j, k, sj, sk) => {
                let v_i = *state.get(i)?;
                let v_j = if sj { *state.get(j)? } else { -*state.get(j)? };
                let v_k = if sk { *state.get(k)? } else { -*state.get(k)? };
                Some(v_i + v_j + v_k)
            }
            // The clamped successor `clamp(x_i + c)`.
            RowKind::Clamp(i, c) => {
                let v = *state.get(i)? + c as i128;
                let (lo, hi) = if row.signed {
                    let half = 1i128 << (row.bw as usize - 1);
                    (-half, half - 1)
                } else {
                    (0i128, (1i128 << row.bw as usize) - 1)
                };
                Some(v.clamp(lo, hi))
            }
        }
    }

    /// Template membership: `⋀_r lb_r ≤ f_r(X) ≤ ub_r`.
    fn in_invariant(tpl: &crate::hir::bii::BiiTemplate, state: &[i128]) -> bool {
        tpl.rows.iter().all(|row| match eval_row(row, state) {
            Some(v) => {
                let v_big = BigInt::from(v);
                row.lb <= v_big && v_big <= row.ub
            }
            None => false,
        })
    }

    /// Init condition: `⋀_i x_i = init_i`.
    fn init_holds(problem: &BiiLoopProblem, state: &[i128]) -> bool {
        problem
            .init
            .iter()
            .enumerate()
            .all(|(i, e)| match eval_expr(e, state) {
                Some(v) => state.get(i) == Some(&v),
                None => false,
            })
    }

    /// Single-state check: `Init ⇒ Inv` and (inside Inv)
    /// `Inv ∧ guard ∧ def ⇒ Inv'`.
    fn check_state(
        problem: &BiiLoopProblem,
        tpl: &crate::hir::bii::BiiTemplate,
        state: &[i128],
    ) -> bool {
        if init_holds(problem, state) && !in_invariant(tpl, state) {
            return false; // Init ⇒ Inv counterexample.
        }
        if in_invariant(tpl, state) {
            // The loop-header guard (G) is the implicit premise of every
            // back edge (induction: A(X) ∧ G(X) ∧ edge(X,X') ⇒ A(X')).
            // If the guard fails, the body does not run — no successor
            // to check for this state.
            if !eval_cond(&problem.loop_guard, state).unwrap_or(false) {
                return true;
            }
            for edge in &problem.back_edges {
                if edge.kind != EdgeKind::Back {
                    continue;
                }
                if let Some(g) = &edge.guard {
                    if !eval_cond(g, state).unwrap_or(false) {
                        continue;
                    }
                }
                if let Some(d) = &edge.definedness {
                    if !eval_cond(d, state).unwrap_or(false) {
                        continue;
                    }
                }
                // Apply the edge: next_values updates vars (params stay
                // unchanged).
                let mut next = state.to_vec();
                for (i, e) in edge.next_values.iter().enumerate() {
                    match eval_expr(e, state) {
                        Some(v) => next[i] = v,
                        None => return false,
                    }
                }
                if !in_invariant(tpl, &next) {
                    return false; // Inv ∧ edge ⇒ Inv' counterexample.
                }
            }
        }
        true
    }

    /// Enumerate all states (0..2^bw−1 per variable, small widths) and
    /// check the template is an inductive invariant.
    fn enumerate_verify(problem: &BiiLoopProblem, tpl: &crate::hir::bii::BiiTemplate) -> bool {
        let n_total = problem.vars.len() + problem.params.len();
        let widths: Vec<u32> = problem
            .vars
            .iter()
            .chain(problem.params.iter())
            .map(|v| v.bw as u32)
            .collect();
        fn rec(
            problem: &BiiLoopProblem,
            tpl: &crate::hir::bii::BiiTemplate,
            widths: &[u32],
            state: &mut [i128],
            idx: usize,
        ) -> bool {
            if idx == widths.len() {
                return check_state(problem, tpl, state);
            }
            let max = (1i128 << widths[idx]) - 1;
            for v in 0..=max {
                state[idx] = v;
                if !rec(problem, tpl, widths, state, idx + 1) {
                    return false;
                }
            }
            true
        }
        rec(problem, tpl, &widths, &mut vec![0i128; n_total], 0)
    }

    /// oracle: synthesized templates pass enumeration; injected bad bounds
    /// must be rejected. LIA and BV modes.
    #[test]
    fn test_oracle_enumerate_verify() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_oracle_enumerate_verify");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let bw = vec![4u8]; // small width: 16 states per variable.
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        for use_bv in [false, true] {
            let tpl_good = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, use_bv)
                .expect_proven("must synthesize");
            assert!(
                enumerate_verify(&problem, &tpl_good),
                "synthesized template must pass enumeration (use_bv={use_bv})"
            );
            // Bad template: upper bound 3 (i=3 → i'=4 escapes; enumeration
            // must catch it).
            let mut tpl_bad = tpl_good.clone();
            tpl_bad.rows[0].ub = BigInt::from(3);
            assert!(
                !enumerate_verify(&problem, &tpl_bad),
                "broken template must fail enumeration (use_bv={use_bv})"
            );
        }
    }

    /// oracle: descending loop `i := 5; while i > 0 { i := i - 1 }`
    /// (bw=4). The BII includes the exit successor (i=1 → i'=0 must be in
    /// the invariant); enumeration passes.
    #[test]
    fn test_oracle_descending() {
        let solver = crate::hir::smt::SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_oracle_descending");
            return;
        }
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 5)];
        let body = vec![LoopInstr::TestGe(0, 1), LoopInstr::AddVar(0, -1)];
        let bw = vec![4u8];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &bw, &[false], &[], true)
            .expect("must lower");
        let tpl = crate::hir::bii::synthesize_problem_bii(&solver, &problem, 512, false)
            .expect_proven("must synthesize");
        assert!(
            enumerate_verify(&problem, &tpl),
            "descending-loop template must pass enumeration"
        );
    }

    /// `loop_instrs_to_loop_problem` sets `post: None`; `exit_edges` contains one Exit edge.
    #[test]
    fn test_problem_post_none_and_exit_edge() {
        let vars = vec![Symbol::intern("i")];
        let init = vec![LoopInstr::ConstVar(0, 0)];
        let body = vec![LoopInstr::TestLe(0, 5), LoopInstr::AddVar(0, 1)];
        let problem = loop_instrs_to_loop_problem(&vars, &init, &body, &[8], &[false], &[], true)
            .expect("must lower");
        assert!(problem.post.is_none(), "lowering must set post: None");
        assert_eq!(problem.exit_edges.len(), 1);
        assert_eq!(problem.exit_edges[0].kind, EdgeKind::Exit);
        assert_eq!(problem.exit_edges[0].next_values.len(), 1);
    }
}
