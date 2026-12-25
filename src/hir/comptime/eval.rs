use crate::ast::FileId;
use crate::ast::IntLit;
use crate::diagnostics::DiagCtxt;
use crate::diagnostics::kind::{ComptimeReason, maybe_span};
use crate::hir::hir::{HirExpr, HirMatchArm, HirPattern, HirProgram, HirStmt};
use crate::hir::symbol::SymbolTable;
use crate::hir::types::{TypeContext, TypeData, TypeId};
use crate::symbol::Symbol;
use std::borrow::Cow;

use super::error::ComptimeError;
use super::value::{ComptimeValue, SlotId};

use crate::ast::JoinExact;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;

/// A registered comptime function: (parameter_names, body_statements).
/// The body is wrapped in `Arc` to avoid deep-cloning the AST on every call.
type ComptimeFn<'input> = (Vec<Symbol>, Arc<[HirStmt<'input>]>);

/// Compute the representable range for a signed integer of `bits` width.
fn signed_range(bits: u32) -> (i128, i128) {
    if bits == 0 {
        (0, 0)
    } else if bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        let max = (1i128 << (bits - 1)) - 1;
        let min = -(1i128 << (bits - 1));
        (min, max)
    }
}

/// Compute the representable range for an unsigned integer of `bits` width.
fn unsigned_range(bits: u32) -> (i128, i128) {
    if bits >= 128 {
        (0, i128::MAX)
    } else if bits == 127 {
        (0, i128::MAX)
    } else {
        let max = ((1u128 << bits) - 1) as i128;
        (0, max)
    }
}

/// Apply the overflow policy to `result` given the type's representable range.
/// Returns the corrected value, or `Overflow` error if the policy is `Trap`.
fn apply_overflow_policy<'input>(
    result: i128,
    min: i128,
    max: i128,
    policy: &crate::ast::OverflowPolicy,
) -> Result<i128, ComptimeError> {
    if result >= min && result <= max {
        return Ok(result);
    }
    match policy {
        crate::ast::OverflowPolicy::Wrap => {
            // Two's complement wrapping within [min, max].
            let range = max.wrapping_sub(min).wrapping_add(1);
            if range == 0 {
                return Ok(result);
            }
            Ok(result
                .wrapping_sub(min)
                .wrapping_rem_euclid(range)
                .wrapping_add(min))
        }
        crate::ast::OverflowPolicy::Saturate => {
            if result < min {
                Ok(min)
            } else {
                Ok(max)
            }
        }
        // `Ieee` is a FLOAT opt-in; an integer hitting it is a
        // misconfiguration — trap is the safest behavior.
        crate::ast::OverflowPolicy::Trap | crate::ast::OverflowPolicy::Ieee => {
            Err(ComptimeError::Overflow)
        }
    }
}

/// Check `result` against the type's bit width and overflow policy.
/// Returns the (possibly adjusted) value, or `Overflow` if the policy is `Trap`.
/// SYNTAX.md:346 — comptime float ops use IEEE 754 semantics on the host
/// FPU and CHECK the anomaly flags (FE_OVERFLOW / FE_INVALID /
/// FE_DIVBYZERO): a flagged result (overflow → ±inf, or NaN) is a
/// COMPILE ERROR.
fn checked_float<'input>(r: f64, op: &str) -> Result<f64, ComptimeError> {
    if r.is_finite() {
        Ok(r)
    } else if r.is_infinite() {
        Err(ComptimeError::AssertionFailed(format!(
            "{op} overflowed (IEEE 754 → ±∞) — SYNTAX.md float default is `trap`"
        )))
    } else {
        Err(ComptimeError::AssertionFailed(format!(
            "{op} produced NaN (IEEE 754 invalid operation) — SYNTAX.md float default is `trap`"
        )))
    }
}

/// Round a float result to the target type's IEEE width before checking for
/// overflow/NaN.  `Float<32>` operations must be computed at f32 precision to
/// match the runtime representation instead of silently retaining f64 precision.
fn checked_float_typed<'input>(
    r: f64,
    op: &str,
    ty: TypeId,
    ctx: &TypeContext<'input>,
) -> Result<f64, ComptimeError> {
    let rounded = if ty == TypeId::NONE {
        r
    } else {
        match ctx.get(ty) {
            crate::hir::types::TypeData::Float { bits: 32 } => r as f32 as f64,
            _ => r,
        }
    };
    checked_float(rounded, op)
}

fn check_range<'input>(
    result: i128,
    ty: TypeId,
    ctx: &TypeContext<'input>,
) -> Result<i128, ComptimeError> {
    match ctx.get(ty) {
        crate::hir::types::TypeData::Int {
            bits,
            overflow_policy,
            ..
        } => {
            let (min, max) = signed_range(*bits);
            apply_overflow_policy(result, min, max, overflow_policy)
        }
        crate::hir::types::TypeData::UInt {
            bits,
            overflow_policy,
            ..
        } => {
            let (min, max) = unsigned_range(*bits);
            apply_overflow_policy(result, min, max, overflow_policy)
        }
        // During comptime evaluation within type checking, the result type
        // may still be an un-resolved InferVar (e.g. TypeVariableKind::Numeric
        // from a BinaryOp).  Skip range checking in that case — the type
        // checker will resolve it later and catch any mismatches.
        crate::hir::types::TypeData::InferVar { .. } => Ok(result),
        _ => Err(ComptimeError::Internal(format!(
            "check_range called on non-integer type: {:?}",
            ctx.get(ty)
        ))),
    }
}

/// Static payload field name to avoid allocation on every enum construction.
pub(crate) const PAYLOAD_FIELD: &str = "payload";

/// Lazy-growing cache for tuple field names (e.g. `_0`, `_1`, …, `_N`).
/// Avoids the `format!` allocation for indices ≥ 64 by memoizing each name
/// on first access.  Thread-safe via `OnceLock<Mutex<Vec<Symbol>>>`; the
/// lock is held only on cache misses, so repeated lookups of the same index
/// are lock-free reads after the first miss.
fn tuple_field_name(i: usize) -> Symbol {
    // Fast path: pre-computed for indices 0–63 (common case for small tuples).
    const PREFIX: [&str; 64] = [
        "_0", "_1", "_2", "_3", "_4", "_5", "_6", "_7", "_8", "_9", "_10", "_11", "_12", "_13",
        "_14", "_15", "_16", "_17", "_18", "_19", "_20", "_21", "_22", "_23", "_24", "_25", "_26",
        "_27", "_28", "_29", "_30", "_31", "_32", "_33", "_34", "_35", "_36", "_37", "_38", "_39",
        "_40", "_41", "_42", "_43", "_44", "_45", "_46", "_47", "_48", "_49", "_50", "_51", "_52",
        "_53", "_54", "_55", "_56", "_57", "_58", "_59", "_60", "_61", "_62", "_63",
    ];
    if i < 64 {
        return Symbol::intern(PREFIX[i]);
    }
    // Slow path: lazily-grown cache for large indices.
    static CACHE: OnceLock<Mutex<Vec<Symbol>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = cache.lock().unwrap();
    if i < guard.len() {
        return guard[i];
    }
    let name = Symbol::intern(&format!("_{}", i));
    guard.push(name);
    name
}

/// Lazy-growing cache for array field names (e.g. `[0]`, `[1]`, …, `[N]`).
/// Same design as `tuple_field_name`.
fn array_field_name(i: usize) -> Symbol {
    // Fast path: pre-computed for indices 0–63.
    const PREFIX: [&str; 64] = [
        "[0]", "[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]", "[8]", "[9]", "[10]", "[11]",
        "[12]", "[13]", "[14]", "[15]", "[16]", "[17]", "[18]", "[19]", "[20]", "[21]", "[22]",
        "[23]", "[24]", "[25]", "[26]", "[27]", "[28]", "[29]", "[30]", "[31]", "[32]", "[33]",
        "[34]", "[35]", "[36]", "[37]", "[38]", "[39]", "[40]", "[41]", "[42]", "[43]", "[44]",
        "[45]", "[46]", "[47]", "[48]", "[49]", "[50]", "[51]", "[52]", "[53]", "[54]", "[55]",
        "[56]", "[57]", "[58]", "[59]", "[60]", "[61]", "[62]", "[63]",
    ];
    if i < 64 {
        return Symbol::intern(PREFIX[i]);
    }
    // Slow path: lazily-grown cache for large indices.
    static CACHE: OnceLock<Mutex<Vec<Symbol>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = cache.lock().unwrap();
    if i < guard.len() {
        return guard[i];
    }
    let name = Symbol::intern(&format!("[{}]", i));
    guard.push(name);
    name
}

/// Check if a block's statements are all pure expressions (no side effects).
/// Used to refine `is_pure_expr` for `Block` and `If` branches.
fn is_pure_block<'input>(stmts: &[HirStmt<'input>]) -> bool {
    stmts.iter().all(|stmt| match stmt {
        HirStmt::Expression(expr) => is_pure_expr(expr),
        // VariableDef, Assign, While, and other statement kinds have side effects.
        _ => false,
    })
}

/// Check if a HirExpr<'input> is a pure computation with no side effects.
/// Pure expressions can be evaluated and discarded without affecting state.
fn is_pure_expr<'input>(expr: &HirExpr<'input>) -> bool {
    match expr {
        HirExpr::Literal(..) => true,
        HirExpr::BinaryOp {
            op, left, right, ..
        } => {
            // Division and modulo can trigger DivisionByZero comptime errors,
            // which is a side effect — marking them impure prevents the
            // misleading "this computation has no effect" warning when a
            // division-by-zero error follows immediately after.
            // Also recursively check sub-expressions so that e.g.
            // `(1 / 0) + 1` is not falsely marked as pure.
            !matches!(op, crate::ast::BinOp::Div | crate::ast::BinOp::Rem)
                && is_pure_expr(left)
                && is_pure_expr(right)
        }
        HirExpr::UnaryOp { op, expr, .. } => {
            // Ref/RefMut, Deref, etc. have side effects (capturing/accessing state).
            matches!(op, crate::ast::UnaryOp::Not | crate::ast::UnaryOp::Neg) && is_pure_expr(expr)
        }
        HirExpr::Block(stmts, ..) => is_pure_block(stmts),
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            is_pure_expr(cond)
                && is_pure_block(then_branch)
                && else_branch.as_ref().map_or(true, |b| is_pure_block(b))
        }
        HirExpr::Tuple(elems, _, _) => elems.iter().all(is_pure_expr),
        HirExpr::Array(elems, _, _) => elems.iter().all(is_pure_expr),
        HirExpr::StructLit { fields, .. } => fields.iter().all(|(_, e)| is_pure_expr(e)),
        HirExpr::EnumLit { payload, .. } => {
            payload.as_deref().map_or(true, is_pure_expr)
        }
        HirExpr::TypeInfo(..) => true,
        HirExpr::LayoutOf(..) => true,
        HirExpr::CompileError(..) => true,
        HirExpr::TypeAnnotated { expr, .. } => is_pure_expr(expr),
        HirExpr::Cast { expr, .. } => is_pure_expr(expr),
        _ => false,
    }
}

/// Apply a binary operator to two already-evaluated comptime values.
/// Used by compound assignment; mirrors the evaluator's binary-op semantics.
fn apply_binop_values<'input>(
    ctx: &TypeContext<'input>,
    l: ComptimeValue<'input>,
    r: ComptimeValue<'input>,
    op: crate::ast::BinOp,
    ty: TypeId,
) -> Result<ComptimeValue<'input>, ComptimeError> {
    use crate::ast::BinOp;
    match (l, r, op) {
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Add) => {
            let result = a.checked_add(b).ok_or(ComptimeError::Overflow)?;
            check_range(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Sub) => {
            let result = a.checked_sub(b).ok_or(ComptimeError::Overflow)?;
            check_range(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Mul) => {
            let result = a.checked_mul(b).ok_or(ComptimeError::Overflow)?;
            check_range(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Div) => {
            if b == 0 {
                Err(ComptimeError::DivisionByZero)
            } else if a == i128::MIN && b == -1 {
                Err(ComptimeError::Overflow)
            } else {
                check_range(a / b, ty, ctx).map(ComptimeValue::Int)
            }
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Rem) => {
            if b == 0 {
                Err(ComptimeError::DivisionByZero)
            } else if a == i128::MIN && b == -1 {
                Err(ComptimeError::Overflow)
            } else {
                check_range(a % b, ty, ctx).map(ComptimeValue::Int)
            }
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::BitAnd) => {
            check_range(a & b, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::BitOr) => {
            check_range(a | b, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::BitXor) => {
            check_range(a ^ b, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Shl) => {
            if !(0..128).contains(&b) {
                return Err(ComptimeError::Overflow);
            }
            check_range(a << (b as u32), ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::Shr) => {
            if !(0..128).contains(&b) {
                return Err(ComptimeError::Overflow);
            }
            check_range(a >> (b as u32), ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::AddWrap) => {
            check_range(a.wrapping_add(b), ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::SubWrap) => {
            check_range(a.wrapping_sub(b), ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::MulWrap) => {
            check_range(a.wrapping_mul(b), ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::AddSaturate) => {
            let result = a.checked_add(b).unwrap_or(if b >= 0 { i128::MAX } else { i128::MIN });
            clamp_saturating(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), BinOp::SubSaturate) => {
            let result = a.checked_sub(b).unwrap_or(if b >= 0 { i128::MIN } else { i128::MAX });
            clamp_saturating(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Int(a), ComptimeValue::Int(b), op @ (BinOp::AddTrap | BinOp::SubTrap | BinOp::MulTrap)) => {
            let result = match op {
                BinOp::AddTrap => a.checked_add(b).ok_or(ComptimeError::Overflow)?,
                BinOp::SubTrap => a.checked_sub(b).ok_or(ComptimeError::Overflow)?,
                _ => a.checked_mul(b).ok_or(ComptimeError::Overflow)?,
            };
            check_range(result, ty, ctx).map(ComptimeValue::Int)
        }
        (ComptimeValue::Float(a), ComptimeValue::Float(b), BinOp::Add) => Ok(
            ComptimeValue::Float(checked_float_typed(a + b, "comptime float addition", ty, ctx)?),
        ),
        (ComptimeValue::Float(a), ComptimeValue::Float(b), BinOp::Sub) => Ok(
            ComptimeValue::Float(checked_float_typed(a - b, "comptime float subtraction", ty, ctx)?),
        ),
        (ComptimeValue::Float(a), ComptimeValue::Float(b), BinOp::Mul) => {
            Ok(ComptimeValue::Float(checked_float_typed(
                a * b,
                "comptime float multiplication",
                ty,
                ctx,
            )?))
        }
        (ComptimeValue::Float(a), ComptimeValue::Float(b), BinOp::Div) => Ok(
            ComptimeValue::Float(checked_float_typed(a / b, "comptime float division", ty, ctx)?),
        ),
        (ComptimeValue::String(a), ComptimeValue::String(b), BinOp::Add) => {
            let mut result = String::with_capacity(a.len() + b.len());
            result.push_str(&a);
            result.push_str(&b);
            Ok(ComptimeValue::String(Arc::from(result)))
        }
        _ => Err(ComptimeError::type_error("unsupported compound assignment operation")),
    }
}

/// Clamp an integer result to the target type's representable range for
/// saturating compound assignment.
fn clamp_saturating<'input>(
    result: i128,
    ty: TypeId,
    ctx: &TypeContext<'input>,
) -> Result<i128, ComptimeError> {
    let (min, max) = match ctx.get(ty) {
        crate::hir::types::TypeData::Int { bits, .. } => signed_range(*bits),
        crate::hir::types::TypeData::UInt { bits, .. } => unsigned_range(*bits),
        crate::hir::types::TypeData::InferVar { .. } => return Ok(result),
        _ => return Ok(result),
    };
    Ok(result.clamp(min, max))
}

const MAX_CALL_DEPTH: usize = 512;

#[derive(Clone, Copy)]
enum PlaceStep {
    Field(Symbol),
    Index(usize),
}

/// Evaluation context for comptime blocks.
/// Tracks step budget and provides expression evaluation.
pub struct ComptimeEvalContext<'a, 'src, 'input> {
    ctx: &'a mut TypeContext<'input>,
    diag: &'a mut DiagCtxt<'src>,
    steps: usize,
    step_limit: usize,
    /// Estimated memory used by comptime values (in bytes).
    pub(crate) memory_used: usize,
    /// Maximum memory allowed for comptime evaluation (in bytes).
    memory_limit: usize,
    /// The HIR program, used to lookup comptime function definitions.
    /// Optional because the HirProgram<'input> is not available during type checking
    /// (it is the output of check_program).  Will be populated when comptime
    /// function calls are implemented.
    hir_program: Option<&'a HirProgram<'input>>,
    /// The symbol table, used for name resolution.
    symbols: &'a SymbolTable<'input>,
    /// Variable storage: each comptime variable gets a unique `SlotId`.
    /// The slot ID stays the same for the lifetime of the binding, so pointers
    /// (which hold `SlotId`) are immune to variable shadowing.
    pub variables: HashMap<SlotId, ComptimeValue<'input>>,
    /// Maps variable name → current slot ID for name-based lookups (e.g. `Ident`).
    /// When a `VariableDef` shadows an outer variable, this is updated to point
    /// to the new slot; the old slot remains in `variables` until the scope exits.
    pub cur_slot: HashMap<Symbol, SlotId>,
    /// Monotonic counter for allocating unique `SlotId` values.
    next_slot: u32,
    /// Registry of comptime functions: name → (param_names, body).
    /// Populated by the checker as it encounters comptime function definitions.
    fn_registry: HashMap<Symbol, ComptimeFn<'input>>,
    /// Call stack for comptime traceback.
    /// Each entry is (function_name, reason, span).
    call_stack: Vec<(Symbol, ComptimeReason, crate::ast::Span)>,
    /// Outer context traceback from the checker's region_tree.
    /// Populated at creation time with comptime block/fn context.
    outer_traceback: Vec<(ComptimeReason, Option<crate::ast::Span>)>,
    /// Source text for converting byte offsets to line:column in tracebacks.
    source: Option<&'src str>,
    /// `--enable-experimental`: when set, `layout_of!(Int<N>)` /
    /// `layout_of!(UInt<N>)` accept widths up to 128 (SYNTAX.md §Types:
    /// "1..64 (up to 128 with `--enable-experimental`)").  Set by the
    /// checker via [`Self::with_experimental`].
    pub enable_experimental: bool,
    /// Whether the current comptime block is `@trusted`, granting access to
    /// `@trusted` functions and `unsafe` operations during comptime evaluation.
    allow_trusted: bool,
    /// When set, records the name → original `SlotId` of any variable that is
    /// shadowed via `VariableDef` (not `Assign`) inside a scoped block
    /// (e.g. while body).  After the block exits, `cur_slot` is restored to
    /// point to the original slot ID for each shadowed name, so that subsequent
    /// name-based lookups (e.g. `i = i + 1`) find the outer binding again.
    /// Using a HashMap means only the slot IDs of actually-shadowed variables
    /// are stored — O(k) instead of O(n) per iteration.
    scope_shadows: Vec<HashMap<Symbol, SlotId>>,
    /// A `return` reached inside a comptime function body.  The value unwinds out of the enclosing
    /// block — and out of a loop — instead of letting the remaining statements run; the call site
    /// consumes it.  `None` means "no return seen".
    returning: Option<ComptimeValue<'input>>,
}

/// Compose a comptime traceback: the checker's outer frames first, then the inner call stack (most
/// recent first), pushed straight into the bounded window as they arrive.
///
/// Free rather than a method so the ordering contract is testable without building a sandbox, a type
/// context and a diagnostics sink — none of which bear on "outer before inner, oldest to most
/// recent".  Pushing on arrival is the point: materialising a `Vec` first would retain O(depth) frames
/// for the length of the call, which a depth-10⁷ recursion turns into hundreds of megabytes.
pub(crate) fn compose_traceback(
    outer: &[(ComptimeReason, Option<crate::ast::Span>)],
    inner: impl IntoIterator<Item = (ComptimeReason, Option<crate::ast::Span>)>,
) -> crate::diagnostics::kind::Traceback {
    outer.iter().copied().chain(inner).collect()
}

impl<'a, 'src, 'input> ComptimeEvalContext<'a, 'src, 'input> {
    pub fn new(
        ctx: &'a mut TypeContext<'input>,
        symbols: &'a SymbolTable<'input>,
        diag: &'a mut DiagCtxt<'src>,
    ) -> Self {
        Self::new_with_source(ctx, symbols, diag, Vec::new(), None)
    }

    pub fn new_with_source(
        ctx: &'a mut TypeContext<'input>,
        symbols: &'a SymbolTable<'input>,
        diag: &'a mut DiagCtxt<'src>,
        outer_traceback: Vec<(ComptimeReason, Option<crate::ast::Span>)>,
        source: Option<&'src str>,
    ) -> Self {
        ComptimeEvalContext {
            ctx,
            diag,
            symbols,
            hir_program: None,
            steps: 0,
            step_limit: 10_000,
            memory_used: 0,
            memory_limit: 10 * 1024 * 1024,
            variables: HashMap::new(),
            cur_slot: HashMap::new(),
            next_slot: 0,
            fn_registry: HashMap::new(),
            call_stack: Vec::new(),
            outer_traceback,
            source,
            enable_experimental: false,
            allow_trusted: false,
            scope_shadows: Vec::new(),
            returning: None,
        }
    }

    /// `--enable-experimental` (see the field docs).  Chainable so the
    /// checker's construction sites stay one expression.
    pub fn with_experimental(mut self, enabled: bool) -> Self {
        self.enable_experimental = enabled;
        self
    }

    /// Set whether the current comptime block is `@trusted`.
    /// When `true`, the evaluator allows calls to `@trusted` functions
    /// and `unsafe` operations during comptime evaluation.
    pub fn set_trusted(&mut self, trusted: bool) {
        self.allow_trusted = trusted;
    }

    /// Register a comptime function so it can be called from within comptime blocks.
    pub fn register_fn(&mut self, name: Symbol, params: Vec<Symbol>, body: Vec<HirStmt<'input>>) {
        self.fn_registry.insert(name, (params, Arc::from(body)));
    }

    /// Set a custom step limit (for testing).
    pub fn set_step_limit(&mut self, limit: usize) {
        self.step_limit = limit;
    }

    /// Set a custom memory limit in bytes (for testing).
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Allocate a new unique `SlotId` for a variable.
    pub fn allocate_slot(&mut self) -> SlotId {
        let id = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        SlotId(id)
    }

    /// Remove all variables whose slots were created at or after
    /// `next_slot_at_entry`, adjusting `memory_used` accordingly.
    /// Since `SlotId` is monotonic, this is O(m) where m = number of
    /// new slots — the set of "new" slots since that point is exactly
    /// `[next_slot_at_entry, self.next_slot)`.
    fn remove_new_slots_since(&mut self, next_slot_at_entry: u32) {
        for slot_id in next_slot_at_entry..self.next_slot {
            let slot = SlotId(slot_id);
            if let Some(val) = self.variables.remove(&slot) {
                self.memory_used = self.memory_used.saturating_sub(val.memory_size());
            }
        }
    }

    /// Install pattern bindings in a fresh scope; returns the slot watermark for
    /// [`Self::leave_pattern_scope`].
    ///
    /// Bindings shadow outer names for the visited region only and their slots are reclaimed afterwards —
    /// the same discipline `VariableDef` follows inside a scoped block. Both consumers (`match` arms and
    /// `if let` branches) go through this pair, so the scoping rule exists once.
    fn enter_pattern_scope(
        &mut self,
        bindings: Vec<(Symbol, ComptimeValue<'input>)>,
    ) -> Result<u32, ComptimeError> {
        let next_slot_at_entry = self.next_slot;
        self.scope_shadows.push(HashMap::new());
        let mut installed = Vec::with_capacity(bindings.len());
        for (name, value) in bindings {
            let slot = self.allocate_slot();
            if let Some(shadows) = self.scope_shadows.last_mut()
                && let Some(&old_slot) = self.cur_slot.get(&name)
            {
                shadows.entry(name).or_insert(old_slot);
            }
            self.cur_slot.insert(name, slot);
            if let Err(err) = self.track_variable_memory(None, &value) {
                self.cur_slot.remove(&name);
                self.leave_pattern_scope(next_slot_at_entry, installed);
                return Err(err);
            }
            self.variables.insert(slot, value);
            installed.push(name);
        }
        Ok(next_slot_at_entry)
    }

    /// Leave a pattern scope opened by [`Self::enter_pattern_scope`]: restore every
    /// shadowed slot (including names shadowed by variable definitions inside the
    /// scope), remove names whose slots were introduced by the scope, and reclaim
    /// their storage.
    fn leave_pattern_scope(&mut self, next_slot_at_entry: u32, _bound_names: Vec<Symbol>) {
        let shadows = self.scope_shadows.pop().unwrap_or_default();
        for (name, &old_slot) in &shadows {
            if self.variables.contains_key(&old_slot) {
                self.cur_slot.insert(*name, old_slot);
            } else {
                self.cur_slot.remove(name);
            }
        }
        self.cur_slot.retain(|_, slot| slot.0 < next_slot_at_entry);
        self.remove_new_slots_since(next_slot_at_entry);
    }

    /// Evaluate a statement block in a fresh lexical scope using the same
    /// shadow/watermark cleanup protocol as pattern bindings.
    fn eval_scoped_block(&mut self, stmts: &[HirStmt<'input>]) -> Result<ComptimeValue<'input>, ComptimeError> {
        let next_slot_at_entry = self.next_slot;
        self.scope_shadows.push(HashMap::new());
        let result = self.eval_block(stmts);
        self.leave_pattern_scope(next_slot_at_entry, Vec::new());
        result
    }

    /// Attempt to read a field/index chain directly from its root variable,
    /// cloning only the selected final value instead of deep-cloning the whole
    /// aggregate at every access.  Falls back to the general evaluator when
    /// the chain is not a simple lvalue path.
    fn try_lookup_place_value(
        &mut self,
        expr: &HirExpr<'input>,
    ) -> Result<Option<ComptimeValue<'input>>, ComptimeError> {
        let Some((slot, steps)) = self.resolve_place_steps(expr)? else {
            return Ok(None);
        };
        let value = {
            let Some(root) = self.variables.get(&slot) else {
                return Ok(None);
            };
            let Some(value) = Self::navigate_place_value(&self.variables, root, &steps) else {
                return Ok(None);
            };
            value.clone()
        };
        Ok(Some(value))
    }

    fn resolve_place_steps(
        &mut self,
        expr: &HirExpr<'input>,
    ) -> Result<Option<(SlotId, Vec<PlaceStep>)>, ComptimeError> {
        match expr {
            HirExpr::Ident(name, _, _) => Ok(self
                .cur_slot
                .get(name)
                .copied()
                .map(|slot| (slot, Vec::new()))),
            HirExpr::FieldAccess { base, field, .. } => {
                let Some((slot, mut steps)) = self.resolve_place_steps(base)? else {
                    return Ok(None);
                };
                steps.push(PlaceStep::Field(*field));
                Ok(Some((slot, steps)))
            }
            HirExpr::Index { base, index, .. } => {
                let Some((slot, mut steps)) = self.resolve_place_steps(base)? else {
                    return Ok(None);
                };
                if !is_pure_expr(index) {
                    return Ok(None);
                }
                let idx_val = self.eval_expr(index)?;
                let idx = match idx_val {
                    ComptimeValue::Int(n) => n as usize,
                    _ => {
                        return Err(ComptimeError::type_error(
                            "index must be an integer in comptime",
                        ));
                    }
                };
                steps.push(PlaceStep::Index(idx));
                Ok(Some((slot, steps)))
            }
            _ => Ok(None),
        }
    }

    fn navigate_place_value<'v>(
        variables: &'v HashMap<SlotId, ComptimeValue<'input>>,
        mut current: &'v ComptimeValue<'input>,
        steps: &[PlaceStep],
    ) -> Option<&'v ComptimeValue<'input>> {
        for step in steps {
            match step {
                PlaceStep::Field(name) => match current {
                    ComptimeValue::Aggregate { fields } => {
                        current = fields
                            .iter()
                            .find(|(field, _)| field == name)
                            .map(|(_, value)| value)?;
                    }
                    _ => return None,
                },
                PlaceStep::Index(idx) => {
                    if let ComptimeValue::Pointer { slot, .. } = current {
                        current = variables.get(slot)?;
                    }
                    match current {
                        ComptimeValue::Aggregate { fields } => {
                            current = fields.get(*idx).map(|(_, value)| value)?;
                        }
                        _ => return None,
                    }
                }
            }
        }
        Some(current)
    }

    /// Resolve an AST type to a TypeId for layout_of! evaluation.
    /// Creates the type in the TypeContext<'input> arena if needed (via ctx.alloc),
    /// so the returned TypeId is always valid for ctx.get() and layout functions.
    fn resolve_ast_type(&mut self, ty: &crate::ast::Type) -> Result<TypeId, ComptimeError> {
        // ── Future enhancement ─────────────────────────────────────
        // Currently handles Path (Int<32>, MyStruct) and simple Generic
        // (Int<N>, UInt<N>, Float<N>).  Complex type aliases, nested
        // generic projections (e.g. <T as Trait>::Assoc), and multi-
        // segment paths (mod::Type) are not yet supported — they fall
        // through to type_error at the end.  A future pass should
        // resolve these through the symbol table and TypeContext<'input>'s
        // resolve_binding mechanism.
        // ───────────────────────────────────────────────────────────
        use crate::ast::{GenericArg, Literal, Type};
        match ty {
            Type::Path(path, _) => {
                if path.len() == 1 {
                    let name = path[0].as_str();
                    // Built-in types with dedicated fields.
                    match name {
                        "Bool" | "bool" => return Ok(self.ctx.builtin_bool),
                        "Unit" | "unit" | "()" => return Ok(self.ctx.builtin_unit),
                        "Never" | "never" | "!" => return Ok(self.ctx.builtin_never),
                        "String" | "Str" | "string" => return Ok(self.ctx.builtin_str),
                        "Char" => return Ok(self.ctx.builtin_char),
                        "Byte" => return Ok(self.ctx.builtin_byte),
                        "USize" => return Ok(self.ctx.builtin_usize),
                        // Bare names without generic args: defaults Int → Int<32>,
                        // UInt → UInt<32>, Float → Float<64>.
                        "Int" | "int" => {
                            return Ok(self.ctx.alloc(TypeData::Int {
                                bits: 32,
                                signed: true,
                                overflow_policy: crate::ast::OverflowPolicy::Trap,
                            }));
                        }
                        "UInt" | "uint" => {
                            return Ok(self.ctx.alloc(TypeData::UInt {
                                bits: 32,
                                overflow_policy: crate::ast::OverflowPolicy::Trap,
                            }));
                        }
                        "Float" | "float" => {
                            return Ok(self.ctx.alloc(TypeData::Float { bits: 64 }));
                        }
                        _ => {}
                    }
                }
                // Try user-defined types via symbol table.
                if let Some(def_id) = self.symbols.lookup_type_by_path(path)
                    && let Some(ty_id) = self.ctx.get_type_id_for_def_id(def_id)
                {
                    return Ok(ty_id);
                }
                let name_str = path
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                Err(ComptimeError::type_error(format!(
                    "unknown type `{}` in layout_of!",
                    name_str
                )))
            }
            Type::Generic(base, args, _) => {
                // Handle Int<N>, UInt<N>, Float<N>.
                if let Type::Path(path, _) = base
                    && path.len() == 1
                {
                    let name = path[0].as_str();
                    // Extract the bit-width from the first positional argument.
                    let bits_lit: &IntLit = match args.first() {
                        Some(GenericArg::Positional(Type::Literal(expr, _))) => {
                            if let crate::ast::Expr::Literal(Literal::Int(bits), _) = expr {
                                bits
                            } else {
                                return Err(ComptimeError::type_error(format!(
                                    "expected a numeric literal argument for `{}<N>` in layout_of!, found non-literal expression",
                                    name,
                                )));
                            }
                        }
                        _ => {
                            return Err(ComptimeError::type_error(format!(
                                "expected a numeric literal argument for `{}<N>` in layout_of!",
                                name,
                            )));
                        }
                    };

                    let bits_u64 = bits_lit.to_u64().ok_or_else(|| {
                        ComptimeError::type_error(format!(
                            "bit width for `{}` in layout_of! is too large or negative",
                            name,
                        ))
                    })?;

                    let bits = u32::try_from(bits_u64).map_err(|_| {
                        ComptimeError::type_error(format!(
                            "invalid bit width {} for `{}` in layout_of!",
                            bits_u64, name,
                        ))
                    })?;
                    let max_bits: u32 = if self.enable_experimental { 128 } else { 64 };
                    match name {
                        "Int" => {
                            if bits < 1 || bits > max_bits {
                                return Err(ComptimeError::type_error(format!(
                                    "Int<{}> is out of range; bits must be 1..{}",
                                    bits, max_bits,
                                )));
                            }
                            return Ok(self.ctx.alloc(TypeData::Int {
                                bits: bits,
                                signed: true,
                                overflow_policy: crate::ast::OverflowPolicy::Trap,
                            }));
                        }
                        "UInt" => {
                            if bits < 1 || bits > max_bits {
                                return Err(ComptimeError::type_error(format!(
                                    "UInt<{}> is out of range; bits must be 1..{}",
                                    bits, max_bits,
                                )));
                            }
                            return Ok(self.ctx.alloc(TypeData::UInt {
                                bits: bits,
                                overflow_policy: crate::ast::OverflowPolicy::Trap,
                            }));
                        }
                        "Float" => {
                            if bits != 32 && bits != 64 {
                                return Err(ComptimeError::type_error(format!(
                                    "Float<{}> is not a valid IEEE 754 type; bits must be 32 or 64",
                                    bits,
                                )));
                            }
                            return Ok(self.ctx.alloc(TypeData::Float { bits: bits }));
                        }
                        _ => {}
                    }
                }
                // Fall through to error for unknown generic types.
                let name_str = match base {
                    Type::Path(p, _) => p.iter().map(|s| s.as_str()).join_exact("::"),
                    _ => "<complex>".to_string(),
                };
                Err(ComptimeError::type_error(format!(
                    "unknown generic type `{}` in layout_of!",
                    name_str
                )))
            }
            _ => Err(ComptimeError::type_error(
                "complex type expressions in layout_of! are not yet supported in comptime",
            )),
        }
    }

    /// Collect the call stack traceback entries.
    /// Returns structured (ComptimeReason, Option<Span>) pairs for flexible
    /// rendering (`None` = no source position).
    fn format_call_stack_traceback(&self) -> Vec<(ComptimeReason, Option<crate::ast::Span>)> {
        self.call_stack
            .iter()
            .rev()
            .map(|(_, reason, span)| (*reason, maybe_span(*span)))
            .collect()
    }

    /// Track memory usage when adding or replacing a variable.
    /// If `slot` is `Some`, subtracts the old value's memory from that slot
    /// (for updates/assignments).  If `None`, skips subtraction (new variable).
    /// Returns `Err(SandboxViolation)` if the memory limit would be exceeded.
    fn track_variable_memory(
        &mut self,
        slot: Option<&SlotId>,
        new_val: &ComptimeValue,
    ) -> Result<(), ComptimeError> {
        // Subtract old value's memory if a slot is provided and it exists.
        if let Some(slot) = slot
            && let Some(old) = self.variables.get(slot)
        {
            let old_size = old.memory_size();
            // In debug builds, catch accounting errors where memory_used
            // is less than the old value's size.  Only assert when
            // memory_used > 0, since direct HashMap inserts (e.g. in tests)
            // bypass tracking and leave memory_used at 0.
            debug_assert!(
                self.memory_used == 0 || self.memory_used >= old_size,
                "memory accounting error: memory_used ({}) < old value size ({}) for slot {:?}",
                self.memory_used,
                old_size,
                slot,
            );
            // In release builds the assertion is stripped, so we use
            // checked_sub to detect the same accounting bug and surface it
            // as a hard error rather than silently lying about memory usage.
            self.memory_used = self.memory_used.checked_sub(old_size).ok_or_else(|| {
                ComptimeError::Internal(format!(
                    "memory accounting error: memory_used ({}) < old value size ({}) for slot {:?}",
                    self.memory_used, old_size, slot,
                ))
            })?;
        }
        let new_size = new_val.memory_size();
        let new_total = self.memory_used.saturating_add(new_size);
        if new_total > self.memory_limit {
            return Err(ComptimeError::MemoryLimitExceeded(format!(
                "~{} bytes used, limit is {} bytes",
                new_total, self.memory_limit,
            )));
        }
        self.memory_used = new_total;
        Ok(())
    }

    /// Evaluate a comptime block (sequence of statements) and return the result.
    ///
    /// # Errors
    ///
    /// Returns `Err(ComptimeError)` if the step limit is exceeded, a variable
    /// is not found, a type mismatch occurs, or division by zero is attempted.
    #[must_use]
    pub fn eval_block(
        &mut self,
        stmts: &[HirStmt<'input>],
    ) -> Result<ComptimeValue<'input>, ComptimeError> {
        let mut result = ComptimeValue::Unit;
        let len = stmts.len();
        for (i, stmt) in stmts.iter().enumerate() {
            // Count each statement toward the step limit, so a block with 10 000
            // straight-line statements (no loops, no function calls) does not
            // bypass the sandbox.
            self.steps = self.steps.saturating_add(1);
            if self.steps >= self.step_limit {
                return Err(ComptimeError::StepLimitExceeded);
            }
            match stmt {
                HirStmt::Expression(expr) => {
                    // Warn about unused pure expressions in comptime blocks.
                    // A pure expression (literal, arithmetic, comparison) has no
                    // side effects — computing and discarding it is likely a bug.
                    // Only warn for non-last expressions (the last expression is
                    // the block's return value, which is used).
                    if i + 1 < len && is_pure_expr(expr) {
                        self.diag.warn(
                            "unused comptime expression result: this computation has no effect",
                        );
                    }
                    result = self.eval_expr(expr)?;
                }
                HirStmt::VariableDef {
                    name, value, span, ..
                } => {
                    let val = match value {
                        Some(e) => self.eval_expr(e)?,
                        None => {
                            return Err(ComptimeError::not_allowed(
                                "variable definitions in comptime blocks must have a value",
                            ));
                        }
                    };
                    if let Some(n) = name {
                        // Allocate a new slot for this variable definition.
                        // Even if the name shadows an existing variable, the new
                        // slot ensures that pointers to the old slot remain valid.
                        let slot = self.allocate_slot();
                        // Track shadowing: if we're inside a scoped block (while body)
                        // and this `set` shadows an outer variable, record the old
                        // slot ID so `cur_slot` can be restored after the block exits.
                        if let Some(shadows) = self.scope_shadows.last_mut()
                            && let Some(&old_slot) = self.cur_slot.get(n)
                        {
                            shadows.entry(*n).or_insert(old_slot);
                        }
                        // Memory tracking: new slot, no old value to subtract.
                        self.track_variable_memory(None, &val)?;
                        self.cur_slot.insert(*n, slot);
                        self.variables.insert(slot, val.clone());
                        result = val;
                    } else {
                        return Err(ComptimeError::not_allowed(
                            "unnamed variables are not allowed in comptime blocks",
                        ));
                    }
                }
                HirStmt::Assign {
                    target,
                    value,
                    op,
                    span,
                } => {
                    let rhs = self.eval_expr(value)?;
                    // Determine the assignment slot first, then apply a compound
                    // operator (if present) to the current value.
                    let (slot, check_mutable) = match target.as_ref() {
                        HirExpr::Ident(name, _, _) => match self.cur_slot.get(name) {
                            Some(&slot) => (slot, false),
                            None => {
                                return Err(ComptimeError::UnknownIdentifier(
                                    name.as_str().to_string(),
                                ));
                            }
                        },
                        HirExpr::UnaryOp {
                            op: crate::ast::UnaryOp::Deref,
                            expr: ptr_expr,
                            ..
                        } => {
                            let ptr_val = self.eval_expr(ptr_expr)?;
                            match ptr_val {
                                ComptimeValue::Pointer { slot, mutable, .. } => (slot, !mutable),
                                _ => {
                                    return Err(ComptimeError::type_error(
                                        "cannot assign through a non-pointer value",
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(ComptimeError::not_allowed(
                                "only simple variable assignments and pointer dereference assignments \
                                 are supported in comptime blocks",
                            ));
                        }
                    };
                    if check_mutable {
                        return Err(ComptimeError::not_allowed(
                            "cannot assign through an immutable pointer; \
                             use `&mut` to create a mutable reference",
                        ));
                    }
                    let val = if let Some(op) = op {
                        let current = self.variables.get(&slot).cloned().ok_or_else(|| {
                            ComptimeError::type_error(format!(
                                "assignment target slot {:?} is uninitialized",
                                slot,
                            ))
                        })?;
                        apply_binop_values(self.ctx, current, rhs, *op, target.ty())?
                    } else {
                        rhs
                    };
                    self.track_variable_memory(Some(&slot), &val)?;
                    self.variables.insert(slot, val.clone());
                    result = val;
                }
                HirStmt::Return { value, .. } => {
                    // A comptime function body may `return`; the value unwinds to the call site. The
                    // flag is propagated (not taken) so a `return` inside a nested block or a loop
                    // stops those constructs too, and the call site clears it.
                    let val = match value {
                        Some(expr) => self.eval_expr(expr)?,
                        None => ComptimeValue::Unit,
                    };
                    if self.returning.is_none() {
                        self.returning = Some(val);
                    }
                }
                HirStmt::While {
                    cond, body, span, ..
                } => {
                    loop {
                        if self.steps >= self.step_limit {
                            return Err(ComptimeError::StepLimitExceeded);
                        }
                        let cond_val = self.eval_expr(cond)?;
                        match cond_val {
                            ComptimeValue::Bool(true) => {
                                // Isolate loop body scope: variables defined inside
                                // the body (set x = 1) must not leak to subsequent
                                // iterations or to code after the loop.  Modifications
                                // to outer variables (e.g. i = i + 1) are preserved.
                                let body_result = self.eval_scoped_block(body);
                                body_result?;
                                if let Some(value) = self.returning.clone() {
                                    return Ok(value);
                                }
                            }
                            ComptimeValue::Bool(false) => break,
                            ComptimeValue::Float(_) => {
                                return Err(ComptimeError::type_error(
                                    "while condition must be a boolean, found Float",
                                ));
                            }
                            ComptimeValue::String(_) => {
                                return Err(ComptimeError::type_error(
                                    "while condition must be a boolean, found String",
                                ));
                            }
                            _ => {
                                return Err(ComptimeError::type_error(
                                    "while condition must be a boolean",
                                ));
                            }
                        }
                    }
                    result = ComptimeValue::Unit;
                }
                _ => {
                    // Reject unsafe blocks and other prohibited constructs
                    // at runtime as a defense-in-depth measure.
                    return Err(ComptimeError::SandboxViolation(
                        "only expressions, variable definitions, and assignments are allowed in comptime blocks".into(),
                    ));
                }
            }
            // A `return` unwinds: the remaining statements must not run.
            if self.returning.is_some() {
                return Ok(self.returning.clone().expect("checked by is_some"));
            }
        }
        Ok(result)
    }

    /// Evaluate a comptime expression to a value.
    ///
    /// # Errors
    ///
    /// Returns `Err(ComptimeError)` if the step limit is exceeded, a variable
    /// is not found, a type mismatch occurs, or division by zero is attempted.
    #[must_use]
    pub fn eval_expr(
        &mut self,
        expr: &HirExpr<'input>,
    ) -> Result<ComptimeValue<'input>, ComptimeError> {
        if self.steps >= self.step_limit {
            return Err(ComptimeError::StepLimitExceeded);
        }
        if let Some(value) = &self.returning {
            return Ok(value.clone());
        }
        self.steps = self.steps.saturating_add(1);

        if matches!(
            expr,
            HirExpr::FieldAccess { .. } | HirExpr::Index { .. }
        ) && let Some(value) = self.try_lookup_place_value(expr)?
        {
            return Ok(value);
        }

        match expr {
            HirExpr::Literal(lit, ty, _span) => match lit {
                crate::ast::Literal::Int(n) => Ok(ComptimeValue::Int(
                    n.to_i128().ok_or(ComptimeError::Overflow)?,
                )),
                crate::ast::Literal::Float(f) => Ok(ComptimeValue::Float(
                    checked_float_typed(*f, "comptime float literal", *ty, self.ctx)?,
                )),
                crate::ast::Literal::Char(c) => Ok(ComptimeValue::Int(*c as i128)),
                crate::ast::Literal::Byte(b) => Ok(ComptimeValue::Int(*b as i128)),
                crate::ast::Literal::Bool(b) => Ok(ComptimeValue::Bool(*b)),
                crate::ast::Literal::String(s) => Ok(ComptimeValue::String(Arc::from(*s))),
                crate::ast::Literal::ByteString(b) => Ok(ComptimeValue::String(Arc::from(
                    String::from_utf8_lossy(b).as_ref(),
                ))),
            },
            HirExpr::Block(stmts, _ty, _span) => self.eval_scoped_block(stmts),
            HirExpr::BinaryOp {
                left,
                op,
                right,
                ty,
                ..
            } => {
                let l = self.eval_expr(left)?;
                let r = self.eval_expr(right)?;
                match (l, r, op) {
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Add) => {
                        let result = a.checked_add(b).ok_or(ComptimeError::Overflow)?;
                        check_range(result, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Sub) => {
                        let result = a.checked_sub(b).ok_or(ComptimeError::Overflow)?;
                        check_range(result, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Mul) => {
                        let result = a.checked_mul(b).ok_or(ComptimeError::Overflow)?;
                        check_range(result, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Div) => {
                        if b == 0 {
                            Err(ComptimeError::DivisionByZero)
                        } else if a == i128::MIN && b == -1 {
                            // i128::MIN / -1 overflows (can't represent as i128)
                            Err(ComptimeError::Overflow)
                        } else {
                            let result = a / b;
                            check_range(result, *ty, self.ctx).map(ComptimeValue::Int)
                        }
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Rem) => {
                        if b == 0 {
                            Err(ComptimeError::DivisionByZero)
                        } else if a == i128::MIN && b == -1 {
                            // i128::MIN % -1 overflows in the same way as division
                            Err(ComptimeError::Overflow)
                        } else {
                            let result = a % b;
                            check_range(result, *ty, self.ctx).map(ComptimeValue::Int)
                        }
                    }
                    // Comparison operators: return Bool
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Eq) => {
                        Ok(ComptimeValue::Bool(a == b))
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Neq) => {
                        Ok(ComptimeValue::Bool(a != b))
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Lt) => {
                        Ok(ComptimeValue::Bool(a < b))
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Gt) => {
                        Ok(ComptimeValue::Bool(a > b))
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Le) => {
                        Ok(ComptimeValue::Bool(a <= b))
                    }
                    (ComptimeValue::Int(a), ComptimeValue::Int(b), crate::ast::BinOp::Ge) => {
                        Ok(ComptimeValue::Bool(a >= b))
                    }
                    // ── Float arithmetic ───────────────────────────────
                    // SYNTAX.md:346 — comptime float ops use IEEE 754
                    // semantics on the host FPU and CHECK the anomaly
                    // flags (FE_OVERFLOW / FE_INVALID / FE_DIVBYZERO): a
                    // flagged result is a COMPILE ERROR.
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Add) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            a + b,
                            "comptime float addition",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Sub) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            a - b,
                            "comptime float subtraction",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Mul) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            a * b,
                            "comptime float multiplication",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Div) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            a / b,
                            "comptime float division",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    // ── Float comparisons ──────────────────────────────
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Eq) => {
                        Ok(ComptimeValue::Bool(a == b))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Neq) => {
                        Ok(ComptimeValue::Bool(a != b))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Lt) => {
                        Ok(ComptimeValue::Bool(a < b))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Gt) => {
                        Ok(ComptimeValue::Bool(a > b))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Le) => {
                        Ok(ComptimeValue::Bool(a <= b))
                    }
                    (ComptimeValue::Float(a), ComptimeValue::Float(b), crate::ast::BinOp::Ge) => {
                        Ok(ComptimeValue::Bool(a >= b))
                    }
                    // ── String concatenation ───────────────────────────
                    (
                        ComptimeValue::String(a),
                        ComptimeValue::String(b),
                        crate::ast::BinOp::Add,
                    ) => {
                        let mut result = String::with_capacity(a.len() + b.len());
                        result.push_str(&a);
                        result.push_str(&b);
                        Ok(ComptimeValue::String(Arc::from(result)))
                    }
                    // ── String equality ────────────────────────────────
                    (ComptimeValue::String(a), ComptimeValue::String(b), crate::ast::BinOp::Eq) => {
                        Ok(ComptimeValue::Bool(a == b))
                    }
                    (
                        ComptimeValue::String(a),
                        ComptimeValue::String(b),
                        crate::ast::BinOp::Neq,
                    ) => Ok(ComptimeValue::Bool(a != b)),
                    // ── Bool equality ───────────────────────────────────
                    (ComptimeValue::Bool(a), ComptimeValue::Bool(b), crate::ast::BinOp::Eq) => {
                        Ok(ComptimeValue::Bool(a == b))
                    }
                    (ComptimeValue::Bool(a), ComptimeValue::Bool(b), crate::ast::BinOp::Neq) => {
                        Ok(ComptimeValue::Bool(a != b))
                    }
                    // ── Unit equality ────────────────────────────────────
                    (ComptimeValue::Unit, ComptimeValue::Unit, crate::ast::BinOp::Eq) => {
                        Ok(ComptimeValue::Bool(true))
                    }
                    (ComptimeValue::Unit, ComptimeValue::Unit, crate::ast::BinOp::Neq) => {
                        Ok(ComptimeValue::Bool(false))
                    }
                    _ => Err(ComptimeError::type_error("unsupported binary operation")),
                }
            }
            HirExpr::UnaryOp { op, expr, .. } => {
                match op {
                    crate::ast::UnaryOp::Ref | crate::ast::UnaryOp::RefMut => {
                        // &expr / &mut expr — create a comptime pointer.
                        // Evaluate the expression to ensure it exists, then
                        // store it and return a pointer with the slot ID.
                        let val = self.eval_expr(expr)?;
                        let slot = match expr.as_ref() {
                            HirExpr::Ident(n, _, _) => {
                                // Look up the current slot for this variable.
                                *self.cur_slot.get(n).ok_or_else(|| {
                                    ComptimeError::type_error(format!(
                                        "cannot take reference of unknown variable `{}`",
                                        n.as_str(),
                                    ))
                                })?
                            }
                            _ => {
                                return Err(ComptimeError::type_error(
                                    "comptime references can only be taken of simple variables",
                                ));
                            }
                        };
                        Ok(ComptimeValue::Pointer {
                            slot,
                            mutable: *op == crate::ast::UnaryOp::RefMut,
                        })
                    }
                    crate::ast::UnaryOp::Deref => {
                        // *ptr — dereference a comptime pointer.
                        let ptr_val = self.eval_expr(expr)?;
                        match ptr_val {
                            ComptimeValue::Pointer { slot, mutable, .. } => {
                                // Look up the current value by slot ID, so that
                                // shadowing (same name, inner scope) does NOT
                                // affect pointer dereference.
                                match self.variables.get(&slot) {
                                    Some(val) => Ok(val.clone()),
                                    None => Err(ComptimeError::type_error(format!(
                                        "dereferenced pointer to slot {:?} \
                                         points to a variable that went out of \
                                         scope (use-after-scope); comptime pointers \
                                         are tied to the variable's lifetime in \
                                         the current scope",
                                        slot,
                                    ))),
                                }
                            }
                            _ => Err(ComptimeError::type_error(
                                "cannot dereference non-pointer value in comptime",
                            )),
                        }
                    }
                    crate::ast::UnaryOp::Neg => {
                        let val = self.eval_expr(expr)?;
                        match val {
                            ComptimeValue::Int(n) => Ok(ComptimeValue::Int(n.wrapping_neg())),
                            ComptimeValue::Float(f) => Ok(ComptimeValue::Float(-f)),
                            _ => Err(ComptimeError::type_error(
                                "negation is only supported for integers and floats in comptime",
                            )),
                        }
                    }
                    crate::ast::UnaryOp::Not => {
                        let val = self.eval_expr(expr)?;
                        match val {
                            ComptimeValue::Bool(b) => Ok(ComptimeValue::Bool(!b)),
                            ComptimeValue::Int(n) => Ok(ComptimeValue::Int(!n)),
                            _ => Err(ComptimeError::type_error(
                                "logical not is only supported for booleans and integers in comptime",
                            )),
                        }
                    }
                    _ => Err(ComptimeError::Deferred),
                }
            }
            HirExpr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let cond_val = self.eval_expr(cond)?;
                match cond_val {
                    ComptimeValue::Bool(true) => self.eval_scoped_block(then_branch),
                    ComptimeValue::Bool(false) => {
                        if let Some(else_branch) = else_branch {
                            self.eval_scoped_block(else_branch)
                        } else {
                            Ok(ComptimeValue::Unit)
                        }
                    }
                    ComptimeValue::Float(_) => Err(ComptimeError::type_error(
                        "if condition must be a boolean, found Float",
                    )),
                    ComptimeValue::String(_) => Err(ComptimeError::type_error(
                        "if condition must be a boolean, found String",
                    )),
                    _ => Err(ComptimeError::type_error("if condition must be a boolean")),
                }
            }
            HirExpr::Ident(name, _ty, span) => {
                // 1. Check local variables first via the name→slot mapping.
                if let Some(&slot) = self.cur_slot.get(name)
                    && let Some(val) = self.variables.get(&slot)
                {
                    return Ok(val.clone());
                }
                // 2. Check if the name is a zero-argument comptime function
                //    (e.g. `comptime def N() -> Int<32> { 5 }` referenced as `N`).
                //    It must use the same isolation protocol as a comp-time call:
                //    save/restore variables, cur_slot and memory accounting, and
                //    push a traceback frame.
                if let Some((params, body)) = self.fn_registry.get(name)
                    && params.is_empty()
                {
                    if self.call_stack.len() >= MAX_CALL_DEPTH {
                        return Err(ComptimeError::Internal(format!(
                            "comptime call depth limit ({MAX_CALL_DEPTH}) exceeded"
                        )));
                    }
                    let body = Arc::clone(body);
                    let saved_variables = std::mem::take(&mut self.variables);
                    let saved_cur_slot = std::mem::take(&mut self.cur_slot);
                    let saved_memory = self.memory_used;
                    self.call_stack
                        .push((*name, ComptimeReason::ComptimeFnCall, *span));
                    let result = self.eval_block(&body);
                    self.call_stack.pop();
                    self.variables = saved_variables;
                    self.cur_slot = saved_cur_slot;
                    self.memory_used = saved_memory;
                    if let Some(value) = self.returning.take() {
                        return Ok(value);
                    }
                    return result;
                }
                // 3. Check the symbol table for runtime variables.
                //    These are variables declared outside the comptime block
                //    (e.g. `let x = 42; comptime { ... x ... }`).
                //    If the variable was declared as `let` with a literal initializer,
                //    the checker already pre-populated `self.variables` with its
                //    comptime value (see above), so step 1 caught it.
                //    If we reach here, the variable is a true runtime variable whose
                //    value is NOT known at compile time — emit a clear error instead
                //    of silently returning the type.
                if let Some(binding) = self
                    .symbols
                    .lookup_variable(*name, crate::ast::Span::new(FileId::DUMMY, 0, 0))
                {
                    let mutability = if binding.mutable {
                        "mutable"
                    } else {
                        "immutable"
                    };
                    return Err(ComptimeError::not_allowed(format!(
                        "cannot access {} runtime variable `{}` in comptime context; \
                         its value is not available at compile time. \
                         Use a comptime function parameter or a `let` binding with a \
                         literal initializer to make values available at compile time",
                        mutability, name,
                    )));
                }
                // 4. Check if it's a known function (for better error messages).
                if let Some(_func) = self.symbols.lookup_function(*name) {
                    return Err(ComptimeError::not_allowed(format!(
                        "cannot call function `{}` without `!` in comptime context; use `{}!()`",
                        name, name,
                    )));
                }
                Err(ComptimeError::UnknownIdentifier(name.as_str().to_string()))
            }
            HirExpr::Call {
                callee,
                args,
                comptime,
                span,
                ..
            } if *comptime => {
                // Resolve the callee to a function name.
                let fn_name = match callee.as_ref() {
                    HirExpr::Ident(name, _, _) => *name,
                    _ => {
                        return Err(ComptimeError::type_error(
                            "comptime call target must be a simple function name",
                        ));
                    }
                };
                // Built-in: assert(condition)
                if fn_name.eq_str("assert") {
                    if args.len() != 1 {
                        return Err(ComptimeError::type_error(
                            "assert takes exactly one argument",
                        ));
                    }
                    let cond = self.eval_expr(&args[0])?;
                    match cond {
                        ComptimeValue::Bool(true) => Ok(ComptimeValue::Unit),
                        ComptimeValue::Bool(false) => {
                            Err(ComptimeError::AssertionFailed("assertion failed".into()))
                        }
                        _ => Err(ComptimeError::type_error(
                            "assert argument must be a boolean",
                        )),
                    }
                } else {
                    // ── @trusted/@io boundary check ──────────────────
                    // If this comptime block is not @trusted, reject calls
                    // to functions marked @trusted or @io.
                    if !self.allow_trusted
                        && let Some(func) = self.symbols.lookup_function(fn_name)
                    {
                        if func.attributes.iter().any(|a| a.name.eq_str("trusted")) {
                            return Err(ComptimeError::not_allowed(format!(
                                "cannot call @trusted function `{}` from a non-@trusted \
                                 comptime block; annotate the block with `comptime @trusted`",
                                fn_name,
                            )));
                        }
                        if func.attributes.iter().any(|a| a.name.eq_str("io")) {
                            return Err(ComptimeError::not_allowed(format!(
                                "cannot call @io function `{}` from a non-@trusted \
                                 comptime block; annotate the block with `comptime @trusted`",
                                fn_name,
                            )));
                        }
                    }
                    // Look up the function in the registry.
                    if let Some((params, body)) = self.fn_registry.get(&fn_name) {
                        if self.call_stack.len() >= MAX_CALL_DEPTH {
                            return Err(ComptimeError::Internal(format!(
                                "comptime call depth limit ({MAX_CALL_DEPTH}) exceeded"
                            )));
                        }
                        let params = params.clone();
                        let body = Arc::clone(body);
                        // Evaluate arguments.
                        let arg_vals: Vec<ComptimeValue> = args
                            .iter()
                            .map(|a| self.eval_expr(a))
                            .collect::<Result<Vec<_>, _>>()?;
                        if let Some(value) = &self.returning {
                            return Ok(value.clone());
                        }
                        if arg_vals.len() != params.len() {
                            return Err(ComptimeError::type_error(format!(
                                "comptime function `{}` expected {} arguments, got {}",
                                fn_name,
                                params.len(),
                                arg_vals.len(),
                            )));
                        }
                        // Save the current variable scope (caller's variables and
                        // cur_slot) so the function body runs in isolation.
                        let saved = std::mem::take(&mut self.variables);
                        let saved_cur_slot = std::mem::take(&mut self.cur_slot);
                        let saved_memory = self.memory_used;
                        // Bind parameters into the now-empty scope.
                        // If any parameter's memory check fails, restore the outer
                        // state before propagating the error so the evaluator is
                        // never left with empty maps after a partial bind.
                        let bind_result: Result<(), ComptimeError> = (|| {
                            for (param, val) in params.iter().zip(arg_vals.into_iter()) {
                                let slot = self.allocate_slot();
                                self.cur_slot.insert(*param, slot);
                                self.track_variable_memory(None, &val)?;
                                self.variables.insert(slot, val);
                            }
                            Ok(())
                        })();
                        let saved = match bind_result {
                            Ok(()) => saved,
                            Err(e) => {
                                self.variables = saved;
                                self.cur_slot = saved_cur_slot;
                                self.memory_used = saved_memory;
                                return Err(e);
                            }
                        };
                        // Push call stack entry for traceback.
                        self.call_stack
                            .push((fn_name, ComptimeReason::ComptimeFnCall, *span));
                        // Evaluate the function body.
                        let result = self.eval_block(&body);
                        // Pop call stack entry.
                        self.call_stack.pop();
                        // Restore the previous variable scope and memory accounting.
                        self.variables = saved;
                        self.cur_slot = saved_cur_slot;
                        self.memory_used = saved_memory;
                        // A `return` leaves the *callee*, not the caller: consume the flag so the
                        // enclosing block keeps evaluating with the returned value.
                        if let Some(value) = self.returning.take() {
                            Ok(value)
                        } else {
                            result
                        }
                    } else if self.symbols.lookup_function(fn_name).is_some() {
                        // Known function but not a comptime function.
                        Err(ComptimeError::not_allowed(format!(
                            "function `{}` is not defined with `comptime def` and cannot be called with `!` in comptime context",
                            fn_name,
                        )))
                    } else {
                        Err(ComptimeError::UnknownIdentifier(
                            fn_name.as_str().to_string(),
                        ))
                    }
                }
            }
            HirExpr::FieldAccess { base, field, .. } => {
                // Evaluate the base, then resolve the field name.
                let base_val = self.eval_expr(base)?;
                match base_val {
                    ComptimeValue::TypeInfo(info) => {
                        if field.eq_str("name") {
                            Ok(ComptimeValue::String(Arc::from(info.name.as_ref())))
                        } else if field.eq_str("kind") {
                            Ok(ComptimeValue::String(Arc::from(format!("{:?}", info.kind))))
                        } else if field.eq_str("bits") {
                            if let Some(b) = info.bits {
                                Ok(ComptimeValue::Int(b as i128))
                            } else {
                                Ok(ComptimeValue::Unit)
                            }
                        } else if field.eq_str("float_bits") {
                            if let Some(b) = info.float_bits {
                                Ok(ComptimeValue::Int(b as i128))
                            } else {
                                Ok(ComptimeValue::Unit)
                            }
                        } else if field.eq_str("params") {
                            // NOTE: Serialized to a comma-separated string.
                            // For programmatic iteration over generic params,
                            // use `generate` blocks instead.
                            let s = info.params.join(", ");
                            Ok(ComptimeValue::String(Arc::from(s)))
                        } else if field.eq_str("fields") {
                            // NOTE: This serializes fields to a display string.
                            // For programmatic iteration over fields (e.g. code
                            // generation per field), use `generate` blocks instead.
                            let s = info
                                .fields
                                .iter()
                                .map(|f| format!("{}: {:?}", f.name, f.ty))
                                .collect::<Vec<_>>()
                                .join(", ");
                            Ok(ComptimeValue::String(Arc::from(s)))
                        } else if field.eq_str("variants") {
                            // NOTE: Serialized to a display string.  For programmatic
                            // iteration over variants, use `generate` blocks instead.
                            let s = info
                                .variants
                                .iter()
                                .map(|v| {
                                    let payload = v
                                        .payload
                                        .iter()
                                        .map(|f| format!("{}: {:?}", f.name, f.ty))
                                        .collect::<Vec<_>>()
                                        .join(", ");
                                    format!("{}({})", v.name, payload)
                                })
                                .collect::<Vec<_>>()
                                .join(", ");
                            Ok(ComptimeValue::String(Arc::from(s)))
                        } else {
                            Err(ComptimeError::type_error(format!(
                                "unknown field `{}` on TypeInfo; expected name, kind, bits, float_bits, params, fields, or variants",
                                field.as_str(),
                            )))
                        }
                    }
                    ComptimeValue::LayoutDescriptor(desc) => {
                        if field.eq_str("size") {
                            Ok(ComptimeValue::Int(desc.size as i128))
                        } else if field.eq_str("align") {
                            Ok(ComptimeValue::Int(desc.align as i128))
                        } else if field.eq_str("fields") {
                            let s = desc
                                .fields
                                .iter()
                                .map(|f| format!("{}@{}:{}", f.name, f.offset, f.size))
                                .collect::<Vec<_>>()
                                .join(", ");
                            Ok(ComptimeValue::String(Arc::from(s)))
                        } else {
                            Err(ComptimeError::type_error(format!(
                                "unknown field `{}` on LayoutDescriptor; expected size, align, or fields",
                                field.as_str(),
                            )))
                        }
                    }
                    ComptimeValue::Aggregate { fields } => fields
                        .into_iter()
                        .find(|(name, _)| name == field)
                        .map(|(_, val)| val)
                        .ok_or_else(|| {
                            ComptimeError::type_error(format!(
                                "unknown field `{}` on aggregate value",
                                field.as_str(),
                            ))
                        }),
                    _ => Err(ComptimeError::type_error(
                        "field access is only supported on TypeInfo, LayoutDescriptor, Aggregate, and Pointer values in comptime",
                    )),
                }
            }
            HirExpr::Index { base, index, .. } => {
                let base_val = self.eval_expr(base)?;
                let idx_val = self.eval_expr(index)?;
                let idx = match idx_val {
                    ComptimeValue::Int(n) => n as usize,
                    _ => {
                        return Err(ComptimeError::type_error(
                            "index must be an integer in comptime",
                        ));
                    }
                };
                match base_val {
                    ComptimeValue::Pointer { slot, .. } => {
                        // ptr[i] — access element through a pointer by slot ID.
                        let arr = self.variables.get(&slot).ok_or_else(|| {
                            ComptimeError::type_error(format!(
                                "pointer to slot {:?} points to a variable that went out of \
                                 scope (use-after-scope) — comptime pointers are tied to \
                                 the variable's lifetime in the current scope",
                                slot,
                            ))
                        })?;
                        if let ComptimeValue::Aggregate { fields } = arr {
                            fields.get(idx).map(|(_, val)| val.clone()).ok_or_else(|| {
                                ComptimeError::type_error(format!(
                                    "index {} out of bounds for array",
                                    idx
                                ))
                            })
                        } else {
                            return Err(ComptimeError::type_error(format!(
                                "cannot index into non-aggregate type (index {}) — \
                                 `ptr[i]` requires a pointer to an array or aggregate",
                                idx,
                            )));
                        }
                    }
                    ComptimeValue::Aggregate { fields } => fields
                        .into_iter()
                        .nth(idx)
                        .map(|(_, val)| val)
                        .ok_or_else(|| {
                            ComptimeError::type_error(format!(
                                "index {} out of bounds for array",
                                idx
                            ))
                        }),
                    _ => Err(ComptimeError::type_error(
                        "indexing is only supported on Aggregate and Pointer values in comptime",
                    )),
                }
            }
            HirExpr::TypeInfo(ty, _) => {
                // @typeInfo(T) returns a structured TypeInfo value describing
                // the type's fields, variants, parameters, etc.
                let info = crate::hir::generate::get_type_info(self.ctx, self.symbols, *ty);
                Ok(ComptimeValue::TypeInfo(Box::new(info)))
            }
            HirExpr::LayoutOf(ty, _) => {
                // layout_of!(T) returns a LayoutDescriptor describing the
                // type's size, alignment, and field offsets.
                // Resolve the AST type to a TypeId first.
                let ty_id = self.resolve_ast_type(ty)?;
                // debug_assert — if MutVisitor skips generic substitution
                // inside LayoutOf's AST type (see walk_expr_mut in visit.rs),
                // the resolved TypeId may still contain InferVar.  This
                // catches that case at test/dev time with a clear message.
                debug_assert!(
                    !self.ctx.is_infer_var(ty_id),
                    "layout_of! resolved type contains InferVar — \
                     MutVisitor likely skipped generic substitution \
                     inside LayoutOf's AST type"
                );
                use crate::hir::target::layout::compute_adt_layout;
                let target = self.ctx.target.clone();
                let layout =
                    compute_adt_layout(self.ctx, Some(self.symbols), &target, ty_id, self.diag)
                        .ok_or_else(|| {
                            ComptimeError::type_error(
                                "layout_of! requires a concrete type with known layout",
                            )
                        })?;
                Ok(ComptimeValue::LayoutDescriptor(Box::new(layout)))
            }
            HirExpr::CompileError(msg, _) => Err(ComptimeError::AssertionFailed(msg.clone())),
            HirExpr::StructLit { fields, .. } => {
                let mut agg_fields = Vec::new();
                for (name, expr) in fields {
                    let val = self.eval_expr(expr)?;
                    agg_fields.push((*name, val));
                }
                Ok(ComptimeValue::Aggregate { fields: agg_fields })
            }
            HirExpr::Tuple(elems, _, _) => {
                let mut agg_fields = Vec::with_capacity(elems.len());
                for (i, expr) in elems.iter().enumerate() {
                    let val = self.eval_expr(expr)?;
                    agg_fields.push((tuple_field_name(i), val));
                }
                Ok(ComptimeValue::Aggregate { fields: agg_fields })
            }
            HirExpr::Array(elems, _, _) => {
                let mut agg_fields = Vec::with_capacity(elems.len());
                for (i, expr) in elems.iter().enumerate() {
                    let val = self.eval_expr(expr)?;
                    agg_fields.push((array_field_name(i), val));
                }
                Ok(ComptimeValue::Aggregate { fields: agg_fields })
            }
            HirExpr::TypeAnnotated { expr, .. } => self.eval_expr(expr),
            HirExpr::Cast {
                expr,
                ty,
                safe: _,
                rounding,
                ..
            } => {
                let val = self.eval_expr(expr)?;
                let target_tag = crate::hir::types::TypeTag::from(self.ctx.get(*ty));
                match (val, target_tag) {
                    (ComptimeValue::Int(n), crate::hir::types::TypeTag::Int) => {
                        check_range(n, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Int(n), crate::hir::types::TypeTag::UInt) => {
                        if n < 0 {
                            return Err(ComptimeError::type_error(
                                "cannot cast negative integer to unsigned type",
                            ));
                        }
                        check_range(n, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Int(n), crate::hir::types::TypeTag::Float) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            n as f64,
                            "comptime int-to-float cast",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    (ComptimeValue::Int(n), crate::hir::types::TypeTag::Bool) => {
                        Ok(ComptimeValue::Bool(n != 0))
                    }
                    (ComptimeValue::Bool(b), crate::hir::types::TypeTag::Int) => {
                        check_range(if b { 1 } else { 0 }, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Bool(b), crate::hir::types::TypeTag::UInt) => {
                        check_range(if b { 1 } else { 0 }, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Float(f), tag) if tag == crate::hir::types::TypeTag::Int
                        || tag == crate::hir::types::TypeTag::UInt =>
                    {
                        if f.is_nan() || f.is_infinite() {
                            return Err(ComptimeError::type_error(format!(
                                "cannot cast {} float to integer",
                                if f.is_nan() { "NaN" } else { "infinite" },
                            )));
                        }
                        let rounded = match rounding.unwrap_or(crate::ast::Rounding::Trunc) {
                            crate::ast::Rounding::Round => f.round_ties_even(),
                            crate::ast::Rounding::Trunc => f.trunc(),
                            crate::ast::Rounding::Ceil => f.ceil(),
                            crate::ast::Rounding::Floor => f.floor(),
                        };
                        if tag == crate::hir::types::TypeTag::UInt && rounded < 0.0 {
                            return Err(ComptimeError::type_error(
                                "cannot cast negative float to unsigned integer",
                            ));
                        }
                        // Check range BEFORE the `as i128` cast to avoid misleading
                        // "integer overflow" error when the saturating cast produces
                        // i128::MAX/MIN but the target type is smaller (e.g. Int<32>).
                        let max_int = i128::MAX as f64;
                        let min_int = i128::MIN as f64;
                        if rounded > max_int || rounded < min_int {
                            return Err(ComptimeError::type_error(format!(
                                "cannot cast float value {} to integer — value exceeds \
                                 representable integer range ({} .. {})",
                                f,
                                i128::MIN,
                                i128::MAX,
                            )));
                        }
                        let n = rounded as i128;
                        check_range(n, *ty, self.ctx).map(ComptimeValue::Int)
                    }
                    (ComptimeValue::Float(f), crate::hir::types::TypeTag::Float) => {
                        Ok(ComptimeValue::Float(checked_float_typed(
                            f,
                            "comptime float cast",
                            *ty,
                            self.ctx,
                        )?))
                    }
                    (v, tag) => Err(ComptimeError::type_error(format!(
                        "unsupported comptime cast from {} to {}",
                        match v {
                            ComptimeValue::Int(_) => "Int",
                            ComptimeValue::Float(_) => "Float",
                            ComptimeValue::Bool(_) => "Bool",
                            ComptimeValue::String(_) => "String",
                            ComptimeValue::Unit => "Unit",
                            ComptimeValue::Type(_) => "Type",
                            ComptimeValue::Aggregate { .. } => "Aggregate",
                            ComptimeValue::Pointer { .. } => "Pointer",
                            ComptimeValue::TypeInfo(_) => "TypeInfo",
                            ComptimeValue::LayoutDescriptor(_) => "LayoutDescriptor",
                        },
                        format!("{:?}", tag),
                    ))),
                }
            }
            HirExpr::EnumLit {
                path,
                variant,
                payload,
                ..
            } => {
                // Store variant + path + optional payload.
                // The first field is the variant name (used for matching).
                let mut fields = vec![(*variant, ComptimeValue::Unit)];
                // Second field: the type path, so patterns can distinguish
                // e.g. Result::Ok from MyEnum::Ok.
                let path_str = path
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                fields.push((
                    Symbol::intern("$path"),
                    ComptimeValue::String(Arc::from(path_str)),
                ));
                debug_assert_eq!(
                    fields[0].0.as_str(),
                    variant.as_str(),
                    "variant must be at index 0"
                );
                debug_assert_eq!(
                    fields[1].0.as_str(),
                    "$path",
                    "$path metadata must be at index 1"
                );
                if let Some(payload_expr) = payload {
                    let val = self.eval_expr(payload_expr)?;
                    fields.push((Symbol::intern(PAYLOAD_FIELD), val));
                }
                Ok(ComptimeValue::Aggregate { fields })
            }
            HirExpr::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                let val = self.eval_expr(scrutinee)?;
                let mut bindings = Vec::new();
                if self.eval_pattern(pattern, &val, &mut bindings)? {
                    // `if let` binds its pattern exactly like a `match` arm does.
                    let bound_names: Vec<Symbol> = bindings.iter().map(|(name, _)| *name).collect();
                    let next_slot_at_entry = self.enter_pattern_scope(bindings)?;
                    let outcome = self.eval_block(then_branch);
                    self.leave_pattern_scope(next_slot_at_entry, bound_names);
                    outcome
                } else if let Some(else_branch) = else_branch {
                    self.eval_block(else_branch)
                } else {
                    Ok(ComptimeValue::Unit)
                }
            }
            HirExpr::Match {
                scrutinee, arms, ..
            } => self.eval_match(scrutinee, arms),
            // ── Partially supported expression types ──────────────────
            HirExpr::Closure { body, params, .. } => {
                if params.is_empty() {
                    // Zero-parameter closure: evaluate the body immediately in an
                    // isolated lexical scope (same discipline as a block).
                    self.eval_scoped_block(body)
                } else {
                    Err(ComptimeError::Deferred)
                }
            }
            HirExpr::Try { expr, .. } => {
                // `expr?` — in comptime, just evaluate the expression.
                self.eval_expr(expr)
            }
            HirExpr::Catch { expr, branches, .. } => {
                let val = self.eval_expr(expr)?;
                // For comptime, the expression succeeded — return it.
                // If it had failed, we'd match branches, but in comptime
                // errors are propagated via ComptimeError, not catch.
                Ok(val)
            }
            HirExpr::LeaveWith { expr, .. } => {
                // `leave with expr` — comptime error exit.
                // Evaluate the expression for its side effects, then
                // return a type error since comptime can't have error exits.
                let _val = self.eval_expr(expr)?;
                Err(ComptimeError::not_allowed(
                    "`leave with` is not supported in comptime context",
                ))
            }
            HirExpr::Await { expr, .. } => {
                let _val = self.eval_expr(expr)?;
                Err(ComptimeError::not_allowed(
                    "`await` is not supported in comptime context",
                ))
            }
            HirExpr::UnsafeBlock { body, .. } => {
                // Unsafe blocks in comptime: evaluate the body.
                // The checker already verifies that comptime code cannot
                // call @trusted/@io functions, so unsafe is just a block.
                self.eval_scoped_block(body)
            }
            HirExpr::PolyBox { expr, .. } => {
                // `poly(expr)` — box a polymorphic expression.
                self.eval_expr(expr)
            }
            HirExpr::PolyUnbox { expr, .. } => {
                // `unbox(expr)` — unbox a polymorphic expression.
                self.eval_expr(expr)
            }
            HirExpr::AttrAccess { base, attr, .. } => {
                // `T'default` — access a type attribute.
                let base_val = self.eval_expr(base)?;
                let attr_name = attr.as_str();
                match attr_name {
                    "default" => {
                        // T'default — return the type itself as a value.
                        Ok(base_val)
                    }
                    _ => Err(ComptimeError::type_error(format!(
                        "unknown type attribute `{:?}'{}`",
                        base_val, attr_name,
                    ))),
                }
            }
            HirExpr::Return { value, .. } => {
                let val = self.eval_expr(value)?;
                if let Some(existing) = &self.returning {
                    Ok(existing.clone())
                } else {
                    self.returning = Some(val.clone());
                    Ok(val)
                }
            }
            _ => Err(ComptimeError::Deferred),
        }
    }

    /// Evaluate a match expression in comptime.
    /// Evaluates the scrutinee, then tries each arm's pattern.
    /// Supports guard expressions (`if guard` on each arm).
    fn eval_match(
        &mut self,
        scrutinee: &HirExpr<'input>,
        arms: &[HirMatchArm<'input>],
    ) -> Result<ComptimeValue<'input>, ComptimeError> {
        let val = self.eval_expr(scrutinee)?;
        for arm in arms {
            let mut bindings = Vec::new();
            if self.eval_pattern(&arm.pattern, &val, &mut bindings)? {
                // Pattern bindings live in the arm's own scope: they shadow outer names for the guard and
                // the body only, and their slots are reclaimed when the arm finishes — the same discipline
                // `VariableDef` follows inside a scoped block.
                let bound_names: Vec<Symbol> = bindings.iter().map(|(name, _)| *name).collect();
                let next_slot_at_entry = self.enter_pattern_scope(bindings)?;
                let outcome = match &arm.guard {
                    Some(guard) => match self.eval_expr(guard) {
                        Ok(ComptimeValue::Bool(true)) => Some(self.eval_expr(&arm.body)),
                        Ok(ComptimeValue::Bool(false)) => None,
                        Ok(_) => {
                            self.leave_pattern_scope(next_slot_at_entry, bound_names);
                            return Err(ComptimeError::type_error(
                                "match arm guard must evaluate to a boolean",
                            ));
                        }
                        Err(err) => {
                            self.leave_pattern_scope(next_slot_at_entry, bound_names);
                            return Err(err);
                        }
                    },
                    None => Some(self.eval_expr(&arm.body)),
                };
                // Leave the arm's scope: restore shadowed slots, drop the rest, reclaim the slots.
                self.leave_pattern_scope(next_slot_at_entry, bound_names);
                if let Some(result) = outcome {
                    return result;
                }
            }
        }
        Err(ComptimeError::type_error(
            "non-exhaustive match: no arm matched the value",
        ))
    }

    /// Check if a comptime value matches a pattern, collecting the bindings it introduces.
    ///
    /// Named patterns (`Some(n)`, `x`) append `(name, value)` pairs to `bindings`; the caller installs them
    /// in the arm's scope, so a comptime body may reference what its pattern bound.
    fn eval_pattern(
        &mut self,
        pattern: &HirPattern<'input>,
        val: &ComptimeValue<'input>,
        bindings: &mut Vec<(Symbol, ComptimeValue<'input>)>,
    ) -> Result<bool, ComptimeError> {
        match pattern {
            HirPattern::Wildcard(_) => Ok(true),
            HirPattern::Ident(name, _, _) => {
                bindings.push((*name, val.clone()));
                Ok(true)
            }
            HirPattern::Literal(pat_expr, _) => {
                let pat_val = self.eval_expr(pat_expr)?;
                let matched = match (&pat_val, val) {
                    (ComptimeValue::Int(a), ComptimeValue::Int(b)) => a == b,
                    (ComptimeValue::Float(a), ComptimeValue::Float(b)) => {
                        // Exact bitwise comparison for comptime pattern matching.
                        // `a.to_bits() == b.to_bits()` matches identical bit patterns,
                        // including NaN == NaN (unlike IEEE 754).  This is intentional:
                        // comptime code should not depend on floating-point semantics.
                        a.to_bits() == b.to_bits()
                    }
                    (ComptimeValue::Bool(a), ComptimeValue::Bool(b)) => a == b,
                    (ComptimeValue::String(a), ComptimeValue::String(b)) => a == b,
                    (ComptimeValue::Unit, ComptimeValue::Unit) => true,
                    _ => false,
                };
                Ok(matched)
            }
            HirPattern::Enum {
                path,
                variant,
                inner,
                ..
            } => match val {
                ComptimeValue::Aggregate { fields } => {
                    // The EnumLit handler stores the variant name as the
                    // first field (index 0) — check it by position rather
                    // than scanning all fields by name, avoiding false
                    // matches when a variant name coincides with a
                    // metadata field name like "$path" or "payload".
                    let variant_matches = fields
                        .first()
                        .map(|(name, _)| *name == *variant)
                        .unwrap_or(false);
                    if !variant_matches {
                        return Ok(false);
                    }
                    // Also check the enum type path if present in the
                    // pattern (e.g. Result::Ok vs MyEnum::Ok).
                    // Look up "$path" by name rather than relying on position index.
                    let path_matches = if !path.is_empty() {
                        let pattern_path = path
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join("::");
                        fields
                            .iter()
                            .find_map(|(name, val)| {
                                if name.eq_str("$path") {
                                    Some(matches!(val, ComptimeValue::String(s) if s.as_ref() == pattern_path))
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(false)
                    } else {
                        true
                    };
                    if !path_matches {
                        return Ok(false);
                    }
                    // If there's an inner pattern, match it against the
                    // payload field (stored at the last position only when
                    // the enum variant has a payload).
                    if let Some(inner_pat) = inner {
                        match fields.iter().find(|(name, _)| name.eq_str(PAYLOAD_FIELD)) {
                            Some((_, v)) => self.eval_pattern(inner_pat, v, bindings),
                            None => Ok(false),
                        }
                    } else {
                        Ok(true)
                    }
                }
                _ => Ok(false),
            },
            HirPattern::Tuple(patterns, _) => match val {
                ComptimeValue::Aggregate { fields } => {
                    if fields.len() != patterns.len() {
                        return Ok(false);
                    }
                    for (p, (_, v)) in patterns.iter().zip(fields.iter()) {
                        if !self.eval_pattern(p, v, bindings)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            HirPattern::Struct { fields, rest: _, .. } => match val {
                ComptimeValue::Aggregate { fields: val_fields } => {
                    for (field_name, pat) in fields {
                        let field_val = val_fields.iter().find(|(n, _)| n == field_name);
                        match field_val {
                            Some((_, v)) => {
                                if !self.eval_pattern(pat, v, bindings)? {
                                    return Ok(false);
                                }
                            }
                            None => {
                                // `..` tolerates extra fields on the value; a
                                // missing explicitly named field never matches.
                                return Ok(false);
                            }
                        }
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            HirPattern::Or(alternatives, _) => {
                for alt in alternatives {
                    if self.eval_pattern(alt, val, bindings)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            HirPattern::Slice(before, mid, after, _) => match val {
                ComptimeValue::Aggregate { fields } => {
                    let total = before.len() + after.len();
                    if fields.len() < total {
                        return Ok(false);
                    }
                    let remaining = fields.len() - total;
                    if mid.is_none() && remaining != 0 {
                        return Ok(false);
                    }
                    let mut pos = 0;
                    for p in before {
                        if !self.eval_pattern(p, &fields[pos].1, bindings)? {
                            return Ok(false);
                        }
                        pos += 1;
                    }
                    if let Some(mid_pat) = mid {
                        let mid_fields: Vec<(Symbol, ComptimeValue)> =
                            fields.iter().skip(pos).take(remaining).cloned().collect();
                        if !self.eval_pattern(
                            mid_pat,
                            &ComptimeValue::Aggregate { fields: mid_fields },
                            bindings,
                        )? {
                            return Ok(false);
                        }
                        pos += remaining;
                    }
                    for p in after {
                        if !self.eval_pattern(p, &fields[pos].1, bindings)? {
                            return Ok(false);
                        }
                        pos += 1;
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            HirPattern::Error(_) => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Span;

    #[test]
    fn unsigned_range_127_does_not_overflow() {
        assert_eq!(unsigned_range(127), (0, i128::MAX));
        assert_eq!(unsigned_range(128), (0, i128::MAX));
        assert_eq!(unsigned_range(8), (0, 255));
    }

    /// The producer's ordering contract and the window it feeds: outer frames first, then the inner
    /// call stack, with the middle elided and the marker armed.
    ///
    /// This is the half the `kind.rs` tests cannot see — they are handed a `Traceback`, not the
    /// evaluator's composition of the two sources.
    #[test]
    fn compose_traceback_orders_outer_then_inner_and_elides_the_middle() {
        let span = |i: u32| Some(Span::new(FileId::DUMMY, i, i + 1));
        let outer: Vec<(ComptimeReason, Option<Span>)> = (0..3)
            .map(|i| (ComptimeReason::ComptimeBlock, span(100 + i)))
            .collect();
        let inner: Vec<(ComptimeReason, Option<Span>)> = (0..20)
            .map(|i| (ComptimeReason::ComptimeFnCall, span(i)))
            .collect();

        let traceback = compose_traceback(&outer, inner);
        assert_eq!(traceback.len(), 23, "len counts every pushed frame");
        assert_eq!(
            traceback.iter().count(),
            16,
            "retention is the bounded window"
        );
        assert_eq!(traceback.dropped(), 7, "23 frames, 16 retained");
        assert!(
            traceback.dropped_new(),
            "the elided middle frames were new information"
        );

        let offsets: Vec<u32> = traceback
            .iter()
            .map(|(_, frame_span)| frame_span.expect("every frame here has a span").start)
            .collect();
        assert_eq!(
            offsets,
            vec![100, 101, 102, 0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 17, 18, 19],
            "head = outer frames + innermost inner; tail = outermost inner frames"
        );
    }
}
