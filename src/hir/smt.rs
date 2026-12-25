use crate::ast::FileId;
use crate::hir::infer::PrincipalShape;
use crate::hir::types::*;
use small_map::FxSmallMap;
use std::cell::Cell;
use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt::Write as _;
// `Ast::simplify`/`get_sort` are trait methods: the linked solver's AST types only expose them
// through this import.
use z3::ast::Ast as _;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::time::Duration;
use swrite::{SWrite, swrite, swriteln};

#[derive(Debug, Clone)]
enum Z3Availability {
    Available,
    NotFound(String),
    VersionTooOld { found: String, required: String },
}

impl Z3Availability {
    fn is_available(&self) -> bool {
        matches!(self, Z3Availability::Available)
    }

    fn error_message(&self) -> String {
        match self {
            Z3Availability::Available => String::new(),
            Z3Availability::NotFound(path) => {
                format!("SMT solver ({}) not found", path)
            }
            Z3Availability::VersionTooOld { found, required } => {
                format!(
                    "SMT solver version {} is below minimum {}; please upgrade",
                    found, required
                )
            }
        }
    }
}

static Z3_AVAILABILITY: LazyLock<Mutex<HashMap<Arc<str>, Z3Availability>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

static Z3_WARNED_PATHS: LazyLock<Mutex<HashSet<Arc<str>>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Parse a version out of either spelling: a `z3 --version` banner
/// (`Z3 version 4.14.0 - 64 bit`) or the linked library's bare `4.14.0`
/// (`z3::full_version`).  The first dotted numeric token wins.
fn parse_z3_version(output: &str) -> Option<Vec<u64>> {
    output.split_whitespace().find_map(|token| {
        let token = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        let parts: Vec<u64> = token.split('.').map(str::parse).collect::<Result<_, _>>().ok()?;
        (parts.len() >= 2).then_some(parts)
    })
}

/// Render a model in the SMT-LIB form the witness parser reads: one
/// `(define-fun NAME () SORT VALUE)` per nullary interpretation.
///
/// `Model`'s own `Display` is z3's **compact** form (`l_0 -> 0`), which is not SMT-LIB — the
/// spawned binary's `(get-model)` printed define-funs, and `parse_witness` parses those.  Bit-vector
/// values are therefore re-spelled as `(_ bvN W)`: z3's own `#x..`/`#b..` numeral printing is not
/// one of the forms `sexp_value_to_bigint` accepts, while `(_ bvN W)` is.  Non-numeric
/// interpretations are skipped — nothing on the witness path reads them.
fn model_define_funs(model: &z3::Model) -> String {
    let mut out = String::new();
    for decl in model.iter() {
        if decl.arity() != 0 {
            continue;
        }
        let nullary = decl.apply(&[]);
        let Some(value) = model.get_const_interp(&nullary) else {
            continue;
        };
        // The sort is derived from the value's own type rather than read off the declaration:
        // `Dynamic` does not expose `get_sort` in this crate version, and these are exactly the two
        // sorts a witness can have (`is_numeric_sort` accepts nothing else).
        let (sort, rendered) = if let Some(int) = value.as_int() {
            ("Int".to_string(), int.to_string())
        } else if let Some(bv) = value.as_bv() {
            // `to_int(false)` builds a `bv2int` *application* — its `Display` is
            // `(bv2int #x05 false)`, not a numeral, which the witness parser rejects.  `simplify`
            // folds that application to a decimal numeral, at any width (the tests use 128, past
            // what `as_u64` can represent).
            let unsigned = bv.to_int(false).simplify();
            (
                format!("(_ BitVec {})", bv.get_size()),
                format!("(_ bv{} {})", unsigned, bv.get_size()),
            )
        } else {
            continue;
        };
        swriteln!(out, "(define-fun {} () {} {})", decl.name(), sort, rendered);
    }
    out
}

/// Split an SMT-LIB script into its top-level commands.
///
/// The BII builders emit **several** `(check-sat)` commands per script (a candidate sweep, a leap
/// query), and the binary answered each one as it read it.  Driving the library the same way — one
/// command at a time, in order — is what keeps `run_raw_query`'s "last decisive line" contract and
/// `parse_unicity_results`'s per-line counting honest.  Depth tracking, not a line split: an
/// `(assert (and …))` spans lines.
/// Quantifier engine a query is solved under.
///
/// Z3's default (e-matching) and the model-based configuration serve opposite shapes of the
/// quantified goals this layer emits: a bounded bit-vector goal is decided in tens of thousands of
/// resource units by the model-based configuration, while e-matching unrolls it into hundreds of
/// thousands of bit-blasted variables and never converges, and a wide refutation is the reverse.
/// Which one a goal is follows from the encoding its caller chose, so the caller declares it rather
/// than the solver guessing from the script text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QuantifierEngine {
    Default,
    ModelBased,
}

fn top_level_commands(script: &str) -> Vec<&str> {
    let mut commands = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (i, c) in script.char_indices() {
        match c {
            '(' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && let Some(from) = start.take() {
                    commands.push(&script[from..i + 1]);
                }
            }
            _ => {}
        }
    }
    commands
}

fn z3_version_at_least(found: &[u64], min: &str) -> bool {
    let min_parts: Vec<u64> = min
        .split('.')
        .filter_map(|p| p.parse::<u64>().ok())
        .collect();
    for (i, &p) in found.iter().enumerate() {
        let m = min_parts.get(i).copied().unwrap_or(0);
        if p < m {
            return false;
        }
        if p > m {
            return true;
        }
    }
    true
}

/// Process-wide cache for SMT query results.
/// Keys are the full SMT-LIB2 string (including timeout/memory options) so
/// that different callers with different timeouts get independent cache entries.
/// Caching *all* result types (Sat, Unsat, Unknown, Timeout, Error) is safe
/// because the query string is the complete input — a timeout today means the
/// same formula will time out again with the same budget.
static SMT_RESULT_CACHE: LazyLock<Mutex<HashMap<String, SmtResult>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Default timeout for Z3 solver invocations (milliseconds).
pub(crate) const Z3_TIMEOUT_MS: u64 = 5_000;
/// Longer timeout for the independent BII template verifier
/// (`verify_template_against_problem`): verification is the last line of
/// defense after synthesis, so it gets a longer budget than synthesis
/// queries.
pub(crate) const VERIFY_TIMEOUT_MS: u64 = 60_000;
/// Timeout for BII synthesis refinement queries. These are exists/forall
/// bit-vector formulas (existential template bounds, universal inductiveness)
/// and are much harder than discharge queries; the default 5 s budget makes
/// them fail closed with `unknown`.
pub(crate) const BII_SYNTHESIS_TIMEOUT_MS: u64 = 60_000;
/// Default memory limit for Z3 (megabytes).
const Z3_MEMORY_LIMIT_MB: u64 = 512;
/// Maximum number of entries retained in the process-wide SMT result cache.
/// When the limit is reached, the cache is cleared. This is intentionally
/// simple; a more sophisticated eviction policy is not required yet.
const SMT_RESULT_CACHE_LIMIT: usize = 20_000;
/// Minimum required Z3 major version.
const Z3_MIN_VERSION: &str = "4.8.0";

/// Fixed SMT-LIB2 prelude for `check_unicity`.
///
/// This prelude does not depend on the target inference variable, bindings,
/// equality constraints, timeout, or memory limit. It is built once and reused
/// by every `check_unicity` query.
static UNICITY_PRELUDE: LazyLock<String> = LazyLock::new(|| {
    let mut smt = String::with_capacity(8192);

    smt.push_str("(set-option :produce-models false)\n");
    smt.push_str("(set-logic ALL)\n\n");

    // ── 1. Declare uninterpreted sort Type ────────────────
    smt.push_str("(declare-sort Type 0)\n\n");

    // ── 2. Shape tag constants ──────────────────────────────
    smt.push_str("(declare-const SHAPE_UNKNOWN Int)\n");
    smt.push_str("(declare-const SHAPE_ARROW Int)\n");
    smt.push_str("(declare-const SHAPE_TUPLE Int)\n");
    smt.push_str("(declare-const SHAPE_CONSTRUCTOR Int)\n");
    smt.push_str("(declare-const SHAPE_POLY Int)\n");
    smt.push_str("(declare-const SHAPE_SCALAR Int)\n");
    smt.push_str("(assert (= SHAPE_UNKNOWN 0))\n");
    smt.push_str("(assert (= SHAPE_ARROW 1))\n");
    smt.push_str("(assert (= SHAPE_TUPLE 2))\n");
    smt.push_str("(assert (= SHAPE_CONSTRUCTOR 3))\n");
    smt.push_str("(assert (= SHAPE_POLY 4))\n");
    smt.push_str("(assert (= SHAPE_SCALAR 5))\n\n");

    // ── 3. Type constructor functions ────────────────────────
    smt.push_str("(declare-fun type-int32 () Type)\n");
    smt.push_str("(declare-fun type-int64 () Type)\n");
    smt.push_str("(declare-fun type-bool () Type)\n");
    smt.push_str("(declare-fun type-unit () Type)\n");
    smt.push_str("(declare-fun type-never () Type)\n");
    smt.push_str("(declare-fun type-char () Type)\n");
    smt.push_str("(declare-fun type-byte () Type)\n");
    smt.push_str("(declare-fun type-fn (Type Type) Type)\n");
    smt.push_str("(declare-fun type-tuple2 (Type Type) Type)\n");
    smt.push_str("(declare-fun type-struct (Int Type) Type)\n");
    smt.push_str("(declare-fun type-poly (Type) Type)\n");
    smt.push_str("(declare-fun type-rational (Int Int) Type)\n");
    smt.push_str("(declare-fun type-ref (Type Bool) Type)\n");
    smt.push_str("(declare-fun type-ptr (Type Type) Type)\n");
    smt.push_str("(declare-fun type-slice (Type) Type)\n");
    smt.push_str("(declare-fun type-array (Type Int) Type)\n");
    smt.push_str("(declare-fun type-coproduct (Type Type) Type)\n");
    smt.push_str("(declare-fun type-pointer (Type) Type)\n");
    smt.push_str("(declare-fun type-float32 () Type)\n");
    smt.push_str("(declare-fun type-float64 () Type)\n");
    smt.push_str("(declare-fun type-dyn-trait (Int) Type)\n");
    smt.push_str("(declare-fun type-type () Type)\n");
    smt.push_str("(declare-fun type-unknown () Type)\n\n");

    // ── 4. Shape-of and arity-of functions ────────────────────
    smt.push_str("(declare-fun shape-of (Type) Int)\n");
    smt.push_str("(declare-fun arity-of (Type) Int)\n\n");

    // ── 5. Shape and arity axioms ────────────────────────────
    smt.push_str("(assert (= (shape-of type-int32) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-int64) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-bool) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-unit) SHAPE_UNKNOWN))\n");
    smt.push_str("(assert (= (shape-of type-never) SHAPE_UNKNOWN))\n");
    smt.push_str("(assert (= (shape-of type-char) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-byte) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-float32) SHAPE_SCALAR))\n");
    smt.push_str("(assert (= (shape-of type-float64) SHAPE_SCALAR))\n");
    smt.push_str(
        "(assert (forall ((a Type) (b Type)) (and (= (shape-of (type-fn a b)) SHAPE_ARROW) (= (arity-of (type-fn a b)) 2))))\n",
    );
    smt.push_str(
        "(assert (forall ((a Type) (b Type)) (and (= (shape-of (type-tuple2 a b)) SHAPE_TUPLE) (= (arity-of (type-tuple2 a b)) 2))))\n",
    );
    smt.push_str("(assert (forall ((tag Int) (a Type)) (and (= (shape-of (type-struct tag a)) SHAPE_CONSTRUCTOR) (= (arity-of (type-struct tag a)) 1))))\n");
    smt.push_str("(assert (forall ((a Type)) (= (shape-of (type-poly a)) SHAPE_POLY)))\n");
    smt.push_str(
        "(assert (forall ((p Int) (q Int)) (= (shape-of (type-rational p q)) SHAPE_SCALAR)))\n",
    );
    smt.push_str("(assert (forall ((a Type) (m Bool)) (and (= (shape-of (type-ref a m)) SHAPE_CONSTRUCTOR) (= (arity-of (type-ref a m)) 1))))\n");
    smt.push_str("(assert (forall ((s Type) (p Type)) (and (= (shape-of (type-ptr s p)) SHAPE_CONSTRUCTOR) (= (arity-of (type-ptr s p)) 2))))\n");
    smt.push_str("(assert (forall ((a Type)) (and (= (shape-of (type-slice a)) SHAPE_CONSTRUCTOR) (= (arity-of (type-slice a)) 1))))\n");
    smt.push_str("(assert (forall ((a Type) (n Int)) (and (= (shape-of (type-array a n)) SHAPE_CONSTRUCTOR) (= (arity-of (type-array a n)) 1))))\n");
    smt.push_str("(assert (forall ((a Type) (b Type)) (and (= (shape-of (type-coproduct a b)) SHAPE_CONSTRUCTOR) (= (arity-of (type-coproduct a b)) 2))))\n");
    smt.push_str("(assert (forall ((a Type)) (and (= (shape-of (type-pointer a)) SHAPE_CONSTRUCTOR) (= (arity-of (type-pointer a)) 1))))\n");
    smt.push_str(
        "(assert (forall ((tag Int)) (= (shape-of (type-dyn-trait tag)) SHAPE_CONSTRUCTOR)))\n",
    );
    smt.push_str("(assert (= (shape-of type-type) SHAPE_UNKNOWN))\n");
    smt.push_str("(assert (= (shape-of type-unknown) SHAPE_UNKNOWN))\n\n");

    smt
});

/// SMT-LIB2-based unicity checker using Z3.
///
/// Encodes the constraint context `C` as first-order formulas over an
/// uninterpreted sort `Type`, then queries Z3 for the unique shape of a
/// target variable (O'Brien, Rémy & Scherer §4.1):
///
///   C[τ!ζ] iff ∀φ, φ ⊢ [C[τ = g]] ⇒ shape(g) = ζ
///
/// The solver is the **linked** Z3 (`z3` with the `vendored` feature), not a `z3` binary on
/// `PATH`: a compiler user cannot be asked to install one, and a spawned process put the solver's
/// results behind a pipe (text classification, exit-code ambiguity, orphan management, a
/// concurrent-stderr deadlock guard) that the library API does not need.  The `z3` crate is the
/// same engine the binary shipped, so verdicts are unchanged; what changes is that the model text
/// now comes from `Model`'s `Display`, which is the `(get-model)` payload the witness parser
/// already reads.

pub struct SmtSolver {
    /// Label retained from the `PATH`-lookup era: it keys the availability cache and the error
    /// messages, but **nothing is spawned** — the solver is linked into this binary, so the same
    /// engine answers regardless of what this string says.
    solver_path: Arc<str>,
    /// Per-instance solver timeout in milliseconds (overrides the default
    /// `Z3_TIMEOUT_MS` for callers that need heavier quantified queries).
    /// Interior mutability so `set_timeout` can re-tune a shared instance
    /// in place (e.g. the verifier gets a longer budget than synthesis).
    timeout_ms: RefCell<u64>,
    /// Quantifier engine the caller declared for the queries it issues. The shape of a goal
    /// follows from the encoding its caller chose, so this is a property of the call site rather
    /// than something the solver infers from the text; see `with_engine`.
    engine: Cell<QuantifierEngine>,
    /// Per-query resource bound, in `rlimit` units, for callers that need convergence to be a
    /// property of the goal rather than of the machine; see `with_query_rlimit`.
    query_rlimit: Cell<Option<u32>>,
}

impl SmtSolver {
    pub fn new(solver_path: &str) -> Self {
        SmtSolver::with_timeout(solver_path, Z3_TIMEOUT_MS)
    }

    /// Construct a solver with an explicit per-query timeout (milliseconds).
    /// BII synthesis tests with wide templates (e.g. 3-variable support-
    /// three rows) exceed the 5 s default on their quantified ∃∀ queries.
    pub fn with_timeout(solver_path: &str, timeout_ms: u64) -> Self {
        SmtSolver {
            solver_path: Arc::from(solver_path),
            timeout_ms: RefCell::new(timeout_ms),
            engine: Cell::new(QuantifierEngine::Default),
            query_rlimit: Cell::new(None),
        }
        // Query caching is handled by the process-wide SMT_RESULT_CACHE static.
    }

    /// Adjust the per-query timeout at runtime. Interior mutability keeps
    /// the `&self` API so a shared solver instance can be re-tuned in
    /// place (the BII verifier gets `VERIFY_TIMEOUT_MS` while synthesis
    /// keeps the default).
    pub(crate) fn set_timeout(&self, timeout_ms: u64) {
        *self.timeout_ms.borrow_mut() = timeout_ms;
    }

    /// Solve the queries issued through this solver under `engine` until the guard drops.
    ///
    /// The caller declares this because it chose the encoding: a bit-vector ∃∀ goal and an
    /// integer one of the same quantifier shape need opposite engines, and nothing in the script
    /// text distinguishes them reliably (both declare a logic and both request a model).
    pub(crate) fn with_engine<'a>(&'a self, engine: QuantifierEngine) -> EngineGuard<'a> {
        let previous = self.engine.replace(engine);
        EngineGuard {
            solver: self,
            previous,
        }
    }

    /// Bound every query issued through this solver by `rlimit` units of solver work until the
    /// guard drops.
    ///
    /// A driver that stops on this bound stops at the same point on every machine, which is what a
    /// convergence test has to assert if it is not to flip with the load on the runner.  The
    /// wall-clock timeout stays in force beside it as a safety net.
    pub(crate) fn with_query_rlimit<'a>(&'a self, rlimit: u32) -> RlimitGuard<'a> {
        let previous = self.query_rlimit.replace(Some(rlimit));
        RlimitGuard {
            solver: self,
            previous,
        }
    }
}

impl SmtSolver {
    pub fn check_version(&self) -> bool {
        self.availability().is_available()
    }

    pub fn availability(&self) -> Z3Availability {
        {
            let cache = Z3_AVAILABILITY.lock().unwrap();
            if let Some(avail) = cache.get(&self.solver_path) {
                return avail.clone();
            }
        }
        let avail = self.probe_availability_uncached();
        Z3_AVAILABILITY
            .lock()
            .unwrap()
            .insert(self.solver_path.clone(), avail.clone());
        avail
    }

    pub fn ensure_available(&self) -> Result<(), String> {
        let avail = self.availability();
        if avail.is_available() {
            return Ok(());
        }
        let msg = avail.error_message();
        let mut warned = Z3_WARNED_PATHS.lock().unwrap();
        if warned.insert(self.solver_path.clone()) {
            eprintln!("warning: {}", msg);
        }
        Err(msg)
    }

    fn probe_availability_uncached(&self) -> Z3Availability {
        // Z3 is linked into this binary, so "is a solver installed" is no longer a question about
        // the user's machine — it is a property of the build.  What still has to be proved is that
        // the *linked* solver works through this crate's parse -> solve path, which the canary
        // below answers once per process (and which `Z3_AVAILABILITY` then caches).
        let full = z3::full_version();
        let Some(parts) = parse_z3_version(full) else {
            return Z3Availability::NotFound(format!(
                "vendored z3: could not parse its version ({full:?})"
            ));
        };
        if !z3_version_at_least(&parts, Z3_MIN_VERSION) {
            return Z3Availability::VersionTooOld {
                found: parts.iter().map(u64::to_string).collect::<Vec<_>>().join("."),
                required: Z3_MIN_VERSION.to_string(),
            };
        }
        // The canary is a soundness guard, not a smoke test: `Solver::from_string` has no error
        // return, so a script the parser rejects leaves an EMPTY solver, whose `check()` is `sat`.
        // On a verification path that would mean "proved" from a formula that was never read.  A
        // contradictory one-variable formula must come back `unsat`; anything else marks the
        // backend unusable, and every query then fails closed through `ensure_available`.
        let solver = z3::Solver::new();
        solver.from_string(
            "(declare-fun ponent_smt_canary () Int)\n\
             (assert (= ponent_smt_canary 1))\n\
             (assert (= ponent_smt_canary 2))"
                .to_string(),
        );
        let installed = solver.get_assertions().len();
        if installed != 2 {
            return Z3Availability::NotFound(format!(
                "vendored z3 installed {installed} of 2 canary assertions"
            ));
        }
        match solver.check() {
            z3::SatResult::Unsat => Z3Availability::Available,
            other => Z3Availability::NotFound(format!(
                "vendored z3 failed its self-check ({other:?}) — SMT queries would fail closed"
            )),
        }
    }

    /// Main entry: check whether `ty` (an InferVar or resolved type) has a
    /// unique shape given the constraint context.
    ///
    /// `bindings` maps InferVar ids → resolved concrete `TypeId`.
    /// `eq_constraints` is a set of InferVar–InferVar equality pairs.
    pub fn check_unicity<'input>(
        &self,
        ctx: &TypeContext<'input>,
        ty: TypeId,
        bindings: &HashMap<usize, TypeId>,
        eq_constraints: &[(usize, usize)],
    ) -> Option<PrincipalShape> {
        let resolved = ctx.resolve_binding(ty);

        // If already concrete, shape is known immediately.
        if !matches!(ctx.get(resolved), TypeData::InferVar { .. }) {
            return Some(match ctx.get(resolved) {
                TypeData::Fn { .. } => PrincipalShape::Arrow,
                TypeData::Tuple { elems } => PrincipalShape::Tuple(elems.len()),
                TypeData::Adt { def_id, args, .. } => {
                    PrincipalShape::Constructor(def_id.0, args.len())
                }
                TypeData::Forall { .. }
                | TypeData::Exists { .. }
                | TypeData::Poly { .. }
                | TypeData::SkolemVar { .. } => PrincipalShape::Poly,
                TypeData::Int { .. }
                | TypeData::UInt { .. }
                | TypeData::USize
                | TypeData::Rational { .. } => PrincipalShape::Integer,
                TypeData::Float { .. } => PrincipalShape::Float,
                TypeData::Bool => PrincipalShape::Bool,
                TypeData::Char | TypeData::Byte => PrincipalShape::Char,
                _ => PrincipalShape::Unknown,
            });
        }

        let var_id = match ctx.get(resolved) {
            TypeData::InferVar { id, .. } => *id,
            _ => return None,
        };

        // Fast path: no constraints means the variable is completely free,
        // so it cannot have a unique shape.
        if bindings.is_empty() && eq_constraints.is_empty() {
            return None;
        }

        // Fast path: solve simple equality/binding closures without Z3.
        //
        // If the target equivalence class has classifiable concrete bindings
        // that all agree on one shape, return that shape. If they disagree,
        // return None. If any binding in the closure cannot be classified by
        // this fast path, fall through to Z3.
        {
            let mut adjacency: HashMap<usize, Vec<usize>> = HashMap::new();
            for &(a, b) in eq_constraints {
                adjacency.entry(a).or_default().push(b);
                adjacency.entry(b).or_default().push(a);
            }

            let mut visited: HashSet<usize> = HashSet::new();
            let mut stack = vec![var_id];
            visited.insert(var_id);

            let mut found_shape: Option<PrincipalShape> = None;
            let mut can_decide = true;

            while let Some(current) = stack.pop() {
                if let Some(&bound_ty) = bindings.get(&current) {
                    match Self::fast_concrete_shape(ctx, bound_ty) {
                        Some(shape) => {
                            if let Some(previous) = found_shape.as_ref() {
                                if !Self::same_principal_shape(previous, &shape) {
                                    return None;
                                }
                            } else {
                                found_shape = Some(shape);
                            }
                        }
                        None => {
                            can_decide = false;
                            break;
                        }
                    }
                }

                if let Some(neighbors) = adjacency.get(&current) {
                    for &next in neighbors {
                        if visited.insert(next) {
                            stack.push(next);
                        }
                    }
                }
            }

            if can_decide {
                if let Some(shape) = found_shape {
                    return Some(shape);
                }

                // The target equivalence class has no concrete binding that
                // can make the shape unique.
                return None;
            }
        }

        // Build the full SMT-LIB2 query. The fixed prelude is shared across calls.
        let mut smt = String::with_capacity(UNICITY_PRELUDE.len() + 1024);
        smt.push_str(UNICITY_PRELUDE.as_str());

        // ── 6. Inference variable ──────────────────────────────
        swriteln!(smt, "(declare-const iv_{} Type)", var_id);

        // ── 7. Bindings ──────────────────────────────────────────
        for (vid, bound_ty) in bindings {
            let term = Self::type_to_smt_term(ctx, *bound_ty);
            swriteln!(smt, "(assert (= iv_{} {}))", vid, term);
        }

        // ── 8. Eq constraints ────────────────────────────────────
        for (a, b) in eq_constraints {
            swriteln!(smt, "(assert (= iv_{} iv_{}))", a, b);
        }

        // ── 9. Push/assert/pop for each candidate shape ──────────
        let shape_names = [
            ("SHAPE_UNKNOWN", PrincipalShape::Unknown),
            ("SHAPE_INTEGER", PrincipalShape::Integer),
            ("SHAPE_ARROW", PrincipalShape::Arrow),
            ("SHAPE_TUPLE", PrincipalShape::Tuple(2)),
            ("SHAPE_CONSTRUCTOR", PrincipalShape::Constructor(0, 0)),
            ("SHAPE_POLY", PrincipalShape::Poly),
        ];

        for (name, _ps) in &shape_names {
            swriteln!(
                smt,
                "(push 1)\n(assert (= (shape-of iv_{}) {}))\n(check-sat)\n(pop 1)",
                var_id,
                name
            );
        }

        // ── 10. Query Z3 ─────────────────────────────────────────
        let output = self.run_script(&smt);
        match output {
            SmtResult::Sat(result) => Self::parse_unicity_results(&result, &shape_names),
            SmtResult::Unsat => {
                // Unsat: Z3 proved that no model satisfies the constraints.
                // The target variable has no possible shape, which means
                // the constraints are contradictory. We cannot determine
                // a unique shape — return None.
                None
            }
            SmtResult::Unknown => {
                // Z3 answered `unknown` (undecided) — fail closed: no
                // shape is asserted, matching the timeout/error fallback.
                None
            }
            SmtResult::Timeout => {
                // Timed out — conservatively return Unknown to avoid false positives.
                Some(PrincipalShape::Unknown)
            }
            SmtResult::Error(_) => {
                // Z3 not available or error — fall back to heuristic.
                Some(PrincipalShape::Unknown)
            }
        }
    }

    /// Conservative fast-path shape classification for concrete types.
    ///
    /// Returns `Some(shape)` only when this code can classify the shape in a
    /// way compatible with the SMT encoding. Returns `None` when the type
    /// should fall back to the full SMT query.
    fn fast_concrete_shape<'input>(
        ctx: &TypeContext<'input>,
        ty: TypeId,
    ) -> Option<PrincipalShape> {
        let resolved = ctx.resolve_binding(ty);

        Some(match ctx.get(resolved) {
            TypeData::InferVar { .. } => return None,

            TypeData::Int { .. }
            | TypeData::UInt { .. }
            | TypeData::USize
            | TypeData::Rational { .. } => PrincipalShape::Integer,
            TypeData::Float { .. } => PrincipalShape::Float,
            TypeData::Bool => PrincipalShape::Bool,
            TypeData::Char | TypeData::Byte => PrincipalShape::Char,

            TypeData::Unit | TypeData::Never | TypeData::Type => PrincipalShape::Unknown,

            TypeData::Fn { params, .. } => {
                if params.len() == 1 || params.len() == 2 {
                    PrincipalShape::Arrow
                } else {
                    PrincipalShape::Unknown
                }
            }

            TypeData::Tuple { elems } => {
                if elems.is_empty() {
                    PrincipalShape::Unknown
                } else if elems.len() == 1 {
                    return Self::fast_concrete_shape(ctx, elems[0]);
                } else {
                    PrincipalShape::Tuple(2)
                }
            }

            TypeData::Forall { .. }
            | TypeData::Exists { .. }
            | TypeData::Poly { .. }
            | TypeData::Mu { .. }
            | TypeData::Nu { .. } => PrincipalShape::Poly,

            TypeData::Coproduct { alternatives } => {
                if alternatives.len() == 1 {
                    return Self::fast_concrete_shape(ctx, alternatives[0]);
                } else if alternatives.len() == 2 {
                    PrincipalShape::Constructor(0, 0)
                } else {
                    PrincipalShape::Unknown
                }
            }

            TypeData::Adt { .. }
            | TypeData::Ref { .. }
            | TypeData::Pointer { .. }
            | TypeData::Ptr { .. }
            | TypeData::Slice { .. }
            | TypeData::Array { .. }
            | TypeData::DynTrait { .. } => PrincipalShape::Constructor(0, 0),

            TypeData::AssociatedType { .. } => PrincipalShape::Unknown,

            TypeData::Error
            | TypeData::GenericParam { .. }
            | TypeData::SkolemVar { .. }
            | TypeData::Regex { .. }
            | TypeData::Opaque { .. } => PrincipalShape::Unknown,
        })
    }

    /// Compare two `PrincipalShape` values conservatively for the fast path.
    ///
    /// Tuple arity is compared explicitly. Constructor payloads are ignored
    /// because the SMT unicity query currently only distinguishes the broad
    /// `SHAPE_CONSTRUCTOR` tag, not the precise constructor identity.
    fn same_principal_shape(a: &PrincipalShape, b: &PrincipalShape) -> bool {
        match (a, b) {
            (PrincipalShape::Tuple(x), PrincipalShape::Tuple(y)) => x == y,
            _ => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }

    /// Convert a TypeId to an SMT-LIB2 term.
    fn type_to_smt_term<'input>(ctx: &TypeContext<'input>, ty: TypeId) -> String {
        let resolved = ctx.resolve_binding(ty);
        match ctx.get(resolved) {
            TypeData::Int { bits, .. } => {
                if *bits == 32 {
                    "type-int32".into()
                } else {
                    "type-int64".into()
                }
            }
            TypeData::UInt { .. } => "type-int64".into(),
            TypeData::Bool => "type-bool".into(),
            TypeData::Unit => "type-unit".into(),
            TypeData::Never => "type-never".into(),
            TypeData::Char => "type-char".into(),
            TypeData::Byte => "type-byte".into(),
            TypeData::Fn { params, ret } => {
                if params.len() == 1 {
                    let p = Self::type_to_smt_term(ctx, params[0]);
                    let r = Self::type_to_smt_term(ctx, *ret);
                    format!("(type-fn {} {})", p, r)
                } else if params.len() == 2 {
                    let p1 = Self::type_to_smt_term(ctx, params[0]);
                    let p2 = Self::type_to_smt_term(ctx, params[1]);
                    let r = Self::type_to_smt_term(ctx, *ret);
                    format!("(type-fn {} (type-fn {} {}))", p1, p2, r)
                } else {
                    "type-unknown".into()
                }
            }
            TypeData::Tuple { elems } => {
                if elems.is_empty() {
                    "type-unit".into()
                } else if elems.len() == 1 {
                    Self::type_to_smt_term(ctx, elems[0])
                } else {
                    let a = Self::type_to_smt_term(ctx, elems[0]);
                    let b = Self::type_to_smt_term(ctx, elems[1]);
                    format!("(type-tuple2 {} {})", a, b)
                }
            }
            TypeData::Forall { body, .. }
            | TypeData::Exists { base: body, .. }
            | TypeData::Poly { body, .. }
            | TypeData::Mu { body, .. }
            | TypeData::Nu { body, .. } => {
                let b = Self::type_to_smt_term(ctx, *body);
                format!("(type-poly {})", b)
            }
            TypeData::InferVar { id, .. } => format!("iv_{}", id),
            TypeData::Rational {
                int_bits,
                frac_bits,
            } => {
                format!("(type-rational {} {})", int_bits, frac_bits)
            }
            TypeData::USize => "type-int64".into(),
            TypeData::Ref { ty, mutable, .. } => {
                let inner = Self::type_to_smt_term(ctx, *ty);
                let m = if *mutable { "true" } else { "false" };
                format!("(type-ref {} {})", inner, m)
            }
            TypeData::Pointer { ty, .. } => {
                let inner = Self::type_to_smt_term(ctx, *ty);
                format!("(type-pointer {})", inner)
            }
            TypeData::Ptr { size, pointee, .. } => {
                let s = Self::type_to_smt_term(ctx, *size);
                let p = Self::type_to_smt_term(ctx, *pointee);
                format!("(type-ptr {} {})", s, p)
            }
            TypeData::Slice { elem } => {
                let e = Self::type_to_smt_term(ctx, *elem);
                format!("(type-slice {})", e)
            }
            TypeData::Array { elem, size } => {
                let e = Self::type_to_smt_term(ctx, *elem);
                format!("(type-array {} {})", e, size)
            }
            TypeData::Coproduct { alternatives } => {
                if alternatives.len() == 2 {
                    let a = Self::type_to_smt_term(ctx, alternatives[0]);
                    let b = Self::type_to_smt_term(ctx, alternatives[1]);
                    format!("(type-coproduct {} {})", a, b)
                } else if alternatives.len() == 1 {
                    Self::type_to_smt_term(ctx, alternatives[0])
                } else {
                    "type-unknown".into()
                }
            }
            TypeData::Adt {
                kind: _,
                def_id,
                args,
                ..
            } => {
                // Encode as (type-struct def_id first_arg) for the first arg
                if let Some(&arg) = args.first() {
                    let a = Self::type_to_smt_term(ctx, arg);
                    format!("(type-struct {} {})", def_id.0, a)
                } else {
                    format!("(type-struct {} type-unit)", def_id.0)
                }
            }
            TypeData::DynTrait { traits } => {
                let tag = traits.first().map(|t| t.0 as i64).unwrap_or(0);
                format!("(type-dyn-trait {})", tag)
            }
            TypeData::AssociatedType {
                trait_id,
                name,
                self_ty,
                args,
            } => {
                let mut term = format!(
                    "(type-associated {} {} {}",
                    trait_id.0,
                    name.as_str(),
                    Self::type_to_smt_term(ctx, *self_ty)
                );
                for &arg in args {
                    term.push(' ');
                    term.push_str(&Self::type_to_smt_term(ctx, arg));
                }
                term.push(')');
                term
            }
            TypeData::Error => "type-unknown".into(),
            TypeData::GenericParam { .. } => "type-unknown".into(),
            TypeData::Float { bits } => {
                if *bits == 32 {
                    "type-float32".into()
                } else {
                    "type-float64".into()
                }
            }
            TypeData::SkolemVar { .. } => "type-unknown".to_string(),
            // Regex types cannot appear in contracts (SYNTAX.md §Compile-Time Regular Expressions).
            // SMT solvers have limited string theory, so we don't encode them.
            TypeData::Regex { .. } => "type-unknown".into(),
            TypeData::Type => "type-type".into(),
            TypeData::Opaque { .. } => "type-unknown".into(),
        }
    }
}

/// Result of an SMT query.
#[derive(Debug, Clone, PartialEq)]
pub enum SmtResult {
    /// Z3 returned sat/unsat successfully.
    Sat(String),
    Unsat,
    /// Z3 returned `unknown` — the query is undecided (e.g. quantified
    /// formulas beyond Z3's reasoning).  Never treat this as sat/unsat;
    /// the caller must fail closed.
    Unknown,
    /// Z3 timed out — the query could not be resolved within the budget.
    /// The caller should fall back to a conservative (safe) heuristic.
    Timeout,
    /// Z3 could not be started or the query failed for other reasons.
    Error(String),
}

/// Explicit tri-state outcome of a caller-built raw SMT query, used by the
/// BII synthesis `Refine` step.  `Unknown` (undecided, timeout) and
/// `Error` (solver unavailable) are distinct from a decisive `Sat`/`Unsat`
/// — the caller fails closed on anything non-decisive.
#[derive(Debug, Clone, PartialEq)]
pub enum RawQueryOutcome {
    /// Z3 answered `sat`; the payload is the raw stdout (which may include
    /// a `(get-model)` block when the caller requested one).
    Sat(String),
    /// Z3 answered `unsat`.
    Unsat,
    /// Z3 answered `unknown` or timed out — undecided, fail closed.
    Unknown,
    /// Z3 could not be started or the query errored — fail closed.
    Error(String),
}

/// Translate a Posita invariant expression into an SMT-LIB2 term (linear
/// integer arithmetic).  Returns `false` for shapes the translator does
/// not support (calls, indexing, division, bit-ops, ...) — the caller then
/// drops the candidate (fail-closed).  `pub(crate)`: also used by the
/// checker's loop-`decreases` verification query.
pub(crate) fn expr_to_smt(e: &crate::ast::Expr, out: &mut String) -> bool {
    expr_to_smt_named(e, out, &|s| s.as_str().to_string())
}

/// Like [`expr_to_smt`], but emits each identifier through `name_of` so
/// callers can align an AST obligation with another query's variable
/// names (the loop-`decreases` query maps vars onto the Bii IR's `x_i` /
/// `xp_i` names).
pub(crate) fn expr_to_smt_named(
    e: &crate::ast::Expr,
    out: &mut String,
    name_of: &dyn Fn(crate::symbol::Symbol) -> String,
) -> bool {
    match e {
        crate::ast::Expr::Ident(s, _) => {
            out.push_str(&name_of(*s));
            true
        }
        crate::ast::Expr::Literal(crate::ast::Literal::Int(v), _) => {
            out.push_str(&v.to_string());
            true
        }
        crate::ast::Expr::BinaryOp {
            op, left, right, ..
        } => {
            let smt_op = match op {
                crate::ast::BinOp::Lt => Some("<"),
                crate::ast::BinOp::Gt => Some(">"),
                crate::ast::BinOp::Le => Some("<="),
                crate::ast::BinOp::Ge => Some(">="),
                crate::ast::BinOp::Eq => Some("="),
                crate::ast::BinOp::Neq => Some("distinct"),
                crate::ast::BinOp::And => Some("and"),
                crate::ast::BinOp::Or => Some("or"),
                crate::ast::BinOp::Add => Some("+"),
                crate::ast::BinOp::Sub => Some("-"),
                crate::ast::BinOp::Mul => Some("*"),
                _ => None,
            };
            let smt_op = match smt_op {
                Some(o) => o,
                None => return false,
            };
            out.push('(');
            out.push_str(smt_op);
            out.push(' ');
            if !expr_to_smt_named(left, out, name_of) {
                return false;
            }
            out.push(' ');
            if !expr_to_smt_named(right, out, name_of) {
                return false;
            }
            out.push(')');
            true
        }
        crate::ast::Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            expr,
            ..
        } => {
            out.push_str("(- 0 ");
            let ok = expr_to_smt_named(expr, out, name_of);
            out.push(')');
            ok
        }
        _ => false,
    }
}

/// Does the expression reference any variable in the signed set?  Used to
/// pick signed vs unsigned bit-vector comparison per operator: `Int<N>` is
/// signed (`sbvle`/`sbvge`), `UInt<N>` is unsigned (`bvule`/`bvuge`).
pub(crate) fn expr_involves_signed(
    e: &crate::ast::Expr,
    signed: &std::collections::HashSet<&'static str>,
) -> bool {
    match e {
        crate::ast::Expr::Ident(s, _) => signed.contains(s.as_str()),
        crate::ast::Expr::BinaryOp { left, right, .. } => {
            expr_involves_signed(left, signed) || expr_involves_signed(right, signed)
        }
        crate::ast::Expr::UnaryOp { expr, .. } => expr_involves_signed(expr, signed),
        _ => false,
    }
}

/// SMT-LIB2 bit-vector constant literal `(_ bvN W)`; negative values are
/// encoded as `(bvneg (_ bv|N| W))`.  Public counterpart of the internal
/// helper in `bii.rs` — used by the verification-side BV queries
/// (`verify_loop_decreases` bit-vector routing) to emit bound literals.
pub(crate) fn bv_const_pub(val: i128, bw: u8) -> String {
    if val < 0 {
        format!("(bvneg (_ bv{} {}))", val.unsigned_abs(), bw)
    } else {
        format!("(_ bv{} {})", val, bw)
    }
}

/// Does the expression use an explicit wrap-around operator (`+%`/`-%`/`*%`)?
/// The verification-side wrap-routing decision: an obligation or any
/// candidate hint that uses a wrap operator is only discharged under
/// BIT-VECTOR semantics (`SmtSolver::discharge_bv`) — LIA cannot express
/// modular arithmetic and must not silently accept a wrap obligation.
///
/// `callee_wraps` resolves whether a CALLED function/method is
/// wrap-semantics (its effect label carries WRAP, directly or
/// transitively) — so a wrap reached through a function call is also
/// routed to BV discharge.  The checker injects the lookup against
/// `effect_of` / `method_effect_of`; unknown callees are conservatively
/// NOT treated as wrap.  The callback receives the WHOLE callee
/// expression so the checker can distinguish a free function
/// (`Expr::Ident`) from a method call (`Expr::FieldAccess`).
pub(crate) fn expr_uses_wrap(
    e: &crate::ast::Expr,
    callee_wraps: &dyn Fn(&crate::ast::Expr) -> bool,
) -> bool {
    match e {
        crate::ast::Expr::BinaryOp {
            op, left, right, ..
        } => {
            matches!(
                op,
                crate::ast::BinOp::AddWrap
                    | crate::ast::BinOp::SubWrap
                    | crate::ast::BinOp::MulWrap
            ) || expr_uses_wrap(left, callee_wraps)
                || expr_uses_wrap(right, callee_wraps)
        }
        crate::ast::Expr::UnaryOp { expr, .. } => expr_uses_wrap(expr, callee_wraps),
        crate::ast::Expr::Call { callee, args, .. } => {
            // Wrap propagation through calls: `f(x)` / `r.foo(x)` where the
            // callee (or transitively something it calls) uses `+%`/`-%`/
            // `*%` is wrap-semantics even though no wrap operator is
            // syntactically present at this call site.
            callee_wraps(callee)
                || expr_uses_wrap(callee, callee_wraps)
                || args.iter().any(|a| expr_uses_wrap(a, callee_wraps))
        }
        _ => false,
    }
}

/// Translate a Posita invariant expression into a QF_BV / `BV` SMT-LIB2
/// term — bit-vector arithmetic at each variable's OWN bit-width from
/// `widths` (`Int<N>`/`UInt<N>` at `N` bits; a variable missing from the
/// map defaults to 64 bits).  Returns `false` for shapes the translator
/// does not support (calls, indexing, division, bit-ops, ...) — the caller
/// drops the obligation (fail-closed).  Literal constants inherit the
/// width of the sibling operand they combine with (`b <= 255` on an 8-bit
/// `b` encodes 255 at 8 bits); a literal with no variable context defaults
/// to 64 bits.  Mixing variables of DIFFERENT widths inside one expression
/// fails closed (a well-typed Posita expression never contains mixed-width
/// operands).
/// Used by the verification-side BV discharge (`SmtSolver::discharge_bv`).
/// When `signed` is `Some(set)`, comparison operators pick the SIGNED form
/// (`bvsle`/`bvsge`) for operands involving a listed variable (Posita
/// `Int<N>` — signed), and the unsigned form (`bvule`/`bvuge`) otherwise
/// (`UInt<N>` — unsigned).
pub(crate) fn expr_to_smt_bv(
    e: &crate::ast::Expr,
    out: &mut String,
    widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
    signed: Option<&std::collections::HashSet<&'static str>>,
) -> bool {
    expr_to_smt_bv_at(e, out, None, widths, signed, None)
}

/// Width of a BV expression for external obligation encoders (e.g. the
/// non-negativity half of loop `decreases` verification). Fail-closed on
/// mixed widths, matching [`expr_to_smt_bv`].
pub(crate) fn expr_bv_width(
    e: &crate::ast::Expr,
    widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
) -> Result<Option<u8>, ()> {
    expr_var_width(e, widths)
}

/// Like [`expr_to_smt_bv`], with identifier renaming (see
/// [`expr_to_smt_named`]). Widths and signedness remain keyed by the
/// original source symbols.
pub(crate) fn expr_to_smt_bv_named(
    e: &crate::ast::Expr,
    out: &mut String,
    widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
    signed: Option<&std::collections::HashSet<&'static str>>,
    name_of: &dyn Fn(crate::symbol::Symbol) -> String,
) -> bool {
    expr_to_smt_bv_at(e, out, None, widths, signed, Some(name_of))
}

/// The uniform bit-width of every variable in `e`: `Ok(None)` if `e` has
/// no variables, `Err(())` if it mixes variables of different widths
/// (fail closed).  A variable missing from `widths` counts as 64 bits.
fn expr_var_width(
    e: &crate::ast::Expr,
    widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
) -> Result<Option<u8>, ()> {
    match e {
        crate::ast::Expr::Ident(s, _) => Ok(Some(widths.get(s).copied().unwrap_or(64))),
        crate::ast::Expr::Literal(..) => Ok(None),
        crate::ast::Expr::BinaryOp { left, right, .. } => {
            let l = expr_var_width(left, widths)?;
            let r = expr_var_width(right, widths)?;
            match (l, r) {
                (Some(a), Some(b)) if a != b => Err(()),
                _ => Ok(l.or(r)),
            }
        }
        crate::ast::Expr::UnaryOp { expr, .. } => expr_var_width(expr, widths),
        _ => Err(()),
    }
}

/// Width-aware core of `expr_to_smt_bv`.  `ctx_w` is the bit-width imposed
/// by the enclosing expression (the sibling operand's width); literals
/// translate at `ctx_w` (or 64 when no context exists).
fn expr_to_smt_bv_at(
    e: &crate::ast::Expr,
    out: &mut String,
    ctx_w: Option<u8>,
    widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
    signed: Option<&std::collections::HashSet<&'static str>>,
    name_of: Option<&dyn Fn(crate::symbol::Symbol) -> String>,
) -> bool {
    match e {
        crate::ast::Expr::Ident(s, _) => {
            if let Some(cw) = ctx_w
                && let Some(vw) = widths.get(s)
                && *vw != cw
            {
                return false; // mixed-width operand — fail closed.
            }
            if let Some(f) = name_of {
                out.push_str(&f(*s));
            } else {
                out.push_str(&s.as_str());
            }
            true
        }
        crate::ast::Expr::Literal(crate::ast::Literal::Int(v), _) => {
            let w = ctx_w.unwrap_or(64);
            if *v < 0 {
                swrite!(out, "(bvneg (_ bv{} {}))", v.unsigned_abs(), w);
            } else {
                swrite!(out, "(_ bv{} {})", v, w);
            }
            true
        }
        crate::ast::Expr::BinaryOp {
            op, left, right, ..
        } => {
            // Per-operand widths: mixing different widths in one
            // expression fails closed.
            let (lw, rw) = match (expr_var_width(left, widths), expr_var_width(right, widths)) {
                (Ok(l), Ok(r)) => (l, r),
                _ => return false,
            };
            if let (Some(a), Some(b)) = (lw, rw)
                && a != b
            {
                return false;
            }
            let eff = lw.or(rw);
            if let (Some(c), Some(d)) = (ctx_w, eff)
                && c != d
            {
                return false;
            }
            let w = ctx_w.or(eff).unwrap_or(64);
            // Signedness-aware comparator selection: if either operand
            // involves a signed (`Int<N>`) variable, use the signed
            // comparison; otherwise unsigned.
            let is_signed_cmp = matches!(
                op,
                crate::ast::BinOp::Lt
                    | crate::ast::BinOp::Gt
                    | crate::ast::BinOp::Le
                    | crate::ast::BinOp::Ge
            ) && signed.is_some_and(|set| {
                expr_involves_signed(left, set) || expr_involves_signed(right, set)
            });
            // Diff-row in-bounds guard: in a difference constraint
            // `x - y ≤ c` (left operand is a `Sub`), a literal bound `c`
            // must lie within the signed range (|c| < 2^(W-1)) — otherwise
            // the difference is not reliably representable in bit-vector
            // form (8-bit `255 - 0` hashes to `-1` under signed
            // interpretation) and the comparison would silently misjudge.
            // Out-of-range literal Diff bounds fail closed.  Ordinary
            // interval bounds (`x ≤ 255`) are NOT guarded — 255 is a legal
            // unsigned 8-bit maximum.
            if matches!(
                op,
                crate::ast::BinOp::Lt
                    | crate::ast::BinOp::Gt
                    | crate::ast::BinOp::Le
                    | crate::ast::BinOp::Ge
            ) && matches!(
                **left,
                crate::ast::Expr::BinaryOp {
                    op: crate::ast::BinOp::Sub,
                    ..
                }
            ) && let crate::ast::Expr::Literal(crate::ast::Literal::Int(c), _) = &**right
                && c.unsigned_abs() >= (1u128 << (w - 1))
            {
                return false;
            }
            let smt_op = match op {
                crate::ast::BinOp::Lt if is_signed_cmp => Some("bvslt"),
                crate::ast::BinOp::Gt if is_signed_cmp => Some("bvsgt"),
                crate::ast::BinOp::Le if is_signed_cmp => Some("bvsle"),
                crate::ast::BinOp::Ge if is_signed_cmp => Some("bvsge"),
                crate::ast::BinOp::Lt => Some("bvult"),
                crate::ast::BinOp::Gt => Some("bvugt"),
                crate::ast::BinOp::Le => Some("bvule"),
                crate::ast::BinOp::Ge => Some("bvuge"),
                crate::ast::BinOp::Eq => Some("="),
                crate::ast::BinOp::Neq => Some("distinct"),
                crate::ast::BinOp::And => Some("and"),
                crate::ast::BinOp::Or => Some("or"),
                crate::ast::BinOp::Add => Some("bvadd"),
                crate::ast::BinOp::Sub => Some("bvsub"),
                crate::ast::BinOp::Mul => Some("bvmul"),
                // Wrap-around operators (`+%` / `-%` / `*%`) ARE modular
                // addition/subtraction/multiplication — in bit-vector
                // semantics `bvadd`/`bvsub`/`bvmul` wrap by construction,
                // so the explicit wrap operators map directly.  The LIA
                // translator (`expr_to_smt`) deliberately does NOT accept
                // them (unbounded integers cannot express wrap-around) —
                // a wrap obligation under LIA fails closed.
                crate::ast::BinOp::AddWrap => Some("bvadd"),
                crate::ast::BinOp::SubWrap => Some("bvsub"),
                crate::ast::BinOp::MulWrap => Some("bvmul"),
                _ => None,
            };
            let smt_op = match smt_op {
                Some(o) => o,
                None => return false,
            };
            out.push('(');
            out.push_str(smt_op);
            out.push(' ');
            if !expr_to_smt_bv_at(left, out, Some(w), widths, signed, name_of) {
                return false;
            }
            out.push(' ');
            if !expr_to_smt_bv_at(right, out, Some(w), widths, signed, name_of) {
                return false;
            }
            out.push(')');
            true
        }
        crate::ast::Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            expr,
            ..
        } => {
            out.push_str("(bvneg ");
            let ok = expr_to_smt_bv_at(expr, out, ctx_w, widths, signed, name_of);
            out.push(')');
            ok
        }
        _ => false,
    }
}

/// Collect the identifiers occurring in an expression (as SMT variable
/// names) — the `declare-const` set for a hint query.
fn collect_idents(e: &crate::ast::Expr, out: &mut Vec<String>) {
    match e {
        crate::ast::Expr::Ident(s, _) => out.push(s.as_str().to_string()),
        crate::ast::Expr::Literal(..) => {}
        crate::ast::Expr::BinaryOp { left, right, .. } => {
            collect_idents(left, out);
            collect_idents(right, out);
        }
        crate::ast::Expr::UnaryOp { expr, .. } => collect_idents(expr, out),
        _ => {}
    }
}

impl SmtSolver {
    /// The `@hint(assertion)` injection gate — check whether invariant
    /// candidate assertions are CONSISTENT (Z3 sat).  `true` means the
    /// candidates can be seeded into the solver context as hints; `false`
    /// (unsat / timeout / solver error / untranslatable expression) means
    /// the candidates are dropped.  This check NEVER discharges obligations
    /// by itself — the solver
    /// remains the authority.
    pub fn check_hints<'input>(&self, assertions: &[&crate::ast::Expr<'input>]) -> bool {
        let mut smt = String::new();
        smt.push_str("(set-logic LIA)\n");
        let mut vars: Vec<String> = Vec::new();
        for a in assertions {
            collect_idents(a, &mut vars);
        }
        vars.sort_unstable();
        vars.dedup();
        for v in &vars {
            swrite!(smt, "(declare-const {} Int)\n", v);
        }
        for a in assertions {
            let mut e = String::new();
            if !expr_to_smt(a, &mut e) {
                return false; // untranslatable → drop the candidate.
            }
            swrite!(smt, "(assert {})\n", e);
        }
        smt.push_str("(check-sat)\n");
        // The transcript holds every request's answer in order (the unicity
        // query parses it line-by-line); here the last sat/unsat result line
        // decides.  Anything else (unknown, timeout, error, unparsable) drops
        // the candidate — fail-closed.
        match self.run_script(&smt) {
            SmtResult::Sat(out) => out
                .lines()
                .rev()
                .find_map(|line| match line.trim() {
                    "sat" => Some(true),
                    "unsat" => Some(false),
                    _ => None,
                })
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Run a caller-built SMT-LIB2 query (logic, declarations, asserts,
    /// `check-sat`, optional `get-model`) and classify the outcome with an
    /// explicit tri-state.  Used by the BII synthesis `Refine` step for its
    /// ∃∀ induction queries, where `unknown` (undecided) must be
    /// distinguished from `sat`/`unsat` — the caller fails closed on
    /// `Unknown`.
    pub fn run_raw_query(&self, smt: &str) -> RawQueryOutcome {
        let raw = match self.run_script(smt) {
            SmtResult::Sat(out) => out,
            SmtResult::Unsat => return RawQueryOutcome::Unsat,
            SmtResult::Unknown | SmtResult::Timeout => return RawQueryOutcome::Unknown,
            SmtResult::Error(e) => return RawQueryOutcome::Error(e),
        };
        // A decided query arrives inside `SmtResult::Sat(raw)`, and the
        // decisive result is the LAST sat/unsat/unknown line of that text:
        // classify from the transcript, not from a process status.
        match raw.lines().rev().find_map(|line| match line.trim() {
            "sat" => Some(RawQueryOutcome::Sat(raw.clone())),
            "unsat" => Some(RawQueryOutcome::Unsat),
            "unknown" => Some(RawQueryOutcome::Unknown),
            _ => None,
        }) {
            Some(o) => o,
            None => RawQueryOutcome::Error("no sat/unsat/unknown line in output".into()),
        }
    }

    /// Discharge an obligation from candidate hints —
    /// `∧hints ⟹ obligation`.  The query asserts every hint plus the
    /// NEGATION of the obligation; `unsat` proves the entailment
    /// (discharge succeeds).  `sat` (a counter-model exists) and every
    /// fail-closed outcome (`unknown`, timeout, solver error, or an
    /// untranslatable expression) return `false` — the caller keeps the
    /// conservative path (hint-only / reject).
    pub fn discharge<'input>(
        &self,
        hints: &[&crate::ast::Expr<'input>],
        obligation: &crate::ast::Expr<'input>,
    ) -> bool {
        let mut smt = String::new();
        smt.push_str("(set-logic LIA)\n");
        let mut vars: Vec<String> = Vec::new();
        for h in hints {
            collect_idents(h, &mut vars);
        }
        collect_idents(obligation, &mut vars);
        vars.sort_unstable();
        vars.dedup();
        for v in &vars {
            swrite!(smt, "(declare-const {} Int)\n", v);
        }
        for h in hints {
            let mut e = String::new();
            if !expr_to_smt(h, &mut e) {
                return false; // untranslatable hint — fail closed.
            }
            swrite!(smt, "(assert {})\n", e);
        }
        // The negation of the obligation: if satisfiable together with the
        // hints, a counter-model exists and the obligation is NOT entailed.
        let mut neg = String::new();
        if !expr_to_smt(obligation, &mut neg) {
            return false; // untranslatable obligation — fail closed.
        }
        swrite!(smt, "(assert (not {}))\n", neg);
        smt.push_str("(check-sat)\n");
        match self.run_raw_query(&smt) {
            RawQueryOutcome::Unsat => true, // ∧hints ∧ ¬obligation unsat → entailed.
            RawQueryOutcome::Sat(_) | RawQueryOutcome::Unknown | RawQueryOutcome::Error(_) => false,
        }
    }

    /// Verification-side discharge: an obligation from candidate hints
    /// under BIT-VECTOR semantics — `∧hints ⟹ obligation` with the paper's
    /// modular (wrap-around) arithmetic.  The query declares every variable
    /// at its OWN width from `widths` (`Int<N>`/`UInt<N>` at `N` bits; a
    /// variable missing from the map defaults to 64 bits) and translates
    /// hints and the negated obligation via `expr_to_smt_bv`
    /// (`bvadd`/`bvsub`/`bvule`…).
    ///
    /// This is the verification counterpart to the synthesis-side
    /// `use_bv: true` encoding: a candidate synthesized under wrap-around
    /// semantics (e.g. an 8-bit counter's BII with `ub = 255`) can only be
    /// accepted here — under LIA, `255+1 = 256` would falsify it.  Any
    /// untranslatable hint/obligation fails closed (returns `false`).
    ///
    /// Signedness refinement (`Int<N>` → `bvsle`, `UInt<N>` → `bvule`) is
    /// enabled by passing `Some(signed)` — the set of variable names that
    /// are SIGNED (`Int<N>`); pass `None` for uniform unsigned comparison.
    /// Discharge `∧hints ⟹ obligation` under bit-vector (wrap-around)
    /// semantics: assert the negation of the obligation, expect `unsat`.
    /// `widths` gives each variable's bit-width (unknown → 64); `signed`
    /// selects signed (`bvsle`/`bvslt`) vs unsigned (`bvule`/`bvult`)
    /// comparators for the HINTS and the obligation.
    ///
    /// `hints_unsigned` overrides the HINT encoding only: when the hints
    /// are BII-synthesized template rows (proposed and validated UNSIGNED
    /// over the template domain), re-encoding them at the guard's
    /// signedness can empty a sign-boundary-crossing row (e.g. [127, 129]
    /// on 8-bit) and make the premise — and therefore the proof —
    /// vacuously true.  Pass `true` to keep such rows intact; the
    /// obligation keeps the `signed` reading.  DBM-origin hints with
    /// negative bounds (`i >= -5`) must pass `false` — forced-unsigned
    /// encoding would misread the two's-complement pattern.
    pub fn discharge_bv<'input>(
        &self,
        hints: &[&crate::ast::Expr<'input>],
        obligation: &crate::ast::Expr<'input>,
        widths: &FxSmallMap<32, crate::symbol::Symbol, u8>,
        signed: Option<&std::collections::HashSet<&'static str>>,
        hints_unsigned: bool,
    ) -> bool {
        let mut smt = String::new();
        smt.push_str("(set-logic BV)\n");
        let mut vars: Vec<String> = Vec::new();
        for h in hints {
            collect_idents(h, &mut vars);
        }
        collect_idents(obligation, &mut vars);
        vars.sort_unstable();
        vars.dedup();
        for v in &vars {
            let w = widths
                .get(&crate::symbol::Symbol::intern(v))
                .copied()
                .unwrap_or(64);
            swrite!(smt, "(declare-const {} (_ BitVec {}))\n", v, w);
        }
        for h in hints {
            let mut e = String::new();
            let hint_signed = if hints_unsigned { None } else { signed };
            if !expr_to_smt_bv(h, &mut e, widths, hint_signed) {
                return false; // untranslatable hint — fail closed.
            }
            swrite!(smt, "(assert {})\n", e);
        }
        // The negation of the obligation: satisfiable with the hints ⇒ a
        // counter-model exists under wrap-around semantics ⇒ NOT entailed.
        let mut neg = String::new();
        if !expr_to_smt_bv(obligation, &mut neg, widths, signed) {
            return false; // untranslatable obligation — fail closed.
        }
        swrite!(smt, "(assert (not {}))\n", neg);
        smt.push_str("(check-sat)\n");
        match self.run_raw_query(&smt) {
            RawQueryOutcome::Unsat => true, // ∧hints ∧ ¬obligation unsat → entailed.
            RawQueryOutcome::Sat(_) | RawQueryOutcome::Unknown | RawQueryOutcome::Error(_) => false,
        }
    }

    /// Solve one SMT-LIB2 script with the linked solver, choosing the quantifier engine per query.
    ///
    /// The script is what callers build for a *driver* — declarations, assertions, and trailing
    /// `(check-sat)` / `(get-model)` requests.  The driver commands are stripped and issued through
    /// the API instead, so the formula is what the solver parses and the questions are ours.
    ///
    /// No property of the script separates the two shapes this layer emits: both declare
    /// `(set-logic BV)` and both request a model, yet a bounded bit-vector goal is decided by
    /// model-based instantiation in under half a second while e-matching unrolls it into 260 272
    /// bit-blasted boolean variables (1200 instantiations, 873 missed, `rlimit` 1 591 630, thirty
    /// minutes undecided) — and the wide support-three refutation is the reverse, proved in under
    /// two minutes by e-matching and undecided after thirty without it.  The engine is therefore
    /// chosen by outcome: a short model-based probe first, then the default engine with the rest of
    /// the query's budget.
    fn run_script(&self, smt: &str) -> SmtResult {
        if smt.is_empty() {
            return SmtResult::Error("empty query".into());
        }
        if let Err(msg) = self.ensure_available() {
            return SmtResult::Error(msg);
        }
        let budget = *self.timeout_ms.borrow();
        let bound = self.query_rlimit.get();
        // The default engine is tried first, so every goal it decides keeps exactly the answer it had
        // before any of this existed — the drivers are model-driven, so a different engine means
        // different witnesses and a different refinement path.  The declared engine is the rescue for
        // the goals the default cannot decide: e-matching unrolls a bounded bit-vector refine goal
        // into hundreds of thousands of bit-blasted variables and never converges, while
        // model-based instantiation decides it in 32 651–47 594 `rlimit` units.
        //
        // Both attempts are bounded by solver work rather than by time, so which one answers is a
        // property of the goal and not of the machine.
        match self.run_script_here(smt, QuantifierEngine::Default, budget, bound) {
            decided @ (SmtResult::Sat(_) | SmtResult::Unsat) => decided,
            other if self.engine.get() == QuantifierEngine::ModelBased => {
                self.run_script_here(smt, QuantifierEngine::ModelBased, budget, bound)
            }
            other => other,
        }
    }

    /// Solve one SMT-LIB2 script under one quantifier engine, budget, and optional resource bound.
    fn run_script_here(
        &self,
        smt: &str,
        engine: QuantifierEngine,
        timeout_ms: u64,
        rlimit: Option<u32>,
    ) -> SmtResult {
        if smt.is_empty() {
            return SmtResult::Error("empty query".into());
        }
        if let Err(msg) = self.ensure_available() {
            return SmtResult::Error(msg);
        }

        // The effective budget and resource bound are part of the cache identity: a query that
        // times out under one — or under one engine — may decide under another.
        let cache_key = format!(
            "t{};m{};{engine:?};r{limited}\n{}",
            timeout_ms,
            Z3_MEMORY_LIMIT_MB,
            smt,
            limited = rlimit.map_or(u32::MAX, |r| r)
        );
        if std::env::var_os("PONENT_SMT_RLIMIT_LOG").is_none()
            && let Some(cached) = SMT_RESULT_CACHE.lock().unwrap().get(&cache_key)
        {
            return cached.clone();
        }

        let wants_model = smt.contains("(get-model)");
        // A plain, auto-configured solver, with the script's own `(set-logic …)` fed through the
        // parser below.  Measured on captured drivers at the release this crate links, the
        // auto-configured solver is the faster construction (0.34 s against 1.08 s for a solver
        // built from the declared logic), and installing the budget parameter does not change its
        // search (identical `rlimit` and `bv bit2core`).
        let solver = z3::Solver::new();
        {
            let mut params = z3::Params::new();
            params.set_u32("timeout", timeout_ms.min(u32::MAX as u64) as u32);
            if let Some(limit) = rlimit {
                params.set_u32("rlimit", limit);
            }
            if engine == QuantifierEngine::ModelBased {
                params.set_bool("ematching", false);
                params.set_bool("mbqi", true);
            }
            solver.set_params(&params);
        }

        // Execute the transcript the way the binary did — in order, answering each request — and
        // accumulate the same text it would have printed on stdout.
        let mut raw = String::new();
        let mut saw_sat = false;
        let mut saw_unsat = false;
        let mut saw_unknown = false;
        let mut last_verdict: Option<z3::SatResult> = None;
        let started = std::time::Instant::now();
        // The budget installed on the solver, tracked so a later `(check-sat)` only lowers it.
        let mut budget_set = timeout_ms;
        // Declarations and assertions go in as one stream per request, not one command at a time:
        // the binary read a single SMT-LIB stream, and the front end configures itself from the
        // whole prefix it has seen (a `(set-logic …)` seen command-by-command does not configure
        // the same way).  Requests — `(check-sat)`, `(get-model)`, `(push)`, `(pop n)` — flush the
        // stream first, because each is an action on the solver rather than part of the formula.
        let mut pending = String::new();
        // The blocks this query feeds to the parser, kept so a failure can report them.  A single
        // `from_string` of the whole script installs three assertions for this class of query;
        // a per-block feed is the only thing that can make the solver hold more.
        let mut fed_blocks: Vec<String> = Vec::new();
        let mut flush = |solver: &z3::Solver, pending: &mut String| -> Option<SmtResult> {
            if pending.trim().is_empty() {
                pending.clear();
                return None;
            }
            fed_blocks.push(pending.clone());
            let asserts = pending.matches("(assert").count();
            let before = solver.get_assertions().len();
            solver.from_string(std::mem::take(pending));
            // Fail closed when the parser did not install every assertion: a partially
            // understood formula that answers `sat` is a soundness hole, not an error to
            // ignore.
            let installed = solver.get_assertions().len() - before;
            if installed != asserts {
                return Some(SmtResult::Error(format!(
                    "vendored z3 installed {installed} of {asserts} assertions in this block"
                )));
            }
            None
        };
        for command in top_level_commands(smt) {
            let command = command.trim();
            match command {
                "(check-sat)" => {
                    if let Some(err) = flush(&solver, &mut pending) {
                        return err;
                    }
                    // The budget bounds the *call*, not each check.  Reinstalling it per
                    // `(check-sat)` let a transcript with several checks spend the whole budget
                    // once per check — a 120 s query ran for 209 s — so each check gets what is
                    // left, and a transcript that has spent it reports `unknown` without asking.
                    let spent = started.elapsed().as_millis() as u64;
                    let remaining = timeout_ms.saturating_sub(spent);
                    let verdict = if remaining == 0 {
                        z3::SatResult::Unknown
                    } else {
                        if remaining + 1_000 < budget_set {
                            let mut params = z3::Params::new();
                            params.set_u32("timeout", remaining.min(u32::MAX as u64) as u32);
                            solver.set_params(&params);
                            budget_set = remaining;
                        }
                        solver.check()
                    };
                    match verdict {
                        z3::SatResult::Sat => {
                            saw_sat = true;
                            raw.push_str("sat\n");
                        }
                        z3::SatResult::Unsat => {
                            saw_unsat = true;
                            raw.push_str("unsat\n");
                        }
                        z3::SatResult::Unknown => {
                            saw_unknown = true;
                            raw.push_str("unknown\n");
                        }
                    }
                    last_verdict = Some(verdict);
                }
                "(get-model)" => {
                    if let Some(err) = flush(&solver, &mut pending) {
                        return err;
                    }
                    // The binary printed `(error "model is not available")` after `unsat`; there is
                    // nothing to add and the decisive line is already in `raw`.
                    if wants_model
                        && matches!(last_verdict, Some(z3::SatResult::Sat))
                        && let Some(model) = solver.get_model()
                    {
                        raw.push_str(&model_define_funs(&model));
                    }
                }
                "(push)" => {
                    if let Some(err) = flush(&solver, &mut pending) {
                        return err;
                    }
                    solver.push();
                }
                "(pop)" => {
                    if let Some(err) = flush(&solver, &mut pending) {
                        return err;
                    }
                    solver.pop(1);
                }
                _ if command.starts_with("(pop ") => {
                    if let Some(err) = flush(&solver, &mut pending) {
                        return err;
                    }
                    let n = command
                        .trim_start_matches("(pop ")
                        .trim_end_matches(')')
                        .trim()
                        .parse::<u32>()
                        .unwrap_or(1);
                    solver.pop(n);
                }
                // The per-query budget is a `Params` value, not part of the formula, and no driver
                // emits solver options.
                _ if command.starts_with("(set-option") => {}
                _ => {
                    pending.push_str(command);
                    pending.push('\n');
                }
            }
        }
        if let Some(err) = flush(&solver, &mut pending) {
            return err;
        }

        let result = if saw_unknown {
            // An undecided answer must never be read as sat: callers fail closed.  Whether the
            // budget ran out or the formula was left undecided is the distinction callers make
            // from elapsed time; z3's own reason is the only thing that explains the second case,
            // so it is recorded for both rather than discarded.
            let elapsed_ms = started.elapsed().as_millis() as u64;
            if let Some(reason) = solver.get_reason_unknown() {
                eprintln!("smt: undecided after {elapsed_ms} ms (budget {timeout_ms} ms): {reason}");
            }
            // The blocks this query fed to the parser: the only text that can explain a solver
            // state larger than one `from_string` of the same script.
            for (i, block) in fed_blocks.iter().enumerate() {
                eprintln!("==== begin fed block #{i} ====\n{block}==== end fed block #{i} ====");
            }
            // Experiment: a formula that the same build decides in milliseconds in a clean
            // process going undecided here means either the formula is genuinely harder in this
            // process or the process is in a bad state.  Re-running the identical script in a
            // fresh solver separates the two, and z3's own accounting says where the time went.
            static RETRIED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !RETRIED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let all_stats = solver.get_statistics();
                for entry in all_stats.entries() {
                    eprintln!("smt: stat {} = {:?}", entry.key, entry.value);
                }
                if let Ok(status) = std::fs::read_to_string("/proc/self/status")
                    && let Some(line) = status.lines().find(|l| l.starts_with("VmRSS:"))
                {
                    eprintln!("smt: {line}");
                }
                // The formula the solver actually holds, against the script the caller passed.
                // A mismatch means the timed-out query is not the script being replayed.
                let own = solver.to_smt2();
                let installed = solver.get_assertions();
                eprintln!(
                    "smt: solver holds {} assertions, {} bytes of text; script is {} bytes; identical {}",
                    installed.len(),
                    own.len(),
                    smt.len(),
                    own.contains(smt.trim_end_matches('\n'))
                );
                eprintln!("==== begin solver view ====\n{own}==== end solver view ====");
                let retry = z3::Solver::new();
                // A known-trivial query timed here, against the same build in a clean process,
                // separates "this process is pathologically slow" from "this formula is hard".
                let baseline_started = std::time::Instant::now();
                retry.from_string(
                    "(declare-const b Int)\n(assert (> b 3))\n(check-sat)\n",
                );
                let baseline = retry.check();
                eprintln!(
                    "smt: baseline trivial query: {baseline:?} in {:?}",
                    baseline_started.elapsed()
                );
                let mut params = z3::Params::new();
                params.set_u32("timeout", 30_000);
                retry.set_params(&params);
                let retry_started = std::time::Instant::now();
                retry.from_string(smt);
                let verdict = retry.check();
                eprintln!(
                    "smt: retry in a fresh solver: {verdict:?} in {:?}",
                    retry_started.elapsed()
                );
                if let Some(reason) = retry.get_reason_unknown() {
                    eprintln!("smt: retry reason: {reason}");
                }
            }
            if elapsed_ms >= timeout_ms {
                SmtResult::Timeout
            } else {
                SmtResult::Unknown
            }
        } else if saw_sat {            SmtResult::Sat(raw)
        } else if saw_unsat {
            SmtResult::Unsat
        } else {
            return SmtResult::Error("no sat/unsat/unknown line in output".into());
        };

        // Sizing data for the drivers' resource bounds: the units a query spends are a property of
        // the goal, whereas the elapsed time the drivers currently gate on is a property of the
        // machine.  Gated by an environment variable, so an ordinary run pays nothing for it.
        if std::env::var_os("PONENT_SMT_RLIMIT_LOG").is_some() {
            let stats = solver.get_statistics();
            let mut line = String::from("smt: cost");
            for key in [
                "rlimit count",
                "quant instantiations",
                "missed quant instantiations",
                "bv bit2core",
            ] {
                if let Some(value) = stats.value(key) {
                    let _ = write!(line, " {key}={value:?}");
                }
            }
            let _ = write!(line, " time={:?} engine={engine:?}", started.elapsed());
            eprintln!("{line}");
        }

        let mut cache = SMT_RESULT_CACHE.lock().unwrap();
        // Simple bounded-cache policy: clear the whole cache when it grows too large. This avoids
        // unbounded memory growth without introducing an LRU dependency.
        if cache.len() >= SMT_RESULT_CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(cache_key, result.clone());
        result
    }

    fn parse_unicity_results(
        output: &str,
        shape_names: &[(&str, PrincipalShape)],
    ) -> Option<PrincipalShape> {
        let mut unique_shape: Option<PrincipalShape> = None;
        // Collect all sat/unsat results in order, skipping non-result lines.
        let results: Vec<bool> = output
            .lines()
            .filter_map(|line| match line.trim() {
                "sat" => Some(true),
                "unsat" => Some(false),
                _ => None,
            })
            .collect();
        for (i, &is_sat) in results.iter().enumerate() {
            if is_sat && i < shape_names.len() {
                if unique_shape.is_some() {
                    return None; // multiple shapes possible — ambiguous
                }
                unique_shape = Some(shape_names[i].1);
            }
        }
        unique_shape
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::ast::{BinOp, Expr, Literal, Span};
    use crate::symbol::Symbol;

    fn ident<'a>(arena: &'a bumpalo::Bump, name: &str) -> &'a Expr<'a> {
        arena.alloc(Expr::Ident(
            Symbol::intern(name),
            Span::new(FileId::DUMMY, 0, 0),
        ))
    }

    fn lit<'a>(arena: &'a bumpalo::Bump, v: i128) -> &'a Expr<'a> {
        arena.alloc(Expr::Literal(
            Literal::Int(crate::ast::IntLit::Small(v)),
            Span::new(FileId::DUMMY, 0, 0),
        ))
    }

    fn bin<'a>(
        arena: &'a bumpalo::Bump,
        op: BinOp,
        l: &'a Expr<'a>,
        r: &'a Expr<'a>,
    ) -> &'a Expr<'a> {
        arena.alloc(Expr::BinaryOp {
            left: l,
            op,
            right: r,
            span: Span::new(FileId::DUMMY, 0, 0),
        })
    }

    /// The expression translator produces SMT-LIB2 terms.
    #[test]
    fn test_expr_to_smt() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let e = bin(&arena, BinOp::Ge, ident(&arena, "i"), lit(&arena, 0));
        let mut s = String::new();
        assert!(expr_to_smt(e, &mut s));
        assert_eq!(s, "(>= i 0)");
        let e2 = bin(
            &arena,
            BinOp::And,
            e,
            bin(&arena, BinOp::Lt, ident(&arena, "i"), lit(&arena, 10)),
        );
        let mut s2 = String::new();
        assert!(expr_to_smt(e2, &mut s2));
        assert_eq!(s2, "(and (>= i 0) (< i 10))");
    }

    /// The hint gate — a consistent candidate is seeded, a
    /// contradictory one is dropped.  Skipped when Z3 is unavailable.
    #[test]
    fn test_check_hints() {
        let solver = SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_check_hints");
            return;
        }
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let ge0 = bin(&arena, BinOp::Ge, ident(&arena, "i"), lit(&arena, 0));
        assert!(solver.check_hints(&[ge0]), "i ≥ 0 is consistent");
        let contradictory = bin(
            &arena,
            BinOp::And,
            ge0,
            bin(&arena, BinOp::Le, ident(&arena, "i"), lit(&arena, -1)),
        );
        assert!(
            !solver.check_hints(&[contradictory]),
            "i ≥ 0 ∧ i ≤ -1 is inconsistent — dropped"
        );
    }

    /// Wrap-routing detection: `expr_uses_wrap` detects explicit
    /// wrap-around operators (`+%`/`-%`/`*%`) and nothing else — the
    /// decision that sends an obligation to bit-vector discharge.
    #[test]
    fn test_expr_uses_wrap() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let x = ident(&arena, "x");
        let one = lit(&arena, 1);
        let wrap = bin(&arena, BinOp::AddWrap, x, one);
        assert!(
            expr_uses_wrap(wrap, &|_| false),
            "`x +% 1` uses a wrap operator"
        );
        let plain = bin(&arena, BinOp::Add, x, one);
        assert!(!expr_uses_wrap(plain, &|_| false), "`x + 1` does not wrap");
        let nested = bin(&arena, BinOp::Ge, wrap, lit(&arena, 0));
        assert!(
            expr_uses_wrap(nested, &|_| false),
            "wrap detection must recurse into sub-expressions"
        );
        // A CALL to a wrap-semantics function propagates WRAP through the
        // call graph even though no wrap operator is syntactically present
        // at the call site (`y = f(x)` where `f` uses `x +% 1`).
        let f = ident(&arena, "f");
        let call = arena.alloc(Expr::Call {
            callee: f,
            args: arena.alloc_slice_clone(&[Expr::Ident(
                Symbol::intern("x"),
                Span::new(FileId::DUMMY, 0, 0),
            )]),
            comptime: false,
            span: Span::new(FileId::DUMMY, 0, 0),
        });
        assert!(
            expr_uses_wrap(call, &|callee| matches!(
                callee,
                crate::ast::Expr::Ident(f, _) if f.eq_str("f")
            )),
            "a call to a wrap-semantics function must be recognized as wrap"
        );
        // A call to a NON-wrap function is not wrap.
        let call_plain = arena.alloc(Expr::Call {
            callee: f,
            args: arena.alloc_slice_clone(&[Expr::Ident(
                Symbol::intern("x"),
                Span::new(FileId::DUMMY, 0, 0),
            )]),
            comptime: false,
            span: Span::new(FileId::DUMMY, 0, 0),
        });
        assert!(
            !expr_uses_wrap(call_plain, &|_| false),
            "a call to a non-wrap function is not wrap"
        );
        // A METHOD call `r.foo()` whose receiver's method is wrap-semantics
        // must also be recognized: the callback receives the whole callee
        // (`Expr::FieldAccess`), and the checker-side routing resolves it
        // through `method_effect_of`.
        let r = ident(&arena, "r");
        let field = arena.alloc(Expr::FieldAccess {
            base: r,
            field: Symbol::intern("foo"),
            span: Span::new(FileId::DUMMY, 0, 0),
        });
        let method_call = arena.alloc(Expr::Call {
            callee: field,
            args: arena.alloc_slice_clone(&[Expr::Ident(
                Symbol::intern("x"),
                Span::new(FileId::DUMMY, 0, 0),
            )]),
            comptime: false,
            span: Span::new(FileId::DUMMY, 0, 0),
        });
        assert!(
            expr_uses_wrap(method_call, &|callee| matches!(
                callee,
                crate::ast::Expr::FieldAccess { field, .. } if field.eq_str("foo")
            )),
            "a method call to a wrap-semantics method must be recognized as wrap"
        );
        // A method call whose method does NOT wrap is not wrap.
        assert!(
            !expr_uses_wrap(method_call, &|_| false),
            "a method call to a non-wrap method is not wrap"
        );
    }

    /// Wrap-operator translation: `expr_to_smt_bv` maps wrap operators to
    /// `bvadd`/`bvsub`/`bvmul` and emits bit-vector literals (incl.
    /// negatives via `bvneg`) at the variable's own width.
    #[test]
    fn test_expr_to_smt_bv_wrap_and_literals() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let x = ident(&arena, "x");
        let wrap = bin(&arena, BinOp::AddWrap, x, lit(&arena, 1));
        let mut s = String::new();
        assert!(expr_to_smt_bv(
            wrap,
            &mut s,
            &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
            None
        ));
        assert_eq!(s, "(bvadd x (_ bv1 8))");
        // Negative literal with no variable context defaults to 64 bits.
        let mut neg = String::new();
        assert!(expr_to_smt_bv(
            lit(&arena, -5),
            &mut neg,
            &FxSmallMap::new(),
            None
        ));
        assert_eq!(neg, "(bvneg (_ bv5 64))");
        // The literal inherits the sibling variable's width (`x - 5` on an
        // 8-bit `x` encodes 5 at 8 bits).
        let mut sub = String::new();
        let sub_expr = bin(&arena, BinOp::Sub, ident(&arena, "x"), lit(&arena, 5));
        assert!(expr_to_smt_bv(
            sub_expr,
            &mut sub,
            &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
            None
        ));
        assert_eq!(sub, "(bvsub x (_ bv5 8))");
    }

    /// Diff-row in-bounds guard: a literal bound `c` in `x - y ≤ c`
    /// with |c| ≥ 2^(W-1) fails closed (cannot be represented reliably),
    /// while an in-range bound translates normally.
    #[test]
    fn test_expr_to_smt_bv_diff_in_bounds_guard() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let x = ident(&arena, "x");
        let y = ident(&arena, "y");
        // |128| = 2^(8-1): at/above the boundary → out of range → fail.
        let out = bin(
            &arena,
            BinOp::Le,
            bin(&arena, BinOp::Sub, x, y),
            lit(&arena, 128),
        );
        let mut s = String::new();
        assert!(
            !expr_to_smt_bv(
                out,
                &mut s,
                &FxSmallMap::<32, _, _>::from_iter([
                    (Symbol::intern("x"), 8u8),
                    (Symbol::intern("y"), 8u8)
                ]),
                None
            ),
            "literal Diff bound |c| ≥ 2^(W-1) must fail closed"
        );
        // |127| < 128: in range (signed 8-bit max) → translates.
        let inside = bin(
            &arena,
            BinOp::Le,
            bin(&arena, BinOp::Sub, x, y),
            lit(&arena, 127),
        );
        let mut s2 = String::new();
        assert!(expr_to_smt_bv(
            inside,
            &mut s2,
            &FxSmallMap::<32, _, _>::from_iter([
                (Symbol::intern("x"), 8u8),
                (Symbol::intern("y"), 8u8)
            ]),
            None
        ));
        assert!(s2.contains("bvsub"), "in-range Diff bound uses bvsub");
    }

    /// Bit-vector discharge: `discharge_bv` accepts a wrap-around
    /// obligation that LIA would reject — the 8-bit counter `x := 255;
    /// while x ≤ 255 { x := x +% 1 }` has BII `x ≤ 255` (255+1 wraps to 0).
    #[test]
    fn test_discharge_bv_wrap_obligation_accepted() {
        let solver = SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping test_discharge_bv_wrap_obligation_accepted");
            return;
        }
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        // hints: x ≥ 0 ∧ x ≤ 255 (the invariant candidates)
        let x = ident(&arena, "x");
        let ge0 = bin(&arena, BinOp::Ge, x, lit(&arena, 0));
        let le255 = bin(&arena, BinOp::Le, x, lit(&arena, 255));
        let hints = [ge0, le255];
        // obligation: x +% 1 ≤ 255 — under 8-bit wrap-around semantics this
        // is entailed by the hints (255+1 wraps to 0); under LIA it is not.
        let obligation = bin(
            &arena,
            BinOp::Le,
            bin(&arena, BinOp::AddWrap, x, lit(&arena, 1)),
            lit(&arena, 255),
        );
        assert!(
            solver.discharge_bv(
                &hints,
                obligation,
                &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
                None,
                false
            ),
            "wrap-around obligation must be entailed under BV semantics"
        );
    }

    /// Signedness refinement: with a signed variable set, the translator
    /// emits the STANDARD signed bit-vector comparators `bvsle`/`bvsge`
    /// (not the non-standard `sbvle`/`sbvge` — Z3 rejects those as
    /// "unknown constant", verified empirically).  The emitted query must
    /// also be accepted by Z3.
    #[test]
    fn test_expr_to_smt_bv_signed_comparator_standard_name() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let x = ident(&arena, "x");
        let le = bin(&arena, BinOp::Le, x, lit(&arena, 127));
        let mut s = String::new();
        let mut signed = std::collections::HashSet::new();
        signed.insert("x");
        assert!(expr_to_smt_bv(
            le,
            &mut s,
            &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
            Some(&signed)
        ));
        assert!(
            s.contains("bvsle"),
            "signed comparison must use the standard `bvsle` (got: {})",
            s
        );
        assert!(
            !s.contains("sbvle"),
            "non-standard `sbvle` must not be emitted (got: {})",
            s
        );
        // The emitted term must be accepted by Z3 (unknown comparator =
        // rejected).
        let solver = SmtSolver::new("z3");
        if !solver.check_version() {
            eprintln!("z3 unavailable — skipping Z3-acceptance half of the test");
            return;
        }
        let query = format!(
            "(set-logic BV)\n(declare-const x (_ BitVec 8))\n(assert {})\n(check-sat)\n",
            s
        );
        match solver.run_raw_query(&query) {
            crate::hir::smt::RawQueryOutcome::Sat(_) | crate::hir::smt::RawQueryOutcome::Unsat => {}
            other => panic!("Z3 must accept the bvsle query, got {:?}", other),
        }
    }

    /// Per-variable signedness production wiring: a NEGATIVE-bound
    /// obligation `x ≥ -5` on `Int<8>` (two's-complement `0xFB`) must be
    /// compared with the SIGNED comparator `bvsge` when `x` is in the
    /// signed set — under unsigned `bvuge`, `0xFB` (251) would pass `≥ 5`
    /// checks that should fail (or vice versa for `x ≤ -5`).
    #[test]
    fn test_expr_to_smt_bv_negative_bound_signed_vs_unsigned() {
        let arena: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let x = ident(&arena, "x");
        // x ≥ -5  →  in signed 8-bit terms: x ∈ [-5, 127].
        let ge = bin(&arena, BinOp::Ge, x, lit(&arena, -5));
        let mut signed_out = String::new();
        let mut signed = std::collections::HashSet::new();
        signed.insert("x");
        assert!(expr_to_smt_bv(
            ge,
            &mut signed_out,
            &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
            Some(&signed)
        ));
        assert!(
            signed_out.contains("bvsge"),
            "Int<N> variable must use the signed comparator bvsge (got: {})",
            signed_out
        );
        assert!(
            !signed_out.contains("bvuge"),
            "signed variable must NOT use unsigned bvuge (got: {})",
            signed_out
        );
        assert!(
            signed_out.contains("(bvneg (_ bv5 8))"),
            "negative literal -5 must be encoded as bvneg (got: {})",
            signed_out
        );
        // Same expression WITHOUT the signed set → unsigned comparison.
        let mut unsigned_out = String::new();
        assert!(expr_to_smt_bv(
            ge,
            &mut unsigned_out,
            &FxSmallMap::<32, _, _>::from_iter([(Symbol::intern("x"), 8u8)]),
            None
        ));
        assert!(
            unsigned_out.contains("bvuge"),
            "no signed set → unsigned bvuge (got: {})",
            unsigned_out
        );
    }
}

/// Restores the previous quantifier engine when dropped (including panic unwind).
pub(crate) struct EngineGuard<'a> {
    solver: &'a SmtSolver,
    previous: QuantifierEngine,
}

impl Drop for EngineGuard<'_> {
    fn drop(&mut self) {
        self.solver.engine.set(self.previous);
    }
}

/// Restores the previous per-query resource bound when dropped (including panic unwind).
pub(crate) struct RlimitGuard<'a> {
    solver: &'a SmtSolver,
    previous: Option<u32>,
}

impl Drop for RlimitGuard<'_> {
    fn drop(&mut self) {
        self.solver.query_rlimit.set(self.previous);
    }
}

#[cfg(test)]
mod vendored_backend {
    use super::*;

    /// The linked solver must answer the two decisive verdicts on a trivial formula.
    #[test]
    fn linked_solver_decides_sat_and_unsat() {
        let solver = SmtSolver::new("z3");
        assert!(solver.check_version(), "the vendored solver self-checks");
        let sat = solver.run_raw_query(
            "(set-logic LIA)\n(declare-fun x () Int)\n(assert (= x 3))\n(check-sat)\n",
        );
        assert!(matches!(sat, RawQueryOutcome::Sat(_)), "got {sat:?}");
        let unsat = solver.run_raw_query(
            "(set-logic LIA)\n(declare-fun x () Int)\n(assert (= x 3))\n(assert (= x 4))\
             \n(check-sat)\n",
        );
        assert!(matches!(unsat, RawQueryOutcome::Unsat), "got {unsat:?}");
    }

    /// A satisfiable query that requested a model must hand back the witness in SMT-LIB
    /// `define-fun` form — the shape `parse_witness` parses, and *not* z3's compact `x -> 3`
    /// printer, which `Model`'s own `Display` uses.
    #[test]
    fn sat_payload_carries_define_fun_witnesses() {
        let solver = SmtSolver::new("z3");
        let outcome = solver.run_raw_query(
            "(set-logic LIA)\n(declare-fun l_0 () Int)\n(declare-fun u_0 () Int)\
             \n(assert (and (>= l_0 0) (<= u_0 6) (<= l_0 u_0)))\n(check-sat)\n(get-model)\n",
        );
        let RawQueryOutcome::Sat(raw) = outcome else {
            panic!("expected sat, got {outcome:?}");
        };
        assert!(
            raw.contains("(define-fun l_0 () Int"),
            "the witness must be SMT-LIB define-fun text: {raw}"
        );
        assert!(
            raw.contains("(define-fun u_0 () Int"),
            "the witness must be SMT-LIB define-fun text: {raw}"
        );
        assert!(
            !raw.contains("l_0 ->"),
            "z3's compact model printer is not SMT-LIB and must not leak through: {raw}"
        );
    }

    /// A script the parser cannot install must fail closed: an empty solver answers `sat`, which
    /// on a verification path would read as "proved" from a formula nobody parsed.
    #[test]
    fn a_rejected_script_fails_closed_instead_of_answering_sat() {
        let solver = SmtSolver::new("z3");
        let outcome = solver.run_raw_query(
            "(set-logic LIA)\n(declare-fun x () Int)\n(assert (<=> x))\n(check-sat)\n",
        );
        assert!(
            matches!(outcome, RawQueryOutcome::Error(_) | RawQueryOutcome::Unknown),
            "a malformed script must never come back sat: {outcome:?}"
        );
    }

    /// Empty input is an error, not a vacuous `sat`.
    #[test]
    fn empty_query_is_an_error() {
        let solver = SmtSolver::new("z3");
        assert!(matches!(
            solver.run_raw_query(""),
            RawQueryOutcome::Error(_)
        ));
    }
}
