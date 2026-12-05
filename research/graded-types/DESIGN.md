# Graded function types: what the checker can decide, and where the rest belongs

Status: the graded-parameter surface syntax, the usage semiring, and the
definition-time decision procedure are implemented. Obligations over *symbolic*
grades (`const` parameters and `comptime` results) are reported as
instantiation-dependent rather than guessed. This note records why, with the
evidence, and what the complete implementation requires.

## 1. The spec's three operand forms

`SYNTAX.md` §Graded Function Types allows the grade `s` to be

1. a literal (`0`, `1`, `2`, …, `ω`),
2. a `const` generic parameter (`@consume(<= N)`), or
3. a `comptime` function result (`@consume(capacity())`).

The subject grade `s` is a claim about the **body** ("how many times `x` is used
in the function body"); the type grade `r` is derived from the signature and has
no surface syntax. Only `s` is checked here.

## 2. The two quantities being compared

- `actual` — the number of uses of the binder in the body. This is a syntactic
  count (`crate::grade::count_uses`), a concrete `Grade`.
- `declared` — the declaration. For forms (2) and (3) this is a **constant
  expression whose value is not known where the body is checked**.

The obligation is therefore `actual ≡ declared` (exact) or `actual ≤ declared`
(bound). Whether it holds is a property of the pair *(body, instantiation)*,
not of the body alone.

## 3. What the compiler actually provides (verified)

| Fact | Evidence |
|---|---|
| Body checks are keyed by function only, never by instantiation | `src/hir/query/queries.rs`: `impl Query for CheckFnBody { type Key = FnId; … }` |
| Const generic parameters carry a **value type**, never a value | `src/hir/checker/mod.rs` `const_param_value_types: FxSmallMap<16, Symbol, TypeId>`; the only inserts are `resolve_type(ty)` |
| There is no const-expression evaluator in the checker | no `eval_const_expr` / `const_eval` / `eval_anon_const` in `src/hir/` |
| Call sites keep const arguments as syntax | `GenericArg::Const(AnonConst { value, span })` is cloned through `resolve_self_ty` |
| Comptime evaluation exists, but is a separate subsystem | `src/hir/comptime/eval.rs` (`ComptimeEvaluator::eval_expr`), not reachable from the type checker's context |

Consequence: at the point where `CheckFnBody` runs, `N` is a **rigid** symbol. No
part of the pipeline ever asks "what is `N` here?", and no later pass re-checks
the body with a concrete `N`.

## 4. Why "accept" and "reject" are both wrong for a symbolic operand

For `@consume(<= N)` with a body that uses the parameter twice:

- **Accepting** is unsound: instantiating `N = 1` yields a body that uses `x`
  twice under a bound of one. Nothing later catches it (per §3 there is no
  per-instantiation check), so the program compiles with a violated declaration.
- **Rejecting** is a false error: instantiating `N = 2` (or any `N ≥ 2`)
  satisfies the declaration, and the generic function is a perfectly good
  abstraction. Under the universal reading `?N. 2 ≤ N`, only `N = ω` works, so
  rejection would make the form nearly unusable.

The honest third answer is **deferral**: the obligation belongs to the
instantiation. The checker reports exactly that and names the missing mechanism,
rather than pretending either answer.

## 5. The decidable subset that *is* universally provable

One shape needs no instantiation: an **upper bound on a parameter the body never
uses**. Every grade value is a natural number or `ω`, i.e. every value is `≥ 0`,
so `0 ≤ s` holds for every admissible `s`. `crate::grade::DeclaredGrade::decide`
returns `Decision::Provable` for that case and `Decision::Deferred` for every
other symbolic shape (including `Exact` over a rigid parameter, which is never a
property of the body alone).

This is not a workaround: it is the fragment of the graded-type discipline that
quantifies correctly at definition time. It also matches the spec's own
recommendation — "`@consume(≤ s)` … recommended for public APIs: implementations
may reduce usage without breaking callers" — because the reduction to zero is
precisely what makes the bound instantiation-independent.

## 6. What a complete implementation requires

### Option A — discharge at instantiation (post-monomorphization)

Key body checking by instantiation: `CheckFnBody` becomes keyed by
`(FnId, ConstArgs)` where `ConstArgs` is the concrete const tuple, and the const
slot for a parameter becomes a value rather than only a type. A call site with
literal const arguments enqueues the callee body under that instantiation; the
declared grade is then evaluated (`N := 2`) and compared with the recorded body
count.

- **Soundness**: for every instantiation that appears in the program. This is the
  same contract rustc's `generic_const_exprs` post-mono errors provide, and it is
  how const generics are already documented to behave in this compiler
  (`SYNTAX.md` §Const Generics: "each instantiation is checked separately").
- **Cost**: a new query key, cache partitioning, and a driver pass that collects
  instantiations. The body-check cache currently holds one value per free
  function; this multiplies it by the number of distinct instantiations, so the
  capacity sizing in §3 of the query design must be revisited.
- **Precondition**: a const evaluator for the argument expressions (currently
  absent, §3). Literal arguments suffice for the first version.

### Option B — symbolic arithmetic with a solver

Keep one check per function and prove the obligation symbolically: `actual ≤ N`
for a rigid `N` requires assuming constraints on `N`. The spec already has the
surface for them — `where N >= 1`, `requires N >= 1` — and GrTT's reference
implementation (gerty) discharges grade constraints with an SMT solver over
integers (`Language/Gerty/TypeChecking/Constraints/SymbolicGrades.hs`, `Data.SBV`).
Ponent has a SAT core (`src/sat/`) and an octagon/interval domain
(`src/hir/octagon.rs`), so an interval reading of const-parameter constraints is
the cheapest path: feed `where`/`requires` facts about const parameters into an
integer interval domain and decide `actual ≤ [lo, hi]` by interval comparison.

- **Soundness**: universal, matching the ∀ reading, and strictly stronger than
  Option A because a provable declaration is honoured by *all* instantiations.
- **Cost**: domain plumbing from contracts into the check, a notion of "const
  parameter has a lower bound", and a careful story for what happens when the
  interval is inconclusive (fall back to Option A's deferral).
- **Payoff**: accepts the common `@consume(<= N)` with `N ≥ 1` declared in the
  signature — the form the spec recommends for public APIs.

#### The cheap half of Option B is implemented, and its one prerequisite is missing

`crate::grade::const_bounds` reads `requires` clauses of the recognised shapes
(`N >= k`, `N > k`, `k <= N`, `k < N`, `N == k`) into a `ConstRange`, and
`DeclaredGrade::decide_in` discharges an upper bound from a proven lower bound
(`actual ≤ lo ≤ N`) or decides an exact grade from a pinned value. Both are
unit-tested.

What is missing is the **fact**, not the analysis: a `const` generic parameter is
not a value expression inside a contract. `requires N >= 2` on
`def f<const N: usize>(…)` is reported as `undefined name: N` by the expression
checker, so no clause can currently produce a bound. This is pinned by
`hir::checker::tests::a_symbolic_grade_reports_the_missing_precondition`, which
asserts both diagnostics — the grade deferral *and* the undefined-name error — so
the gap is visible in CI rather than silent.

Prerequisite, precisely: const generic parameters must be bindable as values of
their declared value type in contract/expression position (and ideally
evaluable, so `requires N == 2` can also be *checked* rather than only assumed).
Until then this half of Option B cannot fire in real code; it is exercised only
by the `grade` unit tests that supply the `ConstRange` directly.

**A scope insertion is not enough (probed).** Binding every `const` parameter into
`local_variable_types` for the duration of the contract loop — with
`Rigidity::Rigid`, inside `check_function_def_stmt_inner` where
`const_param_value_types` is already computed — was implemented and measured:
`requires N >= 2` still reports `undefined name: N`. So the parameter never
reaches expression resolution on this path, which points at one of two causes,
both of which must be settled before Option B can be finished:

1. the function-level `const_param_value_types` map is empty here (the parser
   does produce `TypeParamKind::Const`, so the likely branch is
   `resolve_type(value_ty)` failing silently behind its `if let Ok(..)` guard), or
2. contract expressions are resolved through a path that does not consult
   `local_variable_types` at all.

The attempt was reverted rather than left in place: inert code that appears to
implement a capability is worse than a documented gap. The boundary test keeps
both current diagnostics pinned so the state cannot change silently.

### Recommendation

Option A first (it makes every instantiation checked and needs no solver
theory), then Option B's interval layer to discharge the universal cases that
would otherwise force a per-instantiation entry for every call. Both share the
`Decision` taxonomy introduced here: `Provable` (accepted now), `Refuted`
(rejected now), `Deferred` (handed to whichever mechanism lands).

## 7. What is implemented today

- `crate::grade`: the `usage` semiring (`Nat`/`Ω`), `UsageGrade` for literals,
  `GradeOperand`/`DeclaredGrade` for symbolic operands, and
  `Decision::{Provable, Refuted, Deferred}` with the universal rule of §5.
- Parser: the operand is captured as constant-expression source text and parsed
  by `DeclaredGrade::parse_spec`, so `<= N`, `capacity()` and `<= capacity()` are
  grammar-valid; malformed operands (`1 + 1`, `<=`) are reported.
- AST carrier: the grade rides on the function item as a synthetic `@consume`
  attribute (the parameter list has no grade slot), spec text included.
- Checker: `Provable` is silent, `Refuted` reports the count mismatch, and
  `Deferred` reports that the declaration depends on an instantiation.
- `Lease<T, N>` (§Graded Modality) is a standard-library type; its compiler
  prerequisites — generics, const generics, and `@consume` — now exist, but the
  conservation check it needs is the *type-grade* side of §5, i.e. Option A/B
  again.

## 8. Open questions

1. Should `Exact` over a rigid parameter be *rejected* rather than deferred? A
   body cannot use a parameter "exactly `N` times" for a rigid `N` unless the
   signature constrains `N` to the actual count, which no current constraint can
   express. Deferral keeps it expressible for the solver that could.
2. Does the type grade `r` (occurrences in the result type) deserve the same
   treatment? It has no surface syntax, so it is currently neither declared nor
   checked; the substitution-elision optimization is the only consumer imagined
   by the spec, and it is unbuilt.
3. `@grades(sec)` changes what a grade *means* (information-flow levels, not use
   counts). The semiring selection is a module-level decision that `crate::grade`
   does not model yet; the algebra is the same shape with a different order.
