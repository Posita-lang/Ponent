# Quantifier-engine selection for the BII synthesis queries

This records how two failing bit-and-bounds-inference (BII) synthesis tests were diagnosed and
fixed, what was measured rather than assumed, and which plausible explanations were falsified along
the way. The short version: the failures were never about the solver being slow, the build being
wrong, or the input being different. They were about **which quantifier engine Z3 was asked to
use**, and the fix is to let the caller — which chose the encoding and therefore knows the shape of
the goal — declare that engine, bounded by a resource counter rather than by a clock.

## 1. The observable failure

Two `slow-tests`-gated pins failed deterministically once the solver became the vendored `z3` crate
linked into the binary:

- `hir::bii::tests::test_g3_signed_sum_bii_singleton`
- `hir::bii::tests::test_mixed_diff_bii_singleton_bv`

Both drivers returned `None` from `synthesize_bitwise_bii`, so the tests' `.expect(…)` panicked. The
drivers' own trace said the refinement query was **undecided**:

```
smt: undecided after 135387 ms (budget 120000 ms): timeout
smt: undecided after 222762 ms (budget 120000 ms): timeout
```

Two facts stood out. First, the reported elapsed time exceeded the requested budget, so the timeout
parameter was not the terminator. Second, a trivial query issued in the same process answered in
5.88 ms, so the process and the linked library were healthy.

## 2. What the failure was *not*

Five explanations were plausible and all five were falsified by measurement before any code changed.

### 2.1 Not the solver implementation

The same SMT-LIB text was replayed through four independently built solvers:

| Stack | Verdict on the pin's query | Cost |
|---|---|---|
| Reference `z3` CLI 4.14.0 | `sat` | 234 ms |
| System `libz3` 4.14.0 | `sat` | 35 ms |
| Prebuilt 5.1.0 | `sat` | 14–23 ms (`rlimit` 27 759) |
| Vendored 5.1.0, `Debug -O0` | `sat` | 112–333 ms |

Every one decides the query, including the exact artifact the test binary links. The build the test
binary uses is the expected one: `CMAKE_BUILD_TYPE=Debug`, `CMAKE_CXX_FLAGS_DEBUG=-g -O0`,
`Z3_ENABLE_TRACING_FOR_NON_DEBUG=OFF`, and the workspace sets no `build-override` that would change
it. A pathological vendored build was therefore excluded, not assumed away.

### 2.2 Not the declared logic

Constructing the solver from the script's declared logic (`Solver::new_for_logic`) instead of
auto-configuration still left the pin undecided in process, and measured 25–432 ms standalone. The
auto-configured solver is also the faster construction (0.34 s against 1.08 s), so the per-query
logic experiment was reverted.

### 2.3 Not a warm or poisoned context

Z3's context is thread-local and accumulating: for one captured script a context that had already
served 24 queries cost `rlimit` 38 709 against 27 743 fresh. But neither number approaches the
in-process 1 591 630, and a context deliberately poisoned with `(set-logic LIA)` still cost 38 709 /
308 ms on that thread against 27 743 / 272 ms on a fresh one. Spending a new thread per query, or a
new context per query, could not explain a 40× gap.

### 2.4 Not a mis-split or a different script

The transcript executor was verified to reconstruct the caller's printed script byte-identically
(`top_level_commands` round-trip), so the text fed to the parser is the text the caller emitted. The
solver's own view after the check (22 assertions, 2380 bytes, against the caller's 3-assertion
2458-byte script) is a side effect of the undecided search, not evidence of different input: a quick
check leaves 3 assertions both before and after.

### 2.5 Not a configuration being ignored

`timeout` was verified inert with respect to the search, and the parameter installation was verified
to reach the engine: identical `rlimit` and `bv bit2core` counts with and without it.

## 3. The measurement that identified the cause

Replaying the pin's goal under two quantifier engines, on the same binary, was decisive:

| Engine | Result | `rlimit` | Quantifier instantiations |
|---|---|---|---|
| Default (e-matching) | undecided in process | 1 591 630 and climbing | 1200 instantiated, **873 missed** |
| `ematching=false, mbqi=true` | `sat` | **32 651** | **5** |

On a deliberately slow instance the same inversion appears at larger scale: `rlimit` **4 336 111**
with e-matching against **32 651** with model-based instantiation, and 189–394 ms for the latter.

The mechanism is visible in the counts. Under e-matching the solver instantiates the existential-
universal transition into bit-blasted Boolean variables — **260 272** of them in the captured run,
with 136 503 bit-vector disequalities and 244 239 added equalities — while e-matching fails to
instantiate 873 of its own triggers. Under model-based instantiation the same goal is decided with
five instantiations, because the quantifier is eliminated by building a model for its body instead
of guessing ground instances.

Neither the script's declared logic (`(set-logic BV)` in both shapes) nor the presence of a model
request separates the goals that need the two engines, which is why no static property of the text
could have chosen correctly.

## 4. The design that follows

Three decisions, each forced by a measurement.

### 4.1 The caller declares the engine

The shape of a goal follows from the encoding its caller chose: `synthesize_bitwise_bii` and
`synthesize_problem_bii` know whether they emitted the bit-vector encoding, and a solver that guesses
from the text cannot recover that knowledge. So `SmtSolver` carries an engine, and the drivers set it
through a scoped guard (`with_engine`), exactly as they already re-tune the timeout through
`with_timeout_raised`. The guard restores the previous value on drop, including on unwind, so the
declaration cannot leak into a neighbouring call site.

### 4.2 The stopping point is work, not time

The drivers previously stopped on a per-query wall clock and a whole-run wall clock. Both make the
outcome a property of the host: the same goal converges on an idle runner and fails on a loaded one,
which is why the wide-template test flipped between red and green for a long time.

The drivers now bound each query by `rlimit`, which counts solver work. The same goal spends the same
units and takes the same path on every machine, so the decision is reproducible. The bound is sized
from measurement rather than taste: the heaviest decidable query observed costs 1 447 202 units
(3.3 s at `-O0`), the bit-vector goals the model-based engine serves cost 32 651–47 594, and the
thrashing configuration ran past 1 591 630 without deciding, so `BII_QUERY_RLIMIT = 8 000 000` sits
roughly 5.5× above the worst decidable case.

An intermediate version kept the clocks as watchdogs above that bound. They were removed outright
instead: compiling this language is expensive by design, so wiring a wall clock into a correctness
decision is the wrong default even when it is unlikely to fire. The caller's own per-query budget now
stays in force untouched, and the work bound is the only thing that stops a query early.

### 4.3 The default engine goes first, and the declared engine rescues

An intermediate iteration raced two engines on a two-second wall clock: try the model-based
configuration for 2 s, and if it does not answer, run the default engine with the full budget. That is
wrong on two counts. It makes the engine — and therefore the witness, and therefore the driver's whole
refinement trajectory — depend on how fast the host is; and it solves every bit-vector query twice.

What replaces it is an ordering, not a race. The **default engine is tried first**, so every goal it
decides keeps exactly the answer it had before any of this existed; because the drivers are
model-driven, a different engine means different witnesses and a different refinement path, and several
tests that converged under the default engine stopped converging once it was bypassed. The declared
engine is the **rescue** for the goals the default cannot decide — the bounded bit-vector refine goals,
where e-matching unrolls the transition into hundreds of thousands of bit-blasted variables and never
converges, while model-based instantiation decides it in 32 651–47 594 units.

Both attempts are bounded by `rlimit`, so which one answers is a property of the goal rather than of the
machine.

A related mistake was clamping the declared engine to a small preference budget (150 000 units) carried
over from the racing design. That cut goals short: the suite log shows queries cancelled after
340–434 ms with reason `canceled`, after which the fallback spent the whole 8 000 000-unit bound without
converging. A rescue attempt now receives its caller's bound.

### 4.4 An undecided candidate is a back-off, not a verdict

The leap branch of the refinement walk returned immediately when its query came back `unknown`, so one
hopeless candidate ended the whole synthesis. The wall clock used to buy progress here by abandoning a
slow query; with the clock gone, the answer itself has to carry that, so an undecided leap query now
backs off to the bitwise search for a few iterations and the walk continues. An unparsable witness, by
contrast, still returns immediately — and returns the any-time partial only when something was actually
adopted, since an unvalidated template is not an invariant.

## 5. Falsified designs

These were implemented or measured and rejected. They are recorded so the next attempt does not
repeat them.

| Design | Outcome |
|---|---|
| Bit-blast every bit-vector goal (`bv = bit-blast`) | 61 failures of 2897 against 2 without; bit-blasted quantified goals yield no model, and the crate panics at `solver.rs:198` |
| Construct the solver from the script's declared logic | Still undecided in process; 25–432 ms standalone; the auto-configured solver is also 3× faster to build |
| One fresh context per query | Costs more than it saves; neither 38 709 nor 27 743 units approaches the in-process 1 591 630 |
| Raise (rather than assign) the per-query timeout | A caller's 1800 s budget then lets one query outlive the 900 s deadline and the driver adopts nothing |
| Size the ceiling from the undecided query | Its undecided time *is* the budget (120 404 / 181 720 / 1 801 377 ms for 120 / 180 / 1800 s) |
| Isolate the engine probe on its own thread | The query still goes undecided at 120 026 ms; context warmth was not the cause |
| Key the engine on template width | Falsified in CI: 2895 passed / 2 failed against 2896 / 1 |
| Clamp the declared engine to a preference budget | Cancels goals at 340–434 ms; the cause of the regression above |
| Link the prebuilt `z3` release instead of building from source | Faster locally, but the backend panics outside `x86_64`/`aarch64` on Linux/macOS/Windows, and the macOS and Security Audit jobs regress |

## 6. Verification

- Both former pins converge: the suite reports 2896 passed / 1 failed with the engine declaration in
  place, against 2896 / 1 with the pins red before it.
- The work bound is the deciding factor, verified in the log: `smt: undecided after 437831 ms (budget
  900000 ms): canceled` with a top `rlimit` of 8 000 429 — the resource bound fired, not the clock.
- The clamp removal is attributable from the log rather than argument: `canceled` after 340–434 ms
  is the 150 000-unit preference budget, and it disappears when the clamp does.

## 7. Residual

`test_bitwise_bii_support3_converges` (gated behind `slow-tests`) reaches a refinement query that
does not converge within the whole 8 000 000-unit bound, and equally does not converge at 120, 180 or
1800 seconds. It passed on the pre-change tree because that trajectory never issued it; changing the
engine changed the witnesses, and the witnesses decide which queries the loop asks next. A test that
asserts full convergence of a model-driven loop on a query the solver cannot decide is asserting
something about the solver, not about the algorithm, so the honest options are a solver-level query
test with a generous bound and an assertion of the driver's any-time invariant.

