# Multi-part suggestions (atomic grouped fixes)

Status: **design only — not implemented.** This document exists because the change is
model-level (one `Suggestion` type used by every renderer and by `--fix`), and a half-migrated
`Suggestion` does not compile. It records the reference model, the exact gap, the algorithm, and the
migration order sized against the current tree.

## 1. Why

`--fix` today can only express "replace one span with one string". Every fix that needs two
coordinates at once is therefore either wrong or unreliable:

| Fix shape | Today | With parts |
|---|---|---|
| `foo.bar` → `a.b` (two identifiers, one rename) | two independent suggestions: they resolve separately, so one can be applied and the other dropped by the overlap resolver | one suggestion, applied atomically or not at all |
| add an import **and** rewrite the use site | impossible in one fix | two parts |
| wrap an expression and fix its precedence-shaped sub-expression | impossible | two parts |

rustc models exactly this and rustfix consumes it; without it we cannot match `cargo fix` on any
rename/import fix, which is most of what users run autofix for.

## 2. Reference model (rustc, verified)

`~/rust/compiler/rustc_errors/src/lib.rs:158-205`:

```rust
pub struct CodeSuggestion {
    pub substitutions: Vec<Substitution>, // alternatives (variants) of one fix
    pub msg: DiagMessage,
    pub style: SuggestionStyle,
    pub applicability: Applicability,    // per suggestion, not per part
}
pub struct Substitution { pub parts: Vec<SubstitutionPart> }
pub struct SubstitutionPart { pub span: Span, pub snippet: String }
```

JSON emission (`~/rust/compiler/rustc_errors/src/json.rs:500-522`) flattens every part of every
substitution into one `DiagnosticSpan` list, each carrying **the suggestion's** applicability —
which is what lets rustfix reconstruct groups: consecutive spans where
`suggested_replacement == None` delimit a group, and each group is one atomic substitution.

Properties worth adopting, in the order they constrain the design:

1. **Parts are ordered and non-overlapping** within one suggestion; they are byte offsets into the
   same buffer as every other span.
2. **Applicability and style belong to the suggestion**, not to a part. A group is
   machine-applicable or it is not; "part 2 of 3 is maybe-incorrect" is not a representable state,
   and representing it would make `--fix`'s all-or-nothing guarantee unsound.
3. **Alternatives are a list** (`substitutions`). Ponent does not need variants today (no producer
   emits two variants of one fix), and adding a `Vec` of variants without a producer is dead weight.
   The design keeps the field shape extensible (a `Vec<Substitution>` at the diagnostic level) but
   Ponent's first implementation adds **one group per suggestion**, i.e. `parts` + no variants. The
   variant list is a separate decision with its own producer work.
4. **Atomicity is the whole point**: if any part conflicts, the *whole* suggestion is dropped. A
   partial application is the one failure mode that looks plausible in the output and silently
   breaks the program.

## 3. Current Ponent model (verified)

`src/diagnostics/mod.rs:1307-1317`:

```rust
pub struct Suggestion<'src> {
    pub message: Cow<'src, str>,
    pub applicability: Applicability,
    pub style: SuggestionStyle,
    pub span: Option<Span>,                    // `Some` + `replacement: Some` ⇒ diff rendering
    pub replacement: Option<Cow<'src, str>>,
}
```

Consumer map (production code; `wc -l` over `src/`, excluding tests where the count is dominated by
fixtures):

| Site | Reads | What it needs from `parts` |
|---|---|---|
| `renderers/json.rs:1172,1197` | `sug.span`, `sug.replacement` | one JSON span per part, same applicability |
| `renderers/html.rs:688,689` | `suggestion.span`, `.replacement` | one `-`/`+` block per part |
| `glyph.rs:1070` | `sug.span` | an annotation per part |
| `glyph.rs:2544` | `(span, replacement)` | the diff body for the single-part case |
| `fix.rs:274,280` | eligibility predicate (`span`+`replacement` presence) | group-aware eligibility: a group is eligible iff **all** parts are |
| `fix.rs:367` | collect into `FixEdit` | one `FixEdit` per part, tagged with a group id |

Sizing of the migration (measured on the current tree with `grep`):

- 15 `Suggestion { .. }` struct literals (all break the moment a field changes)
- 181 `with_suggestion*` calls (do **not** break if the builder signatures are preserved)
- 28 `.replacement` / `.span` reads total, of which the table above is the production subset

So the migration is mechanical but not free; it is dominated by the algorithm change in §4, not by
the field change.

## 4. Algorithm: atomic groups in `FixSet`

Today `resolve_overlaps` is a maximum-weight independent set over **intervals** (weighted interval
scheduling: DP with a `partition_point` prefix, plus a greedy path for equal weights). That
optimality is not extensible to bundles: choosing a set of non-overlapping *groups* where each group
owns several intervals is the unsplittable-flow / job-with-multiple-resources shape and is NP-hard in
general. Any claim of "maximum weight" with grouped edits would be false.

Proposed resolution, in this order:

1. **Groups first, greedily, in diagnostic then part order.** A group is accepted iff every one of
   its parts is disjoint from every already-accepted part (group or single). This is deterministic,
   O(accepted × parts) with an interval index, and it is exactly rustfix's behaviour, so the two
   tools agree about which fixes survive.
2. **Singles second, by the existing DP**, over the intervals left after step 1. The DP stays
   maximum-weight *among the singles*, which is the common case; the suboptimality is confined to
   "a single could have displaced a group", and it is disclosed rather than papered over.
3. `dropped` accounting (already shipped) reports group-and-single discards uniformly, so the
   user-facing "N fixes withheld" stays exact.

Alternative considered and rejected: enumerate all group subsets and pick the maximum. Exponential,
and the greedy is what every other fixer (rustc's own `--fix`) does; matching them is worth more than
a theoretical optimum nobody can verify.

## 5. Proposed types

```rust
/// One part of an atomic grouped edit: replace `span` with `replacement`.
pub struct SuggestionPart<'src> {
    pub span: Span,
    pub replacement: Cow<'src, str>,
}

pub struct Suggestion<'src> {
    pub message: Cow<'src, str>,
    pub applicability: Applicability,
    pub style: SuggestionStyle,
    /// Ordered, non-overlapping parts of one **atomic** edit. Empty ⇒ message-only suggestion
    /// (a help line with no replacement), which is the `span: None, replacement: None` case today.
    pub parts: SmallVec<[SuggestionPart<'src>; 1]>,
}
```

Invariants (each gets a debug assertion at construction, since `Suggestion` is `pub`):

- parts are sorted by `span.start` and pairwise disjoint (`prev.end <= next.start`);
- every part's span is well-formed (`start <= end`); in-buffer bounds are the producer's contract
  and stay enforced at apply time (`is_char_boundary` filtering, as today);
- a single-part suggestion is the old `span: Some(..), replacement: Some(..)` with **no** behaviour
  change, and `N = 1` inline keeps the allocation-free shape (`SmallVec<[_; 1]>`).

Builders keep every existing call site source-compatible:

- `with_suggestion(msg, app)` → message-only (`parts` empty);
- `with_span_suggestion(span, replacement, msg, app)` → one part;
- **new** `with_grouped_suggestion(msg, app, parts)` (and `style` variant) → N parts;
- `with_suggestions(Vec<Suggestion>)` unchanged.

`Suggestion` also gains `fn parts(&self) -> &[SuggestionPart]` (with an internal single-part view for
the empty case, so renderers have one code path) and keeps `Display`.

## 6. Migration order (each step compiles and is verifiable)

1. **Type change + builders** (`mod.rs`): add `SuggestionPart`, swap the two fields for `parts`,
   update the 15 literals, add the constructors/accessors. Renderers keep rendering `parts[0]` here —
   behaviour identical for every existing producer. Pin: `a_single_part_suggestion_renders_as_before`.
2. **Renderers** (`json.rs`, `html.rs`, `glyph.rs`): iterate parts; one annotation/diff block per
   part, each carrying the suggestion's applicability and style. Pin: JSON emits one span per part
   with equal applicability; the human renderer shows every part.
3. **`fix.rs` collect**: one `FixEdit` per part with a `group: Option<u32>`; eligibility requires all
   parts well-formed. Pin: a group with a malformed part contributes nothing.
4. **`fix.rs` resolution**: groups-first greedy, then the existing DP over singles (§4). Pins: group
   atomicity (a group whose second part overlaps an accepted single contributes **no** edit), group
   vs group, group vs single both orders, and `dropped` counting.
5. **Round-trip**: JSON output consumed by the fix layer (a driver could reconstruct groups from the
   spans, as rustfix does) — deferred until the CLI grows machine-readable output.

## 7. Open questions (need a decision, not an implementation)

1. **Variants** (`Vec<Substitution>` in rustc): do we ever want "two ways to fix this" in one
   diagnostic? No producer today; adding it doubles the renderer and fix paths. Recommendation: no,
   until a producer needs it.
2. **Rendering a group**: one `-`/`+` block per part (rustc) or one combined block when the parts are
   adjacent? Recommendation: per part first (exactly rustc), combined display later if the UX
   warrants it — combined display is a wrapping problem, not a model problem.
3. **Applicability of a partially-placeholder group**: rustc has one level per suggestion; we should
   refuse to construct `HasPlaceholders` groups where only one part has a placeholder, because
   `--fix-hints=all` would then apply a group that is partially a placeholder. Enforce in the
   constructor with a `debug_assert!`, documented.
