//! Apply machine-applicable suggestions to source text (`--fix`).
//!
//! [`SuggestionBody::Replace`] already carries everything a rewrite needs:
//! the target [`Span`] and the replacement text.  This module walks the
//! emitted diagnostics, collects the applicable edits, and resolves overlaps
//! by weighted interval scheduling (maximum applicability weight; equal
//! weights break ties by earliest end, then earliest start).
//!
//! Application is a single **forward** pass into a fresh buffer: each edit's
//! span offsets still refer to the original source, so a later edit never sees
//! an earlier replacement and no reverse-order dance is needed.  The
//! `start >= last` guard in `apply_slice_count_into` (the body shared by every
//! public `apply` entry point) therefore holds by construction; it exists as a
//! **corrupted-set backstop**, not as a policy — no public path can mix files
//! into one buffer (`edits` is private and `apply_for_file*` filters by
//! `FileId`), so a trigger means the disjointness invariant was broken upstream.
//!
//! The write-back path itself (reading the source, writing the fixed file,
//! re-running the check) belongs in the CLI; this is the library layer that
//! makes the write-back trivial.
//!
//! # Non-goals
//!
//! **Incremental resolution.**  [`FixSet::collect`] is a batch operation: it sorts, dedups and
//! resolves the whole diagnostic set in `O(n log n)`.  An incremental API (insert or remove one
//! diagnostic, maintain the per-file resolution) needs a *dynamic* maximum-weight independent set per
//! file, which is a genuinely different algorithmic project — worth it only when an interactive
//! consumer (a fix-all loop keyed by an editor diff) actually exists.  The batch contract is
//! deliberate: a driver that re-collects per keystroke re-pays the sort, so it should collect once per
//! **check** and reuse the set across files, which is the shape
//! [`FixSet::apply_for_file_counted_into`] is built for.
//!
//! The shape of the difficulty, recorded so it is not re-derived: the recurrence
//! `w[i] = max(w[i−1], wt(i) + w[p[i]])` is **not invertible for deletion**, so an incremental
//! API is either suffix-invalidate-and-recompute from the insertion point (O(k) in the suffix a
//! new edit's `p` touches) or a balanced structure with lazy DP rebuild.  Neither beats
//! batch-collect-per-check without a consumer that applies one diagnostic's fix at a time against
//! a live buffer; the named trigger is an interactive fix-all keyed on editor diffs.
//!
//! **Cross-file resolution.**  Conflicts are resolved per file (`resolve_overlaps` groups by
//! `FileId`), and two files' edits cannot conflict by construction — their byte offsets are in
//! different buffers — so a global pass would add work and no correctness.
//!
//! # Example
//!
//! ```ignore
//! use ponent::diagnostics::{FixHints, FixSet};
//!
//! let set = FixSet::collect(&diags, FixHints::Auto);
//! // One buffer for the whole run: `apply_for_file_counted_into` clears it on entry and leaves it
//! // empty when this file has nothing to apply, so a clean file costs no allocation and no copy.
//! let mut buf = String::new();
//! for (file, source, path) in files {
//!     // `source` is *this* file's text: the spans of a batch are per-file offsets, so a loop that
//!     // reused one source for every file would splice one file's edits into another.
//!     let applied = set.apply_for_file_counted_into(source, file, &mut buf);
//!     if applied == 0 {
//!         continue;                      // nothing changed: `buf` is empty
//!     }
//!     std::fs::write(path, buf.as_bytes())?;
//! }
//! ```

use crate::ast::{FileId, Span};
use crate::diagnostics::{Applicability, Diagnostic, Suggestion, SuggestionStyle};
use std::borrow::Cow;
use std::collections::BTreeSet;

/// Which suggestion applicability levels a fix pass accepts.
///
/// Mirrors rustc's `--fix` / `--fix-hints` semantics:
///
/// - [`Auto`](Self::Auto): only [`Applicability::MachineApplicable`] —
///   the safe `--fix` default.
/// - [`Review`](Self::Review): also [`Applicability::MaybeIncorrect`].
/// - [`All`](Self::All): every applicability, including
///   [`Applicability::HasPlaceholders`] and
///   [`Applicability::Unspecified`] (still never applies two overlapping
///   edits — see [`FixSet::collect`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FixHints {
    /// `--fix` (safe edits only).
    #[default]
    Auto,
    /// `--fix-hints=review` (machine-applicable plus review-needed).
    Review,
    /// `--fix-hints=all`.
    All,
}

impl FixHints {
    #[inline]
    fn accepts(self, app: Applicability) -> bool {
        // `matches!` is a boolean expression, not an exhaustive `match`: a new
        // `Applicability` variant compiled cleanly and silently made `Auto`/`Review`/`All`
        // reject it, i.e. the exact opposite of the "a conscious `--fix-hints=all`
        // decision" contract.  `All` routes through [`every_applicability`], whose match
        // lists every variant, so adding one fails the build here — the same guarantee
        // `applicability_weight` (already an exhaustive `match`) provides.
        match self {
            FixHints::Auto => app == Applicability::MachineApplicable,
            FixHints::Review => {
                app == Applicability::MachineApplicable || app == Applicability::MaybeIncorrect
            }
            FixHints::All => every_applicability(app),
        }
    }
}

/// True for every `Applicability`; the match exists to be **exhaustive**.
///
/// A wildcard here would defeat the purpose: the point is that adding a variant is a
/// compile error at the one place the `--fix-hints=all` policy is decided.
fn every_applicability(app: Applicability) -> bool {
    match app {
        Applicability::MachineApplicable
        | Applicability::MaybeIncorrect
        | Applicability::HasPlaceholders
        | Applicability::Unspecified => true,
    }
}

/// Static objective for overlap resolution.
///
/// 4 : 2 : 1 encodes "one MachineApplicable edit is worth two
/// MaybeIncorrect edits and four placeholder/unspecified edits" — safety
/// dominates count, but not absolutely: the weights are **per edit**, so two
/// MaybeIncorrect edits (4) *tie* one MachineApplicable edit (4), and the
/// geometry decides (the two `tie_at_double_width_*` tests pin both directions).
/// Width plays no part in the weight; geometry enters only through interval
/// compatibility — a wide span matters because it overlaps more candidates, not
/// because the DP charges by width.
///
/// **At exactly 2× the totals tie, and geometry decides.**  The DP refuses to
/// replace an equal total, so it keeps whichever set it reached first in the
/// `(end, start)` consideration order — two configurations with identical
/// weights and identical totals can resolve to opposite sets (pinned by
/// `tie_at_double_width_keeps_the_wider_edit` and
/// `tie_at_double_width_keeps_the_narrower_pair`).  This is a property of the
/// documented rule, not of this table.
///
/// The constant is policy, not a theorem; change it here if `--fix` grows an
/// objective flag.
#[inline]
fn applicability_weight(app: Applicability) -> u32 {
    match app {
        Applicability::MachineApplicable => 4,
        Applicability::MaybeIncorrect => 2,
        Applicability::HasPlaceholders | Applicability::Unspecified => 1,
    }
}

/// A single edit collected from a diagnostic's suggestions.
///
/// `replacement` keeps the suggestion's own `Cow`: a compiler-authored fix
/// is `Cow::Borrowed` (often `&'static str`), so collecting it clones a
/// pointer instead of copying the bytes onto the heap.  The lifetime is the
/// diagnostics' `'src`, so the borrow checker guarantees the set cannot
/// outlive the `Diagnostic` that owns the text.
#[derive(Debug, Clone)]
pub struct FixEdit<'src> {
    pub span: Span,
    pub replacement: Cow<'src, str>,
    pub applicability: Applicability,
    /// Which **atomic group** this edit belongs to; [`UNGROUPED`] for a standalone suggestion.
    ///
    /// A grouped suggestion (one `Suggestion` with several parts) contributes one `FixEdit` per part
    /// sharing an id, and the resolver accepts the group only if *every* part is disjoint from
    /// everything already accepted.  A partial application would look plausible in the output and
    /// silently break the program, so the group is the unit of resolution, not the part.
    pub group: u32,
}

/// Marker for an edit that is not part of an atomic group.
pub const UNGROUPED: u32 = u32::MAX;

/// Non-overlapping edits for **one or more** source buffers.
///
/// The set is per-file disjoint: `collect` sorts by `(file, start, end)` and resolves conflicts
/// within each file independently, so a batch spanning files is representable — and
/// [`Self::apply_for_file*`] selects one before touching a buffer.  (This used to say "one source
/// buffer", which contradicted the multi-file machinery, the hard assert in `apply_single_file`, and
/// the across-files fuzzer.)
///
/// Sorted by `(file, start, end)`.  That order is *extensional*, not the order
/// the resolver works in: `resolve_overlaps` emits per-file groups in `(end,
/// start)` order, and non-overlapping edits in `(end, start)` order necessarily
/// have non-decreasing starts — which is exactly `(file, start, end)` order.  Do
/// not "fix" the resolver to sort by start: its `partition_point` prefix
/// computation requires end order.
///
/// Overlapping candidates are resolved by maximum total applicability weight
/// (weighted interval scheduling); equal weights retain the edit that ends first,
/// then the one that starts first.
///
/// `Clone` is a **deep** copy of any `Cow::Owned` replacement — collect once and
/// share by reference; do not clone a set per file.
#[derive(Debug, Default, Clone)]
pub struct FixSet<'src> {
    edits: Vec<FixEdit<'src>>,
    /// Candidates discarded after collection: duplicate insertions collapsed at one point, plus the
    /// edits the weighted resolver rejected in favour of a heavier set.
    ///
    /// Nothing reported this before, so a `--fix` run silently applied *fewer* fixes than the batch
    /// suggested and the user had no way to learn that a conflict existed, let alone which side won.
    /// Rustc prints an undifferentiated "fix conflicts" warning; the count here is exact and
    /// `edits_for_file` gives the caller the surviving side, so a driver can report either a total or
    /// a per-file, per-diagnostic explanation.
    dropped: u32,
}

/// Pinned like `ErrCode`'s `assert_send_sync`: a future field that breaks the
/// auto traits (an `Rc` payload, a `RefCell`) must fail *here* rather than at
/// some distant caller that wanted to hand a `FixSet` to a worker.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FixSet<'static>>();
};

#[derive(Default)]
struct ResolveScratch {
    // `u32`, not `usize`/`u64`: weights are ≤ 4 per edit (`w[i] ≤ 4i`) and
    // `p[i] < n`, so both saturate far beyond any batch a compiler can emit.  The
    // DP's working set is `p` and `w` (8 bytes per cell instead of 16 at `usize`), and `idx` stays
    // `u32` because it holds indices — an earlier version of this comment claimed "9 bytes/element
    // instead of 17", which does not parse: `idx` is not per-element and the pair is 8, not 9.
    p: Vec<u32>,
    w: Vec<u32>,
    /// `applicability_weight` of the current group's edits, computed once per group.
    ///
    /// The greedy equality check, the DP fill, the backtrack and the debug oracle each read the
    /// weight of an edit, and the four call sites re-ran the same `match` chain — the most-executed
    /// code in this function.  One sequential pass over the group pays for itself even though the
    /// `match` compiles to a jump table, because the DP touches the same slot three times.
    /// `u8` because a weight is ≤ 4.
    weights: Vec<u8>,
    /// Backtrack result (indices, ascending) — reused across groups.
    idx: Vec<u32>,
}

/// Accepted atomic-group parts during `collect`'s groups-first pass, indexed for
/// logarithmic conflict queries.
///
/// Invariant: for each file the stored intervals are pairwise disjoint under
/// [`FixSet::spans_conflict`]. `conflicts` checks only the greatest predecessor
/// plus the range of starts inside the candidate span; that is sufficient because
/// the set is disjoint, and the invariant is checked before every insertion.
#[derive(Default)]
struct OccupiedIntervals {
    intervals: BTreeSet<(FileId, usize, usize)>,
}

impl OccupiedIntervals {
    /// Would inserting `[start, end)` for `file` conflict with an accepted part?
    ///
    /// The closed-point rule from [`FixSet::spans_conflict`] is delegated to the
    /// one predicate; this method only narrows the candidates. An existing
    /// interval can conflict only if it starts inside `[start, end]` or starts
    /// before `start` and still contains `start`. Disjointness makes a single
    /// predecessor lookup enough for the second case.
    fn conflicts(&self, file: FileId, start: usize, end: usize) -> bool {
        if let Some(&(f, os, oe)) = self
            .intervals
            .range((file, 0usize, 0usize)..=(file, start, usize::MAX))
            .next_back()
            && FixSet::spans_conflict(f, os, oe, file, start, end)
        {
            return true;
        }
        self.intervals
            .range((file, start, 0usize)..=(file, end, usize::MAX))
            .any(|&(f, os, oe)| FixSet::spans_conflict(f, os, oe, file, start, end))
    }

    fn insert(&mut self, file: FileId, start: usize, end: usize) {
        let inserted = self.intervals.insert((file, start, end));
        debug_assert!(inserted, "accepted group intervals must stay pairwise disjoint");
    }
}

#[cfg(test)]
thread_local! {
    /// Forces the per-file resolver onto one path or the other, so a differential test can compare
    /// them on a batch small enough to assert about.  Production reads only the gate.
    static PARALLEL_RESOLVE_FORCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };

    /// How many `collect` calls found the candidate batch **already** in `(file, end, start)` order,
    /// i.e. skipped the comparison sort.
    ///
    /// The sort's doc says the `is_sorted_by_key` pre-check is the right guard, but nothing recorded
    /// whether it ever hits: if emitter order is near-sorted in practice, the interesting follow-up is
    /// whether the emitter can be nudged to emit `(file, end)`-sorted and make the pre-check the common
    /// path.  Thread-local so the counter is exact under `cargo test`'s parallel runner.
    ///
    /// **Measurement gate:** read this counter on a real `--fix` run over the corpus.  If the hit
    /// rate is negligible, move the check *and* the counter under `cfg(test)` and record the answer
    /// — the pre-check is well-shaped either way (early exit is near-free on shuffled input, and it
    /// only pays O(n) where it skips an O(n log n) sort), so the only open question is the win rate.
    static SORT_PRESORTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether a suggestion becomes a fix edit under `hints` — the **single** definition shared by
/// [`FixSet::collect`]'s exact-reservation pre-pass and its fill loop.
///
/// Two homes for this predicate is the drift hazard this file already fixed elsewhere: the fill
/// loop's explicit `match` on [`SuggestionStyle`] is the compile-error canary for a newly added
/// style, while a `matches!` pre-pass would silently disagree — an over-reserve, i.e. a lie about
/// "exact".  Keeping both walks on one function keeps the canary single-homed.
#[inline]
fn suggestion_is_eligible(sug: &Suggestion, hints: FixHints) -> bool {
    // Explicit list, not `matches!`: a new style is a compile error here instead of a silent
    // `--fix` policy change.
    match sug.style {
        SuggestionStyle::HideCodeAlways | SuggestionStyle::CompletelyHidden => return false,
        SuggestionStyle::ShowAlways
        | SuggestionStyle::ShowCode
        | SuggestionStyle::HideCodeInline => {}
    }
    if !hints.accepts(sug.applicability) {
        return false;
    }
    // A text-only suggestion has no span to rewrite, and a malformed part disqualifies the **whole**
    // group: applying the well-formed parts of a group is the partial application this model exists
    // to make impossible.  Rejecting here (rather than at apply time) is also what keeps the exact
    // reservation honest — it used to count span-less and reversed suggestions.
    if sug.parts().is_empty() {
        return false;
    }
    for part in sug.parts() {
        let span = part.span;
        if span.start_as_usize() > span.end_as_usize() {
            return false;
        }
        // An empty insertion changes nothing.  Collecting it consumed a DP node *and* counted as an
        // applied fix, so the driver's "N fixes" overstated the rewrite; a no-op is not a fix.
        if span.start_as_usize() == span.end_as_usize() && part.replacement.is_empty() {
            return false;
        }
    }
    true
}

impl<'src> FixSet<'src> {
    /// Collect applicable fixes from `diags`.
    ///
    /// Only [`SuggestionBody::Replace`] suggestions are collected;
    /// text-only suggestions carry no span to rewrite.  Suggestions whose
    /// applicability is not accepted by `hints` are skipped.
    ///
    /// **Visibility policy:** suggestions styled
    /// [`SuggestionStyle::HideCodeAlways`] or
    /// [`SuggestionStyle::CompletelyHidden`] are skipped even when
    /// machine-applicable.  `--fix` applies only what the renderer shows the
    /// user; a hidden suggestion is invisible by construction, so silently
    /// rewriting source with it would make the tool change files in ways the
    /// output never mentioned.  (A future `--fix-hidden` flag could opt in
    /// by widening this filter.)
    ///
    /// **Conflict resolution maximises applicability weight.**  A set of
    /// pairwise-disjoint edits is chosen by weighted interval scheduling;
    /// same-span equal-weight ties retain the edit that ends first, then the one
    /// that starts first (the deterministic `(end, start)` order).  Equal
    /// *total-weight* ties between different geometries are resolved by that
    /// consideration order rather than by a rule on widths — see
    /// [`applicability_weight`] for the two pinned directions.
    ///
    /// **Precondition: the diagnostics must be humanized.**  `suggestions()` reads the materialized
    /// fields; for a kind-built diagnostic that was never humanized the accessor `debug_assert!`s and
    /// returns an **empty** slice in release, so `--fix` would report "0 fixes" — a degraded result
    /// indistinguishable from "nothing to fix".  Run `DiagCtxt::humanize_pending` (or use the
    /// emitter's `&mut` entry points) first; the other consumers of these accessors all document
    /// this, and this one did not.
    #[must_use]
    pub fn collect(diags: &[Diagnostic<'src>], hints: FixHints) -> Self {
        // Boundary assert rather than prose alone: both predicates are visible in-crate, and one
        // bool read per diagnostic is nothing against the walk below.
        // A plain `assert!`, not `debug_assert!`.  In release a non-humanized diagnostic yields an
        // empty `suggestions()` slice, so `--fix` would *succeed with zero rewrites* — a result
        // indistinguishable from a clean file — and the user would believe the file needs no change.
        // The same reasoning the multi-file guard in `apply_single_file` gives for being loud, and the
        // cost is one bool read per diagnostic against the walk below.
        assert!(
            diags.iter().all(|d| d.is_humanized() || d.kind().is_none()),
            "FixSet::collect requires humanized diagnostics — run `DiagCtxt::humanize_pending` first"
        );
        // Exact reservation: one pre-pass sums the suggestion counts, so the
        // vector does not pay its 4→8→16 growth chain on a suggestion-heavy
        // batch.  (`diags.len()` was neither an upper nor even a lower bound —
        // a diagnostic carries *all* of its suggestions — so calling it an
        // upper bound was simply wrong.)
        // Count only the *eligible* suggestions: hidden styles and
        // applicability-rejected ones never become edits, and a batch where most
        // suggestions are hidden (common for `Review`/`Auto` filtering) was
        // reserving for all of them.  One O(suggestions) walk buys an exact
        // reservation; the growth chain it avoids is 4→8→16→…
        // Exact, not approximate: one predicate (`suggestion_is_eligible`) is the reservation's
        // definition *and* the fill loop's, so the two cannot disagree about a span-less, reversed,
        // hidden, applicability-rejected or no-op suggestion.
        let eligible: usize = diags
            .iter()
            .flat_map(|d| d.suggestions())
            .filter(|sug| suggestion_is_eligible(sug, hints))
            .map(|sug| sug.parts().len())
            .sum();
        // Provably empty: the fill loop's predicate is a subset of this one, so no second walk over
        // every suggestion is needed (`Auto` hints over all-`Unspecified` suggestions is the
        // realistic all-rejected shape).
        if eligible == 0 {
            return FixSet::default();
        }
        let mut candidates: Vec<FixEdit<'src>> = Vec::with_capacity(eligible);
        // Group ids are per-`collect` and dense; `UNGROUPED` stays reserved for standalone edits.
        let mut next_group: u32 = 0;
        for diag in diags {
            for sug in diag.suggestions() {
                // One gate for style visibility, applicability, span/replacement presence, span
                // ordering and the no-op insertion — the same predicate the reservation above
                // counted with.
                if !suggestion_is_eligible(sug, hints) {
                    continue;
                }
                let parts = sug.parts();
                let group = if parts.len() > 1 {
                    let id = next_group;
                    next_group += 1;
                    id
                } else {
                    UNGROUPED
                };
                candidates.extend(parts.iter().map(|part| FixEdit {
                    span: part.span,
                    // A pointer copy for a borrowed replacement; the common
                    // compiler-authored fix never touches the heap.
                    replacement: part.replacement.clone(),
                    applicability: sug.applicability,
                    group,
                }));
            }
        }
        // Stable sort is load-bearing: zero-length dedup and the DP
        // `include > exclude` tiebreak preserve diagnostic input order for
        // equal keys.  Do not swap for `sort_unstable_by_key`.
        // One sort, keyed for the DP: `(file, end, start)` is what
        // `resolve_file`'s prefix computation needs, and re-sorting per file
        // afterwards was a second full comparison sort of the same elements.
        // Zero-length dedup adjacency survives because a zero-length edit keys on
        // `(file, p, p)` — equal keys are still adjacent (the dedup compares the
        // full key, not just `end`).
        let presorted = candidates
            .is_sorted_by_key(|e| (e.span.file, e.span.end_as_usize(), e.span.start_as_usize()));
        #[cfg(test)]
        if presorted {
            SORT_PRESORTED.with(|c| c.set(c.get() + 1));
        }
        if !presorted {
            candidates
                .sort_by_key(|e| (e.span.file, e.span.end_as_usize(), e.span.start_as_usize()));
        }
        // A single valid edit cannot overlap anything; skip the dedup/group/DP
        // machinery entirely (the common one-fix batch).
        if candidates.len() <= 1 {
            return FixSet {
                edits: candidates,
                dropped: 0,
            };
        }
        // Drop overlapping candidates by maximum total applicability weight.  The count of discarded
        // candidates is exact and free here: the resolver only ever removes (dedup + DP rejects), so
        // the difference is what a driver can report instead of silently applying fewer fixes.
        let total = candidates.len();
        // ── Atomic groups first ──
        // A grouped suggestion is one edit with several parts: it is accepted only if **every** part is
        // disjoint from everything already accepted, and rejected as a whole otherwise.  This runs
        // before the weighted resolver because that resolver is an interval objective
        // (maximum-weight independent set) and cannot express "all or nothing" — bundling intervals
        // is the unsplittable-flow shape, i.e. NP-hard in general, so claiming optimality over groups
        // would be false.  The greedy is deterministic (group ids ascend in diagnostic/part order) and
        // matches `cargo fix`, which matters more than an unverifiable optimum; the DP then optimises
        // among the singles that survive.  See `research/suggestion-parts/DESIGN.md` §4.
        let mut occupied = OccupiedIntervals::default();
        let mut kept: Vec<FixEdit<'src>> = Vec::new();
        // Group ids are dense 0..next_group (assigned while collecting eligible
        // suggestions), so build group -> candidate indices in one CSR pass.
        // The earlier per-id scan was O(groups × candidates).
        let group_count = next_group as usize;
        if group_count > 0 {
            let mut counts = vec![0usize; group_count];
            let mut grouped = 0usize;
            for edit in &candidates {
                if edit.group != UNGROUPED {
                    counts[edit.group as usize] += 1;
                    grouped += 1;
                }
            }
            let mut offsets = Vec::with_capacity(group_count + 1);
            offsets.push(0usize);
            let mut acc = 0usize;
            for &c in &counts {
                acc += c;
                offsets.push(acc);
            }
            let mut cursor = offsets[..group_count].to_vec();
            let mut order = vec![0usize; grouped];
            for (idx, edit) in candidates.iter().enumerate() {
                if edit.group != UNGROUPED {
                    let g = edit.group as usize;
                    order[cursor[g]] = idx;
                    cursor[g] += 1;
                }
            }
            let mut local: Vec<(FileId, usize, usize)> = Vec::new();
            for g in 0..group_count {
                let idxs = &order[offsets[g]..offsets[g + 1]];
                local.clear();
                local.reserve(idxs.len());
                let mut fits = true;
                for &idx in idxs {
                    let p = &candidates[idx];
                    let (s, e) = (p.span.start_as_usize(), p.span.end_as_usize());
                    if occupied.conflicts(p.span.file, s, e) {
                        fits = false;
                        break;
                    }
                    local.push((p.span.file, s, e));
                }
                // A malformed group whose own parts overlap is rejected
                // wholesale. Sorting by `(file, start, end)` makes conflicts
                // adjacent (the same invariant the final kept set is checked
                // against).
                if fits {
                    local.sort_unstable();
                    if local.windows(2).any(|w| {
                        Self::spans_conflict(w[0].0, w[0].1, w[0].2, w[1].0, w[1].1, w[1].2)
                    }) {
                        fits = false;
                    }
                }
                if fits {
                    local.clear();
                    for &idx in idxs {
                        let p = &candidates[idx];
                        let (s, e) = (p.span.start_as_usize(), p.span.end_as_usize());
                        occupied.insert(p.span.file, s, e);
                        kept.push(p.clone());
                    }
                }
            }
        }
        // A single that conflicts with an accepted group part is dropped before the DP: the group won
        // on determinism, not on weight, and that is the disclosed suboptimality.
        let mut singles: Vec<FixEdit<'src>> = Vec::new();
        for edit in candidates {
            if edit.group != UNGROUPED {
                continue;
            }
            let (s, en) = (edit.span.start_as_usize(), edit.span.end_as_usize());
            if !occupied.conflicts(edit.span.file, s, en) {
                singles.push(edit);
            }
        }
        kept.extend(Self::resolve_overlaps(singles));
        // Group parts and DP survivors occupy disjoint positions, so restore the type's documented
        // `(file, start, end)` order once, here.
        kept.sort_by_key(|e| (e.span.file, e.span.start_as_usize(), e.span.end_as_usize()));
        // The type's headline invariant, pinned at its constructor: adjacent pairs suffice in
        // `(file, start, end)` order — any conflict implies an overlapping pair, and
        // overlapping intervals are adjacent under start order (duplicate points likewise).
        debug_assert!(
            kept.windows(2).all(|w| !Self::spans_conflict(
                w[0].span.file,
                w[0].span.start_as_usize(),
                w[0].span.end_as_usize(),
                w[1].span.file,
                w[1].span.start_as_usize(),
                w[1].span.end_as_usize(),
            )),
            "collect must emit pairwise-disjoint edits, got {:?}",
            kept.windows(2)
                .find(|w| Self::spans_conflict(
                    w[0].span.file,
                    w[0].span.start_as_usize(),
                    w[0].span.end_as_usize(),
                    w[1].span.file,
                    w[1].span.start_as_usize(),
                    w[1].span.end_as_usize(),
                ))
                .map(|w| (w[0].span, w[1].span)),
        );
        // The resolver only ever *removes*, so the difference is the discarded count; the assert turns
        // a future resolver that started *adding* candidates into a loud debug failure instead of a
        // surprising count or an underflow.
        debug_assert!(
            kept.len() <= total,
            "resolution must only remove candidates: kept {} of {total}",
            kept.len()
        );
        debug_assert!(
            total <= u32::MAX as usize,
            "edit batch exceeds the u32 counter"
        );
        FixSet {
            dropped: total.saturating_sub(kept.len()) as u32,
            edits: kept,
        }
    }

    /// Maximum-weight independent set on the per-file interval graph.
    ///
    /// `candidates` must be sorted by `(file, end, start)` — `collect` sorts
    /// before calling (that is the order `resolve_file`'s `partition_point` needs),
    /// and a zero-length edit keys as `(file, p, p)`, so duplicate insertions are
    /// still adjacent for the dedup below.
    ///
    /// Intervals are half-open `[start, end)` **except zero-length edits, which
    /// are closed points**: a point conflicts with any interval *containing* its
    /// offset (so an interior insertion competes with the enclosing replacement
    /// and, being the shorter interval, wins the tie — pinned by
    /// `insertion_inside_replacement_wins_as_shorter_interval`), while a point at
    /// an interval's boundary composes with it.  Duplicate insertions at one
    /// point collapse to the highest weight.
    ///
    /// The distinction is load-bearing: under strict half-open semantics `[3,3)`
    /// would be the empty set, disjoint from everything, which is *not* what the
    /// resolution (or the pinned test) implements.
    fn resolve_overlaps(mut candidates: Vec<FixEdit<'src>>) -> Vec<FixEdit<'src>> {
        // Candidates arrive sorted by `(file, **end**, start)` — the one-sort invariant the fn doc
        // above states — so duplicate zero-length runs are adjacent.  (This said `(file, start,
        // end)`; the conclusion holds either way because a duplicate zero-length run has identical
        // `(file, p, p)` keys and both orders group equal keys, but the stated *reason* was wrong,
        // which is exactly the two-homes-one-drifts shape.)
        //
        // Compaction happens **in place** (write cursor + `swap`): the earlier
        // shape built a second full-size `Vec` for `deduped`, which in the common
        // case (no duplicate zero-length runs) was a pure copy of `candidates`.
        // Order is preserved — `write` only ever trails `read`, and every element
        // it swaps in is the next surviving candidate in input order.
        let key = |e: &FixEdit<'src>| (e.span.file, e.span.start_as_usize(), e.span.end_as_usize());
        let mut write = 0usize;
        let mut read = 0usize;
        while read < candidates.len() {
            let (file, start, end) = key(&candidates[read]);
            if start != end {
                candidates.swap(write, read);
                write += 1;
                read += 1;
                continue;
            }
            // Zero-length run: keep the heaviest applicability.  Strict `>`
            // preserves diagnostic input order on equal weight; the stable
            // sort makes that deterministic for a fixed batch.  The run is
            // skipped wholesale (`read = r`), so swapping the loser into `best`
            // cannot resurrect an element that was already examined.
            let mut best = read;
            let mut best_weight = applicability_weight(candidates[read].applicability);
            let mut r = read + 1;
            while r < candidates.len() {
                let (f, s, e) = key(&candidates[r]);
                if f != file || s != start || e != start {
                    break;
                }
                let weight = applicability_weight(candidates[r].applicability);
                if weight > best_weight {
                    best = r;
                    best_weight = weight;
                }
                r += 1;
            }
            candidates.swap(write, best);
            write += 1;
            read = r;
        }
        candidates.truncate(write);
        let deduped = candidates;
        // Fast path: a conflict-free batch — the overwhelmingly common
        // "suggestions rarely overlap" case — needs neither the per-file grouping
        // nor the DP/greedy.  One linear scan decides it.
        //
        // Consecutive checks suffice under `(file, end, start)` order, by this invariant:
        // **if `a` conflicts with some later `b`, then either `a`'s immediate successor
        // `c` conflicts with `a`, or `c` conflicts with `b`.**
        //
        // (The earlier prose claimed `c.start <= b.start < a.end`; that is false.  With
        // `a = [0,10)`, `c = [10,11)`, `b = [5,12)` the order is `a, c, b` and `c.start =
        // 10 >= a.end`, so `c` does *not* conflict with `a` — the pair that fires is
        // `c`/`b`.  A reader trusting the old sentence could "simplify" this into a
        // single `a`/`b` comparison and silently lose conflicts.)
        //
        // Proof of the invariant: `c` is disjoint from `a` only if `c.start > a.end`,
        // because the end order guarantees `c.end >= a.end >= a.start`.  `a` conflicts
        // with `b` gives `b.start <= a.end` (closed-point semantics), so
        // `b.start <= a.end < c.start`, and `c.end <= b.end` (order), hence
        // `b.start <= c.end` and `c.start <= c.end <= b.end` — `c` and `b` conflict.
        {
            let mut disjoint = true;
            let mut prev: Option<(FileId, usize)> = None;
            for e in &deduped {
                if let Some((f, prev_end)) = prev
                    && f == e.span.file
                    && prev_end > e.span.start_as_usize()
                {
                    disjoint = false;
                    break;
                }
                prev = Some((e.span.file, e.span.end_as_usize()));
            }
            if disjoint {
                // The batch-level fast path returns without running the per-file canary, and its
                // correctness rests on the adjacency invariant whose proof was corrected once
                // already.  Run the (file-aware) canary here so a future "simplify the scan to one
                // compare" regression fails on the first multi-edit collect in debug.
                Self::debug_assert_disjoint(&deduped);
                return deduped;
            }
        }

        // File groups are **contiguous** (the batch is sorted by `(file, end, start)`), so the work
        // splits on file boundaries with no analysis.  The ranges are computed once and feed both the
        // parallel branch (which copies each group into a per-worker buffer) and the serial one (which
        // moves edits out of `deduped`, so it keeps its own loop).
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        {
            let mut lo = 0usize;
            for i in 1..=deduped.len() {
                if i == deduped.len() || deduped[i].span.file != deduped[lo].span.file {
                    if i > lo {
                        ranges.push((lo, i));
                        lo = i;
                    }
                }
            }
        }
        // Per-file resolution is independent and `resolve_file` is deterministic, so the only thing
        // that has to be preserved is the **concatenation order** — ranges are chunked in file order
        // and their outputs concatenated in chunk order, so the result is byte-identical to serial.
        // Gate on both axes: the spawn cost needs several files, and each group must be big enough that
        // its DP dominates the per-group copy this branch needs.
        const PARALLEL_RESOLVE_MIN_GROUPS: usize = 8;
        const PARALLEL_RESOLVE_MIN_EDITS: usize = 4096;
        let parallelism = crate::diagnostics::host_parallelism();
        let parallel = {
            #[cfg(test)]
            match PARALLEL_RESOLVE_FORCE.with(|f| f.get()) {
                Some(forced) => forced,
                None => {
                    parallelism > 1
                        && ranges.len() >= PARALLEL_RESOLVE_MIN_GROUPS
                        && deduped.len() >= PARALLEL_RESOLVE_MIN_EDITS
                }
            }
            #[cfg(not(test))]
            {
                parallelism > 1
                    && ranges.len() >= PARALLEL_RESOLVE_MIN_GROUPS
                    && deduped.len() >= PARALLEL_RESOLVE_MIN_EDITS
            }
        };
        if parallel {
            // A shared borrow of the batch: the `move` closures would otherwise take `deduped` by
            // value on the first spawn (it is not `Copy`), stranding it for the serial path below.
            let edits: &[FixEdit<'src>] = &deduped;
            let per = ranges.len().div_ceil(parallelism.min(ranges.len()));
            let chunk_count = ranges.len().div_ceil(per);
            let mut slots: Vec<Option<Vec<FixEdit<'src>>>> =
                (0..chunk_count).map(|_| None).collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunk_count);
                for (slot, chunk) in slots.chunks_mut(1).zip(ranges.chunks(per)) {
                    handles.push(scope.spawn(move || {
                        let mut out: Vec<FixEdit<'src>> = Vec::new();
                        let mut scratch = ResolveScratch::default();
                        let mut group: Vec<FixEdit<'src>> = Vec::new();
                        for &(lo, hi) in chunk {
                            group.clear();
                            group.extend_from_slice(&edits[lo..hi]);
                            Self::resolve_group(&mut group, &mut out, &mut scratch);
                        }
                        slot[0] = Some(out);
                    }));
                }
                for handle in handles {
                    // `resolve_*` only reads and writes its own buffers, so a panic here is a real
                    // bug and is re-raised rather than becoming a silently missing chunk.
                    if let Err(payload) = handle.join() {
                        std::panic::resume_unwind(payload);
                    }
                }
            });
            let mut out: Vec<FixEdit<'src>> = Vec::with_capacity(deduped.len());
            for piece in slots.into_iter().flatten() {
                out.extend(piece);
            }
            return out;
        }

        let mut result: Vec<FixEdit<'src>> = Vec::with_capacity(deduped.len());
        let mut scratch = ResolveScratch::default();
        let mut group: Vec<FixEdit<'src>> = Vec::new();
        let mut last_file: Option<FileId> = None;
        for edit in deduped {
            if last_file == Some(edit.span.file) {
                group.push(edit);
                continue;
            }
            if !group.is_empty() {
                Self::resolve_group(&mut group, &mut result, &mut scratch);
            }
            last_file = Some(edit.span.file);
            group.push(edit);
        }
        if !group.is_empty() {
            // One buffer serves **every** file: `resolve_group` drains it, so its capacity survives
            // the whole batch.  (`mem::take` here left a capacity-0 shell behind and re-ran the
            // 4→8→16 growth chain once per file — the amortization the comments claimed and the code
            // did not do.)
            Self::resolve_group(&mut group, &mut result, &mut scratch);
        }
        result
    }

    /// Resolve one file's group, taking the disjoint shortcut when it applies.
    ///
    /// The whole-batch scan above only skips the DP when **no** file conflicts, so one overlapping
    /// file made every clean file in a mixed batch pay the grouping, the `resolve_file` setup and the
    /// greedy/DP pass.  The same consecutive-pair argument holds file-locally (the order is
    /// `(end, start)` within a file and all pairs here share the file), and a disjoint set is
    /// *exactly* what the DP returns — so `append` is not an approximation, it is the DP's answer
    /// without the search.
    fn resolve_group(
        group: &mut Vec<FixEdit<'src>>,
        result: &mut Vec<FixEdit<'src>>,
        scratch: &mut ResolveScratch,
    ) {
        let start = result.len();
        let disjoint = {
            let mut prev_end: Option<usize> = None;
            let mut ok = true;
            for e in group.iter() {
                if let Some(end) = prev_end
                    && end > e.span.start_as_usize()
                {
                    ok = false;
                    break;
                }
                prev_end = Some(e.span.end_as_usize());
            }
            ok
        };
        if disjoint {
            // `append` drains the source, so the allocation stays in `group` for the next file.
            result.append(group);
        } else {
            Self::resolve_file(group, result, scratch);
        }
        // Both branches must leave the shell reusable; a non-empty group would silently carry one
        // file's edit into the next file's resolution.
        debug_assert!(
            group.is_empty(),
            "the group buffer must be drained before the next file"
        );
        Self::debug_assert_disjoint(&result[start..]);
    }

    /// Pin the type's headline invariant — "non-overlapping edits for one source
    /// buffer" — rather than only the ordering.  `is_sorted_by_key` accepted a
    /// dropped dedup or a broken tie rule as long as the order still held, which
    /// is exactly what the `start >= last_end` machinery can regress into
    /// silently.
    ///
    /// **File-aware:** the batch-level fast path can hand the whole deduped vector here, where a
    /// consecutive pair may straddle a file boundary — such a pair is trivially disjoint (different
    /// buffers) and must not be compared as a same-buffer pair.
    /// The closed-point conflict relation — the **single home** for the rule.
    ///
    /// Intervals are half-open `[start, end)`; a zero-length edit is a closed point that
    /// conflicts with an interval strictly containing it (so a boundary insertion composes),
    /// and two zero-length edits at one offset conflict with each other (they would splice at
    /// the same cursor and the second would be dropped at apply time).  The point-vs-point arm
    /// is what the group path lost when the predicate was inlined: the batch dedup, both
    /// brute-force oracles and the DP all encode it, but `collect`'s group/target test did not,
    /// so two groups could each insert at one offset and the later group applied *partially* —
    /// the one outcome the atomic-group model exists to forbid.
    #[inline]
    fn spans_conflict(f1: FileId, s1: usize, e1: usize, f2: FileId, s2: usize, e2: usize) -> bool {
        if f1 != f2 {
            return false;
        }
        match (s1 == e1, s2 == e2) {
            (true, true) => s1 == s2,
            (true, false) => s2 < s1 && s1 < e2,
            (false, true) => s1 < s2 && s2 < e1,
            (false, false) => s1 < e2 && s2 < e1,
        }
    }

    fn debug_assert_disjoint(edits: &[FixEdit<'_>]) {
        for pair in edits.windows(2) {
            debug_assert!(
                pair[0].span.file != pair[1].span.file
                    || pair[0].span.end_as_usize() <= pair[1].span.start_as_usize(),
                "the resolver must emit pairwise-disjoint edits in source order, got {:?} then {:?}",
                pair[0].span,
                pair[1].span
            );
        }
    }

    /// Resolve one file's candidate group into `out`, **draining `group` in place**.
    ///
    /// `&mut Vec` rather than by value: the caller owns one buffer for the whole batch, and
    /// `drain(..)` leaves its allocation intact for the next file — the amortization
    /// [`ResolveScratch`] already provides for the DP arrays.  (By value the buffer was moved in and
    /// returned, and the fill loop's `swallow!` hop dropped the returned value, so the "reuse" never
    /// happened.)
    fn resolve_file(
        group: &mut Vec<FixEdit<'src>>,
        out: &mut Vec<FixEdit<'src>>,
        scratch: &mut ResolveScratch,
    ) {
        // No sort here: `collect` already sorted by `(file, end, start)`, which
        // within one file group is exactly the `(end, start)` order the DP needs.
        let n = group.len();
        if n == 0 {
            return;
        }
        // Same reuse discipline as `p`/`w`: grow+fill when short, otherwise truncate and overwrite.
        if scratch.weights.len() < n {
            scratch.weights.resize(n, 0);
        } else {
            scratch.weights.truncate(n);
        }
        for (slot, edit) in scratch.weights.iter_mut().zip(group.iter()) {
            *slot = applicability_weight(edit.applicability) as u8;
        }
        let weights = &scratch.weights;
        // Equal weights make weighted interval scheduling collapse to the
        // classic end-ordered greedy: the strict `include > exclude` tie rule
        // keeps the end-earliest edit at each step.  Zero-length edits still
        // compose at boundaries because `start >= last_end` is inclusive.
        let first_weight = weights[0];
        if weights.iter().all(|&w| w == first_weight) {
            let mut last_end = 0usize;
            for edit in group.drain(..) {
                if edit.span.start_as_usize() >= last_end {
                    last_end = edit.span.end_as_usize();
                    out.push(edit);
                }
            }
            return;
        }
        // `p[i]`/`w[i]` are `u32`/`u32` (and `scratch.idx` carries the backtrack in `u32`); the
        // bound is structural (`n` is a diagnostic batch size), and those arrays are the DP's
        // dominant working set, so the narrower width is a cache win.  (`take[i]` was deleted when
        // the decision started being re-derived from the same expression the DP used.)
        // `w[i] <= 4i` (a weight is <= 4), so the totals that reach `u32` are
        // bounded by `4n` — `n < u32::MAX` claimed four times the headroom the
        // arithmetic has, and past `u32::MAX / 4` release builds would silently
        // wrap to a wrong optimum.
        debug_assert!(
            n <= u32::MAX as usize / 4,
            "fix batch too large for the 4n weight bound"
        );
        // Release builds do not test this and do not need to: `n` is one conflict group for **one
        // file**, i.e. a single file's fix batch, so `n > u32::MAX / 4` is unreachable by
        // construction, not merely unlikely.  Said here (not only in the `debug_assert!` above, which
        // is compiled out) because the `w[i] = weight + w[p[i-1]]` adds below would otherwise wrap
        // silently to a wrong optimum.
        // p[i] = number of earlier edits compatible with i.
        //
        // The backtrack collects *indices* rather than moving edits out of an
        // `Option` shadow: the shadow was a second full-size vector (roughly
        // doubling the DP's per-element footprint) plus a per-element
        // `take().expect()`, which is exactly the shape the dedup pass above
        // brags about avoiding.
        // `p` is fully overwritten below before anything reads it, so reusing the
        // allocation needs no zero-fill: grow+fill only when short, otherwise
        // truncate and let the loop overwrite the stale values.
        if scratch.p.len() < n {
            scratch.p.resize(n, 0);
        } else {
            scratch.p.truncate(n);
        }
        let p = &mut scratch.p;
        for (i, edit) in group.iter().enumerate() {
            p[i] = group[..i].partition_point(|earlier| {
                earlier.span.end_as_usize() <= edit.span.start_as_usize()
            }) as u32;
        }
        // Do **not** "optimize" this into a single two-pointer sweep.  That would need `p` to be
        // monotone along the `(end, start)` order, and it is not: ends are non-decreasing but starts
        // are not (a later edit can start earlier), so the count of compatible predecessors can go
        // down again.  `partition_point` per element — `O(n log n)` total — is the correct tool.
        // W[i] = best weight over the first i edits.  On equal weight we
        // exclude the current edit; because `group` is end-sorted, this
        // retains the edit that ends first, then starts first.
        // Same for `w`: every cell in `1..=n` is written, and `w[0]` is the only
        // read-before-write cell (reset explicitly).  `take` is gone — the
        // backtrack re-derives each decision from `w`/`p` below.
        if scratch.w.len() < n + 1 {
            scratch.w.resize(n + 1, 0);
        } else {
            scratch.w.truncate(n + 1);
        }
        scratch.w[0] = 0;
        let w = &mut scratch.w;
        for i in 1..=n {
            // The DP arrays are `u32` (see `ResolveScratch`); a weight is ≤ 4 by
            // construction, so narrowing here is exact.
            let weight = u32::from(weights[i - 1]);
            let include = weight + w[p[i - 1] as usize];
            let exclude = w[i - 1];
            w[i] = if include > exclude { include } else { exclude };
        }
        // Backtrack to indices (ascending), then merge once over the owned group.
        // The earlier shape built a `Vec<Option<..>>` shadow, collected a second
        // `Vec` of chosen edits and reversed it — two allocations and a doubled
        // element footprint for the same answer.
        //
        // `idx` is reused across file groups (this function is called once per
        // file), so it MUST be cleared here: without this, group *k*−1's leftover
        // indices sit behind the `reverse()`ed new ones, and the merge loop below
        // compares every enumeration index against them.  A stale index that
        // happens to match pushes an edit the DP *rejected*, so the file's
        // `FixSet` holds an overlapping, non-independent set — the type's headline
        // invariant — and the `next == len` canary below still passes.  In debug
        // it usually trips `debug_assert_eq!(next, ...)` instead, i.e. a panic on
        // legitimate multi-file input.  `p`/`w`/`take` were cleared; this one was
        // not.
        scratch.idx.clear();
        debug_assert!(scratch.idx.is_empty(), "stale backtrack indices");
        // The decision is re-derived from the identical expression the DP used,
        // so it cannot diverge — and it removes an `n+1`-element `bool` vector plus
        // its writes (and the "the else branch never stores, so the clear is
        // load-bearing" hazard that came with it).
        let mut i = n;
        while i > 0 {
            let include = u32::from(weights[i - 1]) + w[p[i - 1] as usize];
            if include > w[i - 1] {
                scratch.idx.push((i - 1) as u32);
                i = p[i - 1] as usize;
            } else {
                i -= 1;
            }
        }
        scratch.idx.reverse();
        let start = out.len();
        let mut next = 0usize;
        for (idx, edit) in group.drain(..).enumerate() {
            if next < scratch.idx.len() && scratch.idx[next] as usize == idx {
                out.push(edit);
                next += 1;
            }
        }
        debug_assert_eq!(next, scratch.idx.len(), "backtrack index not consumed");
        // Free internal oracle: the DP already knows the optimum in `w[n]`, so the
        // emitted set's weight is an O(1) check per invocation.  The brute-force
        // test only reaches n ≤ 6; a backtrack regression would silently lose
        // weight on the large inputs it cannot reach.
        #[cfg(debug_assertions)]
        {
            let selected_weight: u32 = out[start..]
                .iter()
                .map(|e| applicability_weight(e.applicability))
                .sum();
            debug_assert_eq!(
                selected_weight, w[n],
                "backtrack dropped weight: w[n]={} but the selected set sums to {}",
                w[n], selected_weight
            );
        }
    }

    /// Whether there is nothing to apply.
    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    /// Number of edits in the set.
    pub fn len(&self) -> usize {
        self.edits.len()
    }

    /// Iterate over the retained edits in source order.
    ///
    /// The concrete `slice::Iter`, not `impl Iterator`: an RPIT would expose only the bounded traits,
    /// so callers could not use `.len()` or `.rev()` — the exact inconvenience
    /// [`Self::as_slice`] exists to remove.  Zero cost, nameable bounds.
    pub fn iter(&self) -> std::slice::Iter<'_, FixEdit<'src>> {
        self.edits.iter()
    }

    /// The edits as a slice, in documented `(file, start, end)` order.
    ///
    /// `iter()` is already `ExactSize + DoubleEnded`, but a caller that needs to
    /// index, binary-search or hand the slice to another API had to collect it.
    #[must_use]
    pub fn as_slice(&self) -> &[FixEdit<'src>] {
        &self.edits
    }

    /// How many candidates the resolver discarded (duplicate insertions at one point, plus the edits
    /// a heavier overlapping set displaced).
    ///
    /// A `--fix` run that applied fewer edits than the batch suggested used to look identical to a
    /// batch with no conflicts at all.  With this count and [`Self::edits_for_file`] a driver can say
    /// *which* file lost fixes and how many, instead of rustc's undifferentiated "fix conflicts".
    #[must_use]
    pub fn dropped(&self) -> usize {
        self.dropped as usize
    }

    /// The retained edits targeting `file`, in source order.
    ///
    /// The inspection half of [`Self::apply_for_file_counted`]: a `--fix --dry-run` or a
    /// machine-readable report needs `(span, replacement, applicability)` per file without splicing
    /// anything.  File groups are contiguous (see the type's ordering note), so this is two
    /// `partition_point`s and a slice — no allocation, no clone of any `Cow::Owned` replacement.
    #[must_use]
    pub fn edits_for_file(&self, file: FileId) -> &[FixEdit<'src>] {
        let (lo, hi) = self.file_range(file);
        &self.edits[lo..hi]
    }

    /// Apply the edits to `source`, returning the rewritten text.
    ///
    /// The source must be the one the spans reference (the emitter contract:
    /// every diagnostic for one file shares that file's source buffer).
    /// Edits are applied in ascending order into a fresh buffer, so every
    /// edit's offsets refer to the original source.  Edits whose span is
    /// malformed (reversed,
    /// past the end, or not on a char boundary) are skipped rather than
    /// panicking — the diagnostic core guarantees well-formed spans, but a
    /// `--fix` run must never crash on a producer bug.
    ///
    /// An empty set borrows `source` unchanged, so a file with no applicable
    /// edits pays no copy to discover there is nothing to do.
    ///
    /// **Multi-file sets.** A batch can carry edits for several files.  `apply` **panics** on such a
    /// set — in every profile, not only debug (`apply_rejects_multi_file_set` covers the panic, and
    /// the assert inside [`Self::apply_single_file`] is a plain `assert!` for exactly this reason).
    ///
    /// This paragraph used to promise that release builds route through `apply_single_file` and keep
    /// only the first edit's file.  That was the lenient behaviour which a per-file loop over a
    /// multi-file set turned into *silent cross-file corruption* — raw byte offsets of one file
    /// spliced into another — and it was deliberately removed.  Do not restore it: the failure mode
    /// is invisible in the output.
    ///
    /// Prefer [`Self::apply_for_file_counted`] / [`Self::apply_for_file`] when the
    /// batch may span files: they make the file choice explicit instead of
    /// leaving it to the sorted order.  The `start < last` guard inside
    /// `apply_slice_count` remains a genuine *same-file* overlap backstop for a
    /// corrupted set; the cross-file defence is the anchor filter above it.
    #[must_use = "apply returns the rewritten source; write it out or the fix is lost"]
    pub fn apply<'s>(&self, source: &'s str) -> Cow<'s, str> {
        self.apply_single_file(source).0
    }

    /// Apply `file`'s edits only if `source` still hashes to `expected_hash`.
    ///
    /// **`source` must be a fresh read of the file taken after collection** — not the buffer the spans
    /// were collected from.  This is a byte-level primitive: it can only compare the text it is
    /// handed with the hash the caller captured, so passing the collection buffer makes the check a
    /// tautology (pinned by `reusing_the_collection_buffer_makes_the_guard_a_no_op`).  The intended
    /// driver sequence is: read → hash → diagnose/collect → **re-read** → call this → write back only
    /// on `Some`.
    ///
    /// Returns `None` when the text changed (a second writer, a formatter, a running editor).  Splicing
    /// byte offsets into *different* text is the one silent-corruption shape a `--fix` write-back can
    /// produce — the spans still parse, the output still looks plausible, and only the content is
    /// wrong.  `content_hash_of` is the 64-bit non-cryptographic cache hash, so this is a consistency
    /// check between two reads, not a defence against a deliberate hash collision.
    ///
    /// `None` means "re-read, re-diagnose, retry", which is what rustc's `--fix` does implicitly by
    /// re-parsing.
    #[must_use = "apply_for_file_if_unchanged returns the rewritten source; write it out or the fix is lost"]
    pub fn apply_for_file_if_unchanged<'s>(
        &self,
        source: &'s str,
        file: FileId,
        expected_hash: u64,
    ) -> Option<(Cow<'s, str>, usize)> {
        if crate::diagnostics::content_hash_of(source.as_bytes()) != expected_hash {
            return None;
        }
        Some(self.apply_for_file_counted(source, file))
    }
}

/// One **atomic unit** of a fix set: a grouped suggestion's parts, or a single standalone edit.
///
/// The unit is the granularity at which a fix can be accepted or rolled back: applying half a group
/// would be the partial application the model forbids.
#[derive(Debug, Clone)]
pub struct FixUnit<'src> {
    pub edits: Vec<FixEdit<'src>>,
}

impl<'src> FixUnit<'src> {
    /// The unit's byte envelope in its file: from the first edit's start to the last edit's end.
    #[must_use]
    pub fn envelope(&self) -> Span {
        let first = self.edits.first().expect("a unit has at least one edit");
        let last = self.edits.last().expect("a unit has at least one edit");
        Span::new(first.span.file, first.span.start, last.span.end)
    }
}

/// A fix that was applied and then **rolled back** because verification rejected the result.
#[derive(Debug, Clone)]
pub struct FixRejection<'src> {
    pub file: FileId,
    /// Envelope of the reverted unit (or the whole file when the culprit could not be isolated).
    pub span: Span,
    /// How many edits the reverted unit carried.
    pub edits: usize,
    /// The verifier's own words ("expected `;`, found `}`"), or the combination note.
    pub evidence: String,
    /// `None` when the original file itself failed verification, so no fix could be blamed.
    pub unattributable: bool,
    _src: std::marker::PhantomData<&'src ()>,
}

impl std::fmt::Display for FixRejection<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "fix reverted ({} edit{} at bytes {}..{}): {}",
            self.edits,
            if self.edits == 1 { "" } else { "s" },
            self.span.start,
            self.span.end,
            self.evidence
        )?;
        write!(f, "\n  likely cause: {}", self.likely_cause())?;
        write!(f, "\n  what to do: {}", self.advice())
    }
}

impl FixRejection<'_> {
    /// The most probable reason, derived from the verifier's message.
    ///
    /// **A heuristic, labelled as one:** the verifier is a black box that returns a message, and this
    /// only maps the message's vocabulary onto the failure classes that actually differ in what the
    /// user should do.  It never claims more than the evidence it was given.
    #[must_use]
    pub fn likely_cause(&self) -> &'static str {
        let e = self.evidence.to_ascii_lowercase();
        if self.unattributable {
            "the file did not verify even before the fix, so this rejection says nothing about the fix itself"
        } else if e.contains("unexpected token")
            || e.contains("expected")
            || e.contains("unclosed")
            || e.contains("parse")
        {
            "the replacement text does not parse where it was spliced: the suggestion was probably \
                 authored for a different construct (or its span drifted from the text it was built for)"
        } else if e.contains("unresolved")
            || e.contains("unknown")
            || e.contains("not found")
            || e.contains("undefined")
        {
            "the fix removed or renamed something that is still referenced elsewhere, so the edit is \
                 incomplete relative to the rest of the file"
        } else if e.contains("mismatch")
            || e.contains("expected type")
            || e.contains("cannot infer")
        {
            "the replacement does not type-check in this position: the suggestion's applicability is \
                 stronger than its correctness (a `MaybeIncorrect` fix applied as if machine-applicable)"
        } else if e.contains("conflict") || e.contains("overlap") {
            "the fix conflicts with another applied fix; the resolver's priority order put them in an \
                 order this file cannot satisfy"
        } else {
            "the fix changed the program's meaning in a way the verifier rejects; the suggestion's \
                 context assumptions did not hold for this file"
        }
    }

    /// What the user should do next, given the cause.
    #[must_use]
    pub fn advice(&self) -> &'static str {
        if self.unattributable {
            "fix the pre-existing error first (or run with verification disabled) — no auto-fix can be \
                 validated against a file that does not verify"
        } else {
            "inspect this edit by hand (`--fix-hints=review` also collects review-needed suggestions); \
                 if the diagnostic itself is wrong, that is a compiler bug worth reporting with the file and \
                 the diagnostic's code"
        }
    }
}

/// Result of [`FixSet::apply_verified_with`]: the accepted text plus every rolled-back unit.
#[derive(Debug)]
pub struct VerifiedFix<'s, 'src> {
    /// The rewritten text — the original source (borrowed) when nothing survived verification.
    pub text: Cow<'s, str>,
    /// Edits that actually spliced.
    pub applied: usize,
    /// Units applied and then reverted, each carrying why.
    pub rejected: Vec<FixRejection<'src>>,
}

impl VerifiedFix<'_, '_> {
    /// Whether every candidate fix survived verification.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.rejected.is_empty()
    }
}

/// Apply the edits of `file` to `source`, **verifying the result and rolling back what fails**.
///
/// `verify` is the driver's checker (re-parse the text, re-diagnose it, compare against the baseline):
/// `Ok(())` means "this text is at least as good as the original".  The compiler cannot ship a
/// trusted-by-construction fixer — a suggestion is a *claim* about text the caller may have edited
/// since — so this is the difference between "we applied 12 fixes" and "we applied 12 fixes and proved
/// each one did not make the file worse".  rustc's `--fix` trusts the suggestion and lets the next
/// compile discover the damage; this returns the damage to the fixer, with the culprit named.
///
/// Algorithm (all passes are whole-file, because validity is a property of the text, not of an edit):
/// 1. the untouched source must verify — otherwise nothing is attributable and everything is reported
///    as unattributable;
/// 2. apply **all** units and verify once (the common, one-pass case);
/// 3. on failure, remove units one at a time: a unit whose individual removal makes the file valid is
///    rolled back and reported; a unit whose removal does not help is kept (it is not the culprit);
/// 4. if the file still fails, revert everything and report the combination as unattributable.
///
/// Step 3 yields a **1-minimal** accepted set (removing any single survivor breaks validity) but not
/// necessarily the largest one: validity is not monotone in the edit set (one fix can repair an error
/// another introduces), so no algorithm can promise a maximum.  The fallback in step 4 is what keeps
/// the promise that matters — a fix that cannot be validated is never written back.
#[must_use = "apply_verified_with returns the rewritten source; write it out or the fix is lost"]
pub fn apply_verified_with<'s, 'src>(
    set: &FixSet<'src>,
    source: &'s str,
    file: FileId,
    mut verify: impl FnMut(&str) -> Result<(), String>,
) -> VerifiedFix<'s, 'src> {
    let units = set.units_for(file);
    let revert_all = |set: &FixSet<'src>, evidence: String| VerifiedFix {
        text: Cow::Borrowed(source),
        applied: 0,
        rejected: vec![FixRejection {
            file,
            span: Span::new(file, 0, source.len() as u32),
            edits: set.len(),
            evidence,
            unattributable: true,
            _src: std::marker::PhantomData,
        }],
    };
    if units.is_empty() {
        return VerifiedFix {
            text: Cow::Borrowed(source),
            applied: 0,
            rejected: Vec::new(),
        };
    }
    // Step 1: the baseline must verify.  A file with pre-existing errors would blame the first fix for
    // damage that was already there.
    let baseline_evidence = match verify(source) {
        Ok(()) => None,
        Err(e) => Some(e),
    };
    if let Some(e) = baseline_evidence {
        return revert_all(set, e);
    }
    // A whole-file splice of the selected units.
    let build = |keep: &[bool], out: &mut String| -> usize {
        let mut edits: Vec<FixEdit<'src>> = Vec::with_capacity(set.len());
        for (unit, &k) in units.iter().zip(keep) {
            if k {
                edits.extend(unit.edits.iter().cloned());
            }
        }
        edits.sort_by_key(|e| (e.span.start_as_usize(), e.span.end_as_usize()));
        let (spliced, applied) = set.apply_slice_count_into(source, &edits, out);
        // `apply_slice_count_into` leaves `out` **empty** when nothing spliced (its
        // borrow-when-clean contract).  Verifying that empty buffer verified the wrong text:
        // with every unit rejected, or every edit filtered at apply time (mid-character span,
        // past-end), the candidate file is the source itself.  A real verifier rejects `""`,
        // which turned the common single-culprit case into an unattributable revert-all and
        // overwrote `last_err` with the empty-file error.
        if !spliced {
            out.clear();
            out.push_str(source);
        }
        applied
    };
    let mut keep = vec![true; units.len()];
    let mut buf = String::new();
    // Step 2: the common case — everything applies and verifies.
    let applied = build(&keep, &mut buf);
    let mut last_err = match verify(&buf) {
        Ok(()) => {
            return VerifiedFix {
                text: Cow::Owned(buf),
                applied,
                rejected: Vec::new(),
            };
        }
        Err(e) => e,
    };
    // Step 3: 1-minimal rollback.  `last_err` holds the verifier's own words for the current
    // failure, so a rejection reports the *actual* symptom (which is what `likely_cause` classifies)
    // instead of a generic sentence that says nothing the user can act on.
    let mut rejected: Vec<FixRejection<'src>> = Vec::new();
    for i in 0..units.len() {
        keep[i] = false;
        let _ = build(&keep, &mut buf);
        match verify(&buf) {
            Ok(()) => {
                rejected.push(FixRejection {
                    file,
                    span: units[i].envelope(),
                    edits: units[i].edits.len(),
                    evidence: last_err.clone(),
                    unattributable: false,
                    _src: std::marker::PhantomData,
                });
                // The set with `i` removed *is* the text just verified, so every remaining unit
                // ships inside a verified file — the promise that matters.  Continuing tested
                // removals from a known-valid set and cascaded: each innocuous unit whose
                // removal also verified was rejected too, so a culprit-first batch lost its
                // good fixes and reported them as culprits.  1-minimality holds up to this
                // point; units after it are part of the first verified set.
                break;
            }
            Err(e) => {
                // Removing this unit alone does not help: it is not the culprit.
                keep[i] = true;
                last_err = e;
            }
        }
    }
    let applied = build(&keep, &mut buf);
    // Step 4: still failing ⇒ a combination we cannot attribute; write nothing.
    if let Err(e) = verify(&buf) {
        return revert_all(set, e);
    }
    if applied == 0 {
        // Nothing survived: hand the source back **borrowed**, exactly like `apply_for_file` does
        // for a file whose edits all filtered out, so a driver can distinguish "wrote nothing" by
        // pattern rather than by comparing lengths.
        return VerifiedFix {
            text: Cow::Borrowed(source),
            applied: 0,
            rejected,
        };
    }
    VerifiedFix {
        text: Cow::Owned(buf),
        applied,
        rejected,
    }
}

impl<'src> FixSet<'src> {
    /// The atomic units of `file`'s edits, in source order.
    ///
    /// A unit is one grouped suggestion's parts (they share `group`) or a standalone edit.  The
    /// verifier accepts or reverts whole units — never individual parts, since half a group is exactly
    /// the partial application the model forbids.
    ///
    /// Group parts are bucketed by id rather than assumed adjacent: after the position sort, a
    /// disjoint standalone edit can sit *between* two parts of the same group, so adjacency would
    /// silently split the group. One hash-indexed pass groups them in O(edits) instead of the
    /// earlier O(edits × groups) linear bucket search.
    #[must_use]
    pub fn units_for(&self, file: FileId) -> Vec<FixUnit<'src>> {
        let (lo, hi) = self.file_range(file);
        let mut units: Vec<FixUnit<'src>> = Vec::new();
        let mut buckets: Vec<FixUnit<'src>> = Vec::new();
        let mut bucket_of: rustc_hash::FxHashMap<u32, usize> =
            rustc_hash::FxHashMap::default();
        for edit in &self.edits[lo..hi] {
            if edit.group == UNGROUPED {
                units.push(FixUnit {
                    edits: vec![edit.clone()],
                });
            } else if let Some(&bucket) = bucket_of.get(&edit.group) {
                buckets[bucket].edits.push(edit.clone());
            } else {
                let bucket = buckets.len();
                bucket_of.insert(edit.group, bucket);
                buckets.push(FixUnit {
                    edits: vec![edit.clone()],
                });
            }
        }
        units.extend(buckets);
        units.sort_by_key(|u| {
            let env = u.envelope();
            (env.start_as_usize(), env.end_as_usize())
        });
        units
    }

    /// Apply only the edits that target `file` to `source`, returning the
    /// rewritten text.
    ///
    /// [`Self::collect`] gathers suggestions from a whole batch, and a batch
    /// can carry diagnostics from several files; applying such a set to one
    /// file's buffer with [`Self::apply`] would splice another file's edits
    /// into it by raw byte offset.  This entry point filters by
    /// `FileId` first, so `--fix` write-back per file is correct by
    /// construction.
    ///
    /// A file with no matching edits borrows `source` unchanged — the
    /// filter runs in one pass and no per-file `FixSet` (nor a clone of its
    /// edits) is materialized.
    #[must_use = "apply_for_file returns the rewritten source; write it out or the fix is lost"]
    pub fn apply_for_file<'s>(&self, source: &'s str, file: FileId) -> Cow<'s, str> {
        self.apply_for_file_counted(source, file).0
    }

    /// [`Self::apply`] plus the number of edits that actually spliced.
    ///
    /// The name carries the precondition: this applies the edits of **one**
    /// file to **one** buffer.  `apply_counted` read as a drop-in variant of
    /// [`Self::apply`], so a multi-file caller silently got the first file's
    /// edits spliced into an unrelated buffer in release builds (the guard below
    /// is a `debug_assert!`).  Callers holding a batch must use
    /// [`Self::apply_for_file_counted`].
    #[must_use = "apply_single_file returns the rewritten source and count"]
    pub fn apply_single_file<'s>(&self, source: &'s str) -> (Cow<'s, str>, usize) {
        let anchor = self.edits.first().map(|e| e.span.file);
        // A hard assert, not `debug_assert!`.  In release the check was compiled out and
        // `apply` routed to `apply_for_file_counted(source, first_file)`, so a per-file
        // loop over a multi-file set spliced the *first* file's edits into every other
        // file by raw byte offset — silent cross-file corruption.  The foreign-offset
        // filter inside the pass only prevents the opposite mistake (another file's edits
        // leaking in), so nothing else catches this.  Cost is one linear scan over an
        // already-sorted, already-disjoint set, once per `apply`.
        assert!(
            anchor.is_none_or(|f| self.edits.iter().all(|e| e.span.file == f)),
            "FixSet::apply called on a multi-file set; use apply_for_file/apply_for_file_counted",
        );
        match anchor {
            Some(file) => self.apply_for_file_counted(source, file),
            None => (Cow::Borrowed(source), 0),
        }
    }

    /// [`Self::apply_for_file`] plus the number of edits that actually spliced.
    #[must_use = "apply_for_file_counted returns the rewritten source and count"]
    /// Contiguous `[lo, hi)` range of `edits` for `file`.
    ///
    /// File groups are contiguous by construction (see the type's ordering note), so the upper
    /// search is bounded by `lo`; one home for the invariant both `apply_for_file*` entries rely
    /// on — the duplicated pair had already drifted in comment only.
    fn file_range(&self, file: FileId) -> (usize, usize) {
        let lo = self.edits.partition_point(|e| e.span.file < file);
        let hi = lo + self.edits[lo..].partition_point(|e| e.span.file <= file);
        (lo, hi)
    }

    pub fn apply_for_file_counted<'s>(
        &self,
        source: &'s str,
        file: FileId,
    ) -> (Cow<'s, str>, usize) {
        let (lo, hi) = self.file_range(file);
        self.apply_slice_count(source, &self.edits[lo..hi])
    }

    /// [`Self::apply_for_file_counted`] writing into a caller-owned buffer.
    ///
    /// The documented driver — collect once, apply per file — paid one fresh `String` allocation plus
    /// a full copy **per fixed file**, and the buffer is write-only (it goes straight to the
    /// write-back).  With this entry point one buffer serves the whole batch: `out` is cleared on
    /// entry, holds the rewritten text only when this file actually spliced, and keeps its capacity
    /// across files.
    ///
    /// Returns the number of edits that **changed** the file: an edit whose replacement is
    /// byte-identical to the text it replaces is not counted, and `out` is left empty when the count
    /// is 0.
    pub fn apply_for_file_counted_into(
        &self,
        source: &str,
        file: FileId,
        out: &mut String,
    ) -> usize {
        let (lo, hi) = self.file_range(file);
        self.apply_slice_count_into(source, &self.edits[lo..hi], out)
            .1
    }

    /// The single-file forward pass over an already-selected contiguous range.
    /// No allocation happens unless at least one edit actually applies.
    fn apply_slice_count<'s>(
        &self,
        source: &'s str,
        edits: &[FixEdit<'src>],
    ) -> (Cow<'s, str>, usize) {
        let mut buf = String::new();
        let (spliced, applied) = self.apply_slice_count_into(source, edits, &mut buf);
        if spliced {
            (Cow::Owned(buf), applied)
        } else {
            (Cow::Borrowed(source), applied)
        }
    }

    /// The forward pass, writing into a caller-owned buffer.
    ///
    /// `out` is cleared on entry and left empty when nothing spliced, so the caller keeps the
    /// borrow-when-clean contract without having to inspect the count.  Returns
    /// `(spliced, applied)`.
    fn apply_slice_count_into(
        &self,
        source: &str,
        edits: &[FixEdit<'src>],
        out: &mut String,
    ) -> (bool, usize) {
        out.clear();
        let mut applied = 0usize;
        // `apply_for_file_counted` calls this with an empty slice for every file that has
        // no fixes, and the prepass below used to run an O(source) `is_ascii` scan for
        // zero edits — the documented "collect once, apply per file" driver paid that for
        // most files.
        if edits.is_empty() {
            return (false, 0);
        }
        // **EOL preservation.** Compiler-authored replacements are written with `\n`; splicing them
        // verbatim into a CRLF file produces a mixed-ending file, which `git diff` shows as every
        // line changed and which a line-based style gate may reject.  The rule is conservative and
        // only consulted when a replacement actually contains a newline: treat the source as CRLF
        // **only if every `\n` in it is the second half of a `\r\n`**.  Equal `\r`/`\n` counts are
        // *not* sufficient — a stray `\r` elsewhere cancels a lone `\n` — and the false positive is
        // the dangerous direction: it would rewrite the replacement's newlines inside an LF file.
        // (`memmem::find_iter` counts non-overlapping pairs, which is the semantics needed here.)
        fn eol_len(s: &str, crlf_file: bool, prev_cr: bool) -> usize {
            if !crlf_file {
                return s.len();
            }
            let mut extra = 0usize;
            let mut prev = if prev_cr { b'\r' } else { 0u8 };
            for &b in s.as_bytes() {
                if b == b'\n' && prev != b'\r' {
                    extra += 1;
                }
                prev = b;
            }
            s.len() + extra
        }
        /// Write `s` with bare `\n` converted to the file's CRLF, from the next byte after `start`.
        ///
        /// `prev_cr` is the source byte immediately before the edit: a replacement starting with
        /// `\n` right after a `\r` already has its CR, and adding a second one would shear the pair
        /// into `\r\r\n`.  A replacement that *ends* with a lone `\r` is written as authored — it is
        /// the replacement's own content, not a line ending this pass invented.
        fn push_eol(out: &mut String, s: &str, crlf_file: bool, prev_cr: bool) {
            if !crlf_file || !s.contains('\n') {
                out.push_str(s);
                return;
            }
            let mut last = 0usize;
            for (i, c) in s.char_indices() {
                if c != '\n' {
                    continue;
                }
                let preceded = if i == 0 {
                    prev_cr
                } else {
                    s.as_bytes()[i - 1] == b'\r'
                };
                if !preceded {
                    out.push_str(&s[last..i]);
                    out.push_str("\r\n");
                    last = i + 1;
                }
            }
            out.push_str(&s[last..]);
        }
        let crlf_file = edits.iter().any(|e| e.replacement.contains('\n')) && {
            let bytes = source.as_bytes();
            let lf = memchr::memchr_iter(b'\n', bytes).count();
            lf > 0 && lf == memchr::memmem::find_iter(bytes, b"\r\n").count()
        };
        /// Whether the source byte immediately before `start` is a CR.
        ///
        /// Used only by the reservation pre-pass: the write pass reads the **output**
        /// predecessor (see the `prev_cr` binding there), because an adjacent replacement's
        /// tail, not the source, decides it.
        let prev_is_cr =
            |start: usize| start > 0 && source.as_bytes().get(start - 1) == Some(&b'\r');
        // Two passes: an O(n) excess pre-pass sizes the single allocation, and
        // the write pass is the authoritative "did anything apply" test (so the
        // borrowed source is returned when nothing applies).  The old shape
        // walked `edits` three times (any-check, size sum, write).
        // Pre-sum how much the replacements outgrow the text they replace, so the
        // single allocation is the right size: `source.len()` alone is
        // undersized for rewrite-heavy batches and reallocs mid-pass.
        // Signed per-edit delta, not `saturating_sub` per edit: a batch that both
        // shrinks and grows (`"abc" -> ""` plus `"x" -> "long replacement"`) had
        // every shrink counted as zero, so the reservation over-estimated and the
        // shrink savings were lost.  Only the *sum* can be negative, and that just
        // means "no growth beyond `source.len()`".
        // Density-gated ASCII probe.  The scan buys the per-edit `is_char_boundary` checks, which
        // are a bounds check plus a sign test each; for the common "a handful of fixes in a 1 MB
        // file" a full SIMD scan was ~1000x the cost of the handful it replaces, and in a per-file
        // loop it fired for every file.  32 is roughly two SIMD widths of checks per scanned byte,
        // so the gate admits exactly the dense case the optimization was written for.  Hoisted
        // **above** the pre-pass so the reservation can apply the same boundary filter the write
        // pass does.
        let ascii_source = edits.len().saturating_mul(32) >= source.len() && source.is_ascii();
        // Mirror every *predictable* skip the write pass below performs, so the reservation stays
        // exact on well-formed-but-degenerate input.  The shipped repro: on `"xéy"`, edit A
        // `[2,3) -> ""` (start inside `é`, skipped at apply) plus edit B `[3,4) -> "LONG"` (applied)
        // summed to +2 and reserved 6 bytes for a 7-byte result — one whole-buffer realloc plus copy
        // on a degraded batch, while the comment below sells signed-delta exactness.
        //
        // The write pass's `start < last` test is deliberately **not** mirrored: it is a
        // corrupted-set backstop (no public path can put overlapping same-file edits in a set), so a
        // set that trips it has already broken an invariant, and its edits are unpredictable by
        // construction.
        let mut delta: i64 = 0;
        let mut prepass_last = 0usize;
        for e in edits.iter().filter(|e| {
            let (start, end) = (e.span.start_as_usize(), e.span.end_as_usize());
            start <= end
                && end <= source.len()
                && (ascii_source
                    || (source.is_char_boundary(start) && source.is_char_boundary(end)))
        }) {
            let (start, end) = (e.span.start_as_usize(), e.span.end_as_usize());
            // The predecessor byte is *output* state.  When the previous accepted edit ends
            // exactly here, the previous replacement's tail governs it — which this pre-pass
            // cannot see, so assume no CR there: `eol_len` then counts the extra byte, an
            // over-reserve of ≤1 (the safe direction).  Otherwise the emitted text between the
            // edits is `source[prepass_last..start]`, so `source[start-1]` *is* the predecessor.
            let prev_cr =
                start > prepass_last && start > 0 && source.as_bytes()[start - 1] == b'\r';
            delta += eol_len(&e.replacement, crlf_file, prev_cr) as i64
                - end.saturating_sub(start) as i64;
            prepass_last = end;
        }
        let excess: usize = delta.max(0) as usize;
        let mut spliced = false;
        let mut last = 0usize;
        for edit in edits {
            // `collect` sorts edits by `(file, start, end)` and drops
            // overlapping candidates within a file, so a single forward pass
            // builds the result in O(n + Σ|replacement|).
            //
            // Malformed spans (reversed, past the end, or not on a char
            // boundary) are skipped rather than panicking — the diagnostic
            // core guarantees well-formed spans, but a `--fix` run must never
            // crash on a producer bug.  For non-overlapping same-file edits
            // the checks against `source` are equivalent to checks against the
            // mutated buffer: higher-offset edits only ever modified the
            // region above a lower edit's end.
            let start = edit.span.start_as_usize();
            let end = edit.span.end_as_usize();
            if start > end || end > source.len() {
                continue;
            }
            // ASCII sources have a boundary at every offset, so the two checks
            // are provably no-ops there — and `is_ascii()` is a SIMD-fast scan,
            // while `is_char_boundary` is two loads and a shift each, per edit.
            if !ascii_source && (!source.is_char_boundary(start) || !source.is_char_boundary(end)) {
                continue;
            }
            // `collect` already guarantees non-overlapping, in-order spans within
            // a file, so `start >= last` holds there.  This guard is therefore a
            // **corrupted-set backstop**, not a conflict-resolution policy: no
            // public path can mix files into one buffer (`edits` is private and
            // `apply_for_file*` filters by `FileId`), so a trigger here means the
            // set invariant was broken upstream.
            if start < last {
                continue;
            }
            // An identity rewrite ("abc" -> "abc") would splice identical bytes and still increment
            // `applied`, which is the driver's "N fixes applied" — a no-op is not an applied fix.
            // One memcmp per candidate edit, and the region is about to be copied anyway.
            if &source[start..end] == edit.replacement.as_ref() {
                continue;
            }
            if !spliced {
                // Reserved on the **first** splice only, so a file whose edits all filter out never
                // touches the buffer at all — and the caller can therefore treat "empty" as "borrow
                // the source".  The buffer holds `source.len() - Σ|replaced| + Σ|replacement|`; a
                // rewrite-heavy batch outgrows `source.len()` and would otherwise realloc mid-pass,
                // copying everything already written.
                out.reserve(source.len().saturating_add(excess));
                spliced = true;
            }
            out.push_str(&source[last..start]);
            // **Output** state, not source state: with adjacent edits (`last == start`) the
            // previous replacement's last byte decides whether an authored `\n` already has its
            // CR.  Reading `source[start-1]` there sheared the pair into `\r\r\n` — exactly the
            // hazard `push_eol`'s doc names — on the composition rule the module documents.
            let prev_cr = out.as_bytes().last() == Some(&b'\r');
            push_eol(out, &edit.replacement, crlf_file, prev_cr);
            last = end;
            applied += 1;
        }
        if spliced {
            out.push_str(&source[last..]);
        }
        (spliced, applied)
    }
}

/// Convenience: collect fixes from a batch and apply them to `source`,
/// returning `(rewritten_source, edit_count)`.
///
/// **Panics on a multi-file batch** — in every profile.  This function routes through
/// [`FixSet::apply_single_file`], whose guard is a plain `assert!`: a per-file loop over a batch that
/// spans files used to splice the *first* file's edits into every other buffer by raw byte offset,
/// and the failure is invisible in the output.
///
/// Use [`apply_fixes_for_file`] (explicit `FileId`) or, better, collect once and call
/// [`FixSet::apply_for_file_counted`] per file.  `apply_fixes_panics_on_a_multi_file_batch` pins this
/// contract.
#[must_use = "apply_fixes returns the rewritten source; write it out or the fix is lost"]
pub fn apply_fixes<'src, 's>(
    diags: &[Diagnostic<'src>],
    source: &'s str,
    hints: FixHints,
) -> (Cow<'s, str>, usize) {
    let set = FixSet::collect(diags, hints);
    set.apply_single_file(source)
}

/// Single-file convenience: collects once, then applies one file.
///
/// A driver writing several files should instead collect **once** and call
/// [`FixSet::apply_for_file_counted`] per file — this function re-collects on
/// every call, so using it in a per-file loop is O(files × diagnostics).
#[must_use = "apply_fixes_for_file returns the rewritten source and count"]
pub fn apply_fixes_for_file<'src, 's>(
    diags: &[Diagnostic<'src>],
    source: &'s str,
    file: FileId,
    hints: FixHints,
) -> (Cow<'s, str>, usize) {
    let set = FixSet::collect(diags, hints);
    set.apply_for_file_counted(source, file)
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::ast::Span;
    use crate::diagnostics::Diagnostic;
    use crate::diagnostics::ErrCode;

    #[test]
    fn occupied_intervals_conflict_queries_match_closed_point_rules() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let other = FileId::from_raw(FileId::FIRST_REAL + 1);
        let mut occupied = OccupiedIntervals::default();
        occupied.insert(f, 10, 20);
        // Starts-inside-range conflicts.
        assert!(occupied.conflicts(f, 5, 25));
        assert!(occupied.conflicts(f, 15, 16));
        // Boundary-touching intervals/points are disjoint.
        assert!(!occupied.conflicts(f, 2, 5));
        assert!(!occupied.conflicts(f, 5, 10));
        assert!(!occupied.conflicts(f, 20, 30));
        assert!(!occupied.conflicts(f, 10, 10));
        assert!(!occupied.conflicts(f, 20, 20));
        // Points break only when strictly inside.
        assert!(occupied.conflicts(f, 11, 11));
        // Different files never conflict.
        assert!(!occupied.conflicts(other, 10, 20));
        // A second disjoint interval is visible to range/predecessor queries.
        occupied.insert(f, 30, 32);
        assert!(occupied.conflicts(f, 25, 31));
        assert!(occupied.conflicts(f, 31, 31));
        assert!(!occupied.conflicts(f, 20, 30));
    }

    #[test]
    fn units_for_groups_non_adjacent_parts_in_one_pass() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let group = Suggestion::grouped(
            "group",
            Applicability::MachineApplicable,
            SuggestionStyle::ShowAlways,
            [
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 2),
                    replacement: "AA".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 6, 8),
                    replacement: "BB".into(),
                },
            ],
        );
        let single = diag_with_fix(Span::new(f, 4, 5), "X", Applicability::MachineApplicable);
        let set = FixSet::collect(
            &[
                Diagnostic::error("g").with_suggestions(vec![group]),
                single,
            ],
            FixHints::Auto,
        );
        assert_eq!(set.len(), 3);
        let units = set.units_for(f);
        assert_eq!(units.len(), 2, "one grouped unit plus one standalone edit");
        assert_eq!((units[0].edits.len(), units[1].edits.len()), (2, 1));
        assert_eq!(
            (
                units[0].envelope().start_as_usize(),
                units[0].envelope().end_as_usize()
            ),
            (0, 8)
        );
    }

    #[test]
    fn malformed_group_with_internal_overlap_is_rejected_wholesale() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let malformed = Suggestion {
            message: "bad group".into(),
            applicability: Applicability::MachineApplicable,
            style: SuggestionStyle::ShowAlways,
            parts: vec![
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 4),
                    replacement: "AA".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 2, 6),
                    replacement: "BB".into(),
                },
            ]
            .into_boxed_slice(),
        };
        let set = FixSet::collect(
            &[Diagnostic::error("m").with_suggestions(vec![malformed])],
            FixHints::Auto,
        );
        assert_eq!(set.len(), 0, "no part of a malformed group may apply");
        assert_eq!(set.dropped(), 2);
    }

    /// Equal *total* weight (4 vs 2+2) resolved by geometry: the narrow pair
    /// covers `[0,5)` completely, so both sets fit — and the wider edit wins
    /// because the DP meets it before the pair completes.
    #[test]
    fn tie_at_double_width_keeps_the_wider_edit() {
        let wide = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 5),
            "WIDE",
            Applicability::MachineApplicable, // 4
        );
        let left = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "L",
            Applicability::MaybeIncorrect,
        );
        let right = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 5),
            "R",
            Applicability::MaybeIncorrect,
        );
        let set = FixSet::collect(&[wide, left, right], FixHints::All);
        let got: Vec<&str> = set.iter().map(|e| e.replacement.as_ref()).collect();
        assert_eq!(
            got,
            ["WIDE"],
            "the end-earliest consideration order keeps it"
        );
    }

    /// The same weights and the same 4-vs-4 total, a different geometry: the pair
    /// completes *before* the wide edit is considered, so the pair survives.
    /// Together with the test above this pins that exact-2× ties are decided by
    /// `(end, start)` order, not by a width rule.
    #[test]
    fn tie_at_double_width_keeps_the_narrower_pair() {
        let wide = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 5),
            "WIDE",
            Applicability::MachineApplicable, // 4
        );
        let left = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "L",
            Applicability::MaybeIncorrect,
        );
        let right = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 4),
            "R",
            Applicability::MaybeIncorrect,
        );
        let set = FixSet::collect(&[wide, left, right], FixHints::All);
        let got: Vec<&str> = set.iter().map(|e| e.replacement.as_ref()).collect();
        assert_eq!(got, ["L", "R"], "the pair reaches the total first");
    }

    /// The module's whole value proposition is a **maximum**-weight independent
    /// set, and the all-equal-weight greedy fast path is the fork most likely to
    /// lose it silently (a tie-rule tweak, a `p[i]` regression under the
    /// closed-point model).  Nothing pinned it before: the existing tests check
    /// tie-breaking and per-geometry parity, not optimality.
    ///
    /// Brute force over every subset, with the conflict relation the resolution
    /// actually implements: half-open intervals, zero-length edits as closed
    /// points that conflict only with an interval's *interior* (a boundary one
    /// composes), and two insertions at one point mutually exclusive.
    #[test]
    fn collect_is_a_maximum_weight_independent_set() {
        for seed0 in [
            0x5eed_f1ab_cdef_0011,
            0x5eed_f1ab_cdef_0011 ^ 0x9e37_79b9_7f4a_7c15,
            0x5eed_f1ab_cdef_0011 ^ 0x2545_f491_4f6c_dd1d,
        ] {
            let mut seed: u64 = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed >> 33
            };
            for _ in 0..300 {
                // `n <= 9`, offsets `< 16`: the closed-point interactions (a point at
                // an interval boundary vs. strictly inside it) need offset room to
                // occur; at `n <= 6`, offsets `< 10` the fuzzer mostly generated
                // non-interacting intervals.  300 cases still run in milliseconds.
                let n = 2 + (next() % 8) as usize; // 2..=9
                let mut spans: Vec<(u32, u32)> = Vec::with_capacity(n);
                let mut diags: Vec<Diagnostic<'static>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let start = (next() % 16) as u32;
                    let len = (next() % 4) as u32; // 0 => a zero-length insertion
                    let app = match next() % 3 {
                        0 => Applicability::MachineApplicable,
                        1 => Applicability::MaybeIncorrect,
                        _ => Applicability::HasPlaceholders,
                    };
                    spans.push((start, start + len));
                    diags.push(diag_with_fix(
                        Span::new(FileId::DUMMY, start, start + len),
                        "R",
                        app,
                    ));
                }
                let weights: Vec<u32> = diags
                    .iter()
                    .map(|d| {
                        let app = d.suggestions()[0].applicability;
                        applicability_weight(app)
                    })
                    .collect();

                let conflicts = |a: (u32, u32), b: (u32, u32)| -> bool {
                    let (sa, ea) = a;
                    let (sb, eb) = b;
                    match (sa == ea, sb == eb) {
                        // Two insertions: only the same point collides (they dedup).
                        (true, true) => sa == sb,
                        // A point only conflicts with an interval's interior.
                        (true, false) => sb < sa && sa < eb,
                        (false, true) => sa < sb && sb < ea,
                        (false, false) => sa < eb && sb < ea,
                    }
                };

                let set = FixSet::collect(&diags, FixHints::All);
                let got: u32 = set
                    .iter()
                    .map(|e| applicability_weight(e.applicability))
                    .sum();
                let mut want = 0u32;
                for mask in 0u32..(1 << n) {
                    let chosen: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
                    let disjoint = chosen.iter().enumerate().all(|(k, &i)| {
                        chosen[k + 1..]
                            .iter()
                            .all(|&j| !conflicts(spans[i], spans[j]))
                    });
                    if disjoint {
                        want = want.max(chosen.iter().map(|&i| weights[i]).sum());
                    }
                }
                assert_eq!(got, want, "not maximum-weight for spans {spans:?}");
            }
        }
    }

    /// The equal-weight greedy fast path, against the same brute-force oracle.
    ///
    /// `resolve_file` forks: all-equal weights take a greedy branch, mixed weights take
    /// the DP.  The fuzzer above assigns three applicability tiers at random, so an
    /// all-equal configuration occurs with probability `(1/3)^(n-1)` — invisible at
    /// `n = 9`.  That greedy branch is the fork most exposed to the **closed-point**
    /// semantics (this is not a standard interval graph: a point at an interval boundary
    /// composes with it), so it gets its own corpus rather than riding on the DP's.
    #[test]
    fn equal_weight_batches_take_the_greedy_path_optimally() {
        // Several seeds **and** several uniform tiers.  The oracle is weight-based, so a tier only
        // has to be uniform across the batch to reach the greedy branch — and the two tiers a
        // non-compiler producer emits (`Unspecified`, `HasPlaceholders`) were never covered, which
        // left the greedy fork untested for the producers most likely to hand it edits.
        let cases = [
            (
                0x9e11_0347_5eed_0007u64,
                Applicability::MachineApplicable,
                FixHints::Auto,
            ),
            (
                0x9e11_0347_5eed_0008,
                Applicability::MachineApplicable,
                FixHints::Review,
            ),
            (
                0x9e11_0347_5eed_0009,
                Applicability::MaybeIncorrect,
                FixHints::Review,
            ),
            (
                0x9e11_0347_5eed_000a,
                Applicability::Unspecified,
                FixHints::All,
            ),
            (
                0x9e11_0347_5eed_000b,
                Applicability::HasPlaceholders,
                FixHints::All,
            ),
        ];
        for (seed0, tier, hints) in cases {
            let mut seed: u64 = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed >> 33
            };
            let conflicts = |a: (u32, u32), b: (u32, u32)| -> bool {
                let (sa, ea) = a;
                let (sb, eb) = b;
                match (sa == ea, sb == eb) {
                    (true, true) => sa == sb,
                    (true, false) => sb < sa && sa < eb,
                    (false, true) => sa < sb && sb < ea,
                    (false, false) => sa < eb && sb < ea,
                }
            };
            for _ in 0..300 {
                // Same shape as the weighted fuzzer: `n <= 9`, offsets `< 16`, so boundary
                // and strictly-interior points both occur.
                let n = 2 + (next() % 8) as usize;
                let mut spans: Vec<(u32, u32)> = Vec::with_capacity(n);
                let mut diags: Vec<Diagnostic<'static>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let start = (next() % 16) as u32;
                    let len = (next() % 4) as u32; // 0 => a zero-length insertion
                    spans.push((start, start + len));
                    // One tier for every edit => identical weights => the greedy branch.
                    diags.push(diag_with_fix(
                        Span::new(FileId::DUMMY, start, start + len),
                        "R",
                        tier,
                    ));
                }
                let got = FixSet::collect(&diags, hints).len();
                let mut want = 0usize;
                for mask in 0u32..(1 << n) {
                    let chosen: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
                    let disjoint = chosen.iter().enumerate().all(|(k, &i)| {
                        chosen[k + 1..]
                            .iter()
                            .all(|&j| !conflicts(spans[i], spans[j]))
                    });
                    if disjoint {
                        want = want.max(chosen.len());
                    }
                }
                assert_eq!(
                    got, want,
                    "greedy lost optimality for spans {spans:?} (seed {seed0:#x}, tier {tier:?})"
                );
            }
        }
    }

    /// Non-ASCII sources: a span is only applicable if both ends are char
    /// boundaries, and the forward pass splices by *byte* offsets.  Generate spans
    /// on real boundaries of a multi-byte source and compare against an
    /// independent reverse-splice reference — the fuzzer's byte-span `"R"`
    /// replacements never exercise this.
    #[test]
    fn multi_byte_sources_apply_matches_reverse_splice() {
        for seed0 in [
            0x0b1e_c7a5_5eed_0001,
            0x0b1e_c7a5_5eed_0001 ^ 0x9e37_79b9_7f4a_7c15,
            0x0b1e_c7a5_5eed_0001 ^ 0x2545_f491_4f6c_dd1d,
        ] {
            let mut seed: u64 = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed >> 33
            };
            for _ in 0..200 {
                // Characters of 1, 2 (é), 3 (你) and 4 (😀) bytes, so boundary
                // arithmetic is genuinely non-uniform.
                let n_chars = 3 + (next() % 6) as usize;
                let mut src = String::new();
                for _ in 0..n_chars {
                    src.push(match next() % 4 {
                        0 => 'a',
                        1 => 'é',
                        2 => '你',
                        _ => '😀',
                    });
                }
                // Boundary offsets only, so every generated edit is applicable.
                let bounds: Vec<u32> = src
                    .char_indices()
                    .map(|(i, _)| i as u32)
                    .chain(std::iter::once(src.len() as u32))
                    .collect();
                let mut edits: Vec<(u32, u32, &'static str)> = Vec::new();
                for _ in 0..(1 + next() % 3) {
                    let a = bounds[(next() as usize) % bounds.len()];
                    let b = bounds[(next() as usize) % bounds.len()];
                    let (start, end) = if a <= b { (a, b) } else { (b, a) };
                    edits.push((start, end, "R"));
                }
                let diags: Vec<Diagnostic<'static>> = edits
                    .iter()
                    .map(|&(start, end, rep)| {
                        diag_with_fix(
                            Span::new(FileId::DUMMY, start, end),
                            rep,
                            Applicability::MachineApplicable,
                        )
                    })
                    .collect();
                let set = FixSet::collect(&diags, FixHints::Auto);
                // Reference: splice the *collected* edits back-to-front (they are
                // disjoint, so order of application cannot matter, which is the point).
                let mut expected = src.clone();
                for e in set.as_slice().iter().rev() {
                    expected.replace_range(
                        e.span.start_as_usize()..e.span.end_as_usize(),
                        &e.replacement,
                    );
                }
                let (out, applied) = set.apply_for_file_counted(&src, FileId::DUMMY);
                assert_eq!(
                    applied,
                    set.len(),
                    "all edits are boundary-aligned: {src:?}"
                );
                assert_eq!(&*out.as_ref(), expected.as_str(), "source {src:?}");
            }
        }
    }

    /// The same optimality oracle, but **across files**, and through the DP branch
    /// (the previous fuzzer used `FileId::DUMMY` for everything, so `resolve_file`
    /// ran once, `scratch.idx` was empty at the backtrack, and the leak could
    /// not manifest). The objective decomposes per file, so per-file brute force is a
    /// strict generalization of the single-file check.
    #[test]
    fn collect_is_optimal_and_disjoint_across_file_groups() {
        for seed0 in [
            0xdead_beef_1234_5678,
            0xdead_beef_1234_5678 ^ 0x9e37_79b9_7f4a_7c15,
            0xdead_beef_1234_5678 ^ 0x2545_f491_4f6c_dd1d,
        ] {
            let mut seed: u64 = seed0;
            let mut next = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed >> 33
            };
            let conflicts = |a: (u32, u32), b: (u32, u32)| -> bool {
                let (sa, ea) = a;
                let (sb, eb) = b;
                match (sa == ea, sb == eb) {
                    (true, true) => sa == sb,
                    (true, false) => sb < sa && sa < eb,
                    (false, true) => sa < sb && sb < ea,
                    (false, false) => sa < eb && sb < ea,
                }
            };
            for _ in 0..400 {
                let n = 2 + (next() % 6) as usize; // 2..=7
                let mut spans: Vec<(u32, (u32, u32))> = Vec::with_capacity(n);
                let mut diags: Vec<Diagnostic<'static>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let file = FileId::from_raw(1 + (next() % 3) as u32);
                    let start = (next() % 12) as u32;
                    let len = (next() % 4) as u32; // 0 => zero-length insertion
                    let app = match next() % 3 {
                        0 => Applicability::MachineApplicable,
                        1 => Applicability::MaybeIncorrect,
                        _ => Applicability::HasPlaceholders,
                    };
                    spans.push((file.as_u32(), (start, start + len)));
                    diags.push(diag_with_fix(Span::new(file, start, start + len), "R", app));
                }
                let set = FixSet::collect(&diags, FixHints::All);

                // Per file: the collected weight must equal that file's brute-force
                // optimum, and the kept edits must be pairwise disjoint.  A leaked
                // backtrack index shows up as either an inflated weight or an overlap.
                for file_id in 1..=3u32 {
                    let members: Vec<usize> = (0..n).filter(|&i| spans[i].0 == file_id).collect();
                    let got: u32 = set
                        .iter()
                        .filter(|e| e.span.file.as_u32() == file_id)
                        .map(|e| applicability_weight(e.applicability))
                        .sum();
                    let mut want = 0u32;
                    for mask in 0u32..(1u32 << members.len()) {
                        let chosen: Vec<usize> = members
                            .iter()
                            .enumerate()
                            .filter(|(k, _)| mask >> k & 1 == 1)
                            .map(|(_, &i)| i)
                            .collect();
                        let disjoint = chosen.iter().enumerate().all(|(k, &i)| {
                            chosen[k + 1..]
                                .iter()
                                .all(|&j| !conflicts(spans[i].1, spans[j].1))
                        });
                        if disjoint {
                            let w: u32 = chosen
                                .iter()
                                .map(|&i| {
                                    applicability_weight(diags[i].suggestions()[0].applicability)
                                })
                                .sum();
                            want = want.max(w);
                        }
                    }
                    assert_eq!(
                        got,
                        want,
                        "file {file_id}: not maximum-weight for {:?}",
                        members.iter().map(|&i| spans[i].1).collect::<Vec<_>>()
                    );
                    // Disjointness inside the file, under the closed-point model.
                    let kept: Vec<(u32, u32)> = set
                        .iter()
                        .filter(|e| e.span.file.as_u32() == file_id)
                        .map(|e| (e.span.start_as_usize() as u32, e.span.end_as_usize() as u32))
                        .collect();
                    for (k, a) in kept.iter().enumerate() {
                        for b in &kept[k + 1..] {
                            assert!(!conflicts(*a, *b), "file {file_id}: {a:?} overlaps {b:?}");
                        }
                    }
                }
                // Global order the type documents, and cross-file independence: the
                // set must be (file, start)-sorted with no interleaving.
                assert!(
                    set.iter()
                        .zip(set.iter().skip(1))
                        .all(|(a, b)| (a.span.file, a.span.start) <= (b.span.file, b.span.start)),
                    "set must stay (file, start)-ordered"
                );
            }
        }
    }

    fn diag_with_fix(
        span: Span,
        replacement: &'static str,
        app: Applicability,
    ) -> Diagnostic<'static> {
        Diagnostic::error("placeholder")
            .with_code_str(ErrCode::E030)
            .with_span(span)
            .with_span_suggestion(span, replacement, "apply fix", app)
    }

    #[test]
    fn identical_span_prefers_higher_applicability_weight() {
        let span = Span::new(FileId::DUMMY, 0, 3);
        let a = diag_with_fix(span, "AAA", Applicability::MaybeIncorrect);
        let b = diag_with_fix(span, "BBB", Applicability::MachineApplicable);
        let set = FixSet::collect(&[a, b], FixHints::All);
        assert_eq!(set.len(), 1);
        assert_eq!(
            set.iter().next().unwrap().replacement,
            "BBB",
            "higher-weight edit must win"
        );
    }

    #[test]
    fn auto_collects_machine_applicable_only() {
        let src = "dem main(){}";
        let d1 = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "def",
            Applicability::MachineApplicable,
        );
        let d2 = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "foo",
            Applicability::MaybeIncorrect,
        );
        let set = FixSet::collect(&[d1, d2], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(set.iter().next().unwrap().replacement, "def");
        assert_eq!(set.apply(src), "def main(){}");
    }

    #[test]
    fn review_accepts_maybe_incorrect() {
        let d1 = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "def",
            Applicability::MachineApplicable,
        );
        let d2 = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "foo",
            Applicability::MaybeIncorrect,
        );
        // Both accepted; d1 (MachineApplicable) wins the overlap.
        let set = FixSet::collect(&[d1, d2], FixHints::Review);
        assert_eq!(set.len(), 1);
        assert_eq!(set.iter().next().unwrap().replacement, "def");
    }

    #[test]
    fn overlapping_edits_resolve_by_weight_then_end_order() {
        let src = "abcdef";
        let d1 = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "XXX",
            Applicability::MachineApplicable,
        );
        let d2 = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 5),
            "YYY",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[d1, d2], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(set.iter().next().unwrap().replacement, "XXX");
        assert_eq!(set.apply(src), "XXXdef");
    }

    #[test]
    fn equal_weight_overlap_prefers_earlier_end() {
        let src = "abcdef";
        let wide = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 5),
            "X",
            Applicability::MachineApplicable,
        );
        let narrow = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 3),
            "Y",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[wide, narrow], FixHints::Auto);
        assert_eq!(set.len(), 1);
        // Ends at 3 wins over ends at 5, despite starting later.
        assert_eq!(set.apply(src), "abYdef");
    }

    #[test]
    fn weighted_resolution_prefers_two_machine_edits_over_one_wide_maybe() {
        let src = "abcdef";
        let a = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 2),
            "XX",
            Applicability::MachineApplicable,
        );
        let b = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 5),
            "YY",
            Applicability::MachineApplicable,
        );
        let wide = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 5),
            "ZZ",
            Applicability::MaybeIncorrect,
        );
        let set = FixSet::collect(&[wide, a, b], FixHints::Review);
        assert_eq!(set.len(), 2);
        assert_eq!(set.apply(src), "XXcYYf");
    }

    #[test]
    fn malformed_span_is_rejected_at_collect() {
        let src = "abcdef";
        // Simulate a producer that got the ends backwards (Span::new would
        // reject this, so build the struct literally).
        let sug = crate::diagnostics::Suggestion {
            message: "bad".into(),
            applicability: Applicability::MachineApplicable,
            style: crate::diagnostics::SuggestionStyle::ShowAlways,
            parts: vec![crate::diagnostics::SuggestionPart {
                span: Span {
                    file: FileId::DUMMY,
                    start: 4,
                    end: 2,
                },
                replacement: "YYY".into(),
            }]
            .into_boxed_slice(),
        };
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 3))
            .with_suggestions(vec![sug]);
        let set = FixSet::collect(&[diag], FixHints::Auto);
        assert_eq!(set.len(), 0);
        assert_eq!(set.apply(src), src);
    }

    /// Zero-length edits are insertions; duplicates at one point collapse to the
    /// highest-weight edit, while an insertion at a replacement boundary is a
    /// disjoint half-open interval and composes with the replacement.
    /// Per-file resolution is parallel above its gate, so the only thing that may differ is the
    /// concatenation order — which is `(file, start, end)` in both paths.  Forcing each path on the
    /// same batch pins that, including per-file overlap resolution (the DP, not the disjoint shortcut).
    #[test]
    fn parallel_resolution_matches_serial() {
        // 10 files x 400 edits with deliberate intra-file overlaps, so every group takes the DP.
        let mut diags: Vec<Diagnostic<'static>> = Vec::new();
        for file in 0..10u32 {
            for k in 0..400u32 {
                let start = (k * 3) % 1200;
                let len = if k % 3 == 0 { 0 } else { 2 };
                let app = match k % 4 {
                    0 => Applicability::MachineApplicable,
                    1 => Applicability::MaybeIncorrect,
                    2 => Applicability::HasPlaceholders,
                    _ => Applicability::Unspecified,
                };
                diags.push(diag_with_fix(
                    Span::new(FileId::from_raw(100 + file), start, start + len),
                    "R",
                    app,
                ));
            }
        }
        let key = |e: &FixEdit<'static>| {
            (
                e.span.file.as_u32(),
                e.span.start_as_usize(),
                e.span.end_as_usize(),
            )
        };

        PARALLEL_RESOLVE_FORCE.with(|f| f.set(Some(false)));
        let serial: Vec<_> = FixSet::collect(&diags, FixHints::All)
            .iter()
            .map(key)
            .collect();
        PARALLEL_RESOLVE_FORCE.with(|f| f.set(Some(true)));
        let parallel: Vec<_> = FixSet::collect(&diags, FixHints::All)
            .iter()
            .map(key)
            .collect();
        PARALLEL_RESOLVE_FORCE.with(|f| f.set(None));

        assert!(!serial.is_empty(), "the corpus must produce edits");
        assert_eq!(
            parallel, serial,
            "the chunked resolver must emit the same (file, start, end) sequence as the serial one"
        );
    }

    /// The pre-check is instrumented rather than assumed: a batch that already arrives in
    /// `(file, end, start)` order must skip the sort, a shuffled one must not.  Whether real emitter
    /// order is near-sorted is the open question the counter exists to answer.
    #[test]
    fn presorted_batches_skip_the_sort() {
        let before = SORT_PRESORTED.with(|c| c.get());

        // Already in (file, end, start) order.
        let sorted = [
            diag_with_fix(
                Span::new(FileId::DUMMY, 0, 1),
                "a",
                Applicability::MachineApplicable,
            ),
            diag_with_fix(
                Span::new(FileId::DUMMY, 2, 4),
                "b",
                Applicability::MachineApplicable,
            ),
        ];
        swallow_it::swallow!(FixSet::collect(&sorted, FixHints::Auto));
        let after_sorted = SORT_PRESORTED.with(|c| c.get());
        assert_eq!(
            after_sorted - before,
            1,
            "an already-ordered batch must skip the sort"
        );

        // Deliberately out of order.
        let shuffled = [
            diag_with_fix(
                Span::new(FileId::DUMMY, 2, 4),
                "b",
                Applicability::MachineApplicable,
            ),
            diag_with_fix(
                Span::new(FileId::DUMMY, 0, 1),
                "a",
                Applicability::MachineApplicable,
            ),
        ];
        swallow_it::swallow!(FixSet::collect(&shuffled, FixHints::Auto));
        assert_eq!(
            SORT_PRESORTED.with(|c| c.get()) - after_sorted,
            0,
            "a shuffled batch must take the sort"
        );
    }

    /// An insertion at offset 0 of an **empty** source: the degenerate buffer for the apply core
    /// (`source.len() == 0`), which only the fuzzers reached before.
    #[test]
    fn insertion_at_zero_into_an_empty_source() {
        let d = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 0),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[d], FixHints::Auto);
        let (out, applied) = set.apply_for_file_counted("", FileId::DUMMY);
        assert_eq!(out, "!");
        assert_eq!(applied, 1);
    }

    /// A mixed multi-file batch in which one file's only edit is filtered at apply time: that file
    /// borrows while its neighbour splices — the shape a `--fix` driver loop actually sees, and the
    /// shape that makes `apply_for_file_counted`'s two outcomes coexist in one run.
    #[test]
    fn one_file_borrows_while_another_splices() {
        // File 7's edit starts inside `é` in "xéy" (byte 2), so apply must skip it.
        let filtered = diag_with_fix(
            Span::new(FileId::from_raw(7), 2, 3),
            "",
            Applicability::MachineApplicable,
        );
        let spliced = diag_with_fix(
            Span::new(FileId::from_raw(8), 0, 1),
            "Z",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[filtered, spliced], FixHints::Auto);
        assert_eq!(set.len(), 2, "both files keep one edit each");

        let (a, a_applied) = set.apply_for_file_counted("xéy", FileId::from_raw(7));
        assert_eq!(a_applied, 0);
        assert_eq!(a, "xéy");
        assert!(
            matches!(a, std::borrow::Cow::Borrowed(_)),
            "a fully filtered file must borrow, not copy"
        );

        let (b, b_applied) = set.apply_for_file_counted("abc", FileId::from_raw(8));
        assert_eq!(b_applied, 1);
        assert_eq!(b, "Zbc");
        assert!(matches!(
            b,
            std::borrow::Cow::Borrowed(_) | std::borrow::Cow::Owned(_)
        ));
    }

    /// The **batch-level** disjoint fast path: when no two edits conflict, `resolve_overlaps` returns
    /// the deduped candidates unchanged, so the documented `(file, start, end)` order must fall out of
    /// the initial sort alone.  The cross-file fuzzers reach this path only probabilistically; naming
    /// it here prevents a "simplify the fast path" regression from going unnoticed.
    #[test]
    fn disjoint_batch_fast_path_keeps_file_then_start_order() {
        let diags = [
            // Deliberately shuffled input order.
            diag_with_fix(
                Span::new(FileId::from_raw(2), 4, 5),
                "e",
                Applicability::MachineApplicable,
            ),
            diag_with_fix(
                Span::new(FileId::from_raw(1), 0, 1),
                "a",
                Applicability::MachineApplicable,
            ),
            diag_with_fix(
                Span::new(FileId::from_raw(2), 1, 2),
                "c",
                Applicability::MachineApplicable,
            ),
            diag_with_fix(
                Span::new(FileId::from_raw(1), 2, 3),
                "b",
                Applicability::MachineApplicable,
            ),
        ];
        let set = FixSet::collect(&diags, FixHints::Auto);
        let order: Vec<(u32, usize, usize)> = set
            .iter()
            .map(|e| {
                (
                    e.span.file.as_u32(),
                    e.span.start_as_usize(),
                    e.span.end_as_usize(),
                )
            })
            .collect();
        assert_eq!(
            order,
            vec![(1, 0, 1), (1, 2, 3), (2, 1, 2), (2, 4, 5)],
            "no conflicts: the sort alone must produce (file, start, end) order"
        );
    }

    /// The convenience wrapper's contract: a multi-file batch **panics**, in every profile, instead
    /// of routing the first file's edits into this buffer.  `apply_rejects_multi_file_set` pins the
    /// method; this pins the free function, whose doc used to promise the lenient behaviour that was
    /// removed as silent cross-file corruption.
    #[test]
    #[should_panic(expected = "multi-file set")]
    fn apply_fixes_panics_on_a_multi_file_batch() {
        let d1 = diag_with_fix(
            Span::new(FileId::from_raw(1), 0, 1),
            "a",
            Applicability::MachineApplicable,
        );
        let d2 = diag_with_fix(
            Span::new(FileId::from_raw(2), 0, 1),
            "b",
            Applicability::MachineApplicable,
        );
        swallow_it::swallow!(apply_fixes(&[d1, d2], "xy", FixHints::Auto));
    }

    /// The humanize precondition is a plain `assert!`, so an un-humanized kind-built diagnostic fails
    /// loudly instead of yielding an empty `suggestions()` slice that makes `--fix` "succeed" with
    /// zero rewrites in release.
    #[test]
    #[should_panic(expected = "requires humanized diagnostics")]
    fn collect_rejects_unhumanized_diagnostics() {
        let diag = Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::NoSuchField {
            field_name: "f".into(),
            type_name: "T".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
        });
        swallow_it::swallow!(FixSet::collect(&[diag], FixHints::Auto));
    }

    /// An empty insertion changes nothing: it would take a DP node and increment the driver's "N
    /// fixes applied" while the file is untouched.
    #[test]
    fn empty_insertion_is_not_collected() {
        let empty = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[empty], FixHints::Auto);
        assert!(set.is_empty(), "an empty insertion is not a fix: {set:?}");

        // …while a real insertion at the same point still is one.
        let real = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[real], FixHints::Auto);
        assert_eq!(set.len(), 1, "a non-empty insertion is a fix");
    }

    /// An identity rewrite splices identical bytes, so it must not be *counted*: `applied` is the
    /// driver's number of changes, and a no-op that reports as one is a lie by inflation.
    #[test]
    fn identity_replacement_is_not_counted_as_applied() {
        let d = diag_with_fix(
            Span::new(FileId::DUMMY, 1, 3),
            "bc",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[d], FixHints::Auto);
        assert_eq!(
            set.len(),
            1,
            "collect keeps it: identity is only knowable at apply time"
        );
        let (out, applied) = set.apply_for_file_counted("abcd", FileId::DUMMY);
        assert_eq!(applied, 0, "an identity splice is not an applied fix");
        assert_eq!(out, "abcd");
        assert!(
            matches!(out, std::borrow::Cow::Borrowed(_)),
            "no splice must mean no allocation"
        );
    }

    /// A zero-length insertion whose offset is **inside** a multi-byte character: `collect` keeps it
    /// (it has no source to check) and `apply` filters it, so `applied < len()` holds for an
    /// *insertion* too — the existing filter test only covered a non-degenerate span.
    #[test]
    fn insertion_inside_a_character_is_filtered_at_apply() {
        // "xéy": x at 0, é at 1..3, y at 3..4.
        let d = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 2),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[d], FixHints::Auto);
        assert_eq!(set.len(), 1);
        let (out, applied) = set.apply_for_file_counted("xéy", FileId::DUMMY);
        assert_eq!(applied, 0, "a mid-character insertion is skipped");
        assert_eq!(out, "xéy");
    }

    /// The signed-delta repro, deterministically: an edit that `apply` skips because it sits inside
    /// `é` must not contribute to the reservation, and the boundary-legal edit must still land.
    #[test]
    fn reservation_survives_a_skipped_edit_inside_a_character() {
        let inside = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 3),
            "",
            Applicability::MachineApplicable,
        );
        let legal = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 4),
            "LONG",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[inside, legal], FixHints::Auto);
        let (out, applied) = set.apply_for_file_counted("xéy", FileId::DUMMY);
        assert_eq!(out, "xéLONG", "only the boundary-legal edit may splice");
        assert_eq!(applied, 1);
    }

    // Not `#[cfg(debug_assertions)]`: the assert it covers is a plain `assert!`, so gating the test
    // on debug builds left the *release* panic — the whole point of the upgrade — with no coverage.
    #[test]
    #[should_panic(expected = "multi-file")]
    fn apply_rejects_multi_file_set() {
        let d1 = diag_with_fix(
            Span::new(FileId::from_raw(1), 0, 1),
            "a",
            Applicability::MachineApplicable,
        );
        let d2 = diag_with_fix(
            Span::new(FileId::from_raw(2), 0, 1),
            "b",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[d1, d2], FixHints::Auto);
        swallow_it::swallow!(set.apply("x"));
    }

    /// Regression: `ResolveScratch::idx` is reused across file groups, and it
    /// was never cleared, so file 1's backtrack indices sat behind file 2's after
    /// the `reverse()`. A stale index that happened to match an enumeration index
    /// pushed an edit file 2's DP had **rejected** (leaving an overlapping set),
    /// while the `next == len` canary still passed. Two files, each on the DP
    /// branch (unequal weights) — the minimal trace that reproduces the leak.
    #[test]
    fn backtrack_indices_do_not_leak_across_file_groups() {
        let f1 = FileId::from_raw(1);
        let f2 = FileId::from_raw(2);
        // File 1: [0,2) weight 2 vs [1,5) weight 4 -> the DP keeps [1,5).
        let a1 = diag_with_fix(Span::new(f1, 0, 2), "A", Applicability::MaybeIncorrect);
        let b1 = diag_with_fix(Span::new(f1, 1, 5), "B", Applicability::MachineApplicable);
        // File 2: [1,2) weight 4 vs [0,3) weight 2 -> the DP keeps [1,2) only.
        let c2 = diag_with_fix(Span::new(f2, 1, 2), "C", Applicability::MachineApplicable);
        let d2 = diag_with_fix(Span::new(f2, 0, 3), "D", Applicability::MaybeIncorrect);

        let set = FixSet::collect(&[a1, b1, c2, d2], FixHints::Auto);
        assert_eq!(
            set.iter().filter(|e| e.span.file == f1).count(),
            1,
            "file 1 must keep exactly the MachineApplicable edit: {:?}",
            set.iter()
                .map(|e| (e.span, &*e.replacement))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            set.iter().filter(|e| e.span.file == f2).count(),
            1,
            "file 2 must keep exactly one edit — a leaked backtrack index added a \
             rejected one: {:?}",
            set.iter()
                .map(|e| (e.span, &*e.replacement))
                .collect::<Vec<_>>()
        );
        assert!(
            !set.iter().any(|e| &*e.replacement == "D"),
            "the rejected MaybeIncorrect edit must not survive"
        );
        // Per-file application, which is how a batch driver uses the set.
        assert_eq!(set.apply_for_file("x---y", f1), "xB");
        assert_eq!(set.apply_for_file("--z", f2), "-Cz");
    }

    #[test]
    fn insertion_inside_replacement_wins_as_shorter_interval() {
        let src = "abcdef";
        let repl = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 5),
            "XXX",
            Applicability::MachineApplicable,
        );
        let ins = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[repl, ins], FixHints::Auto);
        assert_eq!(set.len(), 1, "interior insertion is a conflict");
        assert_eq!(set.apply(src), "abc!def");
    }

    /// An insertion at `len == source.len()` is inside the source by the
    /// `end > source.len()` check (equal, not greater) and its span is a char
    /// boundary, so it must apply.  Previously only reachable through the random
    /// brute-force test, which does not name the case.
    #[test]
    fn insertion_at_eof_applies() {
        let src = "abc";
        let eof = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[eof], FixHints::Auto);
        assert_eq!(set.len(), 1, "an EOF insertion is a valid edit");
        assert_eq!(set.apply(src), "abc!");
    }

    /// `--fix-hints=all` is the only policy that accepts `Unspecified`, and the
    /// explicit variant list in `FixHints::accepts` is what keeps a future
    /// applicability tier a conscious decision.  Pin both directions.
    #[test]
    fn all_hints_collect_unspecified_but_auto_does_not() {
        let span = Span::new(FileId::DUMMY, 0, 1);
        let unspecified = diag_with_fix(span, "X", Applicability::Unspecified);

        let all = FixSet::collect(std::slice::from_ref(&unspecified), FixHints::All);
        assert_eq!(all.len(), 1, "All must accept Unspecified");

        for hints in [FixHints::Auto, FixHints::Review] {
            let set = FixSet::collect(std::slice::from_ref(&unspecified), hints);
            assert!(set.is_empty(), "{hints:?} must reject Unspecified");
        }
    }

    /// Unequal weights force the age-weighted interval-scheduling DP (equal
    /// weights collapse to the greedy path), so this pins the DP fork's
    /// closed-point semantics in both directions — a point edit composes with a
    /// boundary-touching interval, and conflicts when strictly inside one.
    #[test]
    fn dp_path_resolves_point_vs_containing_interval_by_weight() {
        let src = "abcdef";

        // Interior point (weight 4) against a MaybeIncorrect interval (weight 2):
        // they conflict, and the heavier point wins.
        let heavy_point = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::MachineApplicable,
        );
        let light_interval = diag_with_fix(
            Span::new(FileId::DUMMY, 1, 5),
            "YYY",
            Applicability::MaybeIncorrect,
        );
        let set = FixSet::collect(&[light_interval, heavy_point], FixHints::Review);
        assert_eq!(set.len(), 1, "interior point and interval conflict");
        assert_eq!(set.apply(src), "abc!def");

        // The same geometry inverted: a light point cannot displace a heavy
        // interval.
        let light_point = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::Unspecified,
        );
        let heavy_interval = diag_with_fix(
            Span::new(FileId::DUMMY, 1, 5),
            "YYY",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[light_point, heavy_interval], FixHints::All);
        assert_eq!(set.len(), 1, "the interval is retained");
        assert_eq!(set.apply(src), "aYYYf");
    }

    /// The "keep the heaviest" rule for duplicate insertions at one point, which
    /// the equal-weight test next door could not distinguish from "keep the first".
    #[test]
    fn zero_length_dedup_keeps_the_heaviest_applicability() {
        let span = Span::new(FileId::DUMMY, 3, 3);
        let weak = diag_with_fix(span, "W", Applicability::Unspecified);
        let strong = diag_with_fix(span, "S", Applicability::MachineApplicable);
        // Both orders: the winner must not depend on diagnostic order.
        for diags in [
            vec![weak.clone(), strong.clone()],
            vec![strong.clone(), weak.clone()],
        ] {
            let set = FixSet::collect(&diags, FixHints::All);
            assert_eq!(set.len(), 1, "duplicate insertions must collapse");
            assert_eq!(&*set.as_slice()[0].replacement, "S");
            assert_eq!(set.apply("abcdef"), "abcSdef");
        }
    }

    /// Equal weight: the *first* diagnostic's replacement wins.  The tier is
    /// `strict >` on weight plus a stable sort, so this is deliberate ordering
    /// policy — pin it rather than letting a `>=` change it silently.
    #[test]
    fn equal_weight_duplicate_insertion_keeps_the_first_diagnostic() {
        let span = Span::new(FileId::DUMMY, 2, 2);
        let first = diag_with_fix(span, "1", Applicability::MachineApplicable);
        let second = diag_with_fix(span, "2", Applicability::MachineApplicable);
        let set = FixSet::collect(&[first, second], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(&*set.as_slice()[0].replacement, "1");
    }

    /// `HideCodeInline` shows the replacement inline in the message, so it is
    /// user-visible and must participate in `--fix`.  Nothing pinned that policy;
    /// flipping the arm to "hidden" would change `--fix` output with no test
    /// failing.
    #[test]
    fn hide_code_inline_suggestions_are_user_visible_and_collected() {
        let span = Span::new(FileId::DUMMY, 0, 1);
        use crate::diagnostics::Suggestion;
        let diag = Diagnostic::error("m").with_suggestions(vec![Suggestion {
            message: "replace".into(),
            applicability: Applicability::MachineApplicable,
            style: SuggestionStyle::HideCodeInline,
            parts: vec![crate::diagnostics::SuggestionPart {
                span,
                replacement: "Z".into(),
            }]
            .into_boxed_slice(),
        }]);
        let set = FixSet::collect(&[diag], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(set.apply("abc"), "Zbc");
    }

    /// `apply_for_file_counted` is what a driver reports as "N fixes applied";
    /// apply-time filters (char boundary, past end) can make it *less* than
    /// `len()`, and that relationship deserves a direct assertion.
    #[test]
    fn apply_for_file_counted_reports_fewer_than_len_when_a_filter_fires() {
        // A span that is not a char boundary in the source: `é` occupies 1..3.
        let bad = diag_with_fix(
            Span::new(FileId::DUMMY, 2, 3),
            "X",
            Applicability::MachineApplicable,
        );
        let good = diag_with_fix(
            Span::new(FileId::DUMMY, 4, 5),
            "Y",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[bad, good], FixHints::Auto);
        assert_eq!(
            set.len(),
            2,
            "collect keeps both: validity is an apply concern"
        );
        let (out, applied) = set.apply_for_file_counted("aébcd", FileId::DUMMY);
        assert_eq!(applied, 1, "only the boundary-aligned edit may splice");
        assert_eq!(&*out.as_ref(), "aébYd");
    }

    /// Deletion edits (`replacement == ""`) at an interior offset and at EOF:
    /// the forward pass must not read past `last` or drop the tail.
    #[test]
    fn deletion_edits_apply_interior_and_at_eof() {
        let interior = diag_with_fix(
            Span::new(FileId::DUMMY, 1, 3),
            "",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[interior], FixHints::Auto);
        assert_eq!(set.apply("abcde"), "ade");

        let eof = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 5),
            "",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[eof], FixHints::Auto);
        assert_eq!(set.apply("abcde"), "abc");

        // Both at once, non-adjacent, to exercise the forward cursor twice.
        let a = diag_with_fix(
            Span::new(FileId::DUMMY, 1, 2),
            "",
            Applicability::MachineApplicable,
        );
        let b = diag_with_fix(
            Span::new(FileId::DUMMY, 4, 5),
            "",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[a, b], FixHints::Auto);
        // "abcde" minus [1,2)='b' minus [4,5)='e'.
        assert_eq!(set.apply("abcde"), "acd");
    }

    /// The `HasPlaceholders` acceptance matrix was only pinned against `All`;
    /// the arms are enumerated deliberately, so pin all four hints levels.
    #[test]
    fn has_placeholders_acceptance_matrix() {
        let diag = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 1),
            "P",
            Applicability::HasPlaceholders,
        );
        // One assertion per policy: `All` accepts placeholders, `Review`/`Auto` reject them.  The
        // `All` case used to be asserted twice, with a comment restating the three lines above it.
        assert!(FixSet::collect(std::slice::from_ref(&diag), FixHints::All).len() == 1);
        assert!(FixSet::collect(std::slice::from_ref(&diag), FixHints::Review).len() == 0);
        assert!(FixSet::collect(std::slice::from_ref(&diag), FixHints::Auto).len() == 0);
    }

    #[test]
    fn zero_length_edits_dedup_at_same_point_and_compose_at_boundaries() {
        let src = "abcdef";
        let ins1 = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "1",
            Applicability::MachineApplicable,
        );
        let ins2 = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "2",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[ins1, ins2], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(set.apply(src), "abc1def");

        // A zero-length insertion at a replacement boundary is a disjoint
        // half-open interval; both edits survive and compose in offset order.
        let ins = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 0),
            "!",
            Applicability::MachineApplicable,
        );
        let repl = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "XXX",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[repl, ins], FixHints::Auto);
        assert_eq!(set.len(), 2);
        assert_eq!(set.apply(src), "!XXXdef");

        let repl = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "XXX",
            Applicability::MachineApplicable,
        );
        let ins_at_end = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 3),
            "!",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[repl, ins_at_end], FixHints::Auto);
        assert_eq!(set.len(), 2);
        assert_eq!(set.apply(src), "XXX!def");

        let repl = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "XXX",
            Applicability::MachineApplicable,
        );
        let after = diag_with_fix(
            Span::new(FileId::DUMMY, 3, 5),
            "ZZ",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[repl, after], FixHints::Auto);
        assert_eq!(set.len(), 2);
        assert_eq!(set.apply(src), "XXXZZf");
    }

    #[test]
    fn disjoint_edits_apply_regardless_of_collection_order() {
        let src = "aaa bbb ccc";
        let make = || {
            (
                diag_with_fix(
                    Span::new(FileId::DUMMY, 0, 3),
                    "XXX",
                    Applicability::MachineApplicable,
                ),
                diag_with_fix(
                    Span::new(FileId::DUMMY, 8, 11),
                    "ZZZ",
                    Applicability::MachineApplicable,
                ),
            )
        };
        for reverse in [false, true] {
            let (d1, d2) = make();
            let set = if reverse {
                FixSet::collect(&[d2, d1], FixHints::Auto)
            } else {
                FixSet::collect(&[d1, d2], FixHints::Auto)
            };
            assert_eq!(set.len(), 2);
            assert_eq!(set.apply(src), "XXX bbb ZZZ");
        }
    }

    /// Regression guard for the lifetime threading: a `Cow::Borrowed`
    /// replacement must stay borrowed.  Reintroducing `to_string()` in
    /// `collect` would silently bring back one heap copy per collected fix.
    #[test]
    fn collected_replacement_stays_borrowed() {
        let diag = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "def",
            Applicability::MachineApplicable,
        );
        let set = FixSet::collect(&[diag], FixHints::Auto);
        assert!(
            matches!(set.iter().next().unwrap().replacement, Cow::Borrowed(_)),
            "borrowed suggestion was copied into an owned String"
        );
    }

    #[test]
    fn empty_set_returns_source_unchanged() {
        let src = "abc";
        let set = FixSet::collect(&[], FixHints::All);
        assert!(set.is_empty());
        // An empty set must borrow the source rather than copy it.
        assert!(
            matches!(set.apply(src), Cow::Borrowed(_)),
            "empty set copied the source"
        );
        assert_eq!(set.apply(src), "abc");
    }

    #[test]
    fn text_only_suggestions_are_skipped() {
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 3))
            .with_suggestion("try something else");
        let set = FixSet::collect(&[diag], FixHints::All);
        assert!(
            set.is_empty(),
            "text-only suggestion must not produce a fix"
        );
    }

    #[test]
    fn malformed_span_is_skipped() {
        let src = "abc";
        // Simulate a producer that got the ends backwards.
        let sug = crate::diagnostics::Suggestion {
            message: "bad".into(),
            applicability: Applicability::MachineApplicable,
            style: crate::diagnostics::SuggestionStyle::ShowAlways,
            parts: vec![crate::diagnostics::SuggestionPart {
                span: Span {
                    file: FileId::DUMMY,
                    start: 5,
                    end: 2,
                },
                replacement: "x".into(),
            }]
            .into_boxed_slice(),
        };
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 3))
            .with_suggestions(vec![sug]);
        let set = FixSet::collect(&[diag], FixHints::All);
        // `collect` rejects reversed spans at the gate, so the edit never
        // enters the set (and `apply` consequently never sees one).
        assert_eq!(set.len(), 0);
        assert_eq!(set.apply(src), "abc");
    }

    #[test]
    fn non_char_boundary_span_is_skipped() {
        let src = "é"; // 2-byte char
        let sug = crate::diagnostics::Suggestion {
            message: "bad".into(),
            applicability: Applicability::MachineApplicable,
            style: crate::diagnostics::SuggestionStyle::ShowAlways,
            parts: vec![crate::diagnostics::SuggestionPart {
                span: Span {
                    // end=1 sits inside `é`
                    file: FileId::DUMMY,
                    start: 0,
                    end: 1,
                },
                replacement: "x".into(),
            }]
            .into_boxed_slice(),
        };
        let diag = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 2))
            .with_suggestions(vec![sug]);
        let set = FixSet::collect(&[diag], FixHints::All);
        assert_eq!(set.len(), 1, "collect has no source and cannot filter");
        let (out, applied) = set.apply_single_file(src);
        assert_eq!(applied, 0);
        assert_eq!(out, src);
    }

    #[test]
    fn apply_fixes_returns_count_and_new_source() {
        let src = "dem main(){}";
        let diag = diag_with_fix(
            Span::new(FileId::DUMMY, 0, 3),
            "def",
            Applicability::MachineApplicable,
        );
        let (fixed, n) = apply_fixes(&[diag], src, FixHints::Auto);
        assert_eq!(n, 1);
        assert_eq!(fixed, "def main(){}");
    }

    /// A machine-applicable but *hidden* suggestion must not be auto-applied
    /// by `--fix`: the renderer would never show it, so the rewrite would be
    /// invisible to the user (the `collect` visibility policy).
    #[test]
    fn hidden_machine_applicable_suggestions_are_not_collected() {
        let mk = |style| crate::diagnostics::Suggestion {
            message: "fix".into(),
            applicability: Applicability::MachineApplicable,
            style,
            parts: vec![crate::diagnostics::SuggestionPart {
                span: Span::new(FileId::DUMMY, 0, 3),
                replacement: "XXX".into(),
            }]
            .into_boxed_slice(),
        };
        let hidden = Diagnostic::error("boom").with_suggestions(vec![
            mk(SuggestionStyle::HideCodeAlways),
            mk(SuggestionStyle::CompletelyHidden),
        ]);
        assert!(
            FixSet::collect(&[hidden], FixHints::Auto).is_empty(),
            "hidden suggestions must not be collected"
        );
        // The visible control is still collected (same applicability).
        let visible =
            Diagnostic::error("boom").with_suggestions(vec![mk(SuggestionStyle::ShowAlways)]);
        let set = FixSet::collect(&[visible], FixHints::Auto);
        assert_eq!(set.len(), 1);
        assert_eq!(set.apply("dem x"), "XXX x");
    }

    /// A conflicting batch reports how many candidates it discarded; a clean one reports zero.
    ///
    /// Nothing exposed this before, so `--fix` applying one of two overlapping machine fixes looked
    /// exactly like a batch that only ever had one.
    #[test]
    fn dropped_counts_the_conflicts_it_resolved() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let a = diag_with_fix(Span::new(f, 0, 4), "AAAA", Applicability::MachineApplicable);
        let b = diag_with_fix(Span::new(f, 2, 6), "BBBB", Applicability::MachineApplicable);
        let set = FixSet::collect(&[a, b], FixHints::Auto);
        assert_eq!(set.len(), 1, "one of the two overlapping edits survives");
        assert_eq!(set.dropped(), 1, "the discarded candidate must be reported");

        let c = diag_with_fix(Span::new(f, 0, 2), "XX", Applicability::MachineApplicable);
        let d = diag_with_fix(Span::new(f, 4, 6), "YY", Applicability::MachineApplicable);
        let clean = FixSet::collect(&[c, d], FixHints::Auto);
        assert_eq!(clean.len(), 2);
        assert_eq!(clean.dropped(), 0, "a disjoint batch discards nothing");
    }

    /// `edits_for_file` is the inspection half of the per-file apply: same slice, no splice, and a
    /// file with no edits yields an empty slice rather than borrowing or copying anything.
    #[test]
    fn edits_for_file_exposes_only_that_files_edits() {
        let f1 = FileId::from_raw(FileId::FIRST_REAL);
        let f2 = FileId::from_raw(FileId::FIRST_REAL + 1);
        let set = FixSet::collect(
            &[
                diag_with_fix(Span::new(f1, 0, 3), "XXX", Applicability::MachineApplicable),
                diag_with_fix(Span::new(f2, 1, 4), "YYY", Applicability::MachineApplicable),
            ],
            FixHints::Auto,
        );
        let one = set.edits_for_file(f1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].span.start_as_usize(), 0);
        assert_eq!(one[0].replacement.as_ref(), "XXX");
        let two = set.edits_for_file(f2);
        assert_eq!(two.len(), 1);
        assert_eq!(two[0].replacement.as_ref(), "YYY");
        assert!(set.edits_for_file(FileId::DUMMY).is_empty());
        // Inspection and application must agree about what is retained.
        assert_eq!(set.apply_for_file("abcdef", f1), "XXXdef");
    }

    /// A CRLF file keeps CRLF when a compiler-authored replacement (written with `\n`) adds lines.
    ///
    /// Splitting the difference — splicing bare `\n` into a CRLF file — rewrites every line of the
    /// file in `git diff` and can trip line-based style gates, which is a worse outcome than the fix
    /// itself.
    #[test]
    fn crlf_source_keeps_crlf_when_a_replacement_adds_lines() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "a\r\nb\r\n";
        // `b` is at bytes 3..4 in `a\r\nb\r\n`.
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 3, 4),
                "x\ny",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        assert_eq!(set.apply_for_file(src, f), "a\r\nx\r\ny\r\n");
    }

    /// The same replacement stays LF in an LF file: the rule is conditional, not a normalizer.
    #[test]
    fn lf_source_is_not_rewritten_by_the_eol_rule() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "a\nb\n";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 2, 3),
                "x\ny",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        assert_eq!(set.apply_for_file(src, f), "a\nx\ny\n");
    }

    /// The transactional guard: unchanged text applies, changed text refuses.
    #[test]
    fn apply_for_file_if_unchanged_rejects_a_modified_source() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 3),
                "XXX",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let hash = crate::diagnostics::content_hash_of(src.as_bytes());
        let (out, n) = set
            .apply_for_file_if_unchanged(src, f, hash)
            .expect("unchanged source must apply");
        assert_eq!(out, "XXXdef");
        assert_eq!(n, 1);
        // Same offsets, different text: byte-offset splicing would silently corrupt it.
        assert!(
            set.apply_for_file_if_unchanged("fedcba", f, hash).is_none(),
            "a source that changed after collection must be refused"
        );
    }

    /// A BOM is preserved: spans are byte offsets into the same buffer, so a fix after it keeps the
    /// prefix intact and never re-emits it.
    ///
    /// The BOM occupies the first three bytes, so the first token starts *after* it — a producer that
    /// ignored that would insert before it and silently strip the file's BOM on the next write.
    #[test]
    fn a_bom_prefixed_source_keeps_its_bom() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "\u{feff}a\n";
        assert_eq!(&src.as_bytes()[..3], &[0xEF, 0xBB, 0xBF]);
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 3, 4),
                "b",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let out = set.apply_for_file(src, f);
        assert_eq!(out, "\u{feff}b\n");
        assert_eq!(&out.as_bytes()[..3], &[0xEF, 0xBB, 0xBF], "the BOM moved");
    }

    /// `--fix` must be deterministic: the same batch collected twice yields the same set, so two runs
    /// of the same command cannot disagree about which side of a conflict won.
    #[test]
    fn collecting_the_same_batch_twice_is_deterministic() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let mk = || {
            vec![
                diag_with_fix(Span::new(f, 0, 4), "AAAA", Applicability::MachineApplicable),
                diag_with_fix(Span::new(f, 2, 6), "BBBB", Applicability::MachineApplicable),
                diag_with_fix(Span::new(f, 8, 10), "CC", Applicability::MachineApplicable),
                diag_with_fix(Span::new(f, 6, 9), "D", Applicability::MaybeIncorrect),
            ]
        };
        let first = FixSet::collect(&mk(), FixHints::All);
        let second = FixSet::collect(&mk(), FixHints::All);
        let key = |s: &FixSet<'_>| {
            s.iter()
                .map(|e| {
                    (
                        e.span.start_as_usize(),
                        e.span.end_as_usize(),
                        e.replacement.to_string(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(key(&first), key(&second), "collection is not deterministic");
        assert_eq!(first.dropped(), second.dropped());
    }

    /// `dropped` is batch-wide even though resolution is per file group: one conflict in each of two
    /// files must report two discards and keep two edits.
    #[test]
    fn dropped_spans_every_file_group() {
        let f1 = FileId::from_raw(FileId::FIRST_REAL);
        let f2 = FileId::from_raw(FileId::FIRST_REAL + 1);
        let set = FixSet::collect(
            &[
                diag_with_fix(
                    Span::new(f1, 0, 4),
                    "AAAA",
                    Applicability::MachineApplicable,
                ),
                diag_with_fix(
                    Span::new(f1, 2, 6),
                    "BBBB",
                    Applicability::MachineApplicable,
                ),
                diag_with_fix(
                    Span::new(f2, 0, 4),
                    "CCCC",
                    Applicability::MachineApplicable,
                ),
                diag_with_fix(
                    Span::new(f2, 2, 6),
                    "DDDD",
                    Applicability::MachineApplicable,
                ),
            ],
            FixHints::Auto,
        );
        assert_eq!(set.len(), 2, "one survivor per file");
        assert_eq!(set.dropped(), 2, "both groups must contribute");
    }

    /// The staleness guard can only compare the text it is *handed* with the hash the caller
    /// captured; passing the collection buffer is a tautology.  This pins that limitation so the doc
    /// ("`source` must be a fresh read") cannot be silently overclaimed again.
    #[test]
    fn reusing_the_collection_buffer_makes_the_guard_a_no_op() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 3),
                "XXX",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let hash = crate::diagnostics::content_hash_of(src.as_bytes());
        assert!(
            set.apply_for_file_if_unchanged(src, f, hash).is_some(),
            "the collection buffer always matches its own hash: the guard is a no-op by design"
        );
    }

    /// Equal `\r`/`\n` counts do **not** mean CRLF: a stray CR cancels a lone LF.  Misclassifying here
    /// would rewrite the replacement's newlines inside an LF file, which is the harmful direction.
    #[test]
    fn an_lf_file_with_a_stray_cr_is_not_treated_as_crlf() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        // `\r\n` at 1..3, a lone `\r` at 4, a lone `\n` at 6: the counts **tie** (2 and 2) while only
        // one LF is the second half of a CRLF — exactly the shape the old count-only rule
        // misclassified.
        let src = "a\r\nb\rc\n";
        let lf = src.bytes().filter(|b| *b == b'\n').count();
        let cr = src.bytes().filter(|b| *b == b'\r').count();
        assert_eq!(lf, cr, "the fixture must defeat the old count-only rule");
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 1),
                "x\ny",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        assert_eq!(
            set.apply_for_file(src, f),
            "x\ny\r\nb\rc\n",
            "a bare-newline replacement must stay as authored: this is not a CRLF file"
        );
    }

    /// A genuine CRLF file is still classified correctly by the pair-counting rule.
    #[test]
    fn a_real_crlf_file_is_still_detected() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "a\r\nb\r\n";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 3, 4),
                "x\ny",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        assert_eq!(set.apply_for_file(src, f), "a\r\nx\r\ny\r\n");
    }

    /// An atomic group applies **every** part or none.
    ///
    /// This is the capability the single-span model could not express: `foo.bar` → `a.b` is one fix
    /// with two coordinates, and applying only one of them is the partial-application failure mode
    /// that still looks plausible in the output.
    #[test]
    fn a_grouped_suggestion_applies_all_parts() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "foo.bar";
        let sug = Suggestion::grouped(
            "rename both",
            Applicability::MachineApplicable,
            SuggestionStyle::ShowAlways,
            [
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 3),
                    replacement: "a".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 4, 7),
                    replacement: "b".into(),
                },
            ],
        );
        let diag = Diagnostic::error("m").with_suggestions(vec![sug]);
        let set = FixSet::collect(&[diag], FixHints::Auto);
        assert_eq!(set.len(), 2, "both parts are collected");
        assert_eq!(set.dropped(), 0);
        assert_eq!(set.apply_for_file(src, f), "a.b");
    }

    /// A group blocked by an already-accepted group contributes **no** edits at all.
    ///
    /// One accepted part plus one discarded part would be exactly the unsound outcome; the count
    /// assertion is what distinguishes "the group was skipped" from "its first part slipped through".
    #[test]
    fn a_blocked_group_contributes_no_edits() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let first = Suggestion::grouped(
            "g1",
            Applicability::MachineApplicable,
            SuggestionStyle::ShowAlways,
            [
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 2),
                    replacement: "XX".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 4, 6),
                    replacement: "YY".into(),
                },
            ],
        );
        // Overlaps g1's first part, so g1 has already claimed 0..2.
        let second = Suggestion::grouped(
            "g2",
            Applicability::MachineApplicable,
            SuggestionStyle::ShowAlways,
            [
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 1, 3),
                    replacement: "ZZ".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 4, 5),
                    replacement: "W".into(),
                },
            ],
        );
        let set = FixSet::collect(
            &[
                Diagnostic::error("a").with_suggestions(vec![first]),
                Diagnostic::error("b").with_suggestions(vec![second]),
            ],
            FixHints::Auto,
        );
        assert_eq!(set.len(), 2, "only the first group survives");
        assert_eq!(
            set.dropped(),
            2,
            "both parts of the blocked group are discarded"
        );
        assert_eq!(set.apply_for_file(src, f), "XXcdYY");
    }

    /// A single conflicting with an accepted group is dropped before the DP (the disclosed
    /// suboptimality: groups win on determinism, not on weight).
    #[test]
    fn an_accepted_group_beats_a_single_it_overlaps() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let group = Suggestion::grouped(
            "g",
            Applicability::MachineApplicable,
            SuggestionStyle::ShowAlways,
            [
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 0, 2),
                    replacement: "XX".into(),
                },
                crate::diagnostics::SuggestionPart {
                    span: Span::new(f, 4, 6),
                    replacement: "YY".into(),
                },
            ],
        );
        let single = diag_with_fix(Span::new(f, 1, 3), "ZZ", Applicability::MachineApplicable);
        let set = FixSet::collect(
            &[Diagnostic::error("a").with_suggestions(vec![group]), single],
            FixHints::Auto,
        );
        assert_eq!(set.len(), 2, "the group's two parts");
        assert_eq!(set.dropped(), 1, "the overlapping single is dropped");
        assert_eq!(set.apply_for_file(src, f), "XXcdYY");
    }

    /// A fix that verifies is applied and reported clean.
    #[test]
    fn verified_fix_accepts_a_clean_rewrite() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 3),
                "XXX",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let out = apply_verified_with(&set, src, f, |_text| Ok(()));
        assert_eq!(out.text, "XXXdef");
        assert_eq!(out.applied, 1);
        assert!(out.is_clean());
    }

    /// A fix whose result fails verification is **rolled back**, and the report says what happened,
    /// the likely cause and what to do next.
    #[test]
    fn verified_fix_rolls_back_a_bad_fix_and_explains() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 3),
                "BAD",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let out = apply_verified_with(&set, src, f, |text| {
            if text.contains("BAD") {
                Err("unexpected token `BAD`, expected an expression".to_string())
            } else {
                Ok(())
            }
        });
        assert_eq!(out.text, src, "a rejected fix must not be written back");
        assert!(
            matches!(out.text, Cow::Borrowed(_)),
            "the source is borrowed"
        );
        assert_eq!(out.applied, 0);
        assert!(!out.is_clean());
        let rej = &out.rejected[0];
        assert!(!rej.unattributable, "the culprit was isolated");
        assert_eq!(rej.span.start_as_usize(), 0);
        assert_eq!(rej.span.end_as_usize(), 3);
        // The report is usable as-is: it names a cause and an action.
        assert!(
            rej.likely_cause().contains("does not parse"),
            "cause was {:?}",
            rej.likely_cause()
        );
        assert!(rej.advice().contains("inspect"));
        let rendered = rej.to_string();
        assert!(rendered.contains("likely cause:") && rendered.contains("what to do:"));
    }

    /// Only the guilty unit is reverted; the good ones survive in one pass.
    #[test]
    fn verified_fix_reverts_only_the_guilty_unit() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "aa bb";
        let good = diag_with_fix(Span::new(f, 0, 2), "XX", Applicability::MachineApplicable);
        let bad = diag_with_fix(Span::new(f, 3, 5), "BAD", Applicability::MachineApplicable);
        let set = FixSet::collect(&[good, bad], FixHints::Auto);
        assert_eq!(set.len(), 2);
        let out = apply_verified_with(&set, src, f, |text| {
            if text.contains("BAD") {
                Err("unknown identifier `BAD`".to_string())
            } else {
                Ok(())
            }
        });
        assert_eq!(
            out.text, "XX bb",
            "the good fix stays, the bad one is undone"
        );
        assert_eq!(out.applied, 1);
        assert_eq!(out.rejected.len(), 1);
        assert!(!out.rejected[0].unattributable);
        assert!(
            out.rejected[0]
                .likely_cause()
                .contains("referenced elsewhere"),
            "cause was {:?}",
            out.rejected[0].likely_cause()
        );
    }

    /// A baseline that already fails verification blames no fix: nothing is applied and the rejection
    /// says the rejection is about the file, not the fix.
    #[test]
    fn verified_fix_refuses_when_the_baseline_fails() {
        let f = FileId::from_raw(FileId::FIRST_REAL);
        let src = "abcdef";
        let set = FixSet::collect(
            &[diag_with_fix(
                Span::new(f, 0, 3),
                "XXX",
                Applicability::MachineApplicable,
            )],
            FixHints::Auto,
        );
        let out = apply_verified_with(&set, src, f, |_| Err("expected `;`, found `}`".to_string()));
        assert_eq!(out.text, src);
        assert_eq!(out.applied, 0);
        assert!(out.rejected.iter().all(|r| r.unattributable));
        assert!(
            out.rejected[0].likely_cause().contains("before the fix"),
            "cause was {:?}",
            out.rejected[0].likely_cause()
        );
    }

    /// `apply_for_file` filters per file; a file with no edits borrows the
    /// source, and per-file buffers never see foreign-file offsets.
    #[test]
    fn apply_for_file_filters_by_file_and_borrows_when_untouched() {
        let f1 = FileId::from_raw(FileId::FIRST_REAL);
        let f2 = FileId::from_raw(FileId::FIRST_REAL + 1);
        let mk = |file, start, end, rep: &'static str| crate::diagnostics::Suggestion {
            message: "fix".into(),
            applicability: Applicability::MachineApplicable,
            style: SuggestionStyle::ShowAlways,
            parts: vec![crate::diagnostics::SuggestionPart {
                span: Span::new(file, start, end),
                replacement: rep.into(),
            }]
            .into_boxed_slice(),
        };
        let d1 = Diagnostic::error("a").with_suggestions(vec![mk(f1, 0, 3, "XXX")]);
        let d2 = Diagnostic::error("b").with_suggestions(vec![mk(f2, 0, 3, "YYY")]);
        let set = FixSet::collect(&[d1, d2], FixHints::Auto);
        assert_eq!(set.len(), 2);
        // f1's buffer gets only f1's edit (the old clone-and-filter
        // behaviour, minus the allocation).
        assert_eq!(set.apply_for_file("abcdef", f1), "XXXdef");
        assert_eq!(set.apply_for_file("abcdef", f2), "YYYdef");
        // f3 has no edits: borrow, no copy.
        let out = set.apply_for_file("abcdef", FileId::DUMMY);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out, "abcdef");
    }
}
