use super::{Diagnostic, EmissionGuarantee};
use crate::diagnostics::emitter::Emitter;
use crate::diagnostics::render::Renderer;
use crate::diagnostics::sink::MakeSink;
use crate::smallvec::SmallVec;
use std::borrow::Cow;
use std::io;

/// Prefix of the release-mode "internal bug" line.
///
/// Named so a test can pin it: this string is written precisely when an
/// invariant already broke, so a garbled prefix is the least affordable kind of
/// typo.  (It can be misread as a truncated `component:` — the crate *is*
/// `ponent`, and no `component:` spelling exists anywhere in the tree; this pin
/// makes that distinction checkable instead of arguable.)
const INTERNAL_BUG_PREFIX: &str = "ponent: internal bug: ";

/// Global diagnostic context, analogous to rustc's `DiagCtxt`.
///
/// Collects diagnostics and provides utilities for error aggregation.
/// Inspired by Lean 4's `MessageLog`, diagnostics are kept in a single
/// `Vec` partitioned by a `reported_len` index:
///
/// ```text
/// diags: [ reported (0..reported_len) | unreported (reported_len..) ]
/// ```
///
/// - **`unreported`** — fresh diagnostics that have not yet been flushed to
///   the output.  New diagnostics via [`push`](Self::push) always land here
///   (appended to the tail).
/// - **`reported`**  — diagnostics that have already been emitted or
///   checkpointed (e.g. saved to a snapshot for incremental compilation).
///
/// This layout makes [`mark_all_reported`](Self::mark_all_reported) a single
/// index update.  [`into_inner`](Self::into_inner) moves the `SmallVec` out
/// without an `extend` pass, but note that `SmallVec::into_vec` still
/// allocates and copies when the diagnostics are inline (the zero/one-diag
/// case) — the claim is "no per-element move through an intermediate
/// `extend`", not "no allocation".  [`into_iter`](Self::into_iter) is the
/// genuinely zero-cost consuming path (it reuses the inline buffer).
/// [`drain_unreported`](Self::drain_unreported) is one in-place `SmallVec`
/// drain plus one allocation for the returned `Vec`.
///
/// `'src` is the lifetime of the source buffer the contained diagnostics may
/// borrow (see [`Diagnostic`]).
/// Bounded `Debug`: the tallies, never the diagnostics.
///
/// `Diagnostic`'s derived `Debug` includes `source: Option<&'src str>` — the **full borrowed source
/// text** — and `DiagCtxt` is the aggregation point, so a derived impl here dumped
/// `O(diagnostics × source_len)` into whatever `{:?}` fired (a panic hook is exactly where that
/// happens by accident).  `sink.rs` already writes size-reporting `Debug` impls for the same
/// reason; this is the one aggregation point that was still derived.
impl std::fmt::Debug for DiagCtxt<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiagCtxt")
            .field("diagnostics", &self.diags.len())
            .field("reported", &self.reported_len)
            .field("humanized", &self.emit_frontier.humanized())
            .field("emit_seen", &self.emit_frontier.seen())
            .field("errors", &self.errors)
            .field("warnings", &self.warnings)
            .field("unreported_errors", &self.unreported_errors)
            .field("unreported_warnings", &self.unreported_warnings)
            .field("reported_errors", &self.reported_errors)
            .field("reported_warnings", &self.reported_warnings)
            .field("suppressed_warnings", &self.suppressed_warnings)
            .field("internal_bugs", &self.internal_bugs)
            .field("can_emit_warnings", &self.can_emit_warnings)
            .field("verdict_scratch", &self.verdict_scratch.len())
            .finish_non_exhaustive()
    }
}

/// Provenance of the processed-for-emit frontier.
///
/// The frontier records which diagnostics a filter *dropped*, so it is meaningful only relative
/// to the filter that produced it.  Ownership is an explicit state, not a `u64::MAX` sentinel:
/// `Unclaimed` covers a fresh/cleared frontier and one advanced by a caller-supplied predicate
/// (no emitter involved), and `Filter(e)` means the recorded drops are that emitter's verdicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrontierOwner {
    Unclaimed,
    Filter(u64),
}

/// The processed-for-emit frontier as an explicit state machine.
///
/// States and transitions:
///
/// * `Unclaimed` — no filter owns `seen`; the next emit must re-derive it from `humanized`.
/// * `Filter(e)` — `seen` was computed under emitter filter epoch `e`; a same-epoch emit may
///   trust it in O(1), any other epoch must reset to `humanized`.
///
/// `seen` is `diags[0..seen]`: processed (humanized-and-kept, or deliberately dropped).
/// `dropped_unhumanized` records that a drop below `seen` was never materialized.
///
/// Invariants, asserted at the transitions:
/// * `humanized <= seen <= diags.len()` (the caller supplies `humanized`/`len`)
/// * `dropped_unhumanized` is meaningful only while `humanized < len`
/// * advancing `seen` under a caller predicate leaves the owner `Unclaimed`
#[derive(Clone, Debug)]
struct EmitFrontier {
    seen: usize,
    /// `diags[0..humanized]` is humanized.
    ///
    /// Monotone in every mutator that *appends* (`push`/`extend`), and adjusted
    /// only when a mutator removes elements from somewhere other than the tail.
    /// It lives here so the three cursors over one vector (`humanized`, `seen`,
    /// `len`) share one owner and one validator; it used to be a bare field
    /// maintained at eight sites, which is the shape that produced the recorded
    /// `drain_unreported` release panic.  Sound because `humanize` is idempotent:
    /// a stale-low value only re-humanizes.
    humanized: usize,
    owner: FrontierOwner,
    dropped_unhumanized: bool,
}

impl EmitFrontier {
    const fn fresh() -> Self {
        Self {
            seen: 0,
            humanized: 0,
            owner: FrontierOwner::Unclaimed,
            dropped_unhumanized: false,
        }
    }

    #[inline]
    fn seen(&self) -> usize {
        self.seen
    }

    #[inline]
    fn humanized(&self) -> usize {
        self.humanized
    }

    #[inline]
    fn set_humanized(&mut self, humanized: usize) {
        self.humanized = humanized;
    }

    #[inline]
    fn advance_humanized(&mut self) {
        self.humanized += 1;
    }

    #[inline]
    fn dropped_unhumanized(&self) -> bool {
        self.dropped_unhumanized
    }

    #[inline]
    fn all_processed(&self, len: usize) -> bool {
        self.seen == len
    }

    /// Claim (or keep) the frontier for `epoch`, resetting to `humanized` on a change of owner.
    fn claim(&mut self, epoch: u64) {
        if self.owner != FrontierOwner::Filter(epoch) {
            debug_assert!(self.humanized <= self.seen);
            self.seen = self.humanized;
            self.owner = FrontierOwner::Filter(epoch);
        }
    }

    /// Mark the frontier unattributable: a caller-supplied predicate advanced it, not an emitter.
    fn release(&mut self) {
        self.owner = FrontierOwner::Unclaimed;
    }

    /// Record a completed pass over `[..len]` (humanized-and-kept or dropped).
    fn record_pass(&mut self, len: usize, dropped: bool) {
        debug_assert!(len >= self.seen);
        self.dropped_unhumanized |= dropped;
        self.seen = len;
    }

    /// Every diagnostic is humanized: the frontier reaches the end and no drop can remain.
    fn finish_all(&mut self, len: usize) {
        self.seen = len;
        self.dropped_unhumanized = false;
    }

    /// The contiguous humanized prefix reached the end, so no un-humanized drop can remain.
    fn note_all_humanized(&mut self, len: usize) {
        if self.humanized == len {
            self.dropped_unhumanized = false;
        }
    }

    fn clear(&mut self) {
        *self = Self::fresh();
    }

    fn truncate_to(&mut self, len: usize) {
        self.humanized = self.humanized.min(len);
        self.seen = self.seen.min(len);
        if self.seen == 0 {
            self.dropped_unhumanized = false;
        }
    }

    fn shift_after_prefix_removal(&mut self, removed: usize) {
        self.humanized = self.humanized.saturating_sub(removed);
        self.seen = self.seen.saturating_sub(removed);
        if self.seen == 0 {
            self.dropped_unhumanized = false;
        }
    }

    /// Clear `dropped_unhumanized` when nothing below `seen` is still un-humanized.
    ///
    /// The inspection walks exactly the range the frontiers bound, so the clear is **proven**:
    /// a stale `false` would let a same-epoch emit skip a genuinely un-humanized diagnostic.
    fn recheck<'a>(&mut self, diags: &[Diagnostic<'a>]) {
        debug_assert!(
            self.humanized <= self.seen && self.seen <= diags.len(),
            "frontier order inverted: humanized {} > seen {} > len {}",
            self.humanized,
            self.seen,
            diags.len()
        );
        if self.dropped_unhumanized
            && diags[self.humanized..self.seen]
                .iter()
                .all(|d| d.is_humanized())
        {
            self.dropped_unhumanized = false;
        }
    }
}

/// The admission mask paired with the index base it is aligned to.
///
/// The two used to travel as separate parameters (`Option<&[bool]>` plus a `reported` index), so
/// a caller that built the mask over one range and passed a stale base read a *neighbouring*
/// diagnostic's bit — in bounds, hence no panic, just wrong admission for a budget-suppressed
/// diagnostic.  Binding them makes the alignment a fact of construction rather than a convention
/// repeated at every call site.
struct AdmissionMask<'a> {
    /// Absolute index of `mask[0]`.
    base: usize,
    mask: &'a [bool],
}

impl AdmissionMask<'_> {
    /// Whether the diagnostic at absolute index `global` was admitted.  Callers must have
    /// checked `global >= base`; indices below it belong to the already-reported prefix.
    #[inline]
    fn admits(&self, global: usize) -> bool {
        self.mask[global - self.base]
    }
}

pub struct DiagCtxt<'src> {
    /// `[reported (0..reported_len) | unreported (reported_len..)]`.
    ///
    /// Inline capacity 2 carries the overwhelmingly common "zero or one
    /// diagnostic per unit" batch on the stack, so constructing a context no
    /// longer heap-allocates up front. `Diagnostic` is large, so the inline
    /// store is kept at 2 rather than widened.
    diags: SmallVec<[Diagnostic<'src>; 2]>,
    reported_len: usize,
    /// Reusable verdict buffer for [`Self::emit`]'s filtered path.
    ///
    /// A fresh `Vec` per filtered emit was one allocation on the LSP per-publish path; the buffer
    /// keeps its capacity across emits and is emptied on every use.  It is taken out for the
    /// duration of an emit (the humanize pass needs `&mut self`), so the field is empty while a
    /// reentrant borrow would be observed — a reentrant emit is already impossible (`EmitInFlight`).
    verdict_scratch: Vec<crate::diagnostics::FilterVerdict>,
    /// How far emission has processed the vector, and which filter owns that frontier — see
    /// [`EmitFrontier`] for the states, transitions and invariants.
    emit_frontier: EmitFrontier,
    /// Debug only: the length at which [`Self::recount_derived_state`] last ran.
    ///
    /// The power-of-two sample assumes each emit *grows* the vector.  It does not
    /// have to: an emit the caller retries, or an external checkpoint consumer
    /// draining and re-arming, re-enters at the same size, which would re-run the
    /// O(n) recount per retry (an O(k·n) debug cliff).
    #[cfg(debug_assertions)]
    last_recounted_len: usize,
    /// If false, warning-level diagnostics are suppressed.
    /// Push-time gate: when `false`, warning-level diagnostics pushed
    /// *afterwards* are suppressed at `push` (returning a suppressed
    /// [`EmissionGuarantee`]).  This is a "build started, warnings disabled"
    /// compile-time flag: diagnostics already pushed before the flag was
    /// cleared remain in the context and are emitted by `emit`/`emit_all_iter`
    /// regardless.  Setting the flag back to `true` re-enables subsequent
    /// pushes but does not retroactively restore anything.
    can_emit_warnings: bool,
    /// Push-time severity tally over *all* entries (reported + unreported).
    /// `has_errors`, `error_count`, `warning_count`, `summary` and `check`
    /// used to scan every `Diagnostic` per call (`check` runs once per
    /// module), so the tally makes them O(1).  Mutators that add, remove or
    /// change severity must update it; `summary` cross-checks it in debug.
    errors: usize,
    warnings: usize,
    /// Errors in the unreported suffix; kept in lockstep with `errors` so
    /// `has_unreported_errors` is O(1) on the per-module path.
    unreported_errors: usize,
    /// Warnings in the unreported suffix — the symmetric counter that lets
    /// `warnings_to_infos` and `for_each_warning` gate and skip the reported
    /// prefix in O(1) instead of scanning the suffix to find out.
    unreported_warnings: usize,
    /// Severity tallies of the **reported** prefix (`0..reported_len`).
    ///
    /// The emitter only ever receives `&mut diags[reported_len..]`, so the
    /// prefix cannot change behind a recount's back; keeping its tallies lets
    /// [`Self::recount_derived_state`] scan only the unreported suffix instead
    /// of the whole vector after every emit (O(n) → O(suffix), O(n²) → O(n)
    /// over a context's lifetime).  Invariant:
    /// `errors == reported_errors + unreported_errors` (same for warnings).
    reported_errors: usize,
    reported_warnings: usize,
    /// Warnings dropped by the [`Self::set_can_emit_warnings`] gate.
    ///
    /// Monotone and *not* derivable from `diags` (a suppressed diagnostic is
    /// never stored), so no recount can or may recompute it.  Surfaced so a
    /// caller can print "N warnings suppressed" instead of losing them
    /// silently.
    suppressed_warnings: usize,
    /// Internal invariant violations reported (never panicked) at the emission
    /// boundary — currently the "diagnostic reached emission without a source"
    /// audit.  Counted so tests can assert exactly-once without parsing stderr;
    /// like `suppressed_warnings` it is monotone and never reset by `clear`.
    internal_bugs: usize,
    /// "Some diagnostic in the *reported prefix* may lack a source."
    ///
    /// Two flags rather than one: the audit scans only the unreported suffix, so
    /// a single flag could not be cleared on a clean suffix (a nonempty prefix
    /// was unaudited) and `reported_len > 0` froze it at `true` for the rest of
    /// the context's life — permanently disabling the O(1) gate on exactly the
    /// LSP re-publish loop it exists for.  Each region now carries the exact flag
    /// its own tally describes: `mark_all_reported` transfers suffix→prefix,
    /// prefix removal clears the prefix flag, `attach_source` (a full-vector
    /// patch) clears both.  Staleness remains sound in one direction only: a
    /// stale `true` costs a scan, a stale `false` would skip a real audit.
    may_have_unsourced_prefix: bool,
    /// Same, for the unreported suffix.  Armed by a sourceless `push`, cleared by
    /// a clean suffix audit (which covers exactly that region) and by
    /// `attach_source`.
    may_have_unsourced_suffix: bool,
}

// Manual, not derived: `verdict_scratch` is a private reusable cache, and a derived clone would
// copy its whole ~1-byte-per-diagnostic heap buffer (100 KB at 10⁵) on exactly the
// snapshot/checkpoint use where the clone is silent.  Semantics are unchanged — the scratch is
// empty on every use and regrown on demand.
impl<'src> Clone for DiagCtxt<'src> {
    fn clone(&self) -> Self {
        Self {
            diags: self.diags.clone(),
            reported_len: self.reported_len,
            verdict_scratch: Vec::new(),
            emit_frontier: self.emit_frontier.clone(),
            #[cfg(debug_assertions)]
            last_recounted_len: self.last_recounted_len,
            can_emit_warnings: self.can_emit_warnings,
            errors: self.errors,
            warnings: self.warnings,
            unreported_errors: self.unreported_errors,
            unreported_warnings: self.unreported_warnings,
            reported_errors: self.reported_errors,
            reported_warnings: self.reported_warnings,
            suppressed_warnings: self.suppressed_warnings,
            internal_bugs: self.internal_bugs,
            may_have_unsourced_prefix: self.may_have_unsourced_prefix,
            may_have_unsourced_suffix: self.may_have_unsourced_suffix,
        }
    }
}

// The inline `SmallVec<[Diagnostic; 2]>` is what keeps a zero/one-diagnostic
// context on the stack; fail the build if `DiagCtxt` (or `Diagnostic`) grows
// enough to make that a silent per-context stack cost.
static_assertions::const_assert!(std::mem::size_of::<DiagCtxt<'_>>() <= 1024);

/// One verdict per diagnostic, chunked across `threads` workers when the caller asks for it.
///
/// **Recorded:** a verdict is one byte per diagnostic; a `SlotSet`-style bitset would cut that 8×
/// on 10⁵-diagnostic batches and make the all-kept fast path a word compare.  The blocker is the
/// API: `FilterVerdict` is the public prefiltered-slice type (`emit_all_prefiltered`), so the
/// bit-packing is a versioned change, not an internal one.
///
/// The filter is plain data and `verdict` is a pure `&Diagnostic` read, so the pass is
/// embarrassingly parallel; the parallel branch exists because this was the last serial stage in
/// front of the already-parallel humanize/render pipeline.  `threads == 1` is the reference
/// implementation (`parallel_verdict_computation_matches_the_serial_pass` pins equality).
pub(crate) fn compute_verdicts(
    diags: &[Diagnostic<'_>],
    filter: &crate::diagnostics::DiagFilter,
    threads: usize,
) -> Vec<crate::diagnostics::FilterVerdict> {
    let mut out = Vec::new();
    compute_verdicts_into(diags, filter, threads, &mut out);
    out
}

/// [`compute_verdicts`] into a caller-owned buffer (`emit` reuses its scratch across batches).
pub(crate) fn compute_verdicts_into(
    diags: &[Diagnostic<'_>],
    filter: &crate::diagnostics::DiagFilter,
    threads: usize,
    verdicts: &mut Vec<crate::diagnostics::FilterVerdict>,
) {
    compute_verdicts_by(diags.len(), threads, verdicts, |i| {
        filter.verdict(&diags[i])
    });
}

/// The same pass over `&[&Diagnostic]`, for the direct emitter entry points (`emit_all`'s
/// `Vec<&Diagnostic>` holders).  They used to evaluate the filter **serially** — the identical
/// serial stage in front of the already-parallel humanize/render pipeline that this pass exists to
/// remove, one API boundary away.  One implementation of the parallelism policy, not two.
pub(crate) fn compute_verdicts_refs(
    diags: &[&Diagnostic<'_>],
    filter: &crate::diagnostics::DiagFilter,
    threads: usize,
) -> Vec<crate::diagnostics::FilterVerdict> {
    let mut out = Vec::new();
    compute_verdicts_refs_into(diags, filter, threads, &mut out);
    out
}

/// `&[&Diagnostic]` verdict pass into a caller-owned buffer — the scratch twin of
/// [`compute_verdicts_refs`], for callers that own a reusable `Vec` (the emitter's batch scratch)
/// so a per-publish allocation does not reappear on the direct-emitter path.
pub(crate) fn compute_verdicts_refs_into(
    diags: &[&Diagnostic<'_>],
    filter: &crate::diagnostics::DiagFilter,
    threads: usize,
    out: &mut Vec<crate::diagnostics::FilterVerdict>,
) {
    compute_verdicts_by(diags.len(), threads, out, |i| filter.verdict(diags[i]));
}

/// Worker count for the verdict pass — the single source of truth for BOTH the gate and the
/// worker formula.
///
/// `PARALLEL_VERDICT_MIN` is the *necessary* floor (a smaller batch never amortizes a spawn), not
/// the effective serial cutoff: the cutoff is effectively `2 * PARALLEL_VERDICT_MIN`, because the
/// worker count is `min(host, len / MIN)` and a `len / MIN == 1` result would "parallelize" into a
/// single worker — pure spawn overhead.  Returning `1` there makes the serial outcome explicit
/// instead of relying on `compute_verdicts_by`'s `threads > 1` guard to rediscover it.  Keeping the
/// gate and the formula in one function is what makes the boundary consistent for the next person
/// who tunes the constant.
#[inline]
pub(crate) fn verdict_workers(len: usize) -> usize {
    // A spawn costs ~50 µs/thread and a verdict ~0.2–1 µs/diag, so the break-even for two
    // workers sits around 500–1000 diagnostics.  64 put parallelism at 128 diagnostics, paying
    // 2–8 spawns to save less; 512 keeps the linear worker growth (`len / 512 = 97` at 10⁵,
    // still full host parallelism) while removing the sub-break-even band the LSP per-publish
    // shape lands in.
    const PARALLEL_VERDICT_MIN: usize = 512;
    if len < PARALLEL_VERDICT_MIN {
        return 1;
    }
    let workers = crate::diagnostics::host_parallelism().min(len / PARALLEL_VERDICT_MIN);
    if workers < 2 { 1 } else { workers }
}

/// Shared parallel core: fill `verdicts` for `len` items from `verdict_at`.
///
/// `threads == 1` is the reference implementation; `parallel_verdict_computation_matches_the_serial_pass`
/// pins the parallel branch against it.
fn compute_verdicts_by<F>(
    len: usize,
    threads: usize,
    verdicts: &mut Vec<crate::diagnostics::FilterVerdict>,
    verdict_at: F,
) where
    F: Fn(usize) -> crate::diagnostics::FilterVerdict + Sync,
{
    verdicts.clear();
    // **Recorded (gated micro-optimization):** both the serial loop and the stolen units cover
    // *every* index, so this `KEPT` fill is a redundant second write per element (~100 KB of
    // stores at 10⁵).  Removing it needs `reserve` + `set_len` (unsafe) or a write-through
    // construction; the expected gain is noise against the filter's own `memmem` walk, and the
    // fill doubles as a safe poison value.  Measure with `perf_verdict_pass_batch_shapes` before
    // touching it; if taken, `thread::scope`'s join-before-read keeps the unsafe variant sound.
    verdicts.resize(len, crate::diagnostics::FilterVerdict::KEPT);
    let threads = threads.max(1);
    if threads > 1 && len >= threads {
        // Steal units, not a spawn-per-chunk partition: `div_ceil(len, threads)` produced exactly
        // `threads` chunks and one worker each, so a verdict-heavy chunk (a long message feeding the
        // `memmem` needles, a code matching many `--allow` patterns) still set the wall clock.  Unit
        // size comes from the shared helper so this pass and the humanize pass cannot drift.
        //
        // **Recorded (gated micro-optimization):** the units vector plus its `Mutex` is one small
        // allocation and one lock per pass; a lock-free `AtomicUsize` cursor (`fetch_add` a unit
        // index) would remove both, and the same change would benefit `humanize_slice_parallel`.
        // Take it only if `perf_verdict_pass_batch_shapes` shows the Vec build visible at 10⁵; the
        // serial branch must stay the reference implementation for the equality pin.
        let units = crate::diagnostics::steal_units_mut(verdicts.as_mut_slice());
        let threads = threads.min(units.len()).max(1);
        if threads > 1 {
            let units = std::sync::Mutex::new(units);
            let verdict_at = &verdict_at;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                let mut spawned = 0usize;
                for _ in 0..threads {
                    let units = &units;
                    // `Builder::spawn_scoped`, not `scope.spawn`: the latter panics on an OS
                    // spawn failure, which would kill the entire batch instead of degrading.
                    // Successful workers drain the shared queue to empty; only the zero-spawned
                    // case needs the caller-thread drain below.
                    match std::thread::Builder::new()
                        .spawn_scoped(scope, move || drain_verdict_units(units, verdict_at))
                    {
                        Ok(handle) => {
                            handles.push(handle);
                            spawned += 1;
                        }
                        Err(_) => break,
                    }
                }
                for handle in handles {
                    if let Err(payload) = handle.join() {
                        std::panic::resume_unwind(payload);
                    }
                }
                if spawned == 0 {
                    drain_verdict_units(&units, verdict_at);
                }
            });
            return;
        }
    }
    for (i, v) in verdicts.iter_mut().enumerate() {
        *v = verdict_at(i);
    }
}

fn drain_verdict_units<'a, F>(
    units: &std::sync::Mutex<Vec<(usize, &'a mut [crate::diagnostics::FilterVerdict])>>,
    verdict_at: &F,
) where
    F: Fn(usize) -> crate::diagnostics::FilterVerdict,
{
    loop {
        let claimed = units.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let Some((offset, chunk)) = claimed else {
            break;
        };
        for (i, v) in (offset..offset + chunk.len()).zip(chunk.iter_mut()) {
            *v = verdict_at(i);
        }
    }
}

/// Prototype bitset for the recorded `FilterVerdict` → `VerdictSet` A/B (test/benchmark only).
///
/// One word per 64 diagnostics — 12.5 KB at 10⁵ against 100 KB for the byte slice — with an
/// O(words) `all_kept` fold.  Production adoption stays gated on the numbers printed by
/// `perf_verdict_pass_batch_shapes`: the blocker is the public `emit_all_prefiltered` slice type,
/// so this type is deliberately absent from the production path until that measurement exists.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VerdictSet {
    words: Vec<u64>,
    len: usize,
}

#[cfg(test)]
impl VerdictSet {
    /// `len` verdicts, all `kept` or all not-kept.  Tail bits are masked so `all_kept` and the
    /// per-index reads are exact for a non-multiple-of-64 length.
    pub(crate) fn with_len(len: usize, kept: bool) -> Self {
        let mut set = Self {
            words: vec![if kept { u64::MAX } else { 0 }; len.div_ceil(64)],
            len,
        };
        let rem = len % 64;
        if rem != 0
            && let Some(last) = set.words.last_mut()
        {
            *last &= (1u64 << rem) - 1;
        }
        set
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn keeps(&self, i: usize) -> bool {
        debug_assert!(
            i < self.len,
            "VerdictSet index {i} out of range {}",
            self.len
        );
        (self.words[i / 64] >> (i % 64)) & 1 == 1
    }

    pub(crate) fn set(&mut self, i: usize, keeps: bool) {
        debug_assert!(
            i < self.len,
            "VerdictSet index {i} out of range {}",
            self.len
        );
        let (word, bit) = (i / 64, 1u64 << (i % 64));
        if keeps {
            self.words[word] |= bit;
        } else {
            self.words[word] &= !bit;
        }
    }

    /// O(words) all-kept fold — the fast path the byte slice cannot express without a scan.
    pub(crate) fn all_kept(&self) -> bool {
        self.words.iter().enumerate().all(|(w, word)| {
            let rem = self.len.saturating_sub(w * 64).min(64);
            let mask = if rem == 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
            *word == mask
        })
    }
}

impl<'src> DiagCtxt<'src> {
    /// Enable/disable warning emission for **subsequent** pushes.
    /// Push-time gate: diagnostics already pushed are unaffected, and
    /// re-enabling does not restore suppressed ones. Encapsulated behind a
    /// setter so a future invariant (e.g. forbidding mid-emit toggles) can be
    /// added without a breaking field change.
    pub fn set_can_emit_warnings(&mut self, enabled: bool) {
        self.can_emit_warnings = enabled;
    }

    #[must_use]
    pub fn can_emit_warnings(&self) -> bool {
        self.can_emit_warnings
    }
    pub fn new() -> Self {
        DiagCtxt {
            diags: SmallVec::new(),
            reported_len: 0,
            verdict_scratch: Vec::new(),
            emit_frontier: EmitFrontier::fresh(),
            #[cfg(debug_assertions)]
            last_recounted_len: 0,
            may_have_unsourced_prefix: false,
            may_have_unsourced_suffix: false,
            can_emit_warnings: true,
            errors: 0,
            warnings: 0,
            unreported_errors: 0,
            unreported_warnings: 0,
            reported_errors: 0,
            reported_warnings: 0,
            suppressed_warnings: 0,
            internal_bugs: 0,
        }
    }

    /// Push a diagnostic into `unreported` and return an `EmissionGuarantee`
    /// proving the diagnostic was recorded (inspired by rustc's `ErrorGuaranteed`).
    pub fn push(&mut self, diag: Diagnostic<'src>) -> EmissionGuarantee {
        // Gate first, and only on `Warning`: a suppressed diagnostic must never
        // reach the counters.  The gate stays ahead of the counting so a
        // suppressed warning cannot be counted twice.
        if diag.is_warning() && !self.can_emit_warnings {
            // Count before dropping: the suppressed diagnostic never enters
            // `diags`, so this is the only record of it.
            self.suppressed_warnings += 1;
            return EmissionGuarantee::suppressed();
        }
        // Counting goes through the *same predicates* as `scan_derived` (the
        // debug oracle), `recount_derived_state`, the truncation scans and
        // `for_each_*`.  The old shape matched `level()` instead, so a
        // level↔predicate divergence biased this one site against the oracle:
        // `summary()` went O(1)-wrong and `check()` could return `Ok` for a
        // context holding an Error, all silently in release.  Now any such
        // divergence biases every site identically and the debug cross-check
        // catches it.  (`is_error()` must keep covering `Fatal`; that bridge is
        // pinned by the assert below and by the tallies' documented contract.)
        if diag.is_error() {
            debug_assert!(
                matches!(
                    diag.level(),
                    super::DiagnosticLevel::Fatal | super::DiagnosticLevel::Error
                ),
                "is_error() must not cover a non-error level"
            );
            self.errors += 1;
            self.unreported_errors += 1;
        } else if diag.is_warning() {
            self.warnings += 1;
            self.unreported_warnings += 1;
        }
        // Conservative marker for `audit_source_attachment`: set when a
        // diagnostic arrives without a source, cleared by `attach_source` (which
        // patches every one).  Staleness only costs a scan, never a missed audit.
        if diag.source().is_none() {
            self.may_have_unsourced_suffix = true;
        }
        self.diags.push(diag);
        EmissionGuarantee::emitted()
    }

    /// Create and push an error diagnostic in one step.
    pub fn error(&mut self, msg: impl Into<Cow<'src, str>>) -> EmissionGuarantee {
        self.push(Diagnostic::error(msg))
    }

    /// Create and push a warning diagnostic in one step.
    pub fn warn(&mut self, msg: impl Into<Cow<'src, str>>) -> EmissionGuarantee {
        self.push(Diagnostic::warning(msg))
    }

    /// Create and push an error with an attached error code.
    pub fn error_with_code(
        &mut self,
        msg: impl Into<Cow<'src, str>>,
        code: &str,
    ) -> EmissionGuarantee {
        let diag = Diagnostic::error(msg).with_code_str(code);
        self.push(diag)
    }

    #[deprecated(note = "use error_with_code")]
    pub fn error_fmt(&mut self, msg: impl Into<Cow<'src, str>>, code: &str) -> EmissionGuarantee {
        self.error_with_code(msg, code)
    }

    /// Extend `unreported` with a batch of diagnostics.
    ///
    /// Every diagnostic goes through [`push`](Self::push), so the
    /// `can_emit_warnings` filter applies to the batch exactly as it does to
    /// single pushes.
    pub fn extend<I: IntoIterator<Item = Diagnostic<'src>>>(&mut self, diags: I) {
        // An honest exact-hint iterator can report `(usize::MAX, Some(usize::MAX))` with pure
        // std iterators, and `Vec::reserve` aborts the process on capacity overflow — before
        // pulling a single item.  The subsystem clamps every other capacity entry point
        // (`MAX_SINK_CAPACITY`, `clamp_io_capacity`), so this one must clamp too; an honest
        // batch past the cap simply grows amortized, exactly like an inexact hint today.
        //
        // Bound **bytes**, not elements: `Diagnostic` is ~392 B, so an element cap of 2²⁰ would
        // commit a ~410 MB spill before pulling an item (the old constant did exactly that, and
        // the clamp test paid it on every run).  16 MiB is ~42 K diagnostics.
        const MAX_BATCH_RESERVE_BYTES: usize = 16 << 20;
        let max_batch_reserve = MAX_BATCH_RESERVE_BYTES / std::mem::size_of::<Diagnostic<'src>>();
        let iter = diags.into_iter();
        // `Vec::extend` would reserve from `size_hint`; the manual `push`
        // loop below must do it explicitly or a batch of N reallocates
        // O(log N) times.  A warning-filtered batch may reserve slightly
        // more than it keeps; that is cheaper than growing repeatedly.
        let (lower, upper) = iter.size_hint();
        // Reserve the hint only when the iterator knows its size exactly.
        // `upper` alone is the *pre-filter* bound for adapters such as
        // `filter`/`filter_map`, so `extend(big.into_iter().filter(..))` would
        // reserve the whole input to keep a handful.  `Vec::extend` uses the
        // lower bound for the same reason; `lower == upper` recovers the exact
        // case (`Vec`, slice, most in-tree iterators) that motivated the
        // reserve.
        //
        // With warnings disabled every `Warning` in the batch is dropped at
        // `push`, so even an exact hint no longer bounds what is kept: reserve
        // nothing rather than capacity the push-time gate empties.
        if self.can_emit_warnings {
            let hint = match (lower, upper) {
                (l, Some(u)) if l == u => u,
                (l, _) => l,
            };
            let hint = hint.min(max_batch_reserve);
            if hint > 0 {
                self.diags.reserve(hint);
            }
            for diag in iter {
                self.push(diag);
            }
            return;
        }
        // Warnings are dropped at `push`, so the pre-filter hint is not a bound on
        // what is kept — but reserving *nothing* makes an all-error batch pay
        // O(log N) reallocations, and that is exactly the batch a
        // warnings-disabled build produces.
        //
        // Shape, stated to match the code (an earlier comment here described the
        // abandoned two-pass collect-and-count version): an iterator cannot be
        // re-scanned, so there is no way to count survivors first without
        // buffering them.  Instead the exact hint `u` is reserved optimistically,
        // the `push` gate drops the warnings, and the slack is returned afterwards
        // — but only when it dominates (see the shrink condition below), because
        // an unconditional `shrink_to_fit` makes a repeatedly mixed batch shrink
        // and regrow on every call.  An **inexact** iterator keeps the
        // reserve-nothing behaviour.
        match (lower, upper) {
            (l, Some(u)) if l == u => {
                // Clamp the optimistic reserve identically to the other branch: an unclamped
                // `reserve(usize::MAX)` aborts before the first item, and the shrink test below
                // must compare against the capacity actually reserved.
                let u = u.min(max_batch_reserve);
                // Reserve the optimistic `u`, let the `push` gate drop warnings,
                // then give the slack back.  The old two-pass shape collected
                // into a temporary `Vec` (u·|Diagnostic| written), counted over it
                // (u·|D| read), then moved the survivors (2·kept·|D|): strictly
                // more traffic at every `kept ≤ u`, and an extra allocation for
                // an all-warning batch, which is the exact batch a
                // warnings-disabled build produces.
                // Only run the reserve/shrink dance when the batch dominates the context: `shrink_to_fit`
                // is global, so a long-lived vector receiving one mostly-warning batch would
                // otherwise pay a full realloc to reserve (moving the prefix) and a second full
                // realloc to shrink it back — per batch.
                if self.diags.len() > u {
                    for diag in iter {
                        self.push(diag);
                    }
                    return;
                }
                self.diags.reserve(u);
                let start_len = self.diags.len();
                for diag in iter {
                    self.push(diag);
                }
                // Give the optimistic slack back only when it dominates: a
                // repeatedly mixed batch would otherwise shrink and regrow every
                // call, resurrecting the reallocation chain the reserve exists to
                // avoid.  An all-warning batch (slack == u) still reclaims it.
                //
                // Measured on the *batch's* survivors, not on `len`: the two
                // differ by whatever reported prefix is already in the vector, and
                // comparing `len` to `u` silently stopped reclaiming once that
                // prefix grew past `u/2` — i.e. exactly in the long-lived
                // warnings-disabled context this dance exists for.
                if (self.diags.len() - start_len) * 2 < u {
                    self.diags.shrink_to_fit();
                }
                // Residual (recorded): a mostly-warning batch against a small pre-existing prefix
                // still pays one reserve (moving the prefix) plus this shrink, because the guard
                // compares only this batch's survivors against `u`.  The alternative (never
                // shrinking) trades that bounded O(prefix) move for a high-water-mark RSS; the
                // current choice favors memory, and the move is the prefix, not the batch.
            }
            _ => {
                for diag in iter {
                    self.push(diag);
                }
            }
        }
    }

    /// Extend from an owned batch, pre-filtering warnings in place.
    ///
    /// The `Vec` case of [`Self::extend`], made explicit: `retain` compacts the
    /// input without a temporary buffer, so the surviving count is exact and the
    /// reserve matches it.  An all-warning batch (what a warnings-disabled build
    /// receives) costs one scan and no allocation for the survivors, and the
    /// warnings it drops are credited to `suppressed_warnings` exactly as the
    /// `push` gate would credit them.
    pub fn extend_from_vec(&mut self, mut diags: Vec<Diagnostic<'src>>) {
        if self.can_emit_warnings {
            let kept = diags.len();
            if kept > 0 {
                self.diags.reserve(kept);
            }
            for diag in diags {
                self.push(diag);
            }
            return;
        }
        // `retain` drops the warnings before `push` can see them, so the
        // suppression tally has to be credited here.  Without this the same batch
        // through `extend` (one `push` per item) reported N suppressed warnings
        // and through this path reported zero — the "N warnings suppressed"
        // surface under-reported by exactly the batch size.
        let before = diags.len();
        diags.retain(|d| !d.is_warning());
        self.suppressed_warnings += before - diags.len();
        let kept = diags.len();
        if kept > 0 {
            self.diags.reserve(kept);
        }
        for diag in diags {
            self.push(diag);
        }
    }

    /// Attach `source` to every diagnostic (reported and unreported) that does
    /// not already carry one.  Called at a producer's boundary so downstream
    /// emitters can render snippets without cloning the source buffer.
    ///
    /// # Provenance lock (write-once)
    ///
    /// The `is_none` guard is not an idempotence optimisation: it is the
    /// provenance lock.  `source` identifies *which file segment* a diagnostic
    /// came from, and a wrong source is structurally undetectable at emission
    /// time (a wrong snippet looks exactly like a right one), so the first
    /// attach must win and later ones must never overwrite it.
    ///
    /// A full scan rather than a remembered frontier: the frontier was a
    /// micro-optimisation that needed a cross-function invariant (below which
    /// index is still unspanned) maintained at every push/truncate/drain/clear
    /// site, and every violation of it silently *dropped* sources instead of
    /// patching them.  With the guard in place a rescan is idempotent, so the
    /// only remaining failure mode — "still without source at emission" — is
    /// covered by the audit in [`Self::emit`].  Measured call count: 4
    /// production sites (two in the checker, two in the resolver), each once
    /// per file.
    pub fn attach_source(&mut self, source: &'src str) {
        if !(self.may_have_unsourced_prefix || self.may_have_unsourced_suffix) {
            // Both `false` means every stored diagnostic is known-sourced: set by
            // two clean audits, a full-vector patch, or a sourced-only batch, and
            // only ever re-armed by a sourceless `push`.  So the common steady
            // state (producer attaches after each push batch) skips the scan.
            return;
        }
        for diag in &mut self.diags {
            if diag.source().is_none() {
                diag.set_source(source);
            }
        }
        // Post-condition: *every* diagnostic in the vector now carries a source
        // (the loop is unconditional over the vector, and an already-sourced one
        // is left alone), so both region flags are clear.  A new sourceless
        // `push` re-arms the suffix flag.
        self.may_have_unsourced_prefix = false;
        self.may_have_unsourced_suffix = false;
    }

    /// Total diagnostics (reported + unreported).
    pub fn len(&self) -> usize {
        self.diags.len()
    }

    /// True when the underlying vector is empty — equivalently, when
    /// [`Self::reported`] and [`Self::unreported`] are both empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.diags.is_empty()
    }

    /// Iterate over all diagnostics (reported first, then unreported).
    #[must_use]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &Diagnostic<'src>> + ExactSizeIterator {
        self.diags.iter()
    }

    /// Humanize only the pending diagnostics `keep` accepts.
    ///
    /// Filtering is a pure predicate over fields that are already set, so it can run
    /// *before* humanization; `emit` used to humanize the whole unreported suffix and let
    /// the emitter drop most of it, so a `-A`/`--only-codes` list or a `max_errors` cap
    /// paid Fluent rendering, label derivation and ~3 allocations per dropped diagnostic.
    ///
    /// The frontier can only advance over a **contiguous** humanized prefix, so a skipped
    /// diagnostic leaves it in place and the next call re-checks the rest — one predicate
    /// per diagnostic, never a second humanization (each survivor also carries its own
    /// `humanized` latch).  The all-kept case, which is every build without filters, takes
    /// the parallel [`Self::humanize_pending`] path unchanged.
    pub fn humanize_pending_for<F>(&mut self, keep: F)
    where
        F: Fn(&Diagnostic<'src>) -> bool + Sync,
    {
        self.humanize_pending_indexed(|d, _| keep(d));
    }

    /// [`Self::humanize_pending_for`] with the filter **verdicts already computed**.
    ///
    /// `verdicts` is aligned to `self.diags[base..]` for a `base` at or below the emit frontier.  The
    /// collector computes the verdicts once and hands the very same values to the emitter's batch
    /// loop ([`Emitter::emit_all_prefiltered`](crate::diagnostics::emitter::Emitter::emit_all_prefiltered)),
    /// so the predicate runs once per diagnostic per emit instead of twice — and, because the value
    /// is a [`FilterVerdict`] rather than a bit on the diagnostic, the two consumers cannot disagree
    /// when the filter changes between emits.
    ///
    /// The frontier check is an `assert!` in every profile: a base past the frontier would index a
    /// verdict for the wrong diagnostic and silently drop a survivor (or render a rejected one).
    pub(crate) fn humanize_pending_for_verdicts(
        &mut self,
        base: usize,
        verdicts: &[crate::diagnostics::FilterVerdict],
    ) {
        self.humanize_pending_ranged(base, verdicts.len(), |j| verdicts[j].keeps(), None);
    }

    /// Humanize `[seen..]` under `keeps_at` (indexed relative to `base`), optionally narrowed by
    /// the `max_errors` pre-pass mask.
    ///
    /// `admitted` is aligned to `[reported..]`; an index below `reported` is never emitted by this
    /// call, so the mask cannot speak for it (and must not: those diagnostics are already in the
    /// reported prefix and are humanized on the filter's verdict alone).
    fn humanize_pending_ranged<F>(
        &mut self,
        base: usize,
        verdict_len: usize,
        keeps_at: F,
        admitted: Option<AdmissionMask<'_>>,
    ) where
        F: Fn(usize) -> bool + Sync,
    {
        let seen = self.emit_frontier.seen();
        assert!(
            base <= seen,
            "verdict base {base} is past the emit frontier {seen}: the verdicts do not cover the pending suffix"
        );
        debug_assert!(
            seen <= self.diags.len(),
            "emit frontier outran the vector ({} > {})",
            seen,
            self.diags.len()
        );
        if self.emit_frontier.all_processed(self.diags.len()) {
            return;
        }
        // The verdict slice **is** the materialization: the old shape copied it into a
        // `SmallVec<bool>` (a second O(n) pass plus an allocation) only because `keep` was an
        // opaque closure.  Here the predicate is a slice read, so the flags buffer disappears.
        debug_assert_eq!(
            seen - base + (self.diags.len() - seen),
            verdict_len,
            "verdicts must cover exactly the pending suffix"
        );
        // One path, not an all-keep fast path: the pre-scan plus the frontier shortcut it saved
        // were two trivial O(pending) passes against a humanize pass costing ~µs per diagnostic —
        // a wash — while its `if !dropped_unhumanized { humanized_len = len }` was *less* correct
        // than the loop below, which advances over every humanized index and therefore heals a
        // stale-low frontier.  A filtered (or budget-suppressed) diagnostic is still never
        // humanized: the pending suffix is sliced from `seen`, so historical drops are untouched.
        let dropped = super::humanize_slice_parallel(&mut self.diags[seen..], |_, i| {
            let global = seen + i;
            keeps_at(global - base)
                && admitted
                    .as_ref()
                    .is_none_or(|m| global < m.base || m.admits(global))
        });
        self.emit_frontier.record_pass(self.diags.len(), dropped);
        // `humanized_len` must stay a contiguous humanized prefix, so advance it only over
        // indices that are humanized *now* — a skipped diagnostic stops it, and
        // `humanize_pending` (inspection) covers the rest from there.
        while self.emit_frontier.humanized() < self.diags.len()
            && self.diags[self.emit_frontier.humanized()].is_humanized()
        {
            self.emit_frontier.advance_humanized();
        }
        // Reaching the end proves every diagnostic is humanized (the loop only stepped over
        // humanized ones), so no drop can remain below the frontier.  This is the recheck's proof
        // made local and free — the loop already paid the reads — and it keeps a stale `true` from
        // forcing every later epoch reset down the slow path for the rest of the context's life.
        self.emit_frontier.note_all_humanized(self.diags.len());
    }

    fn humanize_pending_indexed<F>(&mut self, keep: F)
    where
        F: Fn(&Diagnostic<'src>, usize) -> bool + Sync,
    {
        debug_assert!(
            self.emit_frontier.seen() <= self.diags.len(),
            "emit frontier outran the vector ({} > {})",
            self.emit_frontier.seen(),
            self.diags.len()
        );
        if self.emit_frontier.all_processed(self.diags.len()) {
            return;
        }
        // **One** frontier implementation, and the same parallel verdict pass the emitter uses.
        // This path used to materialize its own `SmallVec<bool>` — a per-call allocation on the
        // public keep-predicate entry point — and carry a second copy of the frontier algebra that
        // could drift from `emit`'s.  The verdicts go into the collector's reusable scratch exactly
        // like `emit` does, and `keep` is still evaluated exactly once per diagnostic.
        let base = self.emit_frontier.seen();
        let pending = self.diags.len() - base;
        let threads = verdict_workers(pending);
        let mut verdicts = std::mem::take(&mut self.verdict_scratch);
        // Accepted trade-off (deliberate, not an oversight): a panic inside the pass below
        // unwinds past the restore at the end of this function, so the scratch capacity is
        // lost for one allocation and the next emit re-grows it.  Correctness is unaffected
        // (the frontier is recorded after the pass, so the next emit re-derives), and panics
        // here are already contained one level up.  A restore guard would have to hold
        // `&mut self.verdict_scratch` across `humanize_pending_for_verdicts(&mut self, ..)`,
        // which the borrow checker forbids without a raw pointer.
        {
            let diags = &self.diags;
            compute_verdicts_by(pending, threads, &mut verdicts, |i| {
                crate::diagnostics::FilterVerdict::from_keep(keep(&diags[base + i], i))
            });
        }
        self.humanize_pending_for_verdicts(base, &verdicts);
        // The frontier now describes verdicts computed under `keep`, not under any emitter's
        // filter, so ownership is released (`Unclaimed`).  The next emit resets to
        // `humanized_len` and re-filters instead of trusting a frontier that latched past a
        // diagnostic *its* filter keeps — the release-silent un-materialized render the owner
        // guard exists to prevent.  Costs nothing when the predicate kept everything
        // (`humanized_len == seen`, reset is a no-op).
        self.emit_frontier.release();
        self.verdict_scratch = verdicts;
    }

    /// Humanize every unreported diagnostic in place.
    ///
    /// Inspection paths (`errors()` / `warnings()` / `for_each_*`) read derived fields
    /// that stay empty on a `*_kind`-built diagnostic until `humanize()` runs.  The
    /// emitter does this itself at its render boundary; call this only when reading
    /// those fields *without* going through an emitter.  Never called by `push` — that
    /// would pay the humanization cost for diagnostics that may never be emitted.
    ///
    /// (This block used to sit above [`Self::humanize_pending_for`], fused with *its*
    /// contract: the `#[test]`-wiring guard in `mod.rs` has no equivalent for docs, so
    /// the load-bearing half — the inspection-path warning and the "never called by
    /// `push`" rule — was documented on the wrong function and this one had none.)
    ///
    /// # `Lang::set` must not run during an in-flight emit
    ///
    /// `Lang` is a process-global atomic and the parallel path below resolves labels in
    /// several threads at once, so a concurrent `Lang::set` yields **per-diagnostic** mixed
    /// languages inside a single emit — strictly worse than the documented "freeze at
    /// humanize time" window.  The emit side therefore has exactly one rule: set the language
    /// *between* emits, never during one.  Deliberately not snapshotted and restored around
    /// the batch, because that would silently revert an intentional mid-batch switch.
    pub fn humanize_pending(&mut self) {
        // Loud instead of silent: a frontier past the end panics on the slice below,
        // but the *other* shape of a stale frontier (it claims a prefix that was never
        // humanized) surfaces only as an empty message at render time — the failure
        // mode this subsystem treats as the worst outcome.
        debug_assert!(
            self.emit_frontier.humanized() <= self.diags.len(),
            "humanization frontier outran the vector ({} > {}) — a mutator forgot to \
             reset it; see `drain_unreported`'s fast path",
            self.emit_frontier.humanized(),
            self.diags.len()
        );
        // Only the un-humanized frontier: see `humanized_len`.  This still covers
        // diagnostics promoted to the reported prefix by `mark_all_reported`
        // without an emit — they stay at indices `>= humanized_len`, so the next
        // call humanizes them (a `*_kind`-built diagnostic in the prefix would
        // otherwise stay un-humanized forever: a debug panic, or an empty message
        // in release, on the very inspection paths this method exists for).
        let pending = &mut self.diags[self.emit_frontier.humanized()..];
        // Humanization is the last serial stage feeding the emitter's *parallel*
        // renderer: at rustc-scale batches (10^5 diagnostics × ~1–5 µs: Fluent message
        // rendering, label derivation, suggestion mapping) that is 0.1–0.5 s of serial
        // work in front of a 4–8× parallel render, i.e. Amdahl's culprit.
        //
        // Sound without any language plumbing: `Lang` is a process-global
        // `AtomicU8` (`i18n::Lang::current`), not a thread-local, so a worker resolves
        // the same locale the caller would.  `Diagnostic: Send` is a compile-time fact
        // here (the emitter's batch path already ships `&mut [Diagnostic]` chunks to
        // workers), the chunks are disjoint `&mut`, and every per-diagnostic cache
        // (`stable_id`'s `AtomicU64`, the humanized latch) is diagnostic-local.
        //
        // The threshold mirrors the emitter's reasoning: a spawn costs ~50 µs, so
        // chunking pays only once the unit count is well past it.  Output is
        // order-independent by construction (each `humanize` touches one diagnostic), so
        // the split cannot change a byte of rendered output.
        // One implementation, shared with the emitter's `&mut` entry points: the threshold, the
        // chunking formula and the cached `available_parallelism` used to exist twice.  The
        // collector keeps every diagnostic, hence the trivial predicate.
        super::humanize_slice_parallel(pending, |_, _| true);
        self.emit_frontier.set_humanized(self.diags.len());
        // Everything is humanized, so it is also processed for emit and no drop can remain.
        self.emit_frontier.finish_all(self.diags.len());
    }

    /// Consume `self` and return all diagnostics (reported, then unreported).
    #[must_use]
    pub fn into_inner(self) -> Vec<Diagnostic<'src>> {
        self.diags.into_vec()
    }

    /// Return true if any diagnostic (reported or unreported) is an error.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.errors > 0
    }

    /// Number of fresh (unreported) diagnostics.
    #[must_use]
    pub fn unreported_len(&self) -> usize {
        debug_assert!(
            self.reported_len <= self.diags.len(),
            "reported_len exceeds diagnostics length"
        );
        self.diags.len().saturating_sub(self.reported_len)
    }

    /// Truncate the unreported list to at most `keep_unreported` items, preserving
    /// the reported prefix.  `keep_unreported` is a *count*, not an absolute
    /// diagnostic index; it is normally obtained from [`Self::unreported_len`].
    /// Clear `dropped_unhumanized` when nothing below the emit frontier is still un-humanized.
    ///
    /// Every mutator that can remove the diagnostic which *armed* the flag used to leave it set, so
    /// every later all-keep emit stayed on the `humanize_pending` slow path ("a stale `true` is safe"
    /// is exactly why nobody noticed).  The inspection walks the range the frontiers already bound,
    /// so the clear is **proven**: a stale `false` would let the fast path skip a genuinely
    /// un-humanized diagnostic.  One home — `truncate_unreported`, `drain_reported` and
    /// `discard_reported` all call it after shifting the cursors, instead of the truncation path
    /// carrying the only copy.
    fn recheck_dropped_unhumanized(&mut self) {
        self.emit_frontier.recheck(&self.diags);
    }

    pub fn truncate_unreported(&mut self, keep_unreported: usize) {
        debug_assert!(
            keep_unreported <= self.unreported_len(),
            "truncate_unreported: stale count {keep_unreported} > {}",
            self.unreported_len()
        );
        // Clamp a stale count in release.  Without this, `reported_len + keep`
        // lands past the end, nothing is truncated, and the caller believes the
        // rollback happened.
        let keep_unreported = keep_unreported.min(self.unreported_len());
        let keep = self.reported_len.saturating_add(keep_unreported);
        if keep_unreported == 0 && keep < self.diags.len() {
            // Dropping the whole unreported suffix is the common checkpoint
            // discard, and the tallies already hold exactly its counts, so the
            // per-diagnostic subtraction is dead work.
            self.errors = self.errors.saturating_sub(self.unreported_errors);
            self.warnings = self.warnings.saturating_sub(self.unreported_warnings);
            self.unreported_errors = 0;
            self.unreported_warnings = 0;
            self.diags.truncate(keep);
        } else if keep < self.diags.len() {
            // Scan whichever side is smaller.  "Roll back one diagnostic" keeps
            // almost the whole suffix, so scanning the truncated tail would cost
            // O(suffix) for one subtraction; scanning the kept remainder and
            // deriving `truncated = totals - kept` is O(1) there.  Both branches
            // use the same predicates, so the partition is consistent.
            let truncated = self.diags.len() - keep;
            if truncated <= keep_unreported {
                for d in &self.diags[keep..] {
                    if d.is_error() {
                        self.errors = self.errors.saturating_sub(1);
                        self.unreported_errors = self.unreported_errors.saturating_sub(1);
                    } else if d.is_warning() {
                        self.warnings = self.warnings.saturating_sub(1);
                        self.unreported_warnings = self.unreported_warnings.saturating_sub(1);
                    }
                }
            } else {
                let mut kept_errors = 0usize;
                let mut kept_warnings = 0usize;
                for d in &self.diags[self.reported_len..keep] {
                    if d.is_error() {
                        kept_errors += 1;
                    } else if d.is_warning() {
                        kept_warnings += 1;
                    }
                }
                self.errors = self
                    .errors
                    .saturating_sub(self.unreported_errors.saturating_sub(kept_errors));
                self.warnings = self
                    .warnings
                    .saturating_sub(self.unreported_warnings.saturating_sub(kept_warnings));
                self.unreported_errors = kept_errors;
                self.unreported_warnings = kept_warnings;
            }
            self.diags.truncate(keep);
        }
        self.emit_frontier.truncate_to(self.diags.len());
        self.recheck_dropped_unhumanized();
        if self.diags.len() == self.reported_len {
            // `keep` truncated all the way to the partition: the suffix is empty,
            // so its flag cannot be true any more.
            self.may_have_unsourced_suffix = false;
        }
        self.refresh_unsourced_flag();
    }

    /// Reset diagnostic data but **preserve** `can_emit_warnings`, which is
    /// configuration rather than data.
    /// Clear the conservative unsourced marker when the vector is empty.
    ///
    /// "Empty ⇒ no diagnostic can be missing a source" is the same argument
    /// `clear` documents, but only `clear` applied it: draining or truncating to
    /// empty left the flag set, so the next `emit` paid an O(suffix) audit and
    /// `attach_source` lost its O(1) fast path.  Called at the end of every
    /// mutator; the `is_empty` test encodes exactly the difference between "the
    /// region that could be unsourced is gone" (clear) and "a region that could
    /// be unsourced remains" (do not clear).
    #[inline]
    fn refresh_unsourced_flag(&mut self) {
        if self.diags.is_empty() {
            self.may_have_unsourced_prefix = false;
            self.may_have_unsourced_suffix = false;
        }
    }

    pub fn clear(&mut self) {
        self.diags.clear();
        self.reported_len = 0;
        self.emit_frontier.clear();
        self.errors = 0;
        self.warnings = 0;
        self.unreported_errors = 0;
        self.unreported_warnings = 0;
        self.reported_errors = 0;
        self.reported_warnings = 0;
        // Derived state: the vector is empty, so "some diagnostic may lack a
        // source" is provably false for both regions.
        self.may_have_unsourced_prefix = false;
        self.may_have_unsourced_suffix = false;
        // `suppressed_warnings` is deliberately NOT reset: it is a
        // session-lifetime observation, not derived state.
        #[cfg(debug_assertions)]
        {
            // The sampled-recount oracle fires at power-of-two lengths *different
            // from the last recounted one*; after a `clear` a refill to a previously
            // recounted length would silently skip its sample.
            self.last_recounted_len = 0;
        }
    }

    /// Emit all unreported diagnostics via the given emitter.
    ///
    /// The reported/unreported partition advances only after the emitter
    /// has fully succeeded, so a failed emission leaves the diagnostics
    /// unreported for a later retry.  Note the retry re-renders from the
    /// start of the batch: any output the failed attempt already flushed
    /// (a partial write to a fallible sink) WILL be emitted again —
    /// callers whose sinks can partially flush should tolerate that, not
    /// assume exactly-once output.
    /// **Framing policy.**  When nothing is unreported this returns `Ok(())` without touching the
    /// sink: no `begin`/`end`, no document.  `crate::diagnostics::emit_collector` (the batch
    /// convenience) keeps its always-emit-a-document contract explicitly, so a machine consumer of
    /// that surface distinguishes "nothing new" from "empty publish" by which entry point it used.
    pub fn emit<R: Renderer, M: MakeSink>(
        &mut self,
        emitter: &mut Emitter<R, M>,
    ) -> io::Result<()> {
        debug_assert!(
            self.reported_len <= self.diags.len(),
            "reported_len desynchronized from the diagnostic vector"
        );
        if self.reported_len == self.diags.len() {
            return Ok(());
        }
        self.audit_source_attachment();
        // §3.1: the mutation channel is closed by the *type*, not by an
        // observation.  `DiagCtxt` humanizes at the boundary (the emitter's batch
        // paths take `&Diagnostic`, since every `Renderer::render_into` already
        // does), so nothing downstream can change a severity — the pre/post
        // `scan_derived` pair that existed only to detect such a change, and the
        // `HumanizeOnly` wrapper that tried to restrict it, are both gone.  In
        // release the guarantee used to be "trust"; now it is the borrow checker.
        // Bind the drop-cache to the filter instance that produced it: a different emitter means a
        // different predicate, and a frontier that latched past a diagnostic *this* filter keeps
        // would skip humanizing it.  `claim` is the whole transition: same owner keeps the O(1)
        // path, any other owner (including `Unclaimed`) resets to `humanized_len`.
        self.emit_frontier.claim(emitter.filter_epoch());
        // Filter first, then humanize: the emitter drops diagnostics the filter rejects,
        // and humanizing those was the largest avoidable cost in this path.
        // **One** predicate evaluation per diagnostic per emit: the verdicts feed both consumers —
        // this humanize pass (so a rejected diagnostic pays no Fluent render) and the emitter's batch
        // loop (which otherwise re-ran `matches` for every diagnostic it had just seen rejected).
        // `FilterVerdict` is the type-level version of that promise; a `pre_filtered` bit on the
        // diagnostic was rejected precisely because it can outlive the filter it was computed from.
        // `base` is the min of both frontiers so the verdict slice stays aligned with what the
        // emitter can index.  **Recorded (accepted):** the `[base..reported)` part of the window is
        // never emitted, so its verdicts are only slice alignment + flag bookkeeping — O(reported −
        // base) evaluations once per checkpoint→emit transition.  The refinement (verdicts over
        // `[reported..]` plus a keep-everything humanize of `[seen..reported)`) buys a second
        // humanize call and a second alignment convention for a rare shape; the single aligned path
        // is worth more than the saved evaluations.
        //
        // **Recorded (rejected-leaning):** reusing the `[base..len]` verdicts on a failed emit's
        // retry (a `mut_epoch` bumped by every mutator, matched together with base/len/filter
        // epoch) would skip the filter pass, but it is a cross-invariant maintained at every
        // mutation site — and `augment_last_diagnostic`-style field writes make "unchanged"
        // expensive to prove.  Retry frequency does not justify that invalidation surface.
        let base = self.emit_frontier.seen().min(self.reported_len);
        // Scoped borrow: `verdicts` is fully materialized before `emit_all_prefiltered` needs
        // `&mut emitter` (the same pattern `emit_collector` uses).  Cloning the filter here
        // allocated a bitset, two string sets and the `memmem` finder needles on every emit —
        // the LSP per-publish path is exactly where those needles make the clone expensive.
        let filter_empty = emitter.filter().is_empty();
        let verdicts: Vec<crate::diagnostics::FilterVerdict> = if filter_empty {
            // No predicate: skip the per-diagnostic evaluation and the one-byte-per-diagnostic
            // verdict slice entirely; the emitter supplies `KEPT` on the fly.
            Vec::new()
        } else {
            let filter = emitter.filter();
            let pending = &self.diags[base..];
            // The filter is pure data over pre-humanize fields, so its evaluation is a full
            // **serial** pass sitting in front of the parallel humanize/render stages — the same
            // "last serial stage" shape humanize itself already removed.  Chunk it like
            // `humanize_slice_parallel`; below the floor it stays serial, so small batches are
            // unchanged.  The buffer is the collector's scratch: taken out for the emit because
            // the humanize pass below needs `&mut self`, and put back before the tallies fold.
            let threads = verdict_workers(pending.len());
            let mut verdicts = std::mem::take(&mut self.verdict_scratch);
            compute_verdicts_into(pending, filter, threads, &mut verdicts);
            verdicts
        };
        let emit_base = self.reported_len;
        // `base = min(seen, reported_len)`, so `base <= emit_base` holds by construction.
        let off = emit_base - base;
        // Budget admission depends only on level-derived facts, so it is available *before*
        // humanization: a `max_errors = 100` run over 10⁵ diagnostics now renders ~100 messages
        // instead of ~10⁵.  The mask rides *beside* the verdicts, never inside them — folding a
        // budget drop into a non-kept verdict would change `phase1`'s counters (it counts every
        // diagnostic, including budget drops, from level facts), so the emitter entry points take
        // the mask separately.
        let admission = if filter_empty {
            emitter.admission_mask_unfiltered(&self.diags[emit_base..])
        } else {
            emitter.admission_mask(&self.diags[emit_base..], &verdicts[off..])
        };
        match (filter_empty, admission.as_deref()) {
            // Same frontier as the other three arms: sweeping from `base` rather than from
            // `humanized_len` is what stops an all-keep emit from re-rendering diagnostics that a
            // previous filtered/budget emit dropped (they sit below `base` and can never render again).
            (true, None) => self.humanize_pending_ranged(
                base,
                self.diags.len() - base,
                |_| true,
                None,
            ),
            (true, Some(mask)) => self.humanize_pending_ranged(
                base,
                self.diags.len() - base,
                |_| true,
                Some(AdmissionMask {
                    base: emit_base,
                    mask,
                }),
            ),
            (false, None) => self.humanize_pending_for_verdicts(base, &verdicts),
            (false, Some(mask)) => self.humanize_pending_ranged(
                base,
                verdicts.len(),
                |j| verdicts[j].keeps(),
                Some(AdmissionMask {
                    base: emit_base,
                    mask,
                }),
            ),
        }
        // The result is bound before the scratch is returned: an I/O error must not drop the
        // verdict buffer, or every retry (`BrokenPipe` from a channel sink is the documented retry
        // contract) re-allocates it from scratch — the exact per-publish cost the scratch exists to
        // remove.  The closure ends the `&self.diags` borrows before the restore, which is why it
        // wraps the whole match instead of using `?` in the function body.
        let emit_result: io::Result<()> = (|| {
            if filter_empty {
                // No verdict slice exists (and `off` is unused on this path).
                return match admission.as_deref() {
                    Some(mask) => {
                        emitter.emit_all_unfiltered_admitted(&self.diags[emit_base..], mask)
                    }
                    None => emitter.emit_all_unfiltered(&self.diags[emit_base..]),
                };
            }
            // Provably in range: `verdicts.len() == diags.len() - base` and nothing mutates
            // between the computation and here, so `off <= verdicts.len()`.  Kept as a total
            // fallback rather than an index because a release panic would abort the batch; the
            // debug assert is the canary if a future `base` computation breaks the bound.
            match verdicts.get(off..) {
                Some(slice) => match admission.as_deref() {
                    Some(mask) => {
                        emitter.emit_all_prefiltered_admitted(&self.diags[emit_base..], slice, mask)
                    }
                    None => emitter.emit_all_prefiltered(&self.diags[emit_base..], slice),
                },
                None => {
                    debug_assert!(
                        false,
                        "verdict slice must cover [reported..len] — see the off <= verdicts.len() derivation"
                    );
                    emitter.emit_all(&self.diags[emit_base..])
                }
            }
        })();
        // Return the scratch for the next emit — on the success *and* the error path.  The
        // filter-empty path never took it.
        if !filter_empty {
            self.verdict_scratch = verdicts;
        }
        if let Some(mask) = admission {
            emitter.recycle_admission(mask);
        }
        emit_result?;
        // Repair path (not a detector): an external checkpoint consumer may
        // have called `recount_derived_state` between emits, and this keeps the
        // tallies consistent with the vectors it owns.  Sampled rather than
        // unconditional: a context living across N modules with per-module
        // emits would otherwise pay O(N²) full scans in debug builds (the
        // release path's whole point is O(n) over the batch).  Sizes 1, 2, 4, …
        // cost ≈ 2n total across the context's life, and the snapshot assert
        // above stays unconditional.
        #[cfg(debug_assertions)]
        if self.diags.len().is_power_of_two() && self.diags.len() != self.last_recounted_len {
            self.recount_derived_state();
            self.last_recounted_len = self.diags.len();
        }
        // Fold the suffix tallies into the prefix ones: the emitter only ever
        // saw `diags[reported_len..]` (and a debug-only scan above proves it did
        // not change their severity), so the prefix is unchanged and this keeps
        // `errors == reported + unreported`.
        // One copy of the partition fold: `mark_all_reported` documents the
        // "both tallies must be cleared" lesson, and an inline duplicate here is
        // exactly how that lesson gets lost on the next fix.
        self.mark_all_reported();
        Ok(())
    }

    /// Consume the context: `Err(self)` if it holds any error, `Ok(())` otherwise.
    ///
    /// `Ok(())` **drops** the context, warnings included — nothing is drained or returned.
    /// Collect through the [`IntoIterator`] impl (or read [`Self::warnings`]) first if you need them.
    pub fn check(self) -> Result<(), Self> {
        if self.has_errors() { Err(self) } else { Ok(()) }
    }

    // ── Accessors ───────────────────────────────────────────────────

    /// Iterate over all error-level diagnostics (reported + unreported).
    pub fn errors(&self) -> impl Iterator<Item = &Diagnostic<'src>> + '_ {
        self.iter().filter(|d| d.is_error())
    }

    /// Iterate over all warning-level diagnostics (reported + unreported).
    pub fn warnings(&self) -> impl Iterator<Item = &Diagnostic<'src>> + '_ {
        self.iter().filter(|d| d.is_warning())
    }

    /// Iterate over all error-level diagnostics without allocating.
    pub fn for_each_error<F: FnMut(&Diagnostic<'src>)>(&self, mut f: F) {
        if self.errors == 0 {
            return;
        }
        if self.errors == self.unreported_errors {
            // Every error lives in the unreported suffix — skip the reported
            // prefix entirely (the tally proves it holds none).
            self.diags[self.reported_len..]
                .iter()
                .filter(|d| d.is_error())
                .for_each(f);
            return;
        }
        if self.unreported_errors == 0 {
            // Mirror of the branch above: nothing is unreported, so every error
            // is in the reported prefix.  Post-emit inspection walks O(prefix)
            // instead of O(total).
            self.diags[..self.reported_len]
                .iter()
                .filter(|d| d.is_error())
                .for_each(f);
            return;
        }
        self.iter().filter(|d| d.is_error()).for_each(f)
    }

    /// Iterate over all warning-level diagnostics without allocating.
    pub fn for_each_warning<F: FnMut(&Diagnostic<'src>)>(&self, mut f: F) {
        if self.warnings == 0 {
            return;
        }
        if self.warnings == self.unreported_warnings {
            self.diags[self.reported_len..]
                .iter()
                .filter(|d| d.is_warning())
                .for_each(f);
            return;
        }
        if self.unreported_warnings == 0 {
            // Mirror of `for_each_error`: post-emit inspection walks O(prefix),
            // not O(total) over an empty suffix.
            self.diags[..self.reported_len]
                .iter()
                .filter(|d| d.is_warning())
                .for_each(f);
            return;
        }
        self.iter().filter(|d| d.is_warning()).for_each(f)
    }

    /// Iterate over all diagnostics, yielding them with 1-based index.
    #[must_use]
    pub fn enumerate(&self) -> impl Iterator<Item = (usize, &Diagnostic<'src>)> {
        self.iter().enumerate().map(|(i, d)| (i + 1, d))
    }

    /// Total count of error diagnostics.
    ///
    /// Counts **`Fatal` as well as `Error`** (see [`Self::push`]) — it is the
    /// "does this build fail" tally, matching [`Self::check`].  `Fatal` is
    /// excluded from the `errors_to_*` downgrades, so this number and
    /// [`Self::warning_count`] do not sum to the total after a downgrade.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.errors
    }

    /// Total count of warning diagnostics.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.warnings
    }

    /// One-pass `(error_count, warning_count)`.
    ///
    /// `error_count` + `warning_count` are each a full scan; callers that
    /// need both (summary renderers, tests) can share this single pass
    /// instead of paying two.  `is_error` and `is_warning` are disjoint
    /// (Fatal/Error vs Warning), so the `else if` is exact.  `check` uses the
    /// O(1) `has_errors` tally; `summary` is also O(1) in release and only
    /// pays the debug cross-check below.
    ///
    /// In debug builds this additionally performs an O(n) tally/invariant
    /// cross-check; release builds are the O(1) accessor implied above.
    pub fn summary(&self) -> (usize, usize) {
        // Debug-only invariant check: every mutator that adds/removes/changes
        // a diagnostic must keep the tally exact.  Release pays nothing.
        #[cfg(debug_assertions)]
        {
            // O(1) **additive identity** first: it fires at the first mutator that updates one side
            // of the fold and not the other, rather than at the next `summary()` call — strictly
            // better drift detection than the full scan it precedes, at zero cost.  Two asserts,
            // not a four-tuple: the unreported components of the tuple compared a field to
            // itself, which is the `x == x` tautology this codebase records as a past bug.
            debug_assert_eq!(
                self.errors,
                self.reported_errors + self.unreported_errors,
                "DiagCtxt error tally is not the sum of its two regions"
            );
            debug_assert_eq!(
                self.warnings,
                self.reported_warnings + self.unreported_warnings,
                "DiagCtxt warning tally is not the sum of its two regions"
            );
            // The full derivation stays as the oracle, but **sampled exactly like**
            // `recount_derived_state`: this used to be an unconditional O(n) scan, so a per-module
            // `summary()` over an accumulating context was O(n²) per debug session — the shape
            // `emit`'s power-of-two sampling was introduced to kill.  Small batches keep the exact
            // check (that is where a regression is written); past the threshold it runs on
            // power-of-two lengths, so a session pays O(n) total.
            if self.diags.len() <= Self::DEBUG_SCAN_FREE_LEN || self.diags.len().is_power_of_two() {
                // Reuse the same derivation `recount_derived_state` and `From<Vec>` use: a bespoke
                // loop here could drift from them, which is exactly what `scan_derived`'s doc cites
                // as its reason to exist.
                let (e, w, _, _, _) = scan_derived(&self.diags, self.reported_len);
                debug_assert_eq!(
                    (self.errors, self.warnings),
                    (e, w),
                    "DiagCtxt severity tally drifted from the diagnostics"
                );
            }
        }
        (self.errors, self.warnings)
    }

    /// Attach failing-check context (span, and source when absent) to the most
    /// recent diagnostic.
    ///
    /// Purpose-built instead of handing out `&mut Diagnostic` (the old
    /// `last_mut`): the only in-tree caller —
    /// [`adorn_with_span`](crate::diagnostics::adorn_with_span) — needs exactly
    /// these two fields, and a raw handle lets a caller rewrite a *level* behind
    /// the O(1) severity tallies.  `emit` would then fold the stale
    /// `unreported_errors` into the reported prefix, the drift becomes
    /// permanent, and `check()` can return `Ok` for a context holding an
    /// `Error`.  Neither field touches the tallies, so this mutation is safe by
    /// construction.
    ///
    /// Returns `false` when the context is empty (the caller already guards on
    /// "the closure grew the context", so this is belt-and-braces).
    pub(crate) fn augment_last_diagnostic(
        &mut self,
        span: crate::ast::Span,
        source: Option<&'src str>,
    ) -> bool {
        // Target the *unreported suffix*, not "the last element": after an
        // `emit` the vector's tail is a reported diagnostic, and the whole O(1)
        // tally scheme treats the reported prefix as immutable behind
        // `HumanizeOnly`.  `last_mut()` spans the whole vector, so a closure
        // that pushed nothing would silently adorn a previously emitted
        // diagnostic — the wrong one — instead of returning `false`.
        let Some(diag) = self
            .diags
            .get_mut(self.reported_len..)
            .and_then(|suffix| suffix.last_mut())
        else {
            return false;
        };
        // Documented precondition, now checked: a humanized target keeps its pre-augment derived
        // labels, so the injected span/source would never appear.  Callers are the closure-growth
        // path, i.e. immediately after `push`, before any humanize.
        debug_assert!(
            !diag.is_humanized(),
            "augment_last_diagnostic must run before the diagnostic is humanized"
        );
        if diag.spans.first().is_none() {
            diag.spans = super::MultiSpan::new(span);
            diag.mark_spans_user_set();
            diag.invalidate_stable_id();
        }
        if let Some(source) = source
            // Accessor, not the field: every other site reads `source()`.
            && diag.source().is_none()
        {
            diag.set_source(source);
        }
        true
    }

    // ── reported / unreported management (inspired by Lean 4's MessageLog) ──

    /// Access the reported diagnostics.
    #[must_use]
    pub fn reported(&self) -> &[Diagnostic<'src>] {
        &self.diags[..self.reported_len]
    }

    /// Access the unreported diagnostics.
    #[must_use]
    pub fn unreported(&self) -> &[Diagnostic<'src>] {
        &self.diags[self.reported_len..]
    }

    /// True when there are unreported diagnostics.
    #[must_use]
    pub fn has_unreported(&self) -> bool {
        self.diags.len() > self.reported_len
    }

    /// True when there are unreported errors.
    #[must_use]
    pub fn has_unreported_errors(&self) -> bool {
        self.unreported_errors > 0
    }

    /// Move all unreported diagnostics into the reported list.
    ///
    /// After calling this, `unreported()` is empty and `reported()` contains
    /// everything.  Useful after a checkpoint / snapshot in incremental
    /// compilation.
    pub fn mark_all_reported(&mut self) {
        // The suffix's unsourced set becomes the prefix's: the same diagnostics,
        // unaudited, on the other side of the partition.
        self.may_have_unsourced_prefix |= self.may_have_unsourced_suffix;
        self.may_have_unsourced_suffix = false;
        self.reported_errors += self.unreported_errors;
        self.reported_warnings += self.unreported_warnings;
        self.reported_len = self.diags.len();
        self.unreported_errors = 0;
        // BOTH unreported tallies must be cleared.  `for_each_warning`'s fast
        // path is `warnings == unreported_warnings` → scan only the unreported
        // suffix; leaving the warning count stale makes that path scan a now
        // empty suffix and silently drop the just-reported warnings.
        self.unreported_warnings = 0;
    }

    /// Recompute the **unreported suffix's** tallies from `diags` and re-fold the totals.
    ///
    /// It does **not** rescan `diags[..reported_len]`: the reported-prefix tallies
    /// (`reported_errors`/`reported_warnings`) are trusted as recorded, because the emitter only
    /// ever receives `&mut diags[reported_len..]`.  An external checkpoint consumer that rewrote a
    /// *reported* diagnostic's severity must therefore rebuild the context (or call
    /// [`Self::mark_all_reported`]-free paths) rather than expect this call to notice: in release
    /// it will fold the stale prefix totals into `errors`/`warnings` and return success.  The
    /// full-vector scan exists only as the debug oracle below, sampled at power-of-two lengths.
    ///
    /// The emitter receives `&[Diagnostic]` for the suffix, so the **borrow
    /// checker** — not a scan — is what forbids severity mutation there.  This is
    /// called
    /// * from [`Self::emit`] in **debug** builds, sampled at power-of-two lengths,
    ///   as a cross-check that fires next to the offending render path, and
    /// * by an external batch/checkpoint consumer that rewrote the **suffix** on
    ///   purpose — the reason it is `pub(crate)` rather than debug-only.
    ///
    /// Release `emit` does not pay this scan at all; the O(1) tallies stay exact
    /// because every mutator on this type updates them.
    ///
    /// **The unsourced suffix flag is OR-armed here in *every* profile**, not only in debug: the
    /// release scan below derives the suffix tallies and `|=`s its "any unsourced" answer into
    /// `may_have_unsourced_suffix` for free (it touches every suffix diagnostic anyway).  An
    /// earlier version of this comment claimed release did not recompute the flag and derived a
    /// caller obligation ("must call `attach_source`") from that; the obligation is advisory, and
    /// the OR is one-way — it can only arm — so staleness in the unsound direction is impossible
    /// in either profile.  The **prefix** flag is trusted in release (the emitter's documented
    /// boundary is that only the suffix moves) and re-derived by the debug full scan.
    /// Batches at or below this length always run the debug cross-check; above it the check is
    /// sampled on power-of-two lengths (see `recount_derived_state`).
    #[cfg(debug_assertions)]
    const DEBUG_SCAN_FREE_LEN: usize = 64;

    pub(crate) fn recount_derived_state(&mut self) {
        let reported_len = self.reported_len;
        let (unreported_errors, unreported_warnings, has_unsourced_suffix) = {
            let suffix = &self.diags[reported_len..];
            let mut errors = 0usize;
            let mut warnings = 0usize;
            let mut unsourced = false;
            for d in suffix.iter() {
                if d.is_error() {
                    errors += 1;
                } else if d.is_warning() {
                    warnings += 1;
                }
                // Free here: this loop already touches every suffix diagnostic, and the
                // release path otherwise never re-derives the flag after an external
                // rewriter replaces the suffix with unsourced diagnostics.
                unsourced |= d.source().is_none();
            }
            (errors, warnings, unsourced)
        };
        self.unreported_errors = unreported_errors;
        self.unreported_warnings = unreported_warnings;
        self.may_have_unsourced_suffix |= has_unsourced_suffix;
        // Totals = immutable prefix tallies + the freshly scanned suffix.  The
        // emitter only receives `&mut diags[reported_len..]` (through
        // `HumanizeOnly`), so the prefix cannot have changed; rescanning it was
        // the O(n) work that made a long-lived context's emit loop quadratic.
        self.errors = self.reported_errors + unreported_errors;
        self.warnings = self.reported_warnings + unreported_warnings;
        // The full scan is now a debug-only cross-check: if a future mutator
        // touches the prefix, this fails loudly instead of leaving the O(1)
        // tallies silently wrong.
        // Sampled rather than unconditional: `emit_collector` calls this per batch, so a long-lived
        // LSP context emitting per publish paid an O(total) full scan per emit — O(n²) over a
        // session, the exact debug shape `emit`'s power-of-two sampling was introduced to kill.
        // Small batches keep the exact cross-check (that is where a regression is written); past
        // `DEBUG_SCAN_FREE_LEN` it runs on power-of-two lengths, so a session pays O(n) total.
        #[cfg(debug_assertions)]
        if self.diags.len() <= Self::DEBUG_SCAN_FREE_LEN || self.diags.len().is_power_of_two() {
            let (errors, warnings, ue, uw, has_unsourced) =
                scan_derived(&self.diags, self.reported_len);
            debug_assert_eq!(
                (
                    self.errors,
                    self.warnings,
                    self.unreported_errors,
                    self.unreported_warnings
                ),
                (errors, warnings, ue, uw),
                "suffix-only recount diverged from the full scan"
            );
            // Soundness direction: a stale `true` only costs one audit, a stale
            // `false` skips a real one.  This scan is the only place that observes
            // a vector an external consumer rewrote, so its answer is ORed into
            // both region flags rather than discarded (the whole-vector `bool` is
            // region-agnostic, which is exactly what OR-ing wants).
            self.may_have_unsourced_prefix |= has_unsourced;
            self.may_have_unsourced_suffix |= has_unsourced;
        }
    }

    /// Drain the unreported list and return it.
    ///
    /// **Retained deliberately** even though no in-tree caller uses it today:
    /// it is part of the public collector API and an external batch/checkpoint
    /// consumer may. The `mem::take` fast path below is pinned by
    /// `drain_unreported_leaves_reported`, so it is not unowned maintenance
    /// debt.
    #[must_use = "dropping the drained diagnostics destroys them"]
    pub fn drain_unreported(&mut self) -> Vec<Diagnostic<'src>> {
        if self.reported_len == 0 {
            // The reset below is only correct because an empty reported prefix implies zero
            // reported tallies.  Every current mutator maintains that, but nothing stated it: a
            // future one leaving a stale tally behind would be silently *erased* here instead of
            // folded.  Make the precondition loud in debug.
            debug_assert_eq!(
                (self.reported_errors, self.reported_warnings),
                (0, 0),
                "empty reported prefix with non-zero reported tallies"
            );
            self.errors = 0;
            self.warnings = 0;
            self.unreported_errors = 0;
            self.unreported_warnings = 0;
            // The vector is about to be emptied, so the humanization frontier must
            // follow it to 0.  Leaving it stale broke the invariant every other
            // mutator maintains (`humanized_len <= diags.len()`) in two ways:
            // `push → humanize_pending → drain_unreported → humanize_pending` sliced
            // `diags[1..]` on an empty vector (a release-mode panic), and a `push`
            // after the drain landed at index 0 behind a frontier claiming `0..1` was
            // humanized — so that diagnostic was *never* humanized and the renderer
            // emitted an empty message.
            self.emit_frontier.clear();
            #[cfg(debug_assertions)]
            {
                self.last_recounted_len = 0;
            }
            // Take FIRST: `refresh_unsourced_flag` only clears on an **empty** `self.diags`, so
            // calling it before the take was a no-op that left both flags armed against an empty
            // vector — exactly the "draining to empty left the flag set" failure its doc says the
            // helper exists to kill.  `recheck_dropped_unhumanized` over the then-empty frontier is
            // vacuous and clears `dropped_unhumanized`, which is also the correct post-drain state.
            let drained = std::mem::take(&mut self.diags).into_vec();
            self.recheck_dropped_unhumanized();
            self.refresh_unsourced_flag();
            return drained;
        }
        // One allocation, no `into_vec` + `split_off` pair: `SmallVec::drain`
        // removes the suffix in place and the collect moves exactly those
        // elements out.  The retained prefix never leaves the inline buffer.
        let drained: Vec<Diagnostic<'src>> = self.diags.drain(self.reported_len..).collect();
        // O(1): the suffix tallies already hold exactly this region's counts
        // (`push`/`truncate`/`recount` keep them in lockstep), which is the same
        // identity `discard_unreported` already relies on.  Rescanning the
        // drained slice just re-derived a number the collector had.
        self.errors = self.errors.saturating_sub(self.unreported_errors);
        self.warnings = self.warnings.saturating_sub(self.unreported_warnings);
        #[cfg(debug_assertions)]
        {
            let mut errors = 0usize;
            let mut warnings = 0usize;
            for d in &drained {
                if d.is_error() {
                    errors += 1;
                } else if d.is_warning() {
                    warnings += 1;
                }
            }
            debug_assert_eq!(
                (errors, warnings),
                (self.unreported_errors, self.unreported_warnings),
                "drain_unreported tallies disagreed with the drained slice"
            );
        }
        self.unreported_errors = 0;
        self.unreported_warnings = 0;
        // Truncating the tail cannot un-humanize the prefix, but it can leave the
        // frontier past the end.
        self.emit_frontier.truncate_to(self.diags.len());
        // The suffix is gone, so nothing unsourced can be left in it.
        self.may_have_unsourced_suffix = false;
        // The drained region is exactly where the dropped diagnostics lived, so this recheck is free
        // and normally clears the flag — the siblings (`truncate_unreported`, `discard_reported`) both
        // do it, and leaving it out kept the slow path armed until something else rechecked.
        self.recheck_dropped_unhumanized();
        self.refresh_unsourced_flag();
        drained
    }

    /// Drain the reported list and return it.
    #[must_use = "dropping the drained diagnostics destroys them"]
    pub fn drain_reported(&mut self) -> Vec<Diagnostic<'src>> {
        let reported_len = self.reported_len;
        if reported_len == 0 {
            return Vec::new();
        }
        // Symmetric to `drain_unreported`: one in-place drain, one allocation,
        // and the reported-prefix tallies supply the subtraction in O(1).
        let drained: Vec<Diagnostic<'src>> = self.diags.drain(..reported_len).collect();
        self.errors = self.errors.saturating_sub(self.reported_errors);
        self.warnings = self.warnings.saturating_sub(self.reported_warnings);
        #[cfg(debug_assertions)]
        {
            let mut errors = 0usize;
            let mut warnings = 0usize;
            for d in &drained {
                if d.is_error() {
                    errors += 1;
                } else if d.is_warning() {
                    warnings += 1;
                }
            }
            debug_assert_eq!(
                (errors, warnings),
                (self.reported_errors, self.reported_warnings),
                "drain_reported tallies disagreed with the drained slice"
            );
        }
        // The drained region was reported by construction, so the
        // unreported counters are untouched.
        self.reported_len = 0;
        self.reported_errors = 0;
        self.reported_warnings = 0;
        // The prefix left the vector: every remaining index shifted down by
        // exactly `reported_len`, and every one of them was already humanized or
        // not independently of that shift.
        self.emit_frontier
            .shift_after_prefix_removal(reported_len);
        self.recheck_dropped_unhumanized();
        // The prefix is empty, so it cannot hold an unsourced diagnostic.
        // `refresh_unsourced_flag` only clears when the *whole* vector is empty,
        // so a surviving suffix left this armed and made the next `attach_source`
        // pay its O(n) full-vector scan to patch a region that no longer exists —
        // the "frozen flag" failure the region split was introduced to kill.
        self.may_have_unsourced_prefix = false;
        self.refresh_unsourced_flag();
        drained
    }

    /// Drop the reported prefix without allocating.
    ///
    /// [`Self::drain_reported`] has to allocate a `Vec` for the caller; this is
    /// the "just get rid of it" form, which only fixes the tallies and the
    /// partition.
    pub fn discard_reported(&mut self) {
        let reported_len = self.reported_len;
        if reported_len == 0 {
            return;
        }
        self.diags.drain(..reported_len);
        self.reported_len = 0;
        // Same reasoning as `drain_reported`: an empty prefix cannot be unsourced.
        self.may_have_unsourced_prefix = false;
        self.emit_frontier
            .shift_after_prefix_removal(reported_len);
        self.recheck_dropped_unhumanized();
        self.reported_errors = 0;
        self.reported_warnings = 0;
        self.errors = self.unreported_errors;
        self.warnings = self.unreported_warnings;
        self.refresh_unsourced_flag();
    }

    /// Drop the unreported suffix without allocating.
    ///
    /// Symmetric to [`Self::discard_reported`]; the O(1) tally path is the same
    /// one `truncate_unreported(0)` takes.
    pub fn discard_unreported(&mut self) {
        // One tally algebra, not two: this is exactly `truncate_unreported(0)`
        // (the early-return and the no-op cases coincide), and the two
        // hand-maintained copies would have to be updated in lockstep for every
        // future tally field.
        self.truncate_unreported(0);
    }

    /// Warnings dropped by the `can_emit_warnings` gate since construction.
    ///
    /// Monotone: suppressed diagnostics are never stored, so this cannot be
    /// derived from [`Self::iter`] (and [`Self::clear`] deliberately keeps it).
    pub fn suppressed_warning_count(&self) -> usize {
        self.suppressed_warnings
    }

    /// Internal invariant violations reported at the emission boundary.
    ///
    /// Monotone, like [`Self::suppressed_warning_count`]: a bug report is an
    /// observation about this context's lifetime, not derived state.
    pub fn internal_bug_count(&self) -> usize {
        self.internal_bugs
    }

    /// Report an internal invariant violation: loud, counted, never panics.
    ///
    /// Diagnostic output must stay alive even when an upstream invariant
    /// broke — the user's compile is worth more than our assertion.  `stderr`
    /// makes the gap visible in release builds; the counter makes it
    /// assertable in tests without parsing output.
    fn report_internal_bug(&mut self, msg: &str) {
        self.internal_bugs += 1;
        // `eprintln!` panics when stderr is closed or broken (daemonized
        // processes, `2>&-`, closed CI pipes), which would take down the very
        // emission path this function exists to keep alive.  The counter stays
        // the assertable record; the write is best-effort.
        use std::io::Write as _;
        swallow_it::swallow!(writeln!(io::stderr(), "{INTERNAL_BUG_PREFIX}{msg}"));
    }

    /// Terminal source audit, run by [`Self::emit`] before the handoff.
    ///
    /// This is the only component that can observe a breach occurring *after*
    /// the last `attach_source` (no later scan exists), and it also covers the
    /// one failure class the write-once attach leaves open: a diagnostic that
    /// never got a source at all.  `pub(crate)` so tests can drive it without
    /// constructing an emitter.  Scans only the batch about to be emitted, so a
    /// long-lived context stays O(suffix) per emit rather than O(n).
    /// Report unsourced diagnostics at the emit boundary.
    ///
    /// The armed flag is deliberately **not** cleared in the offender branch (the
    /// diagnostics are still unsourced, so a later `attach_source` must still find them),
    /// which means a long compile with an unsourced diagnostic writes one stderr line per
    /// module-emit.  That is the intended trade — the internal-bug counter is the record,
    /// the line is the loud part — and a caller that finds it noisy should attach a source
    /// rather than the audit staying silent.
    pub(crate) fn audit_source_attachment(&mut self) {
        if !self.may_have_unsourced_suffix {
            // Every push since the last clean scan carried a source and no later
            // step can remove one, so the O(suffix) scan below is dead work.
            return;
        }
        let start = self.reported_len;
        let suffix = &self.diags[start..];
        // One pass, not `position` then `count`: the clean path was one full pass either way,
        // but the offender path re-scanned the suffix, and the two passes had to agree about
        // what "unsourced" means.  Tracking the first index as we count removes that shape
        // without losing the early exit (the clean path never early-exited).
        let mut total = 0usize;
        let mut first = None;
        for (i, d) in suffix.iter().enumerate() {
            if d.source().is_none() {
                total += 1;
                first.get_or_insert(i);
            }
        }
        let Some(first) = first else {
            // Exact now: this scan covered precisely the suffix, so it clears
            // precisely the suffix flag.  The prefix keeps its own flag (armed by
            // `mark_all_reported`), so a clean suffix with a nonempty prefix no
            // longer freezes the gate permanently *and* still cannot manufacture
            // the stale `false` the one-way soundness rule forbids.
            self.may_have_unsourced_suffix = false;
            return;
        };
        let msg = if total == 1 {
            format!(
                "diag #{} (1-based) reached emission without a source",
                start + first + 1
            )
        } else {
            // Same convention as the single-offender shape: raw 0-based vector indices here
            // meant a reader who learned "#N is 1-based" from that message misread this one by
            // exactly one — on the message class this module can least afford to garble.
            format!(
                "{total} diagnostics reached emission without a source (first: #{} (1-based))",
                start + first + 1
            )
        };
        self.report_internal_bug(&msg);
    }

    // ── Severity downgrades (inspired by Lean 4's MessageLog) ───────

    /// Downgrade all unreported **Error** diagnostics to warnings.
    ///
    /// `Fatal` is deliberately excluded: fatalness can carry abort/exit
    /// semantics upstream, and "forgive errors" must not silently forgive a
    /// non-recoverable diagnostic.
    ///
    /// Respects the push-time `can_emit_warnings` gate: when warnings are
    /// disabled, the conversion is a no-op rather than injecting warnings
    /// that `emit` would then print.
    ///
    /// **The gate check is deliberately asymmetric with
    /// [`Self::warnings_to_infos`]**: this direction *creates* warnings, so
    /// with the gate off it would manufacture output the gate exists to
    /// suppress.  The other direction only relabels to `Info`, which is not
    /// gated, and cannot create printable warnings from nothing.
    ///
    /// Neither direction can silence warnings pushed *before* the gate was
    /// disabled — the gate is push-time only.  Use
    /// [`Self::truncate_unreported`] at a checkpoint boundary for that.
    pub fn errors_to_warnings(&mut self) {
        if self.unreported_errors == 0 || !self.can_emit_warnings {
            return;
        }
        // `target` counts *every* unreported error, `Fatal` included (the
        // `is_error` bridge), while `moved` counts only `Error` conversions — so
        // the early break below fires only when the suffix holds no `Fatal`.  A
        // Fatal-only suffix passes the gate, scans the whole suffix and converts
        // nothing.  Accepted rather than fixed: a non-fatal tally would be another
        // counter to maintain for a rare call, and the scan is O(suffix) with no
        // writes.
        let target = self.unreported_errors;
        let mut moved = 0usize;
        for diag in &mut self.diags[self.reported_len..] {
            if moved == target {
                // Every Error in the suffix has been converted; the rest of
                // the scan can only find Info/Note entries.
                break;
            }
            if diag.level() == super::DiagnosticLevel::Error {
                diag.set_level(super::DiagnosticLevel::Warning);
                moved += 1;
            }
        }
        self.errors = self.errors.saturating_sub(moved);
        self.warnings = self.warnings.saturating_add(moved);
        self.unreported_errors = self.unreported_errors.saturating_sub(moved);
        // The converted entries are now unreported warnings.
        self.unreported_warnings = self.unreported_warnings.saturating_add(moved);
    }

    /// Downgrade all unreported **Error** diagnostics to information.
    /// `Fatal` is excluded for the same reason as [`errors_to_warnings`].
    pub fn errors_to_infos(&mut self) {
        if self.unreported_errors == 0 {
            return;
        }
        // Same `Fatal` accounting as [`Self::errors_to_warnings`]: the target
        // counts Fatals, the moved counter does not, so a Fatal-only suffix scans
        // without converting.  Documented, not "fixed" — see that function.
        let target = self.unreported_errors;
        let mut moved = 0usize;
        for diag in &mut self.diags[self.reported_len..] {
            if moved == target {
                break;
            }
            if diag.level() == super::DiagnosticLevel::Error {
                diag.set_level(super::DiagnosticLevel::Info);
                moved += 1;
            }
        }
        self.errors = self.errors.saturating_sub(moved);
        self.unreported_errors = self.unreported_errors.saturating_sub(moved);
    }

    /// Downgrade all unreported warning-level diagnostics to information.
    ///
    /// Unlike [`Self::errors_to_warnings`] this does **not** consult the
    /// push-time `can_emit_warnings` gate: `Info` is not gated output, so the
    /// conversion cannot manufacture anything `emit` would have suppressed.
    pub fn warnings_to_infos(&mut self) {
        // Gate on the UNREPORTED tally, matching the sibling downgrades: with
        // every warning already in the reported prefix the loop below is dead
        // work (the old gate used the total and scanned the suffix anyway).
        if self.unreported_warnings == 0 {
            return;
        }
        let target = self.unreported_warnings;
        let mut moved = 0usize;
        for diag in &mut self.diags[self.reported_len..] {
            if moved == target {
                break;
            }
            if diag.is_warning() {
                diag.set_level(super::DiagnosticLevel::Info);
                moved += 1;
            }
        }
        self.warnings = self.warnings.saturating_sub(moved);
        self.unreported_warnings = self.unreported_warnings.saturating_sub(moved);
    }
}

/// One pass over `diags` deriving every cached tally.
///
/// Shared by `From<Vec>` and [`DiagCtxt::recount_derived_state`] so the initial
/// construction and the post-emit recount cannot drift apart: `reported_len`
/// splits "total" from "unreported" counts, and `From<Vec>` passes `0` because
/// a freshly built context has nothing reported yet.
fn scan_derived(
    diags: &[Diagnostic<'_>],
    reported_len: usize,
) -> (usize, usize, usize, usize, bool) {
    let mut errors = 0usize;
    let mut warnings = 0usize;
    let mut unreported_errors = 0usize;
    let mut unreported_warnings = 0usize;
    let mut has_unsourced = false;
    for (i, d) in diags.iter().enumerate() {
        has_unsourced |= d.source().is_none();
        if d.is_error() {
            errors += 1;
            if i >= reported_len {
                unreported_errors += 1;
            }
        } else if d.is_warning() {
            warnings += 1;
            if i >= reported_len {
                unreported_warnings += 1;
            }
        }
    }
    (
        errors,
        warnings,
        unreported_errors,
        unreported_warnings,
        has_unsourced,
    )
}

impl Default for DiagCtxt<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'src> From<Vec<Diagnostic<'src>>> for DiagCtxt<'src> {
    fn from(diags: Vec<Diagnostic<'src>>) -> Self {
        // One shared scan with `recount_derived_state`: every diagnostic starts
        // unreported (`reported_len == 0`), so the totals and the unreported
        // tallies coincide.  Deriving them twice is how the initial
        // construction and the post-emit recount drift apart.
        let (errors, warnings, unreported_errors, unreported_warnings, has_unsourced) =
            scan_derived(&diags, 0);
        DiagCtxt {
            diags: SmallVec::from_vec(diags),
            reported_len: 0,
            // Externally built diagnostics carry no humanization guarantee, so the
            // frontier starts at zero and the first `humanize_pending` covers them.
            verdict_scratch: Vec::new(),
            emit_frontier: EmitFrontier::fresh(),
            #[cfg(debug_assertions)]
            last_recounted_len: 0,
            can_emit_warnings: true,
            errors,
            warnings,
            unreported_errors,
            unreported_warnings,
            reported_errors: 0,
            reported_warnings: 0,
            suppressed_warnings: 0,
            internal_bugs: 0,
            // The constructor's own scan already answered this for the whole
            // (unreported) vector; assuming `true` made every sourced batch pay
            // one wasted audit at first emit and gave up the O(1) path.
            may_have_unsourced_prefix: false,
            may_have_unsourced_suffix: has_unsourced,
        }
    }
}

/// Consuming iteration yields **every** diagnostic in vector order — the reported
/// diagnostics first, then the unreported suffix.  The reported/unreported *partition*
/// is a drain-time concept ([`DiagCtxt::drain_reported`] / [`DiagCtxt::drain_unreported`])
/// and is not honoured here: a caller that must distinguish the two has to drain.
impl<'src> IntoIterator for DiagCtxt<'src> {
    type Item = Diagnostic<'src>;
    type IntoIter = crate::smallvec::IntoIter<[Diagnostic<'src>; 2]>;

    fn into_iter(self) -> Self::IntoIter {
        self.diags.into_iter()
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// Baseline for the recorded `FilterVerdict` → bitset (`VerdictSet`) API versioning.
    ///
    /// The current representation is one byte per diagnostic, so a 10⁵-diagnostic batch moves
    /// 100 KB through the verdict pass and then the humanize predicate.  The bitset is a
    /// memory-traffic change, so its decision must be a number, not an intuition: measure the pass
    /// at the batch sizes it must pay off on.  CI's `benchmark` job runs every `diagnostics::`-
    /// scoped ignored probe, so this prints the baseline the versioning decision compares against.
    /// Data, not a gate.
    ///
    /// The prototype's concrete design (words + `all_kept` fold, reader closure feeding both this
    /// pass and the humanize path) is recorded on `FilterVerdict` in `diagnostics::mod`; the
    /// blocker remains the versioned public slice type used by `emit_all_prefiltered`.
    #[cfg(not(feature = "shuttle"))]
    #[test]
    #[ignore = "measurement only"]
    fn perf_verdict_pass_batch_shapes() {
        use crate::diagnostics::{DiagFilter, DiagOpts};
        // A filter with real per-diagnostic work (the `only_files` memmem walk) so the pass does
        // not degenerate into a constant-time no-op.
        let opts = DiagOpts {
            only_files: vec![compact_str::CompactString::from(".rs")],
            ..DiagOpts::default()
        };
        let filter = DiagFilter::from_opts(&opts);
        for len in [128usize, 256, 512, 1000, 1024, 4096, 10_000, 100_000] {
            let diags: Vec<Diagnostic<'static>> = (0..len)
                .map(|i| {
                    Diagnostic::error("boom")
                        // 1-based: `FileId::from_raw(0)` is reserved for `Option<FileId>`.
                        .with_span(crate::ast::Span::new(
                            crate::ast::FileId::from_raw(i as u32 + 1),
                            0,
                            1,
                        ))
                        .with_source("x")
                        .with_file_name("src/x.rs")
                })
                .collect();
            let threads = verdict_workers(len);
            // Byte slice, serial: the reference arm for a same-work comparison with the bitset.
            let start = std::time::Instant::now();
            let serial = super::compute_verdicts(&diags, &filter, 1);
            let serial_elapsed = start.elapsed();
            // Production-shaped arm (parallel).
            let start = std::time::Instant::now();
            let verdicts = super::compute_verdicts(&diags, &filter, threads);
            let elapsed = start.elapsed();
            // Bitset prototype: the same predicate evaluation, plus a full read-side fold.
            let start = std::time::Instant::now();
            let mut set = VerdictSet::with_len(len, false);
            for (i, d) in diags.iter().enumerate() {
                set.set(i, filter.verdict(d).keeps());
            }
            let kept = (0..len).filter(|&i| set.keeps(i)).count();
            let set_elapsed = start.elapsed();
            assert_eq!(kept, verdicts.iter().filter(|v| v.keeps()).count());
            assert_eq!(serial.len(), verdicts.len());
            eprintln!(
                "perf_verdict_pass len={len} threads={threads} verdicts={} : {:?} ({:.2} ns/diag); \
                 serial {:?} ({:.2} ns/diag); bitset {:?} ({:.2} ns/diag, {} B vs {} B, all_kept={})",
                verdicts.len(),
                elapsed,
                elapsed.as_secs_f64() * 1e9 / len as f64,
                serial_elapsed,
                serial_elapsed.as_secs_f64() * 1e9 / len as f64,
                set_elapsed,
                set_elapsed.as_secs_f64() * 1e9 / len as f64,
                set.len().div_ceil(8),
                len,
                set.all_kept(),
            );
        }
    }

    /// The bitset's bit indexing must agree with the byte slice at every length and pattern:
    /// chunk boundaries are the classic off-by-one, so the corpus covers 0/1, the word edges, and
    /// lengths around a chunk of 64.
    #[test]
    fn verdict_set_bit_indexing_matches_the_byte_slice() {
        use crate::diagnostics::FilterVerdict;

        for len in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 1000] {
            let mut slice = vec![FilterVerdict::KEPT; len];
            let mut set = VerdictSet::with_len(len, false);
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            for i in 0..len {
                // xorshift, so the pattern is deterministic but not periodic in 64.
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let keeps = (state >> 63) == 1 || i % 5 == 0;
                slice[i] = FilterVerdict::from_keep(keeps);
                set.set(i, keeps);
            }
            for i in 0..len {
                assert_eq!(
                    set.keeps(i),
                    slice[i].keeps(),
                    "len {len} index {i}: bitset and slice disagree"
                );
            }
            assert_eq!(
                set.all_kept(),
                slice.iter().all(|v| v.keeps()),
                "len {len}: all_kept must match the slice scan"
            );

            let full = VerdictSet::with_len(len, true);
            assert!(
                full.all_kept(),
                "len {len}: a fully-kept set must fold to true"
            );
            assert!(
                (0..len).all(|i| full.keeps(i)),
                "len {len}: a fully-kept set must read kept at every index"
            );
        }
    }

    /// An honest exact-hint iterator must not abort in `reserve` before yielding its first
    /// item: `(0..usize::MAX).map(make_diag)` reports the same `(usize::MAX, Some(usize::MAX))`
    /// with pure std types, and `Vec::reserve` aborts on capacity overflow.  Both the
    /// warnings-enabled and the warnings-disabled branch must clamp.
    #[test]
    fn extend_clamps_an_unvalidated_size_hint() {
        struct HugeHint;
        impl Iterator for HugeHint {
            type Item = Diagnostic<'static>;
            fn next(&mut self) -> Option<Self::Item> {
                None
            }
            fn size_hint(&self) -> (usize, Option<usize>) {
                (usize::MAX, Some(usize::MAX))
            }
        }

        let mut ctx = DiagCtxt::new();
        ctx.extend(HugeHint);
        assert_eq!(ctx.diags.len(), 0);
        // The reserve is byte-bounded, so the capacity this pathological hint buys is capped —
        // the old element cap committed ~410 MB here on every run.  `SmallVec`'s growth
        // strategy may double the requested count, so the bound is 2× the byte budget.
        let cap_elems = 2 * (16 << 20) / std::mem::size_of::<Diagnostic<'static>>();
        assert!(
            ctx.diags.capacity() <= cap_elems,
            "huge hint reserved {} elements",
            ctx.diags.capacity()
        );

        let mut ctx = DiagCtxt::new();
        ctx.set_can_emit_warnings(false);
        ctx.extend(HugeHint);
        assert_eq!(ctx.diags.len(), 0);
        assert!(
            ctx.diags.capacity() <= cap_elems,
            "huge hint reserved {} elements on the warnings-disabled branch",
            ctx.diags.capacity()
        );
    }

    /// The parallel chunking must be byte-for-byte the serial pass: same keep/drop per index,
    /// including boundaries (`chunks` is not `chunks_exact`, so the last chunk may be short).
    #[test]
    fn parallel_verdict_computation_matches_the_serial_pass() {
        use crate::diagnostics::{DiagFilter, DiagOpts};

        let mut opts = DiagOpts::default();
        opts.only_codes = vec!["E030".into()];
        let filter = DiagFilter::from_opts(&opts);
        let diags: Vec<Diagnostic<'static>> = (0..512)
            .map(|i| {
                let code = if i % 3 == 0 { "E030" } else { "E031" };
                Diagnostic::warning("w").with_code_str(code)
            })
            .collect();

        let serial = super::compute_verdicts(&diags, &filter, 1);
        for threads in [2usize, 3, 4, 7, 8, 16, 64] {
            assert_eq!(
                super::compute_verdicts(&diags, &filter, threads),
                serial,
                "parallel verdict pass disagrees at {threads} threads"
            );
        }
    }

    /// An I/O error must not drop the verdict scratch: `BrokenPipe` from a channel sink is the
    /// documented retry contract, and the scratch restore used to sit *after* the `?`, so every
    /// retry re-allocated the buffer from scratch — the exact per-publish cost the scratch exists
    /// to remove.
    #[test]
    fn emit_io_error_keeps_the_verdict_scratch_for_the_retry() {
        use crate::diagnostics::DiagOpts;
        use crate::diagnostics::emitter::Emitter;
        use crate::diagnostics::renderers::JsonRenderer;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct FlakySink {
            fail: Rc<RefCell<bool>>,
            out: Rc<RefCell<String>>,
        }
        impl io::Write for FlakySink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if std::mem::replace(&mut *self.fail.borrow_mut(), false) {
                    return Err(io::Error::from(io::ErrorKind::BrokenPipe));
                }
                self.out
                    .borrow_mut()
                    .push_str(simdutf8::basic::from_utf8(buf).expect("diagnostic output is UTF-8"));
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut opts = DiagOpts::default();
        // A non-empty filter is what takes the scratch; an unfiltered emit never does.
        opts.only_codes = vec!["E030".into()];
        let fail = Rc::new(RefCell::new(true));
        let out = Rc::new(RefCell::new(String::new()));
        let (fail_c, out_c) = (Rc::clone(&fail), Rc::clone(&out));
        let mut emitter = Emitter::new(
            JsonRenderer::new(false),
            move || FlakySink {
                fail: Rc::clone(&fail_c),
                out: Rc::clone(&out_c),
            },
            opts,
        );
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("boom").with_code_str("E030"));
        assert_eq!(c.verdict_scratch.capacity(), 0);
        assert!(c.emit(&mut emitter).is_err(), "the first write must fail");
        assert!(
            c.verdict_scratch.capacity() >= 1,
            "verdict scratch lost on the I/O-error path"
        );
        // The retry renders the batch and advances the frontier.
        c.emit(&mut emitter).expect("retry succeeds");
        assert!(out.borrow().contains("boom"));
        assert!(!c.has_unreported());
    }

    /// The same batch must credit the same number of suppressed warnings through
    /// both gate implementations.
    ///
    /// `extend_from_vec` filters with `retain` *before* `push` can see the
    /// warnings, so it has to credit the tally itself; when it did not, this
    /// surface under-reported by exactly the batch size while `extend` (one
    /// `push` per item) reported the truth.
    #[test]
    fn suppressed_warning_count_matches_between_extend_and_extend_from_vec() {
        let batch = || {
            vec![
                Diagnostic::warning("w1"),
                Diagnostic::error("e1"),
                Diagnostic::warning("w2"),
            ]
        };
        let mut via_extend = DiagCtxt::new();
        via_extend.set_can_emit_warnings(false);
        via_extend.extend(batch());

        let mut via_vec = DiagCtxt::new();
        via_vec.set_can_emit_warnings(false);
        via_vec.extend_from_vec(batch());

        assert_eq!(via_extend.suppressed_warning_count(), 2);
        assert_eq!(
            via_vec.suppressed_warning_count(),
            via_extend.suppressed_warning_count(),
            "both gate paths must credit the same suppression count"
        );
        assert_eq!(via_vec.len(), via_extend.len());
        assert_eq!(via_vec.error_count(), via_extend.error_count());
    }

    /// Pin the internal-bug prefix literally.
    ///
    /// It is written exactly when an invariant already broke, so it has to be
    /// legible; the current text can be misread as a truncated `component:`
    /// prefix, which this test distinguishes from the crate's real name.
    #[test]
    fn internal_bug_prefix_is_the_crate_name_not_a_truncation() {
        assert_eq!(INTERNAL_BUG_PREFIX, "ponent: internal bug: ");
        assert!(
            !INTERNAL_BUG_PREFIX.contains("component"),
            "the prefix must not read as a truncated `component:`"
        );
        // The message body is appended verbatim, so a multi-line body stays a
        // single readable line-break-free first line.
        assert!(
            format!("{INTERNAL_BUG_PREFIX}{}", "boom").starts_with("ponent: internal bug: boom")
        );
    }

    #[test]
    fn attach_source_is_idempotent_and_patches_later_unspanned_pushes() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.attach_source("first");
        assert!(c.iter().all(|d| d.source() == Some("first")));
        // Idempotent: a second call does not change the recorded source.
        c.attach_source("second");
        assert!(c.iter().all(|d| d.source() == Some("first")));
        // A later unspanned push must be patched, while the earlier one stays.
        c.push(Diagnostic::error("b"));
        c.attach_source("third");
        assert_eq!(c.iter().nth(0).unwrap().source(), Some("first"));
        assert_eq!(c.iter().nth(1).unwrap().source(), Some("third"));
    }

    /// Provenance lock: the first attach wins for an already-sourced
    /// diagnostic, even when a differently-sourced neighbour appears between
    /// the two attaches.  Without the `is_none` guard the second attach would
    /// overwrite the first segment's source, and a wrong snippet is
    /// indistinguishable from a right one at emission time.
    #[test]
    fn attach_source_is_first_wins_for_already_sourced_diagnostics() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.push(Diagnostic::error("b").with_source("src"));
        c.attach_source("src2");
        assert_eq!(c.iter().nth(0).unwrap().source(), Some("src2"));
        assert_eq!(c.iter().nth(1).unwrap().source(), Some("src"));
    }

    /// The terminal audit reports once per emission batch that contains an
    /// unsourced diagnostic, never panics, and never drops the diagnostic:
    /// a compile with an incomplete snippet is still worth emitting.
    #[test]
    fn audit_source_attachment_reports_once_without_panicking() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("no source"));
        c.audit_source_attachment();
        assert_eq!(c.internal_bug_count(), 1);
        // A second emission is an independent observation: it reports again
        // rather than staying silent, but still does not panic or drop.
        c.audit_source_attachment();
        assert_eq!(c.internal_bug_count(), 2);
        assert_eq!(c.len(), 1);
        // Attaching a source clears the condition.
        c.attach_source("src");
        c.audit_source_attachment();
        assert_eq!(c.internal_bug_count(), 2);
    }

    #[test]
    fn errors_to_infos_updates_both_tallies() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e"));
        c.errors_to_infos();
        assert_eq!(c.error_count(), 0);
        assert_eq!(c.warning_count(), 0);
        assert!(!c.has_unreported_errors());
        assert!(!c.unreported()[0].is_error());
    }

    #[test]
    fn warnings_to_infos_updates_warning_tally() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("w"));
        c.warnings_to_infos();
        assert_eq!(c.warning_count(), 0);
        assert!(!c.unreported()[0].is_warning());
    }

    /// The humanization frontier is pure optimisation (`humanize` is latched), so
    /// the pins are about *coverage*: every diagnostic must be humanized after
    /// `humanize_pending`, including one promoted to the reported prefix by
    /// `mark_all_reported` with no emit in between, and the frontier must follow
    /// the vector through drains and truncation.
    #[test]
    fn humanize_frontier_covers_appended_and_promoted_diagnostics() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("w1"));
        c.humanize_pending();
        assert_eq!(c.emit_frontier.humanized(), 1, "the frontier advances over appends");

        // Promote without an emit, then append: the next pass must still cover
        // everything, and the frontier must equal the length afterwards.
        c.mark_all_reported();
        c.push(Diagnostic::warning("w2"));
        c.push(Diagnostic::warning("w3"));
        c.humanize_pending();
        assert_eq!(
            c.emit_frontier.humanized(),
            c.len(),
            "promoted + appended must be covered"
        );

        // Draining the reported prefix shifts the surviving indices down by
        // exactly `reported_len`.
        let drained = c.drain_reported();
        assert_eq!(drained.len(), 1);
        assert_eq!(c.emit_frontier.humanized(), c.len());

        // Truncation clamps the frontier to the surviving length rather than
        // leaving it past the end.
        let mut c = DiagCtxt::new();
        for _ in 0..4 {
            c.push(Diagnostic::warning("w"));
        }
        c.humanize_pending();
        assert_eq!(c.emit_frontier.humanized(), 4);
        c.truncate_unreported(1);
        assert_eq!(c.len(), 1);
        assert_eq!(c.emit_frontier.humanized(), 1);
        // A second pass is a no-op over an empty frontier.
        c.humanize_pending();
        assert_eq!(c.emit_frontier.humanized(), 1);
    }

    /// Draining or discarding the reported prefix must clear
    /// `may_have_unsourced_prefix`: the region is provably empty, so leaving it
    /// armed made the next `attach_source` pay an O(n) full-vector scan — the
    /// frozen-flag failure the region split exists to prevent.
    #[test]
    fn draining_or_discarding_the_prefix_clears_its_unsourced_flag() {
        for discard in [false, true] {
            let mut c = DiagCtxt::new();
            c.push(Diagnostic::warning("w")); // no source
            c.mark_all_reported();
            c.push(Diagnostic::warning("w2"));
            assert!(
                c.may_have_unsourced_prefix,
                "precondition: prefix is unsourced"
            );

            if discard {
                c.discard_reported();
            } else {
                c.drain_reported();
            }
            assert_eq!(c.len(), 1, "the suffix survives");
            assert!(
                !c.may_have_unsourced_prefix,
                "an empty prefix cannot be unsourced (discard: {discard})"
            );
        }
    }

    #[test]
    fn drain_reported_preserves_unreported_error_tally() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.mark_all_reported();
        c.push(Diagnostic::error("b"));
        let drained = c.drain_reported();
        assert_eq!(drained.len(), 1);
        assert!(c.has_unreported_errors());
        assert_eq!(c.error_count(), 1);
    }

    #[test]
    fn from_vec_initializes_tallies() {
        let ctx: DiagCtxt<'_> = vec![
            Diagnostic::error("e1"),
            Diagnostic::warning("w1"),
            Diagnostic::note("n1"),
            Diagnostic::error("e2"),
        ]
        .into();
        assert_eq!(ctx.error_count(), 2);
        assert_eq!(ctx.warning_count(), 1);
        assert!(ctx.has_unreported_errors());
        assert_eq!(ctx.unreported_len(), 4);
    }

    #[test]
    fn errors_to_warnings_updates_is_error_and_is_warning() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e"));
        c.errors_to_warnings();
        let d = c.unreported().first().unwrap();
        assert!(!d.is_error());
        assert!(d.is_warning());
    }

    #[test]
    fn errors_to_warnings_clears_unreported_error_count() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e"));
        c.errors_to_warnings();
        assert!(!c.has_unreported_errors());
    }

    #[test]
    fn errors_to_infos_clears_unreported_error_count() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e"));
        c.errors_to_infos();
        assert!(!c.has_unreported_errors());
    }

    /// `mark_all_reported` with **no emit in between** leaves `off > 0` in the next `emit`'s
    /// verdict alignment.  The reported-but-never-emitted prefix must be skipped — neither
    /// re-rendered nor re-filtered into the output — for both filter shapes: the default filter
    /// exercises the `None if filter_empty` arm (the reachable one, which had no coverage), and a
    /// filtered emitter pins the `emit_all_prefiltered(&diags[off..], &verdicts[off..])` index
    /// alignment.
    #[test]
    fn mark_all_reported_without_emit_keeps_the_verdict_prefix_aligned() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct SharedSink(Rc<RefCell<String>>);
        impl std::io::Write for SharedSink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0
                    .borrow_mut()
                    .push_str(simdutf8::basic::from_utf8(buf).expect("diagnostic output is UTF-8"));
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        for filtered in [false, true] {
            let mut opts = crate::diagnostics::DiagOpts::default();
            if filtered {
                opts.only_files = vec![compact_str::CompactString::from("keep.ps")];
            }
            let out = Rc::new(RefCell::new(String::new()));
            let captured = Rc::clone(&out);
            let mut emitter = crate::diagnostics::Emitter::new(
                crate::diagnostics::HumanRenderer::plain(),
                move || SharedSink(Rc::clone(&captured)),
                opts,
            );
            let mut c = DiagCtxt::new();
            c.push(Diagnostic::error("reported-before-mark").with_file_name("keep.ps"));
            c.mark_all_reported();
            c.push(Diagnostic::warning("unreported-after-mark").with_file_name("keep.ps"));
            c.emit(&mut emitter).unwrap();
            let rendered = out.borrow().clone();
            assert!(
                rendered.contains("unreported-after-mark"),
                "the diagnostic pushed after the mark must render (filtered={filtered}): {rendered:?}"
            );
            assert!(
                !rendered.contains("reported-before-mark"),
                "the reported-but-never-emitted prefix must not be re-rendered \
                 (filtered={filtered}): {rendered:?}"
            );
            assert_eq!(
                c.emit_frontier.seen(),
                c.reported_len,
                "the emit frontier must reach the partition (filtered={filtered})"
            );
        }
    }

    #[test]
    fn mark_all_reported_moves_partition() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.push(Diagnostic::warning("b"));
        assert_eq!(c.reported().len(), 0);
        assert_eq!(c.unreported().len(), 2);
        c.mark_all_reported();
        assert_eq!(c.reported().len(), 2);
        assert!(c.unreported().is_empty());
        assert!(!c.has_unreported());
        // New pushes land after the partition.
        c.push(Diagnostic::error("c"));
        assert_eq!(c.reported().len(), 2);
        assert_eq!(c.unreported().len(), 1);
    }

    #[test]
    fn into_inner_preserves_order() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.mark_all_reported();
        c.push(Diagnostic::warning("b"));
        let all = c.into_inner();
        assert_eq!(all.len(), 2);
        assert!(all[0].is_error());
        assert!(all[1].is_warning());
    }

    /// The `drain_unreported` fast path must move the humanization frontier with the
    /// vector it empties.
    ///
    /// It did not, and the two reachable failure shapes were a *release-mode panic*
    /// (`push → humanize_pending → drain_unreported → humanize_pending` slices
    /// `diags[1..]` on an empty vector) and a silent one: a `push` after the drain
    /// landed at index 0 behind a frontier claiming `0..1` was humanized, so that
    /// diagnostic was never humanized and the renderer emitted an empty message.
    /// `emit` humanizes only the diagnostics the filter keeps.
    ///
    /// The lazy-humanization contract ("filtered-out diagnostics pay nothing") was hollow
    /// while `emit` humanized the whole unreported suffix and the emitter filtered
    /// afterwards: a build with `--only-files`/`--allow` paid a full Fluent render — message,
    /// labels, help, suggestions — for every rejected diagnostic, then dropped it.  `emit`
    /// now humanizes through the emitter's own filter, and a filtered diagnostic stays
    /// latched-unhumanized (it is never rendered; `unhumanized_fallback` covers a breach).
    /// Cross-`DiagCtxt` evidence for the cached-view finding: a **second** emitter over one context
    /// does no humanization work on what the first already materialized.
    ///
    /// The view is keyed by `(lang, *_user_set)` (`Derivation` carries the language), so the second
    /// emitter's `emit` finds the reported diagnostic already humanized in the current language and
    /// derives nothing — the message allocation is untouched.  A re-derive would replace the `String`,
    /// which is what the pointer comparison detects.
    #[test]
    fn a_second_emitter_over_one_context_does_not_rehumanize() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _lang = acquire_test_lang_lock();
        Lang::set(Lang::En);
        let opts = crate::diagnostics::DiagOpts::default();
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error_kind(
            crate::diagnostics::kind::DiagnosticKind::NoSuchField {
                field_name: "width".into(),
                type_name: "Rect".into(),
                span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 3),
            },
        ));
        let mut first = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts.clone(),
        );
        c.emit(&mut first).expect("first emit");
        let first_ptr = c
            .iter()
            .next()
            .expect("one diagnostic")
            .message_unchecked()
            .as_ptr();

        // A second surface over the same context: a new diagnostic gives it pending work, and the
        // already-reported one must come through untouched.
        c.push(Diagnostic::error("second"));
        let mut second = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        c.emit(&mut second).expect("second emit");
        assert_eq!(
            c.iter()
                .next()
                .expect("one diagnostic")
                .message_unchecked()
                .as_ptr(),
            first_ptr,
            "the second emitter re-humanized a diagnostic the first had already materialized"
        );
    }

    /// A filtered emit leaves a drop below the frontier. The next *unfiltered* emit must not re-render it:
    /// all four humanize arms sweep from the same frontier, so "no filter" is not a licence to rewind to
    /// `humanized_len` — those diagnostics sit in the never-re-emitted prefix.
    #[test]
    fn an_all_keep_emit_after_a_filtered_emit_does_not_rehumanize_the_drop() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _guard = acquire_test_lang_lock();
        Lang::set(Lang::En);
        let mut opts = crate::diagnostics::DiagOpts::default();
        opts.only_files = vec!["keep.ps".into()];
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("dropped").with_file_name("drop.ps"));
        c.push(Diagnostic::warning("kept").with_file_name("keep.ps"));

        let mut filtered = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        c.emit(&mut filtered).expect("filtered emit");
        assert!(
            !c.iter().next().expect("drop").is_humanized(),
            "the filtered-out diagnostic stays raw"
        );
        assert!(c.iter().nth(1).expect("kept").is_humanized());

        let mut unfiltered = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            crate::diagnostics::DiagOpts::default(),
        );
        c.emit(&mut unfiltered).expect("unfiltered emit");
        assert!(
            !c.iter().next().expect("drop").is_humanized(),
            "an unfiltered emit must not re-render a diagnostic the filter dropped"
        );
    }

    #[test]
    fn max_errors_skips_humanizing_budget_suppressed_diagnostics() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;
        use crate::diagnostics::{DiagOpts, JsonRenderer};

        let mut opts = DiagOpts::default();
        opts.max_errors = Some(1);
        let mut emitter = Emitter::new(
            JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        let mut c = DiagCtxt::new();
        for i in 0..5u32 {
            c.push(Diagnostic::error_kind(DiagnosticKind::NameNotFound {
                name: format!("n{i}").into(),
                span: Span::new(FileId::DUMMY, i, i + 1),
                suggestions: crate::smallvec::SmallVec::new(),
            }));
        }
        assert_eq!(c.iter().filter(|d| d.is_humanized()).count(), 0);
        c.emit(&mut emitter).expect("emit");

        // Only the admitted diagnostic paid for a message; the four budget-suppressed ones did not
        // (the win), but they are still counted by the tallies (the correctness constraint).
        assert!(c.iter().next().expect("first").is_humanized());
        assert_eq!(
            c.iter().filter(|d| d.is_humanized()).count(),
            1,
            "budget-suppressed diagnostics must not be humanized"
        );
        assert_eq!(c.summary(), (5, 0), "every diagnostic still counts");
        assert!(c.emit_frontier.dropped_unhumanized());

        // Inspection must still materialize them: the lazy contract leaves them recoverable.
        c.humanize_pending();
        assert!(
            c.iter().all(|d| d.is_humanized()),
            "inspection must cover budget-suppressed diagnostics"
        );
    }

    #[test]
    fn filtered_and_budgeted_emit_humanizes_only_the_admitted_survivor() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        let named = |i: u32, file: &'static str| {
            Diagnostic::error_kind(DiagnosticKind::NameNotFound {
                name: format!("n{i}").into(),
                span: Span::new(FileId::DUMMY, i, i + 1),
                suggestions: crate::smallvec::SmallVec::new(),
            })
            .with_file_name(file)
        };
        let mut opts = crate::diagnostics::DiagOpts::default();
        opts.only_files = vec![compact_str::CompactString::from("keep.ps")];
        opts.max_errors = Some(1);
        let mut emitter = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        let mut c = DiagCtxt::new();
        // The one arm composing two index spaces — verdicts align to `[base..]`, the admission
        // mask to `[emit_base..]` — was unpinned; an off-by-one here silently drops a survivor or
        // renders a rejected diagnostic.
        c.push(named(0, "keep.ps"));
        c.push(named(1, "drop.ps"));
        c.push(named(2, "keep.ps"));
        c.push(named(3, "keep.ps"));

        c.emit(&mut emitter).expect("emit");

        // The filter keeps 0/2/3; the budget admits only the first, so exactly that one paid for
        // a message.  The filtered-out and budget-suppressed diagnostics stay raw and counted.
        assert!(
            c.iter().next().expect("first").is_humanized(),
            "the admitted survivor renders"
        );
        assert_eq!(
            c.iter().filter(|d| d.is_humanized()).count(),
            1,
            "filter-rejected and budget-suppressed diagnostics must not be humanized"
        );
        assert_eq!(c.summary(), (4, 0), "every diagnostic still counts");
        assert!(c.emit_frontier.dropped_unhumanized());
    }

    #[test]
    fn emit_humanizes_only_the_diagnostics_the_filter_keeps() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        let named = |i: u32, file: &'static str| {
            Diagnostic::error_kind(DiagnosticKind::NameNotFound {
                name: format!("n{i}").into(),
                span: Span::new(FileId::DUMMY, i, i + 1),
                suggestions: crate::smallvec::SmallVec::new(),
            })
            .with_file_name(file)
        };
        let mut opts = crate::diagnostics::DiagOpts::default();
        opts.only_files = vec![compact_str::CompactString::from("keep.ps")];
        let mut emitter = Emitter::new(
            crate::diagnostics::JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        let mut c = DiagCtxt::new();
        c.push(named(0, "keep.ps"));
        c.push(named(1, "drop.ps"));
        c.emit(&mut emitter).unwrap();

        assert!(
            c.iter().next().expect("kept").is_humanized(),
            "the diagnostic the filter keeps must be humanized"
        );
        assert!(
            !c.iter().nth(1).expect("filtered").is_humanized(),
            "a filtered diagnostic must never be humanized — that was the whole cost"
        );
    }

    /// A filtered emit humanizes only the survivors, leaves the dropped ones raw, and
    /// still records that every index has been *processed* — the contract
    /// `humanize_pending_for` documents and the reason the second (`emit_seen_len`)
    /// cursor exists.
    #[test]
    fn humanize_pending_for_skips_dropped_and_keeps_both_frontiers_honest() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        let named = |i: u32| {
            Diagnostic::error_kind(DiagnosticKind::NameNotFound {
                name: format!("missing_{i}").into(),
                span: Span::new(FileId::DUMMY, i, i + 1),
                suggestions: crate::smallvec::SmallVec::new(),
            })
            .with_file_name(format!("f{i}.ps"))
        };
        let mut c = DiagCtxt::new();
        c.push(named(0));
        c.push(named(1));
        c.push(named(2));

        // Drop the middle one, as a `--only-files` filter would.
        c.humanize_pending_for(|d| d.file_name() != "f1.ps");
        assert!(
            c.iter().next().expect("first").is_humanized(),
            "survivor before the drop must be humanized"
        );
        assert!(
            !c.iter().nth(1).expect("middle").is_humanized(),
            "a dropped diagnostic must stay raw — it is never rendered"
        );
        assert!(
            c.iter().nth(2).expect("last").is_humanized(),
            "survivors after the drop must be humanized too (the pass is not bounded by \
             the contiguous prefix)"
        );
        assert_eq!(
            c.emit_frontier.humanized(), 1,
            "the contiguous humanized prefix stops at the dropped diagnostic"
        );
        assert_eq!(
            c.emit_frontier.seen(),
            3,
            "but every index is processed for emit, so no later emit re-filters them"
        );

        // A second pass with a different filter must not re-examine processed indices.
        c.humanize_pending_for(|_| true);
        assert_eq!(
            c.emit_frontier.seen(),
            c.len(),
            "re-processing would be the O(stale) leak"
        );

        // Inspection (`humanize_pending`) still covers the skipped one.
        c.humanize_pending();
        assert!(
            c.iter().nth(1).expect("middle").is_humanized(),
            "inspection must cover what the filter skipped"
        );
        assert_eq!(c.emit_frontier.humanized(), c.len());
    }

    /// An all-keep emit after a filtered one must humanize **only the pending suffix**.  The fast
    /// path used to call `humanize_pending()` whenever an earlier filtered emit had left a drop
    /// below the frontier, which re-rendered every historical drop — one full Fluent pass over
    /// diagnostics that will never be shown, paid at a surprising time, and contradicting the
    /// documented "a filtered diagnostic is never humanized" contract.
    #[test]
    fn an_all_keep_emit_does_not_humanize_a_previous_drop() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("dropped").with_file_name("drop.ps"));
        c.push(Diagnostic::warning("kept").with_file_name("keep.ps"));
        c.humanize_pending_for(|d| d.file_name() != "drop.ps");
        assert!(!c.iter().next().unwrap().is_humanized());
        assert!(c.iter().nth(1).unwrap().is_humanized());
        assert!(
            c.emit_frontier.dropped_unhumanized(),
            "fixture must leave a drop below the frontier"
        );

        c.push(Diagnostic::warning("later"));
        c.humanize_pending_for(|_| true);
        assert!(
            !c.iter().next().unwrap().is_humanized(),
            "an all-keep emit must not re-render a previously dropped diagnostic"
        );
        assert!(
            c.iter().nth(2).unwrap().is_humanized(),
            "the newly pending diagnostic is still humanized by the fast path"
        );

        // Inspection is what covers the drop, per `humanize_pending`'s contract.
        c.humanize_pending();
        assert!(
            c.iter().next().unwrap().is_humanized(),
            "inspection must still cover what the filter skipped"
        );
    }

    /// The same contract through the verdict fast path (`DiagCtxt::emit`'s entry).
    #[test]
    fn the_verdict_fast_path_does_not_humanize_a_previous_drop() {
        use crate::diagnostics::{DiagFilter, DiagOpts};

        let mut opts = DiagOpts::default();
        opts.only_files = vec!["keep.ps".into()];
        let filter = DiagFilter::from_opts(&opts);

        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("dropped").with_file_name("drop.ps"));
        c.push(Diagnostic::warning("kept").with_file_name("keep.ps"));
        let verdicts: Vec<_> = c.iter().map(|d| filter.verdict(d)).collect();
        c.humanize_pending_for_verdicts(0, &verdicts);
        assert!(!c.iter().next().unwrap().is_humanized());
        assert!(c.iter().nth(1).unwrap().is_humanized());

        c.push(Diagnostic::warning("later").with_file_name("keep.ps"));
        let verdicts: Vec<_> = c.iter().map(|d| filter.verdict(d)).collect();
        c.humanize_pending_for_verdicts(0, &verdicts);
        assert!(
            !c.iter().next().unwrap().is_humanized(),
            "the all-keep fast path must not re-render the historical drop"
        );
        assert!(c.iter().nth(2).unwrap().is_humanized());
    }

    /// A caller-supplied predicate advances `emit_seen_len`, so the frontier no longer describes
    /// any emitter's filter.  A same-epoch emit must **not** trust it: the diagnostic the
    /// predicate dropped was never humanized, and `humanize_pending_for_verdicts`'s frontiers
    /// already claim it was processed — so without the epoch reset the batch renders it with an
    /// empty message (a debug assert in Phase 1, release-silent otherwise).
    #[test]
    fn a_foreign_predicate_frontier_is_not_trusted_by_a_same_epoch_emit() {
        use crate::diagnostics::{DiagOpts, JsonRenderer};

        let mut opts = DiagOpts::default();
        // Non-empty: the filtered emit path is the one with the epoch guard and the frontier
        // fast path (`humanize_pending` never reaches either).
        opts.only_codes = vec!["E030".into()];
        let mut emitter = Emitter::new(
            JsonRenderer::new(false),
            crate::diagnostics::sink::string(),
            opts,
        );
        let mk = |m: &'static str| Diagnostic::error(m).with_code_str("E030");

        let mut c = DiagCtxt::new();
        c.push(mk("a"));
        c.push(mk("b"));
        c.emit(&mut emitter).expect("first emit");
        assert_eq!(
            c.emit_frontier.seen(),
            2,
            "fixture: emit advanced the frontier"
        );

        // A predicate that is *not* the emitter's filter advances the frontier and drops the new
        // diagnostic before humanizing it.
        c.push(mk("c"));
        c.humanize_pending_for(|d| d.message_unchecked() != "c");
        assert!(
            !c.iter().nth(2).expect("third").is_humanized(),
            "fixture: the foreign predicate must leave its drop un-humanized"
        );
        assert_eq!(c.emit_frontier.seen(), 3);
        assert_eq!(c.emit_frontier.humanized(), 2);

        // Same emitter (same filter epoch): the frontier must be re-derived, not trusted.
        c.emit(&mut emitter).expect("second emit");
        assert!(
            c.iter().nth(2).expect("third").is_humanized(),
            "the emit rendered a diagnostic a foreign predicate left un-humanized"
        );
    }

    /// `drain_reported` with an *un-humanized* prefix must leave the survivor re-armed.
    #[test]
    fn drain_reported_with_an_unhumanized_prefix_covers_the_survivor() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("one"));
        c.push(Diagnostic::warning("two"));
        assert_eq!(c.emit_frontier.humanized(), 0, "pushed, never humanized");
        c.mark_all_reported();
        c.push(Diagnostic::warning("three"));
        let drained = c.drain_reported();
        assert_eq!(drained.len(), 2);
        // The prefix left the vector: both cursors shift down to 0, so the survivor is
        // still covered by the next pass (`saturating_sub` is the branch this pins).
        assert_eq!(c.emit_frontier.humanized(), 0);
        assert_eq!(c.emit_frontier.seen(), 0);
        c.humanize_pending();
        assert!(
            c.iter().next().expect("survivor").is_humanized(),
            "the survivor must be humanized after the drain"
        );
    }

    #[test]
    fn drain_unreported_resets_the_humanized_frontier() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("w"));
        c.humanize_pending();
        assert_eq!(c.emit_frontier.humanized(), 1);
        let drained = c.drain_unreported();
        assert_eq!(drained.len(), 1);
        assert_eq!(c.diags.len(), 0);
        assert_eq!(
            c.emit_frontier.humanized(), 0,
            "frontier must follow the emptied vector"
        );
        // Must not panic (the slice would start past the end).
        c.humanize_pending();
        // A kind-built diagnostic pushed after the drain must still be humanized.
        c.push(Diagnostic::error_kind(DiagnosticKind::NameNotFound {
            name: "missing".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec::SmallVec::new(),
        }));
        c.humanize_pending();
        assert!(
            c.iter().next().expect("one diagnostic").is_humanized(),
            "a post-drain push must be covered by the frontier"
        );
    }

    /// The fast path drains **before** refreshing: `refresh_unsourced_flag` only clears on an empty
    /// `self.diags`, so refreshing before the take left both flags armed against an empty context —
    /// the postcondition its doc states.  This also pins `dropped_unhumanized`'s post-drain state.
    #[test]
    fn drain_unreported_fast_path_clears_the_unsourced_flags() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("unsourced"));
        assert!(
            c.may_have_unsourced_suffix,
            "a sourceless push must arm the attachment-scan gate"
        );
        let drained = c.drain_unreported();
        assert_eq!(drained.len(), 1);
        assert!(
            !c.may_have_unsourced_prefix && !c.may_have_unsourced_suffix,
            "an emptied context must not keep the scan gate armed"
        );
        assert!(
            !c.emit_frontier.dropped_unhumanized(),
            "nothing is dropped from an empty context"
        );
    }

    #[test]
    fn drain_unreported_leaves_reported() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.mark_all_reported();
        c.push(Diagnostic::warning("b"));
        let drained = c.drain_unreported();
        assert_eq!(drained.len(), 1);
        assert!(drained[0].is_warning());
        assert_eq!(c.reported().len(), 1);
        assert!(c.unreported().is_empty());
    }

    #[test]
    fn drain_reported_edge_splits() {
        // reported_len == 0: nothing to drain, the buffer stays intact.
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.push(Diagnostic::warning("b"));
        let drained = c.drain_reported();
        assert!(drained.is_empty());
        assert_eq!(c.len(), 2, "unreported diags must remain untouched");

        // reported_len == len: everything drains, the buffer is emptied.
        c.mark_all_reported();
        let drained = c.drain_reported();
        assert_eq!(drained.len(), 2);
        assert_eq!(c.len(), 0);

        // Mixed split: one reported, one unreported.
        c.push(Diagnostic::error("c"));
        c.mark_all_reported();
        c.push(Diagnostic::warning("d"));
        let drained = c.drain_reported();
        assert_eq!(drained.len(), 1);
        assert!(drained[0].is_error());
        assert_eq!(c.len(), 1);
        assert!(c.unreported()[0].is_warning());
    }

    #[test]
    fn truncate_unreported_keeps_reported() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.mark_all_reported();
        c.push(Diagnostic::error("b"));
        c.push(Diagnostic::error("c"));
        let before = c.unreported_len();
        assert_eq!(before, 2);
        c.truncate_unreported(1);
        assert_eq!(c.unreported_len(), 1);
        assert_eq!(c.reported().len(), 1);
    }

    /// `mark_all_reported` must clear BOTH unreported tallies: with only the
    /// error count cleared, `for_each_warning`'s `warnings ==
    /// unreported_warnings` fast path scans the empty unreported suffix and
    /// silently drops the reported warnings.
    #[test]
    fn mark_all_reported_clears_the_unreported_warning_tally() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("w"));
        c.mark_all_reported();
        let mut seen = 0;
        c.for_each_warning(|_| seen += 1);
        assert_eq!(seen, 1, "the reported warning must still be enumerated");
        assert_eq!(c.warning_count(), 1);

        // A later downgrade gates on the same tally: it must not resurrect the
        // already-reported warning, which would double-count it as unreported.
        c.warnings_to_infos();
        assert_eq!(c.warning_count(), 1);
        assert!(c.diags[0].is_warning(), "reported warning was converted");

        // A push after the mark starts from a clean base.
        c.push(Diagnostic::warning("w2"));
        c.warnings_to_infos();
        assert!(c.diags[0].is_warning(), "reported warning was converted");
        assert!(!c.diags[1].is_warning());
        assert_eq!(c.warning_count(), 1);
    }

    /// Dropping the whole unreported suffix takes the O(1) tally path; the
    /// tallies must come out exactly as the per-diagnostic subtraction would
    /// leave them.
    #[test]
    fn truncate_unreported_to_zero_clears_unreported_tallies() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("reported-error"));
        c.push(Diagnostic::warning("reported-warning"));
        c.mark_all_reported();
        c.push(Diagnostic::error("dropped-error"));
        c.push(Diagnostic::warning("dropped-warning"));
        c.push(Diagnostic::note("dropped-note"));
        assert_eq!(c.unreported_len(), 3);

        c.truncate_unreported(0);
        assert_eq!(c.unreported_len(), 0);
        assert_eq!(c.reported().len(), 2);
        assert_eq!(c.error_count(), 1);
        assert_eq!(c.warning_count(), 1);
        assert!(!c.has_unreported_errors());

        let mut warnings = 0;
        c.for_each_warning(|_| warnings += 1);
        assert_eq!(warnings, 1, "the reported warning must survive");
    }

    /// A stale (too large) count is clamped in release instead of silently
    /// truncating nothing.
    #[test]
    fn truncate_unreported_clamps_a_stale_count() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("a"));
        c.push(Diagnostic::error("b"));
        // `usize::MAX` reproduces the release-mode wrap the saturating add and
        // the clamp exist to prevent.
        let stale = if cfg!(debug_assertions) {
            2
        } else {
            usize::MAX
        };
        c.truncate_unreported(stale);
        assert_eq!(c.unreported_len(), 2);
        assert_eq!(c.error_count(), 2);
    }

    /// The `saturating_add` guard is only reachable where the debug assert is
    /// compiled out, and only with a non-empty reported prefix: with
    /// `reported_len > 0`, `reported_len + usize::MAX` wraps (dropping every
    /// diagnostic) unless the add saturates and the `min` clamps.  The test
    /// above exercises `reported_len == 0`, where no wrap can happen.
    #[cfg(not(debug_assertions))]
    #[test]
    fn truncate_unreported_saturates_with_a_reported_prefix() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("reported"));
        c.mark_all_reported();
        c.push(Diagnostic::warning("kept"));
        c.truncate_unreported(usize::MAX);
        assert_eq!(c.reported().len(), 1, "the reported prefix must survive");
        assert_eq!(c.unreported_len(), 1, "nothing to truncate");
        assert_eq!(c.error_count(), 1);
        assert_eq!(c.warning_count(), 1);
    }

    #[test]
    fn extend_applies_warning_filter() {
        let mut c = DiagCtxt::new();
        c.set_can_emit_warnings(false);
        c.extend(vec![Diagnostic::error("e"), Diagnostic::warning("w")]);
        assert_eq!(c.len(), 1);
        assert_eq!(c.unreported_len(), 1);
        assert!(c.unreported()[0].is_error());
        // Any IntoIterator works, and each item still goes through `push`.
        c.extend(std::iter::once(Diagnostic::warning("w2")));
        assert_eq!(c.len(), 1);
    }

    /// Pin: the same batch through `extend` and through `extend_from_vec`
    /// must report the same number of suppressed warnings.  The `retain` path
    /// dropped them before `push` could count them, so this parity was the whole
    /// bug.
    #[test]
    fn suppressed_count_parity_between_extend_and_extend_from_vec() {
        let batch = || {
            (0..8)
                .map(|i| {
                    if i % 2 == 0 {
                        Diagnostic::warning("w")
                    } else {
                        Diagnostic::error("e")
                    }
                })
                .collect::<Vec<_>>()
        };

        let mut via_extend = DiagCtxt::new();
        via_extend.set_can_emit_warnings(false);
        via_extend.extend(batch());

        let mut via_vec = DiagCtxt::new();
        via_vec.set_can_emit_warnings(false);
        via_vec.extend_from_vec(batch());

        assert_eq!(via_extend.suppressed_warning_count(), 4);
        assert_eq!(
            via_vec.suppressed_warning_count(),
            via_extend.suppressed_warning_count(),
            "the pre-filtered path must credit the same suppressions"
        );
        assert_eq!(via_vec.error_count(), via_extend.error_count());
        assert_eq!(via_vec.warning_count(), 0);
    }

    /// Pin: the two region flags are exact, so a clean suffix audit clears
    /// only the suffix flag and the O(1) `attach_source` gate survives a
    /// long-lived context with a reported prefix.
    #[test]
    fn unsourced_flags_are_per_region() {
        let mut ctx = DiagCtxt::new();
        ctx.push(Diagnostic::error("no source"));
        ctx.mark_all_reported();
        assert!(ctx.may_have_unsourced_prefix);
        assert!(!ctx.may_have_unsourced_suffix);

        // A clean suffix audit must not clear the prefix flag (the prefix was
        // never audited), but it does clear the suffix flag exactly.
        ctx.audit_source_attachment();
        assert!(ctx.may_have_unsourced_prefix);
        assert!(!ctx.may_have_unsourced_suffix);

        // A full-vector patch clears both, and the fast path is armed again.
        ctx.attach_source("src/x.ps");
        assert!(!ctx.may_have_unsourced_prefix);
        assert!(!ctx.may_have_unsourced_suffix);
        for d in ctx.iter() {
            assert!(d.source().is_some());
        }
    }

    /// `can_emit_warnings` is a *push-time* gate: diagnostics pushed before the
    /// flag was cleared stay in the context and are emitted; only later pushes
    /// are suppressed.  Its doc block used to sit on the function below (together
    /// with a second, duplicate `#[test]`), which left this contract with **no**
    /// executable coverage at all — the attributes and the prose were paired by
    /// proximity, and neither was where it belonged.
    #[test]
    fn warning_gate_is_push_time_not_emit_time() {
        use crate::diagnostics::DiagOpts;
        use crate::diagnostics::renderers::JsonRenderer;
        use crate::diagnostics::sink::DiagnosticSink;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct SharedSink(Rc<RefCell<String>>);
        // `DiagnosticSink` is sealed and requires `write_fmt`; the blanket
        // `impl<W: Write>` covers this test sink as soon as it implements
        // `Write`, which also exercises the production sink path.
        impl io::Write for SharedSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0
                    .borrow_mut()
                    .push_str(simdutf8::basic::from_utf8(buf).expect("diagnostic output is UTF-8"));
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let out = Rc::new(RefCell::new(String::new()));
        let captured = Rc::clone(&out);
        let mut emitter = Emitter::new(
            JsonRenderer::new(false),
            move || SharedSink(Rc::clone(&captured)),
            DiagOpts::default(),
        );
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::warning("early"));
        c.set_can_emit_warnings(false);
        c.push(Diagnostic::warning("late"));
        // The late push was suppressed...
        assert_eq!(c.len(), 1);
        assert_eq!(c.unreported_len(), 1);
        // ...but the early warning is still emitted.
        c.emit(&mut emitter).unwrap();
        assert!(!c.has_unreported());
        assert!(
            out.borrow().contains("early"),
            "pre-existing warning must still be emitted: {out:?}"
        );
        assert!(
            !out.borrow().contains("late"),
            "suppressed push must not be emitted: {out:?}"
        );
    }

    #[test]
    fn unreported_error_count_tracks_push_truncate_and_report() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("first"));
        assert!(c.has_unreported_errors());
        c.truncate_unreported(0);
        assert!(!c.has_unreported_errors());
        drop(c);
    }

    #[test]
    fn emit_advances_partition_and_does_not_duplicate() {
        use crate::diagnostics::DiagOpts;
        use crate::diagnostics::emitter::Emitter;
        use crate::diagnostics::renderers::JsonRenderer;
        use crate::diagnostics::sink::DiagnosticSink;
        use std::cell::RefCell;
        use std::rc::Rc;

        struct SharedSink(Rc<RefCell<String>>);
        // `DiagnosticSink` is sealed and requires `write_fmt`; the blanket
        // `impl<W: Write>` covers this test sink as soon as it implements
        // `Write`, which also exercises the production sink path.
        impl io::Write for SharedSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0
                    .borrow_mut()
                    .push_str(simdutf8::basic::from_utf8(buf).expect("diagnostic output is UTF-8"));
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let out = Rc::new(RefCell::new(String::new()));
        let captured = Rc::clone(&out);
        let mut emitter = Emitter::new(
            JsonRenderer::new(false),
            move || SharedSink(Rc::clone(&captured)),
            DiagOpts::default(),
        );
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("boom"));
        c.emit(&mut emitter).unwrap();
        assert!(!c.has_unreported());
        // Nothing new was pushed, so a second emit must not re-render it.
        c.emit(&mut emitter).unwrap();
        let rendered = out.borrow();
        assert_eq!(rendered.matches("boom").count(), 1, "out: {rendered}");
    }

    #[test]
    fn fatal_is_not_downgraded() {
        let mut c = DiagCtxt::new();
        let mut d = Diagnostic::error("fatal-boom");
        d.set_level(crate::diagnostics::DiagnosticLevel::Fatal);
        c.push(d);
        c.errors_to_warnings();
        assert_eq!(
            c.iter().next().unwrap().level(),
            crate::diagnostics::DiagnosticLevel::Fatal
        );
        assert_eq!(c.warning_count(), 0);
        c.errors_to_infos();
        assert_eq!(
            c.iter().next().unwrap().level(),
            crate::diagnostics::DiagnosticLevel::Fatal
        );
    }

    #[test]
    fn errors_to_warnings_respects_disabled_gate() {
        let mut c = DiagCtxt::new();
        c.set_can_emit_warnings(false);
        c.push(Diagnostic::error("e"));
        c.errors_to_warnings();
        assert_eq!(c.error_count(), 1);
        assert_eq!(c.warning_count(), 0);
        assert_eq!(
            c.iter().next().unwrap().level(),
            crate::diagnostics::DiagnosticLevel::Error
        );
    }

    /// An all-warning batch through the exact-hint branch under a closed gate:
    /// nothing survives, every warning is credited, and the optimistic capacity is
    /// given back (so a later push does not inherit it).
    #[test]
    fn all_warning_exact_batch_is_counted_and_releases_its_reserve() {
        let mut c = DiagCtxt::new();
        c.set_can_emit_warnings(false);
        c.extend(vec![Diagnostic::warning("a"), Diagnostic::warning("b")]);
        assert_eq!(c.len(), 0);
        assert_eq!(c.error_count(), 0);
        assert_eq!(c.warning_count(), 0);
        assert_eq!(c.suppressed_warning_count(), 2);
        c.push(Diagnostic::error("e"));
        assert_eq!(c.len(), 1);
        assert_eq!(c.error_count(), 1);
    }

    /// The region fast paths must be *tally-exact*: prefix-only, suffix-only and
    /// mixed batches all visit exactly the diagnostics the tallies promise.
    #[test]
    fn region_fast_paths_visit_exactly_the_tallied_diagnostics() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e1"));
        c.push(Diagnostic::warning("w1"));
        // Suffix-only.
        assert_eq!(c.errors().count(), c.error_count());
        assert_eq!(c.warnings().count(), c.warning_count());
        let mut n = 0;
        c.for_each_error(|_| n += 1);
        assert_eq!(n, c.error_count());

        // Prefix-only (everything reported).
        c.mark_all_reported();
        assert_eq!(c.errors().count(), c.error_count());
        assert_eq!(c.warnings().count(), c.warning_count());
        let mut n = 0;
        c.for_each_warning(|_| n += 1);
        assert_eq!(n, c.warning_count());

        // Mixed: one more of each in the suffix.
        c.push(Diagnostic::error("e2"));
        c.push(Diagnostic::warning("w2"));
        assert_eq!(c.errors().count(), c.error_count());
        assert_eq!(c.warnings().count(), c.warning_count());
        assert_eq!(
            c.errors()
                .map(|d| d.message().to_string())
                .collect::<Vec<_>>(),
            vec!["e1".to_string(), "e2".to_string()],
            "the region range must not reorder or drop entries"
        );
        assert_eq!(
            c.warnings()
                .map(|d| d.message().to_string())
                .collect::<Vec<_>>(),
            vec!["w1".to_string(), "w2".to_string()]
        );
    }

    /// A `Fatal` in the suffix is counted by `unreported_errors` (the `is_error`
    /// bridge) but is **not** an `Error` conversion, so `errors_to_warnings` must
    /// move exactly the `Error`s and leave the Fatal untouched — including its
    /// presence in `error_count`.
    #[test]
    fn errors_to_warnings_downgrades_errors_but_never_fatal() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::fatal("f"));
        c.push(Diagnostic::error("e"));
        c.push(Diagnostic::warning("w"));
        let errors_before = c.error_count();
        c.errors_to_warnings();
        assert_eq!(c.error_count(), errors_before - 1);
        assert!(
            c.iter()
                .any(|d| d.level() == crate::diagnostics::DiagnosticLevel::Fatal),
            "the Fatal must survive the downgrade"
        );
        assert_eq!(c.warning_count(), 2, "the Error became a warning");
        assert_eq!(c.len(), 3, "a downgrade never drops diagnostics");
    }

    /// `Clone` must copy every derived tally consistently: the clone's accessors
    /// have to agree with a fresh scan of the clone's own diagnostics.
    #[test]
    fn clone_tallies_agree_with_a_scan_of_the_clone() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::error("e1"));
        c.push(Diagnostic::warning("w1"));
        c.push(Diagnostic::fatal("f1"));
        c.mark_all_reported();
        c.push(Diagnostic::error("e2"));
        let clone = c.clone();
        let scanned_errors = clone.iter().filter(|d| d.is_error()).count();
        let scanned_warnings = clone.iter().filter(|d| d.is_warning()).count();
        assert_eq!(clone.error_count(), scanned_errors);
        assert_eq!(clone.warning_count(), scanned_warnings);
        assert_eq!(clone.len(), c.len());
    }

    /// The parallel `humanize_pending` must produce exactly what the serial loop did.
    ///
    /// Humanization is the last serial stage feeding the emitter's parallel renderer, so
    /// it is chunked over disjoint `&mut [Diagnostic]` once the batch is large enough.
    /// Safe without language plumbing because `Lang` is a process-global `AtomicU8`; the
    /// contract that needs pinning is simply *equality with the serial result*.
    #[test]
    fn parallel_humanize_pending_matches_the_serial_loop() {
        // This test renders on ~200 diagnostics across a thread-pool boundary, so it reads
        // the process-global `Lang`.  Without the lock a parallel `Lang`-mutating test can
        // flip the locale between the parallel batch and the serial reference and fail
        // spuriously — every other rendering test takes it for exactly this reason.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        // Comfortably above `PARALLEL_HUMANIZE_MIN`, so the chunked path runs.
        let make = |i: usize| {
            Diagnostic::error_kind(DiagnosticKind::NameNotFound {
                name: format!("missing_{i}").into(),
                span: Span::new(FileId::DUMMY, i as u32, i as u32 + 1),
                suggestions: smallvec::SmallVec::new(),
            })
        };

        let mut parallel = DiagCtxt::new();
        for i in 0..200 {
            parallel.push(make(i));
        }
        parallel.humanize_pending();

        // Serial reference over a freshly built batch.
        let mut serial: Vec<Diagnostic<'_>> = (0..200).map(make).collect();
        for diag in &mut serial {
            diag.humanize();
        }

        let parallel = parallel.into_inner();
        assert_eq!(parallel.len(), serial.len());
        for (i, (p, s)) in parallel.iter().zip(serial.iter()).enumerate() {
            assert!(p.is_humanized(), "diagnostic {i} not humanized");
            assert_eq!(p.message(), s.message(), "diagnostic {i} message");
            assert_eq!(p.spans().first(), s.spans().first(), "diagnostic {i} span");
            assert_eq!(p.labels().len(), s.labels().len(), "diagnostic {i} labels");
        }
    }

    #[test]
    fn zero_tallies_skip_filter_scans() {
        let mut c = DiagCtxt::new();
        c.push(Diagnostic::note("n"));
        let mut called = false;
        c.for_each_error(|_| called = true);
        c.for_each_warning(|_| called = true);
        c.errors_to_warnings();
        c.errors_to_infos();
        assert!(!called);
        assert_eq!(c.error_count(), 0);
        assert_eq!(c.warning_count(), 0);
    }
}
