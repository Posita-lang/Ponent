//! The emitter: the only layer that performs I/O.
//!
//! An [`Emitter`] pairs a pure [`Renderer`] with a [`MakeSink`] factory.  It
//! owns the batch loop — `begin`, one `render` per diagnostic, the summary,
//! `end`, flush — and is the sole place that touches a sink.  Renderers never
//! see an `io::Write`; sinks never see a `Diagnostic`.

use crate::diagnostics::render::{
    Fingerprint, PRELOAD_SLOTS, PreloadedSource, RenderCtx, Renderer, SharedRenderState,
    SharedSources, source_fingerprint,
};
use crate::diagnostics::sink::{DiagnosticSink, MakeSink};
use crate::diagnostics::{DiagFilter, DiagOpts, Diagnostic, LineIndex, SharedSourceTables};
use crate::smallvec::SmallVec;
use compact_str::CompactString;
use std::io;

/// Test-only arrival counter: proves the resident-pool path was actually taken, so
/// a "parallel == serial" test cannot pass vacuously through the serial branch.
#[cfg(test)]
static PARALLEL_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Written for a diagnostic whose render (or worker setup) panicked.
///
/// The **flat-text** form: correct for every human-oriented format, and wrong
/// for a structured one — [`Renderer::render_internal_error`] exists so JSON can
/// override it, because prose inside a JSON array yields a stream no consumer
/// can parse.
pub(crate) const RENDER_PANIC_PLACEHOLDER: &str = "<internal: diagnostic rendering panicked>\n";

/// Fill `buf` with the renderer's internal-error placeholder, without letting the
/// placeholder itself unwind.
///
/// `render_internal_error` is user-written UI code just like `render_into`, so it
/// can panic too.  In the streaming/dynamic paths a panic here would unwind the
/// worker *before* it fills its slot, and the consumer waits on a slot no other
/// worker can fill (claims are unique) — a permanent hang.  The fallback is the
/// flat-text constant on purpose: a fallback for the fallback must be total, and
/// flat text in a JSON stream is degraded but bounded.
fn fill_internal_error<R: Renderer>(renderer: &R, buf: &mut String) {
    buf.clear();
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        renderer.render_internal_error(buf);
    }))
    .is_ok();
    if !ok {
        buf.clear();
        buf.push_str(RENDER_PANIC_PLACEHOLDER);
    }
}

/// Restores the one-batch permit on unwind, or retires the pool if the permit
/// was already handed to it.
///
/// `submit` consumes the permit by value, so any unwind after that point leaves
/// the pool's in-flight state unknown *and* the permit unobtainable.  Restoring
/// only on the success path meant one recoverable panic made every later
/// parallel batch panic; retiring instead degrades to the serial path, which is
/// always correct.
struct BatchPermit<'a> {
    slot: &'a std::sync::Mutex<Option<crate::pool::BatchToken>>,
    retired: &'a std::sync::atomic::AtomicBool,
    token: Option<crate::pool::BatchToken>,
}

impl<'a> BatchPermit<'a> {
    fn take(
        slot: &'a std::sync::Mutex<Option<crate::pool::BatchToken>>,
        retired: &'a std::sync::atomic::AtomicBool,
    ) -> Self {
        let token = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        Self {
            slot,
            retired,
            token,
        }
    }
}

impl Drop for BatchPermit<'_> {
    fn drop(&mut self) {
        match self.token.take() {
            Some(token) => *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(token),
            // Handed to `submit` and never returned: never start another
            // parallel batch on this pool.
            None => self
                .retired
                .store(true, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

pub mod stylesheet;

/// Distinct-file set used by the batch summary, shaped for the access pattern:
/// the overwhelmingly common batch draws from 1–2 files, where a handful of
/// `eq` checks against a `SmallVec` beat hashing a `CompactString`.
///
/// The set is stored as its **ground truth** — an id set plus an anonymous-name
/// set with the invariant `anon ∩ claimed = ∅` — and `len()` is their sum.  The
/// previous shape additionally maintained a materialized key set that was a
/// derived cache of exactly that sum, kept coherent with three hash containers by
/// hand and rebuilt after every parallel union.  Deleting it removes the
/// stale-rebuild window and the claim/alias bookkeeping the file-count bugs kept
/// landing in.
struct FilesSeen {
    /// The last key inserted or claimed.  Diagnostics arrive grouped by file, so
    /// most `insert` calls repeat the previous key and exit on one compare.
    last: Option<LastKey>,
    /// The `(FileId, display name)` pair recorded most recently.  Independent of
    /// `last`; a hit skips the alias-bucket probe.  A stale entry is harmless (a
    /// miss falls through to the probe, never a wrong pair).
    last_pair: Option<(crate::ast::FileId, CompactString)>,
    seen: FilesSeenInner,
}

/// The previous key, as an id or an anonymous name.
enum LastKey {
    Id(crate::ast::FileId),
    Name(CompactString),
}

/// Inline capacity of [`FilesSeenInner::Small`].  Used in both the array types
/// and the spill check so the two cannot silently drift apart (changing one
/// without the other would move the spill point).
///
/// **Measurement-gated, deliberately not raised.**  A 5-file batch pays the
/// hash-set spill, and the common batch is 1–2 files, so 4 is tighter than ideal;
/// 8 costs ~500 B of stack per `FilesSeen` and only wins for batches of 5–8.  The
/// decision needs a benchmark over batch shapes (1/2/4/8/16 distinct files), not an
/// argument.
const INLINE_FILES: usize = 4;

enum FilesSeenInner {
    Small {
        /// Distinct `FileId`s.  `len` counts these plus `anon`.
        ids: SmallVec<[crate::ast::FileId; INLINE_FILES]>,
        /// Anonymous display names **not** claimed by any id.
        anon: SmallVec<[CompactString; INLINE_FILES]>,
        /// `FileId` → its display aliases.  Also the Small representation's set of
        /// claimed names (a name appearing here is claimed).
        id_names: SmallVec<[(crate::ast::FileId, CompactString); INLINE_FILES]>,
    },
    Large {
        ids: rustc_hash::FxHashSet<crate::ast::FileId>,
        anon: rustc_hash::FxHashSet<CompactString>,
        /// Names claimed by at least one id (disjoint from `anon`).
        claimed: rustc_hash::FxHashSet<CompactString>,
        /// `FileId` → its display aliases.  Keyed by the integer id so the
        /// membership probe is one hash plus an empty-or-small bucket.
        id_names: rustc_hash::FxHashMap<crate::ast::FileId, SmallVec<[CompactString; 2]>>,
    },
}

/// Test-only count of `last_pair` buffer allocations, per thread.
///
/// Thread-local, not a process-global atomic: the assertion is an exact count, and any
/// other test emitting from another thread would have bumped a shared counter (it did —
/// this became order-dependent the moment two emitter tests ran in parallel).
#[cfg(test)]
thread_local! {
    pub(crate) static LAST_PAIR_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl FilesSeen {
    fn new() -> Self {
        FilesSeen {
            last: None,
            last_pair: None,
            seen: FilesSeenInner::Small {
                ids: SmallVec::new(),
                anon: SmallVec::new(),
                id_names: SmallVec::new(),
            },
        }
    }

    fn last_id(&self) -> Option<crate::ast::FileId> {
        match &self.last {
            Some(LastKey::Id(id)) => Some(*id),
            _ => None,
        }
    }

    fn last_name(&self) -> Option<&str> {
        match &self.last {
            Some(LastKey::Name(name)) => Some(name.as_str()),
            _ => None,
        }
    }

    /// Register `id`, claim `name` if it was anonymous, and record `name` as one of
    /// `id`'s aliases.
    ///
    /// One set operation instead of the old swap-then-rescan: the count is
    /// `ids.len() + anon.len()`, so removing the anonymous spelling and adding the id
    /// is exactly the net the summary needs.
    fn claim_or_alias(&mut self, id: crate::ast::FileId, name: &str) {
        self.remove_anonymous(name);
        self.ensure_id(id);
        self.add_id_name(id, name);
        self.last = Some(LastKey::Id(id));
    }

    /// Remove `name` from the anonymous set, returning whether it was present.
    fn remove_anonymous(&mut self, name: &str) -> bool {
        match &mut self.seen {
            FilesSeenInner::Small { anon, .. } => {
                if let Some(pos) = anon.iter().position(|known| known == name) {
                    anon.swap_remove(pos);
                    true
                } else {
                    false
                }
            }
            FilesSeenInner::Large { anon, .. } => anon.remove(name),
        }
    }

    /// Insert `id` into the id set, spilling the inline representation when full.
    fn ensure_id(&mut self, id: crate::ast::FileId) {
        let spill = match &mut self.seen {
            FilesSeenInner::Small { ids, .. } => {
                if ids.contains(&id) {
                    return;
                }
                if ids.len() < INLINE_FILES {
                    ids.push(id);
                    return;
                }
                true
            }
            FilesSeenInner::Large { ids, .. } => {
                ids.insert(id);
                return;
            }
        };
        if spill {
            self.promote_to_large();
            if let FilesSeenInner::Large { ids, .. } = &mut self.seen {
                ids.insert(id);
            }
        }
    }

    /// Move the inline containers into their hash-set forms.
    ///
    /// `Small`'s `id_names` doubles as its claimed-name set, so the promotion derives
    /// `claimed` from it in the same pass.  The result is the single representation the
    /// union and the large-batch paths work in.
    fn promote_to_large(&mut self) {
        let (ids, anon, claimed, id_names) = {
            let FilesSeenInner::Small {
                ids,
                anon,
                id_names,
            } = &self.seen
            else {
                return;
            };
            let ids: rustc_hash::FxHashSet<crate::ast::FileId> =
                ids.iter().copied().collect();
            let anon: rustc_hash::FxHashSet<CompactString> = anon.iter().cloned().collect();
            let mut claimed = rustc_hash::FxHashSet::default();
            let mut buckets: rustc_hash::FxHashMap<
                crate::ast::FileId,
                SmallVec<[CompactString; 2]>,
            > = rustc_hash::FxHashMap::default();
            for (id, name) in id_names.iter() {
                claimed.insert(name.clone());
                let bucket = buckets.entry(*id).or_default();
                if !bucket.iter().any(|known| known == name) {
                    bucket.push(name.clone());
                }
            }
            (ids, anon, claimed, buckets)
        };
        self.seen = FilesSeenInner::Large {
            ids,
            anon,
            claimed,
            id_names,
        };
    }

    fn insert(&mut self, name: &str, id: Option<crate::ast::FileId>) {
        // Grouped batches repeat the same file: check the last key before any
        // probe that could allocate.
        if let Some(id) = id {
            if self.last_id() == Some(id) {
                // Exact-pair memo: `(id, name)` already recorded means there is
                // nothing to claim or alias.
                if let Some((pair_id, pair_name)) = &self.last_pair
                    && *pair_id == id
                    && pair_name.as_str() == name
                {
                    return;
                }
                self.claim_or_alias(id, name);
                return;
            }
        } else if self.last_name() == Some(name) {
            return;
        }
        // A span-less diagnostic falls back to the display name; a name already
        // recorded (anonymous or claimed) is the same file for summary purposes.
        if id.is_none() && self.name_seen(name) {
            return;
        }
        match id {
            Some(id) => self.claim_or_alias(id, name),
            None => self.add_anonymous(name),
        }
    }

    /// Record `name` as an anonymous file (no `FileId`).
    fn add_anonymous(&mut self, name: &str) {
        debug_assert!(
            !self.name_seen(name),
            "add_anonymous must only see genuinely new names — a claimed or duplicate \
             name belongs to claim_or_alias"
        );
        // Spill by **container**, not only by `ids`: the Small representation's premise is
        // that every container fits `INLINE_FILES`, and its lookups are linear scans.  A
        // batch of anonymous-only files (or one id with many aliases) previously kept the
        // inline repr at unbounded length, so K registrations paid K² comparisons — the
        // quadratic cliff the representation claims not to have.
        if let FilesSeenInner::Small { anon, .. } = &self.seen
            && anon.len() >= INLINE_FILES
        {
            self.promote_to_large();
        }
        match &mut self.seen {
            FilesSeenInner::Small { anon, .. } => {
                anon.push(CompactString::from(name));
            }
            FilesSeenInner::Large { anon, claimed, .. } => {
                if !claimed.contains(name) {
                    anon.insert(CompactString::from(name));
                }
            }
        }
        self.last = Some(LastKey::Name(CompactString::from(name)));
    }

    // `claim_anonymous` is gone: `claim_or_alias` performs the same net set
    // operation (drop the anonymous spelling, ensure the id, record the alias).

    fn add_id_name(&mut self, id: crate::ast::FileId, name: &str) {
        if let Some((last_id, last_name)) = &self.last_pair
            && *last_id == id
            && last_name == name
        {
            return;
        }
        match &mut self.seen {
            FilesSeenInner::Small { id_names, .. } => {
                if !id_names
                    .iter()
                    .any(|(known_id, known_name)| *known_id == id && known_name == name)
                {
                    // Spill by container (see `add_anonymous`): one id with many display
                    // names must not keep the linear-scan representation unbounded.
                    if id_names.len() >= INLINE_FILES {
                        self.promote_to_large();
                        if let FilesSeenInner::Large {
                            claimed, id_names, ..
                        } = &mut self.seen
                        {
                            claimed.insert(CompactString::from(name));
                            id_names
                                .entry(id)
                                .or_default()
                                .push(CompactString::from(name));
                        }
                        return;
                    }
                    id_names.push((id, CompactString::from(name)));
                }
            }
            FilesSeenInner::Large {
                claimed, id_names, ..
            } => {
                // Probe before allocating: `CompactString::from` heap-allocates
                // once a name outgrows the inline store, and a batch that keeps
                // re-seeing the same files paid that allocation only for
                // `insert` to drop it.  `claimed` is probed borrow-free.
                if !claimed.contains(name) {
                    claimed.insert(CompactString::from(name));
                }
                // Bucket probe first, so the common (already-seen) case allocates
                // nothing: `get` is an integer hash, and the bucket is empty or holds
                // this file's aliases.
                if !id_names
                    .get(&id)
                    .is_some_and(|bucket| bucket.iter().any(|known| known == name))
                {
                    id_names
                        .entry(id)
                        .or_default()
                        .push(CompactString::from(name));
                }
            }
        }
        // Reuse the stored buffer instead of building a fresh `CompactString` on every
        // non-early-return call.  The memo is a one-entry cache, so it is overwritten on
        // essentially every miss — and `CompactString::from` heap-allocates once a name
        // outgrows the inline store, which a batch alternating two file names paid twice
        // per diagnostic.  `clear` + `push_str` keeps the existing capacity, so the
        // steady state allocates nothing.
        match &mut self.last_pair {
            Some((last_id, last_name)) => {
                *last_id = id;
                last_name.clear();
                last_name.push_str(name);
            }
            None => {
                // Test-only: makes "the one-entry memo reuses its buffer" measurable
                // instead of a claim in a comment.
                #[cfg(test)]
                LAST_PAIR_ALLOCS.with(|c| c.set(c.get() + 1));
                self.last_pair = Some((id, CompactString::from(name)));
            }
        }
    }

    fn anonymous_name_seen(&self, name: &str) -> bool {
        match &self.seen {
            FilesSeenInner::Small { anon, .. } => anon.iter().any(|known| known == name),
            FilesSeenInner::Large { anon, .. } => anon.contains(name),
        }
    }

    fn name_seen(&self, name: &str) -> bool {
        match &self.seen {
            FilesSeenInner::Small { anon, id_names, .. } => {
                anon.iter().any(|known| known == name)
                    || id_names.iter().any(|(_, known)| known == name)
            }
            FilesSeenInner::Large { anon, claimed, .. } => {
                claimed.contains(name) || anon.contains(name)
            }
        }
    }

    fn len(&self) -> usize {
        match &self.seen {
            FilesSeenInner::Small { ids, anon, .. } => ids.len() + anon.len(),
            FilesSeenInner::Large { ids, anon, .. } => ids.len() + anon.len(),
        }
    }

    /// Merge `other`'s file set into `self`.
    ///
    /// **Test-only.**  Production (`phase1`) unions per chunk with [`Self::union_from`];
    /// `merge` is the same operation under its confluence-test name.
    ///
    /// The summary consumes only `len()`, and the claiming rules are idempotent and
    /// confluent (a name is anonymous until some `FileId` claims it), so the merged count
    /// does not depend on the order the chunks were produced in.
    #[cfg(test)]
    fn merge(&mut self, other: &FilesSeen) {
        self.union_from(other);
    }

    /// Union `other`'s ids/aliases and anonymous names into `self`.
    ///
    /// Both operands are united in the `Large` representation (a superset of `Small`;
    /// nothing requires the merged set to stay inline).  `len()` reads the id and
    /// anonymous sets directly, so there is no key-set rebuild and no stale window:
    /// every step is a set operation.
    ///
    /// Merging an empty set is identity and returns *before* the representation
    /// promotion: that promotion builds the hash containers and clones every name, and the
    /// serial path (one chunk, whose `pass.files` was already moved out) hits exactly that
    /// case on every sub-`PARALLEL_PHASE1_MIN` batch.
    fn union_from(&mut self, other: &FilesSeen) {
        if other.len() == 0 {
            return;
        }
        self.promote_to_large();
        let FilesSeenInner::Large {
            ids,
            anon,
            claimed,
            id_names,
        } = &mut self.seen
        else {
            unreachable!("promoted above")
        };
        match &other.seen {
            FilesSeenInner::Small {
                ids: their_ids,
                anon: their_anon,
                id_names: their_names,
            } => {
                ids.extend(their_ids.iter().copied());
                for (id, name) in their_names {
                    union_id_alias(ids, claimed, id_names, *id, name);
                }
                for name in their_anon {
                    if !claimed.contains(name.as_str()) {
                        anon.insert(name.clone());
                    }
                }
            }
            FilesSeenInner::Large {
                ids: their_ids,
                anon: their_anon,
                claimed: their_claimed,
                id_names: their_names,
            } => {
                ids.extend(their_ids.iter().copied());
                for name in their_claimed {
                    if !claimed.contains(name.as_str()) {
                        claimed.insert(name.clone());
                    }
                }
                for (id, aliases) in their_names {
                    for name in aliases {
                        union_id_alias(ids, claimed, id_names, *id, name);
                    }
                }
                for name in their_anon {
                    if !claimed.contains(name.as_str()) {
                        anon.insert(name.clone());
                    }
                }
            }
        }
        // An id claim dominates any anonymous entry.
        {
            let claimed = &*claimed;
            anon.retain(|name| !claimed.contains(name.as_str()));
        }
        // `last`/`last_pair` described the old store.
        self.last = None;
        self.last_pair = None;
    }

    // `rebuild_seen` is gone: `len()` reads `ids` and `anon` directly, so a union
    // leaves no stale key set to rebuild.
}

/// Union one `(FileId, alias)` pair into the large containers, with
/// `add_id_name`'s probe-before-allocate rule.
fn union_id_alias(
    ids: &mut rustc_hash::FxHashSet<crate::ast::FileId>,
    claimed: &mut rustc_hash::FxHashSet<CompactString>,
    id_names: &mut rustc_hash::FxHashMap<crate::ast::FileId, SmallVec<[CompactString; 2]>>,
    id: crate::ast::FileId,
    name: &str,
) {
    ids.insert(id);
    if !claimed.contains(name) {
        claimed.insert(CompactString::from(name));
    }
    let bucket = id_names.entry(id).or_default();
    if !bucket.iter().any(|known| known == name) {
        bucket.push(CompactString::from(name));
    }
}

/// Non-borrowing per-batch scratch.  `filtered`/`items` hold `&mut
/// Diagnostic` and therefore cannot live here; weights are plain integers and are reused across
/// emits.
///
/// There used to be an `order: Vec<usize>` here, filled with `0..n` on every batch, plus a matching
/// `BatchShared::order` that workers read as `order[claim]`.  Both renderers fill it with the
/// identity, so `orig == claim` always: it cost `n` stores plus a dependent load per claim per batch
/// and bought nothing.  Deleted rather than kept "for a future weighted order" — that is exactly the
/// dead shape the decision records in this module remove elsewhere.
#[derive(Default)]
struct BatchScratch {
    weights: Vec<usize>,
    /// Reused claim slots.
    ///
    /// Every parallel batch used to allocate `n * 64 B` of `Padded<Mutex<_>>` and free
    /// it again (256 KB at n=4096).  Hoisting it is safe because a batch provably ends
    /// with every slot empty — the batch stitch takes each one, and the streaming error
    /// path drains the rest after the workers are joined — which the `debug_assert` in
    /// `prepare_slots` checks.  The stitch reads them through `&mut` (`get_mut`), so
    /// hoisting is a pure win rather than trading an allocation for `n` locks.
    slots: Vec<Padded<std::sync::Mutex<Option<(String, usize)>>>>,
    /// Reused verdict slice for the two direct batch entries.
    ///
    /// `compute_verdicts`/`compute_verdicts_refs` allocate a fresh `Vec` per call, and the direct
    /// emitter entries are exactly the LSP per-publish path whose doc frames per-call allocation as
    /// the enemy.  The collector already owns this pattern (`verdict_scratch` take/restore); this
    /// gives the emitter the same discipline.
    verdicts: Vec<crate::diagnostics::FilterVerdict>,
    /// Reused admission mask for the budgeted publish path.
    ///
    /// Same argument as `verdicts`: `admission_mask_by` allocated a fresh `Vec<bool>` (plus a
    /// full memset) on every LSP publish.  The mask is a cache — dropping it on an unwind costs
    /// nothing but the next publish's allocation.
    admitted: Vec<bool>,
}

impl BatchScratch {
    /// Size and clear the claim slots for a batch of `n`.
    fn prepare_slots(&mut self, n: usize) {
        // Slots are ~64 B each and only ever grow, so one freak batch (a 10⁵-diagnostic publish)
        // would pin ~6 MiB for the emitter's lifetime — fine for a one-shot CLI, a permanent RSS
        // bump for the long-lived LSP emitter this path exists for.  The buffer pool has an explicit
        // byte budget; this last growable structure gets the same treatment.
        const SLOT_RETAIN_MAX: usize = 4096;
        if self.slots.len() > SLOT_RETAIN_MAX && n < SLOT_RETAIN_MAX / 4 {
            self.slots.truncate(SLOT_RETAIN_MAX);
            self.slots.shrink_to_fit();
        }
        self.slots
            .resize_with(n, || Padded(std::sync::Mutex::new(None)));
        for slot in &mut self.slots[..n] {
            // A slot that survived its batch means the stitch or the error drain
            // missed it; clearing is correct, but the tripwire is worth having.
            debug_assert!(
                slot.0
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_none(),
                "a claim slot survived its batch — the stitch or the stream drain missed it"
            );
            *slot.0.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

/// Prebuilt line-table entry shared by all workers.
type Prebuilt = crate::diagnostics::render::PreloadedSource;

/// Process-wide sharded line-table cache, shared by every [`Emitter`] in this process.
///
/// The per-emitter window (8 entries, newest-first) is right for one surface.  A long-lived
/// multi-surface process — an LSP writing stderr *and* publishing JSON, or one emitter per format —
/// re-built the same table once per emitter per publish, so an idle keystroke on a 1 MB file paid the
/// `LineIndex` construction N times.  The `BufferPool` precedent says a process-wide sharded lock is
/// house style, and one lock per distinct file per batch is negligible next to the table it guards.
///
/// **Key discipline.**  The key is `(FileId, len, fingerprint)`, and a hit is only *evidence*: the
/// fingerprint (up to eight 8-byte windows + length) is a pure function of the content, so an inequality soundly
/// proves inequality while equality proves nothing.  Callers must confirm a hit with the full
/// `source_content_hash` before reusing the table — exactly the discipline the per-emitter snapshot
/// already uses, which is why this cache cannot serve a stale table for changed content of the same
/// length.  What it saves is the table *construction* (the `starts`/`ascii`/`char_prefixes` pass),
/// not the hash: the hash is inherent to knowing the content is the same without comparing bytes.
const SHARED_INDEX_SHARDS: usize = 16;

// `shared_index_shard` masks with `SHARDS - 1`, which partitions only while the count is a power of
// two: editing this to 12 or 24 would silently fold shards together (correct but unevenly loaded)
// with nothing pointing at the coupling.  Same discipline as the pool's byte-budget assert.
static_assertions::const_assert!(SHARED_INDEX_SHARDS & (SHARED_INDEX_SHARDS - 1) == 0);

/// Entries per shard before the shard is emptied.  A cache that never evicts is a leak; an LRU per
/// shard costs bookkeeping for a best-effort save, so a full shard is simply flushed (the file that
/// triggered the flush is inserted right after).
const SHARED_INDEX_SHARD_MAX: usize = 64;

type SharedIndexKey = (u32, usize, Fingerprint);
type SharedIndexShard = std::sync::RwLock<rustc_hash::FxHashMap<SharedIndexKey, (u64, Prebuilt)>>;

fn shared_index_shards() -> &'static [SharedIndexShard] {
    static SHARDS: std::sync::OnceLock<Vec<SharedIndexShard>> = std::sync::OnceLock::new();
    SHARDS.get_or_init(|| {
        (0..SHARED_INDEX_SHARDS)
            .map(|_| std::sync::RwLock::new(rustc_hash::FxHashMap::default()))
            .collect()
    })
}

fn shared_index_shard(id: crate::ast::FileId) -> &'static SharedIndexShard {
    // Fibonacci hashing on the id: file ids are small and sequential, so the low bits alone would
    // pile consecutive files into one shard.
    let mixed = (id.as_u32() as usize).wrapping_mul(0x9E37_79B1) >> 8;
    &shared_index_shards()[mixed & (SHARED_INDEX_SHARDS - 1)]
}

/// Look a table up process-wide; the caller still has to confirm the content hash.
fn shared_lookup(
    id: crate::ast::FileId,
    len: usize,
    fingerprint: Fingerprint,
) -> Option<(u64, Prebuilt)> {
    shared_index_shard(id)
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(id.as_u32(), len, fingerprint))
        .map(|(hash, prebuilt)| (*hash, prebuilt.clone()))
}

/// Publish a table to every emitter in the process.
fn shared_insert(
    id: crate::ast::FileId,
    len: usize,
    fingerprint: Fingerprint,
    hash: u64,
    prebuilt: &Prebuilt,
) {
    let key = (id.as_u32(), len, fingerprint);
    // Warm batches republish unchanged tables: check under a **read** lock first, so the write lock
    // is only taken on a miss or a hash difference (the fingerprint-collision correction path).
    {
        let shard = shared_index_shard(id)
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if shard
            .get(&key)
            .is_some_and(|(existing, _)| *existing == hash)
        {
            return;
        }
    }
    let mut shard = shared_index_shard(id)
        .write()
        .unwrap_or_else(|e| e.into_inner());
    // Re-check under the write lock: another thread may have published the identical entry between
    // the read and this upgrade, and the insert would clone a `Prebuilt` to rewrite it.
    if shard
        .get(&key)
        .is_some_and(|(existing, _)| *existing == hash)
    {
        return;
    }
    // Volume bound, then insert: the clear-on-full pass exists so one pathological file set cannot
    // grow a shard without limit, and the entry that triggered it is published **right after** the
    // clear (the doc on `shared_index_shards` promises exactly that — a burst of distinct files must
    // not lose the table it just published).  Factored out so
    // `the_shared_shard_flushes_at_its_cap_and_keeps_the_triggering_entry` can pin it on a private
    // map instead of clearing a process-wide shard other tests are using.
    shard_publish(&mut shard, key, hash, prebuilt);
}

/// Publish one entry into `shard`, flushing it first when it is at `SHARED_INDEX_SHARD_MAX`.
fn shard_publish(
    shard: &mut rustc_hash::FxHashMap<SharedIndexKey, (u64, Prebuilt)>,
    key: SharedIndexKey,
    hash: u64,
    prebuilt: &Prebuilt,
) {
    if shard.len() >= SHARED_INDEX_SHARD_MAX {
        shard.clear();
    }
    shard.insert(key, (hash, prebuilt.clone()));
}

/// Full-content hash for the cross-batch line-table cache key.
///
/// Single definition lives in [`crate::diagnostics::content_hash_of`], because
/// `LineIndex::new_hashed` fuses the same accumulation into the line scan; two
/// copies of the mixer could silently disagree and turn every miss into a
/// permanent cache miss.  Kept as a named wrapper for the tests below and for
/// callers that only have the text.
#[inline]
fn source_content_hash(s: &str) -> u64 {
    crate::diagnostics::content_hash_of(s.as_bytes())
}

#[cfg(test)]
mod content_hash_tests {
    use super::source_content_hash;

    #[test]
    fn middle_edit_changes_the_hash() {
        let a = format!("{}{}{}", "a".repeat(64), 'b', "a".repeat(64));
        let b = format!("{}{}{}", "a".repeat(64), 'c', "a".repeat(64));
        assert_ne!(source_content_hash(&a), source_content_hash(&b));
    }

    #[test]
    fn equal_content_hashes_equal() {
        let a = format!("{}{}", "x".repeat(37), "yz");
        assert_eq!(source_content_hash(&a), source_content_hash(&a.clone()));
        assert_eq!(source_content_hash(""), source_content_hash(""));
    }

    #[test]
    fn length_and_tail_are_part_of_the_hash() {
        assert_ne!(source_content_hash(""), source_content_hash("\0"));
        assert_ne!(
            source_content_hash("abcdefg"),
            source_content_hash("abcdefgh")
        );
        assert_ne!(
            source_content_hash("abcdefgh"),
            source_content_hash("abcdefgi")
        );
    }
}

/// One batch shared with resident workers.  No lifetime erasure: the
/// diagnostics live behind `Mutex` cells, so Rust's borrow checker proves the
/// exclusive access that the GLM plan obtained with unsafe raw pointers.
struct BatchShared<'a, 'src, R: Renderer> {
    next: std::sync::atomic::AtomicUsize,
    /// The slot the streaming consumer is currently blocked on, published by the
    /// consumer **while it holds that slot's mutex** and read by a worker after it fills.
    ///
    /// The mutex is what makes this sound: the consumer's store happens-before it releases
    /// the lock to wait, and a worker's fill acquires that same lock, so a worker that
    /// filled the awaited slot always observes the matching value and wakes the consumer.
    /// Without the cursor every fill woke the single waiter, costing a futex pair per
    /// out-of-order completion — O(n) wasted wakeups on a weight-skewed batch.
    next_needed: std::sync::atomic::AtomicUsize,
    /// Set when the streaming consumer's sink fails: workers stop claiming instead
    /// of rendering the rest of a batch whose output nothing will read.  `Relaxed` is
    /// enough — the flag is advisory (any interleaving still yields a correct aborted
    /// stream), and only the *streaming* path ever sets it.
    cancelled: std::sync::atomic::AtomicBool,
    /// The batch's diagnostics themselves.  These used to be
    /// `Vec<Padded<Mutex<&Diagnostic>>>` — one lock/unlock (two atomic RMWs) per
    /// diagnostic plus a 64-byte-per-entry allocation, protecting a *shared
    /// immutable reference*.  Claims are unique (`fetch_add`) and the batch path is
    /// explicitly read-only ("already humanized by the caller: the emitter has no
    /// way to mutate a diagnostic"), so no synchronization is needed at all; the
    /// slice borrow is what makes that a compile-time fact.
    cells: &'a [&'a Diagnostic<'src>],
    /// The batch's claim slots, borrowed from `BatchScratch` (see its field doc).
    slots: &'a [Padded<std::sync::Mutex<Option<(String, usize)>>>],
    slot_cv: std::sync::Condvar,
    renderer: &'a R,
    opts: &'a DiagOpts,
    prebuilt: &'a [Prebuilt],
    /// The worker LRU seed, heaviest-first — deliberately **not** a slice of
    /// `prebuilt`, which is sorted by `(ptr, len)` for the tier-0 binary search (a
    /// prefix of that would be four arbitrary sources, not the four heaviest).
    preload: &'a [Prebuilt],
    /// One buffer pool per resident worker.  A buffer is returned to the pool
    /// of the worker that produced it, so the hot path has no shared mutex.
    string_pools: &'a [crate::diagnostics::sink::BufferPool],
    streaming: bool,
}

/// Largest buffer the pool keeps unconditionally.
/// Rejected / measured-gated designs for the parallel path.
///
/// Recorded rather than re-derived — the same discipline `render.rs`'s "Decision
/// record" block established.  Each entry names the blocker or the number.
///
/// * **Phase 1 (filter + weight + files) parallelization.** **Resolved — shipped as
///   `phase1`** above `PARALLEL_PHASE1_MIN` (4096) items: chunked pass A, a serial O(chunks)
///   exclusive prefix sum of the `max_errors` budget, chunk-local admission, and the
///   `FilesSeen` union merge.  The order-dependent gate and the distinct-file count are pinned
///   by `phase1_matches_between_serial_and_chunked`, which differential-tests the merged
///   outcome against the serial path.  Pass B stayed serial deliberately — the second
///   `thread::scope` round was a measured net loss at every batch the gate admits.
/// * **Folding the prebuild phase into the resident pool.** Not done.  It needs a
///   two-phase `submit` (prebuild jobs, latch, render jobs) under one `BatchToken`,
///   with `BatchPermit` retired across the whole window.  The scoped spawns are now
///   chunked and byte-gated (`prebuild_chunk_len`), so a batch pays `min(P, files)`
///   spawns; reopen only if a profile shows that cost for a frequently-parallel batch
///   (an LSP re-publish loop), not for CLI one-shots.
/// * **One process-wide pool serving humanize + prebuild + render.** Not done.  The
///   blocker is plumbing, not concept: `DiagCtxt` holds no emitter reference, and a
///   global pool needs shutdown semantics for tests.  Worth it only if LSP-style
///   long-lived processes are a first-class target — a product decision.
/// * **Lock-free per-worker string pool.** Rejected with numbers.  The two
///   uncontended lock/unlock pairs cost ~40 ns per diagnostic.  True disjoint
///   ownership is blocked by the borrow checker, not by preference: jobs are
///   `SendJob<'a>` closures handed to a pool that outlives the batch borrow, so
///   `split_at_mut`-style `&mut StringPool` handles cannot be proven across the job
///   indirection.  The sound alternatives (worker-local storage inside the pool's
///   thread lifecycle, or an intrusive freelist) are high effort for that 40 ns.
/// * **A "pre-filtered" flag threaded into `emit_ordered`** (skipping the Phase-1
///   `filter.matches` re-check for the two `&mut` entry points that already filtered).
///   Not done.  The win is one match per diagnostic and only materialises with
///   finder-heavy filters (`--only-files` `memmem` scans) on 10^4-diagnostic batches,
///   while the failure mode of a stale flag is the worst one this subsystem has:
///   *rendering a dropped diagnostic*.  A one-bit invariant guarding the filter contract
///   needs a measurement putting the double check on the critical path; reopen with that
///   bench row, and keep the flag `pub(crate)` set in exactly two places.
/// * **An inlined small-batch source table in `prebuild_entries`** (linear `SmallVec` up
///   to 4 sources, spilling to the hash structures).  Not done.  The common batch has 1-2
///   distinct sources, so the saving is one `FxHashSet` + `FxHashMap` construction per
///   batch — real, but unmeasured, and the rewrite would have to preserve the
///   first-appearance order the cache merge depends on.  Reopen with a `benches/` row on a
///   two-source batch.
/// * **A borrowed message-part view for `compute_stable_id`.** **Resolved by audit — already the
///   implementation.**  The entry claimed the id hashes a materialized `message_part(i)`, paying one
///   `CompactString` per piece of a `Joined` message.  `compute_stable_id` instead walks the
///   `DiagMessage` tree directly through an explicit frame stack and feeds **borrowed** `&str`s
///   (`Static`'s `Cow`, slug names, pair keys/values), so no part is materialized and the only
///   allocation in the walk is the frame `SmallVec` spilling past depth 4 — depth, not width, and a
///   hand-built nested `Joined` is the only way to reach it.  The `slug + args` identity rule it was
///   supposed to centralize is in that one walk.  What remains unmeasured is only whether an
///   allocation-free *visitor* would read better than the frame stack; it would not hash differently,
///   so it is a style question, not an optimization.
/// * **A cached, `Sync` humanized view.** **Resolved by audit — the premise was stale.**  The entry
///   used to claim that two emitters over one `DiagCtxt` (stderr + an LSP publish, or one emitter per
///   format) re-humanize.  They cannot, on two independent grounds: the batch entry points take
///   `&[Diagnostic]`/`&Diagnostic`, so a second emitter has no way to mutate one; and the single
///   `emit(&mut …)` path goes through `Diagnostic::humanize`, which returns **before any Fluent work**
///   when `Derivation` is already `Live` in `Lang::current()` — i.e. the view is already keyed by
///   `(lang, *_user_set)` and the second caller pays a byte compare.  Both facts are pinned by
///   `diagnostics::tests::humanize_view_is_free_within_one_language_and_rederives_on_a_switch`
///   (pointer identity of the materialized message across a second `humanize`).
///
///   The one case that *was* still re-derived is switching **back** (`En -> Zh -> En` on the third
///   step), and that is now covered by a one-generation memo in `Diagnostic` (`SupersededView`): the
///   superseded kind-derived view is stored on the first switch and swapped back in on the second,
///   for a single extra view per diagnostic that has ever switched.  It is deliberately not a
///   per-language table — that would be one full view per language per diagnostic plus an
///   invalidation sweep — and it is not a `DiagCtxt`-owned `Sync` view either, because the batch
///   entry points take `&Diagnostic` and therefore cannot re-humanize at all, so there is nothing for
///   a shared view to save.  Pinned by
///   `diagnostics::tests::switch_back_reuses_the_view_and_user_overlays_disable_the_memo` and
///   `diagnostics::tests::humanize_view_is_free_within_one_language_and_rederives_on_a_switch`.
/// * **Parallel Phase 1 revisited with prefix arithmetic.** **Resolved — this is `phase1`.**
///   The mechanics sketched here are the shipped implementation: (a) chunked pass A with a
///   serial O(C) exclusive prefix sum feeding chunk-local `max_errors` admission (diagnostic
///   *i* depends only on its chunk's start plus the admits before it in that chunk); (b)
///   `FilesSeen`'s order-free union, which is exactly what `claim_anonymous` computes; (c)
///   counts for the suppressed tally and the weight sum.  The differential gate is
///   `phase1_matches_between_serial_and_chunked`, which compares the merged outcome under
///   adversarial alias orderings.  The risk was (b); the merge was made order-free and pinned
///   there rather than leaving the entry open.
/// * **Cross-`Emitter` line-table cache — resolved, shipped as `shared_index_shards`.**  This entry
///   used to say "Not done", which was false: the process-wide sharded
///   `RwLock<FxHashMap<(FileId, len), (u64, Prebuilt)>>` described here *is* the shipped
///   `shared_index_shards`/`shared_lookup`/`shared_insert` pair, used by both
///   `prebuilt_for_single_inner` and `build_prebuilt` and pinned by
///   `shared_index_cache_is_keyed_by_length_and_fingerprint` plus
///   `a_second_emitter_reuses_the_first_ones_line_table`.  The product gate this entry named was
///   safe to cross without a separate decision because the cache is correctness-neutral by
///   construction (a hit is *evidence*, confirmed against the full content hash before reuse, so it
///   cannot serve a stale table) and best-effort (clear-on-full eviction) — it carries none of the
///   shutdown-semantics risk that legitimately defers the shared *worker pool*.
/// * **Coalescing sink calls across the stitch.** Not done.  The natural scratch (the
///   `SectionScratch`/`render_buf` the emitter already owns) is `!Sync`; a shared one needs a
///   per-worker pool, which is the same plumbing as "one process-wide pool" above.  Until then each
///   rendered diagnostic reaches the sink as one `write_str` (the buffer is flushed once per
///   diagnostic), which is already the coalescing this path needs.
/// Bumped per [`Emitter::new`]: identifies which *filter instance* the collector's
/// `emit_seen_len` drop-cache was computed under.
///
/// `DiagCtxt::humanize_pending_for` caches "this prefix has been processed for emit", which
/// includes diagnostics the filter **dropped**.  That cache is only valid for the filter that
/// produced it: emitting with emitter A (drops X, frontier latches past X) and then with emitter
/// B (keeps X) used to early-return and hand Phase 1 an un-humanized diagnostic — a debug panic,
/// and in release an unmaterialized diagnostic reaching the renderers.  Alternating emitters
/// (stderr + LSP publish) is a plausible shape, and `emit` is documented as retry-safe.
static FILTER_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const POOL_SMALL_CAP: usize = 64 * 1024;
/// Largest *oversize* buffer the pool keeps at all: one per pool, so a single
/// huge diagnostic cannot evict its size class permanently while worst-case
/// retention stays `POOL_BYTE_BUDGET + POOL_OVERSIZE_CAP` per pool.
const POOL_OVERSIZE_CAP: usize = 1024 * 1024;
/// Smallest per-pool oversize ceiling worth having, and the floor `oversize_ceiling` applies.
///
/// **It must stay strictly above `POOL_SMALL_CAP`**: `BufferPool::recycle` classifies a buffer as
/// oversize when `capacity > small_cap` and then requires `capacity <= ceiling`, so a ceiling at or
/// below `small_cap` retains *nothing* oversize.  The previous `2 MiB / workers` formula fell into
/// exactly that degenerate region from 32 workers up (`2 MiB / 32 == 64 KiB == POOL_SMALL_CAP`), so
/// every oversize buffer failed both tests in the same direction and the slot the policy exists for
/// (one huge diagnostic per worker, instead of evicting its size class) silently stopped retaining.
const POOL_OVERSIZE_CAP_MIN: usize = 2 * POOL_SMALL_CAP;
static_assertions::const_assert!(POOL_OVERSIZE_CAP_MIN > POOL_SMALL_CAP);
static_assertions::const_assert!(POOL_OVERSIZE_CAP >= POOL_OVERSIZE_CAP_MIN);

/// Byte budget for the *small* buffers one pool retains.
///
/// The old rule kept up to 64 buffers of up to `POOL_SMALL_CAP` (64 KiB) each —
/// up to 4 MiB **per pool**, with one pool per worker, so a finished compile
/// could sit on tens of megabytes of idle RSS.  A byte budget keeps the reuse
/// that matters (a worker re-rendering batches of similar size) while bounding
/// retention at roughly eight typical buffers per pool.
const POOL_BYTE_BUDGET: usize = 512 * 1024;

/// Floor for a single pool's budget after dividing `POOL_BYTE_BUDGET` by the
/// worker count.
///
/// The floor exists because a pool with a few hundred bytes of budget retains
/// nothing worth reusing: reaching a 2 KiB buffer costs the doubling chain (~4
/// allocations), so the budget has to cover at least a few typical buffers.
///
/// **The floor is what makes the aggregate arithmetic exact rather than aspirational.**
/// With `per_pool = max(512 KiB / P, 8 KiB)` the aggregate is
///
/// ```text
/// P <= 64:  512 KiB            (the documented target, exactly)
/// P >  64:  8 KiB * P          (1 MiB at 128 workers)
/// ```
///
/// It used to be 64 KiB, which made the aggregate 4 MiB at 64 workers — 8x the
/// target the surrounding comment claimed, because `max()` hides the multiplication.
/// 8 KiB still retains four typical 2 KiB render buffers, so the reuse the pool exists
/// for survives; only the idle ceiling changes.  `const _` below pins the crossover so
/// a future bump cannot silently reintroduce the 8x.
const POOL_BYTE_BUDGET_MIN: usize = 8 * 1024;
static_assertions::const_assert!(POOL_BYTE_BUDGET % POOL_BYTE_BUDGET_MIN == 0);
static_assertions::const_assert_eq!(POOL_BYTE_BUDGET / POOL_BYTE_BUDGET_MIN, 64);

/// Below this much total source, prebuilding serially beats fanning out.
///
/// A scoped thread costs ~50 µs to spawn and join; a line table for a few hundred
/// bytes is built in ~1 µs.  The gate matters most for the pathological batch: a
/// 1,000-file lint run of small files used to spawn 1,000 threads (and hold 1,000
/// line tables at once) before the render weight gate then chose the serial path
/// anyway.  `prebuild_chunk_len` additionally caps the worker count at
/// `available_parallelism`, so a large batch chunks instead of storming.
const PREBUILD_MIN_TOTAL_BYTES: usize = 64 * 1024;

/// Return `buf` to `pool` under the retained-bytes budget.
///
/// One implementation for both the batch and the streaming path: they carried
/// hand-copied versions of this policy, which is exactly the duplicate that
/// drifts.
/// One resident worker's buffer pool.
///
/// Admission used to recompute `sum(capacities)` and scan for an oversize slot
/// on *every* return — a linear pass per rendered diagnostic on the stitch path.
/// Both quantities only change on push/pop, so they are maintained here.
/// Build one lock-free buffer pool per worker, with the emitter's residency policy.
///
/// The pool used to be a `Mutex<StringPool>` with four hand-maintained fields (`bufs`, `retained`,
/// `oversize`, `budget`); the arithmetic now lives once, in [`crate::diagnostics::sink::BufferPool`],
/// and the take/return path is two lock-free operations.  The count bound is the byte budget divided
/// by the smallest budget unit (a pool can never usefully hold more buffers than that), and the
/// aggregate residency stays constant rather than growing with `parallelism`.
/// Per-pool oversize ceiling for `workers` workers.
///
/// `POOL_OVERSIZE_CAP` is per-pool and outside every byte budget, so at P workers the emitter could
/// sit on `P × 1 MiB` idle after a batch where every worker rendered one large diagnostic
/// (~129 MiB at 128 workers).  Scaling keeps the aggregate near 2 MiB at the worker counts that
/// matter — the **full 1 MiB survives only at `workers ≤ 2`** (`2 MiB / 2 == 1 MiB`); 3 workers get
/// 682 KiB, 4 get 512 KiB, and from 16 up the [`POOL_OVERSIZE_CAP_MIN`] floor (128 KiB) holds — while
/// the floor keeps the slot **usable** at every worker count: without it the formula degenerates to
/// "no oversize retention at all" from 32 workers up.  The documented aggregate is therefore
///
/// ```text
/// P <= 16:  2 MiB            (the scaled target)
/// P >  16:  128 KiB * P      (16 MiB at 128 workers)
/// ```
///
/// — a deliberate trade: the previous hard 2 MiB aggregate bought the bound by silently disabling
/// the retention it was bounding, which is the "documented invariant with an unmarked exception"
/// shape this codebase removes.  `oversize_ceiling_retains_a_large_buffer_at_every_worker_count`
/// pins both halves (usable floor, aggregate shape) across 1–256 workers.
fn oversize_ceiling(workers: usize) -> usize {
    POOL_OVERSIZE_CAP.min((2 * 1024 * 1024 / workers.max(1)).max(POOL_OVERSIZE_CAP_MIN))
}

fn build_string_pools(workers: usize) -> Vec<crate::diagnostics::sink::BufferPool> {
    use crate::diagnostics::sink::{BufferPool, PoolPolicy};
    let workers = workers.max(1);
    let per_pool = (POOL_BYTE_BUDGET / workers).max(POOL_BYTE_BUDGET_MIN);
    // Slot count is a count bound only; the byte budget still bounds retained bytes.  Using
    // `POOL_BYTE_BUDGET_MIN` (8 KiB) as the divisor capped the pool at 8 small buffers at 8
    // workers even when those buffers are ~1 KiB each, discarding reusable buffers across LSP
    // publishes.  Size from a typical small buffer instead.
    let slots = (per_pool / 1024).max(2);
    let oversize_cap = oversize_ceiling(workers);
    (0..workers)
        .map(|_| {
            let pool = BufferPool::with_policy(
                slots,
                PoolPolicy::emitter(per_pool, POOL_SMALL_CAP, oversize_cap),
            );
            // Seed one buffer per worker, for the same reason the sink-side
            // `pooled_string_with_capacity` seeds one: a cold `take(0)` returns a zero-capacity
            // `String`, so the first batch's render grew through the whole doubling chain (4–13
            // reallocs) in every worker.  `recycle` charges the budget, so the accounting stays exact.
            pool.recycle(String::with_capacity(POOL_SMALL_CAP.min(per_pool)));
            pool
        })
        .collect()
}

/// Cache-line-padded cell.
///
/// Workers claim in *weight* order, so adjacent indices are routinely written by
/// different cores — the textbook false-sharing shape for a `Vec<Mutex<_>>` whose
/// entries are ~40 bytes.  Memory grows to one line per slot (a 4k-diagnostic
/// batch goes from ~0.2 MB to ~2 MB of mutexes), which is trivial next to the
/// rendered output the batch holds at the same time.
#[repr(align(64))]
struct Padded<T>(T);

/// Resident-pool worker for one batch.  Claims are atomic and each cell is
/// locked exactly for its own render, so weight-model lies only affect claim
/// order, not load balance.
fn worker_render_dynamic<R: Renderer>(
    shared: &BatchShared<'_, '_, R>,
    sources: std::sync::Arc<SharedSources>,
    urls: crate::diagnostics::render::FileUrlMap,
    worker_idx: usize,
) {
    let cx = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RenderCtx::for_parallel_worker(
            shared.opts,
            None,
            sources,
            urls,
            shared.preload,
            shared.prebuilt,
            crate::diagnostics::render::take_pooled_scratch(),
        )
    }))
    .ok();
    loop {
        // Checked before the claim: after a sink error the main thread breaks and
        // joins, so a claim taken here rendered a diagnostic into a slot nobody reads
        // — potentially the whole remaining batch after an LSP client disconnected.
        if shared.cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let claim = shared
            .next
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if claim >= shared.cells.len() {
            break;
        }
        // The claim **is** the original index: the `order` slice both renderers used to publish was
        // always the identity, so this was a dependent load per claim that never changed anything.
        let orig = claim;
        // If anything between the claim and the slot fill unwinds, the consumer's
        // `slot_cv` wait for *this* slot would block forever — nothing else fills it.  The
        // batch path catches that shape with a loud `expect`; streaming had only prose, and
        // the region is not provably panic-free (`fill_internal_error` runs inside it).
        struct FillOnUnwind<'a> {
            slot: &'a std::sync::Mutex<Option<(String, usize)>>,
            cv: Option<&'a std::sync::Condvar>,
            worker_idx: usize,
            /// The pooled render buffer, owned **by the guard** while it is armed: the old shape
            /// armed before `take(0)` and, on unwind, dropped the pooled `String` and allocated a
            /// fresh one for the placeholder — an allocation on the panic path (which can abort)
            /// and a lost pooled buffer exactly when a re-publish wants it back.
            buf: Option<String>,
            armed: bool,
        }
        impl Drop for FillOnUnwind<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    // Allocation-free: capacity for the placeholder was reserved at arm time.
                    let mut buf = self.buf.take().unwrap_or_default();
                    buf.clear();
                    buf.push_str(RENDER_PANIC_PLACEHOLDER);
                    *slot = Some((buf, self.worker_idx));
                    drop(slot);
                    if let Some(cv) = self.cv {
                        cv.notify_one();
                    }
                }
            }
        }
        let mut fill_guard = FillOnUnwind {
            slot: &shared.slots[orig].0,
            cv: shared.streaming.then_some(&shared.slot_cv),
            worker_idx,
            // Take the pooled buffer here, and reserve the placeholder's bytes while an allocation
            // is still legal: `drop` then only `clear`s and `push_str`s, so the panic path cannot
            // allocate.  One `reserve` per worker per batch (the buffers are pooled).
            buf: {
                let mut pooled = shared.string_pools[worker_idx].take(0);
                pooled.reserve(RENDER_PANIC_PLACEHOLDER.len());
                Some(pooled)
            },
            armed: true,
        };
        // `worker_idx` is already reduced modulo the pool count by the
        // dispatcher (`worker_idx % pool_count` at the submit site) and
        // `shared.string_pools.len() == pool_count`, so this index is in range
        // by construction — the repeated `%` was a division per diagnostic.
        debug_assert!(worker_idx < shared.string_pools.len());
        // The guard owns the buffer (`buf: Option<String>`), so a panic anywhere below still leaves
        // it with the guard, which fills the slot without allocating.  Borrow it here; the normal
        // path moves it out into the slot below.
        let mut buf = fill_guard
            .buf
            .as_mut()
            .expect("armed guard owns the pooled buffer");
        // Cross-file contract: every renderer asserts `out` is empty on entry, and every
        // path that *returns* a buffer hands it back with content.  `BufferPool::take`
        // clears (see its contract), so this holds — but this call site is where the
        // dependency lands, and a regression in the pool would otherwise silently degrade
        // each parallel render into the panic placeholder instead of two spliced objects.
        debug_assert!(
            buf.is_empty(),
            "BufferPool::take must hand back a cleared buffer"
        );
        match &cx {
            Some(cx) => {
                let diag: &Diagnostic<'_> = shared.cells[orig];
                let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // Already humanized by the caller: batches are rendered from
                    // `&Diagnostic`, so the emitter has no way to mutate a
                    // diagnostic (and therefore no way to desynchronise a
                    // collector's tallies).
                    shared.renderer.render_into(diag, cx, &mut buf);
                }));
                if rendered.is_err() {
                    fill_internal_error(&*shared.renderer, &mut buf);
                }
            }
            // Setup panic: keep draining the queue so slots/latch cannot stall.
            None => {
                fill_internal_error(&*shared.renderer, &mut buf);
            }
        };
        *shared.slots[orig]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((
            fill_guard
                .buf
                .take()
                .expect("armed guard owns the pooled buffer"),
            worker_idx,
        ));
        fill_guard.armed = false;
        if shared.streaming {
            // Streaming has exactly one waiter (the main consumer), and it is blocked on
            // one specific slot: waking it for any other completion just costs a futex
            // wake + a re-check + a futex wait.
            if orig
                == shared
                    .next_needed
                    .load(std::sync::atomic::Ordering::Relaxed)
            {
                shared.slot_cv.notify_one();
            }
        }
    }
    // Return the scratch so the next parallel batch reuses its capacities.  Done after the loop
    // (not per diagnostic): the pool's mutex is hit once per worker per batch.
    if let Some(cx) = cx
        && let Some(scratch) = cx.recycle_scratch()
    {
        crate::diagnostics::render::return_pooled_scratch(scratch);
    }
}

/// Restores the previous thread-local parallelism override on drop.
#[must_use = "the guard restores the previous override on drop"]
/// The emitter's count-derived pool state.
///
/// Bundled so "reset every knob together" is one assignment: these five fields
/// are written as a set (`with_parallelism`) and restored as a set
/// (`scoped_parallelism`), and the coupling used to be enforced by comments —
/// a mutator that reset only the string pools left the resident pool at the old
/// worker count and submitted jobs derived from the new one.
struct PoolRuntime {
    /// Host parallelism, resolved once in [`Emitter::new`].  `available_parallelism`
    /// is a syscall and host affinity effectively does not change over a
    /// compiler process's lifetime, so a per-batch query is pure overhead.
    parallelism: usize,
    /// Resident render pool.  Lazily built on the first parallel batch, so a
    /// CLI run that never reaches the threshold pays no threads.
    pool: std::sync::OnceLock<crate::pool::WorkerPool>,
    /// One-batch-at-a-time permit for `pool`.  `submit` demands it by value, so a
    /// second submit before `wait` is a compile error rather than a release-mode
    /// UB path (see `pool::BatchToken`).
    pool_token: std::sync::Mutex<Option<crate::pool::BatchToken>>,
    /// Set when a panic unwound through a batch *after* the permit was handed to
    /// the pool: its in-flight state is then unknown, so parallel rendering is
    /// retired for the rest of this emitter's life and every later batch renders
    /// serially.  A recoverable panic must not become a panic on every subsequent
    /// batch, which is what `expect`ing a swallowed permit produced.
    pool_retired: std::sync::atomic::AtomicBool,
    /// One reusable `String` pool per resident worker.  Workers only ever push
    /// into and pop from their own pool, so the old single hot mutex is gone.
    ///
    /// **Lazily built.**  `Emitter::new` used to seed one `String` per worker
    /// unconditionally — ~512 KiB at 8 workers, ~1 MiB at 128 — even though the
    /// convenience paths construct a fresh emitter per call and a serial/single-emit
    /// batch never touches the parallel pools.  The `OnceLock` also makes the
    /// "`string_pools.len() == worker count`" invariant structural: the vector is
    /// built once from `parallelism` and never mutated afterwards.
    string_pools: std::sync::OnceLock<Vec<crate::diagnostics::sink::BufferPool>>,
}

impl PoolRuntime {
    fn new(parallelism: usize) -> Self {
        Self {
            parallelism,
            pool: std::sync::OnceLock::new(),
            pool_token: std::sync::Mutex::new(None),
            pool_retired: std::sync::atomic::AtomicBool::new(false),
            string_pools: std::sync::OnceLock::new(),
        }
    }
}

impl Default for PoolRuntime {
    fn default() -> Self {
        // `scoped_parallelism` takes the old value out with `mem::take`; a
        // one-worker default is the harmless placeholder until the new value is
        // assigned on the next line.
        Self::new(1)
    }
}

pub struct ParallelismGuard<'a, R: Renderer, M: MakeSink> {
    emitter: &'a mut Emitter<R, M>,
    previous_override: Option<usize>,
    previous_runtime: PoolRuntime,
}

impl<R: Renderer, M: MakeSink> std::ops::Deref for ParallelismGuard<'_, R, M> {
    type Target = Emitter<R, M>;
    fn deref(&self) -> &Self::Target {
        self.emitter
    }
}

impl<R: Renderer, M: MakeSink> std::ops::DerefMut for ParallelismGuard<'_, R, M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.emitter
    }
}

impl<R: Renderer, M: MakeSink> Drop for ParallelismGuard<'_, R, M> {
    fn drop(&mut self) {
        crate::diagnostics::set_host_parallelism_override(self.previous_override);
        // Restore the emitter's own count-derived state too: without this "scoped" only undid the
        // thread-local, leaving every later batch on this emitter at the temporary worker count
        // while the global knob said otherwise — the name's promise, unkept.  One assignment now
        // restores every knob, so a field cannot be forgotten.
        self.emitter.runtime = std::mem::take(&mut self.previous_runtime);
    }
}

/// Composes a renderer with a sink factory and emits batches of diagnostics.
pub struct Emitter<R, M> {
    renderer: R,
    make_sink: M,
    opts: DiagOpts,
    /// Filter view built once from `opts` in [`Emitter::new`] and reused by
    /// every emit path, so a caller looping on [`Emitter::emit`] does not
    /// rebuild the filter's hash sets per diagnostic.
    filter: DiagFilter,
    /// Render state hoisted out of the per-call/per-batch `RenderCtx`: the
    /// `file://` URL cache and the grow-once section scratch (see
    /// `SharedRenderState`).  The per-source line-index cache is deliberately
    /// *not* hoisted — its `(ptr, len)` keys are only sound while the sources
    /// are alive, which a batch ctx guarantees by being dropped with the
    /// batch; a hoisted key could alias a reused allocation in a later call.
    shared: SharedRenderState,
    /// Identity of this emitter's filter instance (see [`FILTER_EPOCH`]); the collector
    /// compares it against the epoch its drop-cache was built under.
    filter_epoch: u64,
    /// Count-derived pool state, bundled so it is reset/restored as one value.
    runtime: PoolRuntime,
    /// Reused across batch emits: weights and claim order.
    batch: BatchScratch,
    /// Cross-batch line tables keyed by `(FileId, full-content hash)`, newest
    /// at the front with FIFO eviction past 8 entries (a recent-files window,
    /// not a timestamp LRU — the per-batch `line_cache` is that).
    /// `Prebuilt` owns its `Arc` tables, so no source lifetime is captured.
    /// Keyed by `(FileId, content hash, content length)`: the hash is
    /// non-cryptographic (64-bit), so two *different* contents of one file could
    /// in principle collide and serve a stale line table — wrong rendering.
    /// Length is free to carry and makes that require a same-length collision.
    file_index_cache: std::cell::RefCell<
        crate::smallvec::SmallVec<[(crate::ast::FileId, u64, usize, Prebuilt); 8]>,
    >,
}

/// One diagnostic's Phase-1 facts — everything the admission loop needs that does **not** depend
/// on any other diagnostic.
///
/// Extracted so the O(n) half of Phase 1 runs on worker threads while the **inherently
/// sequential** half stays serial: `max_errors` makes admission of diagnostic *i* depend on every
/// admit before it, and `FilesSeen` is an order-sensitive memo, so parallelising the merge would
/// need cross-chunk prefix arithmetic plus an alias-set union — more machinery than the
/// classification it would save.  What is parallel here is the per-diagnostic work that used to
/// dominate the serial loop on a large batch: `primary_ref()` (sorts a `Cow`), the weight model
/// (labels/suggestions/children/related/message length), and the level predicates.
struct Classified {
    is_error: bool,
    is_warning: bool,
    promoted: bool,
    weight: usize,
}

/// Classify one diagnostic; `None` means the filter rejected it (the caller skips it).
/// Returns the per-entry facts plus the identity key used for `FilesSeen` insertion.
fn classify(
    diag: &Diagnostic<'_>,
    verdict: crate::diagnostics::FilterVerdict,
    warn_is_error: bool,
) -> Option<(Classified, Option<crate::ast::FileId>)> {
    if !verdict.keeps() {
        return None;
    }
    // `warn_is_error` promotes warnings into the error budget: they count toward the summary and
    // the `max_errors` gate exactly like real errors, but are still rendered at their original
    // level.  A promoted warning counts as an error *only* — not also as a warning — so the
    // summary never double-counts it.
    let is_warning = diag.is_warning();
    let is_error = diag.is_error();
    // One `primary_ref()` for both consumers (the `FilesSeen` key and the weight proxy): the
    // accessor may sort a `Cow`, so calling it twice paid that twice per diagnostic.
    let primary_spans = diag.spans.primary_ref();
    let weight = 1
        + diag.labels.len()
        + diag.suggestions.len()
        + primary_spans.len()
        + usize::from(diag.kind().is_some()) * 4
        + diag.children.len() * 2
        + diag.related_errors.len() * 2
        + diag.message_unchecked().len() / 32;
    let first_file = primary_spans.first().map(|s| s.file);
    Some((
        Classified {
            is_error,
            is_warning,
            promoted: is_warning && warn_is_error,
            weight,
        },
        first_file,
    ))
}

/// Humanize the diagnostics that reached the renderer without their derived
/// fields.
///
/// The batch entry points take `&Diagnostic`, so a kind-built diagnostic that
/// skipped `DiagCtxt::humanize_pending` cannot be humanized in place.  It
/// *can* be humanized in a copy, and the copy rendered — which turns a silent
/// data loss (no labels, no help, no suggestions) into correct output.
///
/// Returns the humanized copies in the order of the diagnostics they replace;
/// an empty vector means "nothing was un-humanized", the ordinary path.
fn humanize_unrendered<'src>(filtered: &[&Diagnostic<'src>]) -> Vec<Diagnostic<'src>> {
    let mut owned = Vec::new();
    for d in filtered.iter() {
        // A kind-less diagnostic has no derived fields to lose: `humanize` is
        // a no-op for it, so cloning it would be pure cost.
        if d.kind().is_some() && !d.is_humanized() {
            let mut copy = (*d).clone();
            copy.humanize_contained();
            owned.push(copy);
        }
    }
    owned
}

/// Pair `filtered` with the humanized copies produced by
/// [`humanize_unrendered`], replacing exactly those entries the copies stand
/// for.
///
/// The two vectors are built from the same predicate in the same order, so
/// the pairing is positional and total.  The result borrows from both, so its
/// lifetime is the shorter of the two — the caller keeps the copies alive for
/// as long as it renders from the selection.
fn select_render_refs<'r, 'o, 'src>(
    filtered: &[&'r Diagnostic<'src>],
    owned: &'o [Diagnostic<'src>],
) -> Vec<&'o Diagnostic<'src>>
where
    'r: 'o,
{
    let mut selected = Vec::with_capacity(filtered.len());
    let mut owned_iter = owned.iter();
    for d in filtered.iter() {
        if d.kind().is_some() && !d.is_humanized() {
            selected.push(
                owned_iter
                    .next()
                    .expect("one humanized copy per un-humanized kind-built diagnostic"),
            );
        } else {
            selected.push(*d);
        }
    }
    selected
}

/// Result of Phase 1: the admitted diagnostics in emission order, plus every tallied value.
struct Phase1Outcome<'r, 'src> {
    filtered: Vec<&'r Diagnostic<'src>>,
    files: FilesSeen,
    errors: usize,
    warnings: usize,
    suppressed: usize,
    emitted_errors: usize,
    total_weight: usize,
}

/// One chunk's **pure** pass: classification, its own file set, and how many diagnostics it puts
/// against the error budget (`is_error || promoted`) — the count the `max_errors` gate consumes.
struct ChunkPass {
    classified: Vec<Option<Classified>>,
    files: FilesSeen,
}

/// Pass A for one chunk: classify and accumulate the file set.
///
/// `admitted` is the `max_errors` pre-pass mask for this chunk (`None` when no pre-pass ran).  A
/// kept-but-unadmitted entry is recorded from **level facts only**: it is dropped by the budget in
/// the merge loop below, so it needs no humanized state — and asking for it is exactly what the
/// caller avoided by not humanizing it (`1–5 µs` of Fluent work per suppressed diagnostic).
fn phase1_chunk<'r, 'src>(
    items: &[(&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict)],
    warn_is_error: bool,
    track_files: bool,
    admitted: Option<&[bool]>,
) -> ChunkPass {
    let mut classified = Vec::with_capacity(items.len());
    // `track_files` is false for a `--quiet` run: the distinct-file set feeds only the summary line,
    // which is gated on the counters, so building it there is pure waste.
    let mut files = FilesSeen::new();
    for (i, (diag, verdict)) in items.iter().enumerate() {
        // Suppressed by the `max_errors` pre-pass (and not filter-dropped): level facts are all the
        // merge loop needs, and the file name still counts toward the summary as it always has
        // (the derived `first_file` id is only used by a rendered row, which this never becomes).
        if verdict.keeps() && admitted.is_some_and(|m| !m[i]) {
            let is_warning = diag.is_warning();
            let is_error = diag.is_error();
            // **Same identity key as the unmasked path** (`classify`'s `first_file`): the primary
            // span's file.  A kind-built diagnostic has no `spans` before humanization — but the
            // *kind already carries* its primary span, so read that instead of accepting a
            // different key.  Without this, two kind-built errors on one file counted as two files
            // when one was budget-suppressed and one when nothing was, i.e. the summary's file count
            // depended on which entry point ran.  `primary_spans` is a field read: no Fluent work.
            let first_file = diag
                .spans
                .primary_ref()
                .first()
                .map(|s| s.file)
                .or_else(|| {
                    diag.kind()
                        .and_then(|k| k.primary_spans().first().map(|s| s.file))
                });
            if track_files && (is_error || is_warning) {
                files.insert(diag.file_name(), first_file);
            }
            classified.push(Some(Classified {
                is_error,
                is_warning,
                promoted: is_warning && warn_is_error,
                weight: 0,
            }));
            continue;
        }
        match classify(diag, *verdict, warn_is_error) {
            Some((class, first_file)) => {
                // The silent-wrong-output class this closes: an un-humanized diagnostic keys the file set
                // and the line tables on *constructor-default* spans and renders an empty message, with
                // no signal at all.  Survivors only — a filtered diagnostic is never rendered.
                //
                // The assert is unconditional, not debug-only: in release the alternative is a batch
                // that renders with no message, no labels and no help — degraded output the consumer
                // cannot distinguish from a genuinely empty diagnostic.  A loud panic on a contract
                // breach is the better trade, and it is the same severity the render path's twin guard
                // uses (see the containment note below).
                assert!(
                    diag.is_humanized(),
                    "batch entry points require humanized diagnostics — run `DiagCtxt::humanize_pending` first (the `&mut` variants do it for you)"
                );
                if track_files && (class.is_error || class.is_warning) {
                    files.insert(diag.file_name(), first_file);
                }
                classified.push(Some(class));
            }
            None => classified.push(None),
        }
    }
    ChunkPass { classified, files }
}

/// Phase 1: classify, admit, and merge — chunked across workers above the gate.
///
/// One implementation for every batch: below the gate it runs as a **single chunk**, so the serial and
/// parallel shapes cannot drift (a hand-written serial copy beside a parallel one is how the two
/// would eventually disagree about a counter).  The parallel shape does per-chunk classification
/// and file sets; admission and the order-preserving merge (concat the admitted weights, union the
/// file sets) are fused into one serial walk, so the only sequential work is that merge itself —
/// no intermediate per-chunk admission vectors and no prefix-sum pass.
fn phase1<'r, 'src>(
    items: &[(&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict)],
    warn_is_error: bool,
    track_files: bool,
    // `admitted`: `max_errors` pre-pass mask aligned with `items` (`None` when no pre-pass ran).  A
    // kept entry with `false` is budget-suppressed, so it is recorded from level facts and never
    // classified — its humanization was skipped for exactly that reason.
    admitted: Option<&[bool]>,
    max_errors: Option<usize>,
    parallelism: usize,
    // The caller's hoisted scratch: Phase 1 pushes weights straight into it, so a batch pays no
    // fresh `Vec` plus a second copy (`filtered` stays per-batch, being lifetime-bound).
    weights: &mut Vec<usize>,
) -> Phase1Outcome<'r, 'src> {
    /// Diagnostics per batch before the chunked passes pay for threads.  A whole Phase 1 is a few
    /// hundred nanoseconds per diagnostic, so below this the ~50 µs spawn dominates — the same
    /// argument the render gate makes.
    const PARALLEL_PHASE1_MIN: usize = 4096;
    let threads = parallelism
        .min(items.len().div_ceil(PARALLEL_PHASE1_MIN))
        .max(1);
    let chunk = items.len().div_ceil(threads).max(1);
    let chunk_count = items.len().div_ceil(chunk).max(1);

    // Pass A: classification, per-chunk file sets, per-chunk budget counts.
    let mut passes: Vec<ChunkPass> = if threads > 1 {
        let mut slots: Vec<Option<ChunkPass>> = (0..chunk_count).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut spawn_failed = false;
            // The mask is chunked with the *same* split so each worker sees its own slice; it is
            // aligned with `items` by construction (`humanize_and_emit_to` builds it over the same
            // emission order).
            let mut mask_chunks = admitted.map(|m| m.chunks(chunk));
            for (idx, items_chunk) in items.chunks(chunk).enumerate() {
                let chunk_mask = mask_chunks.as_mut().and_then(std::iter::Iterator::next);
                if !spawn_failed {
                    // `Builder::spawn_scoped` instead of `scope.spawn`: OS spawn failure must
                    // degrade to inline work for the remaining chunks, not panic the whole batch.
                    // The closure captures only Copy inputs, so a failed spawn can still compute
                    // this chunk inline.
                    match std::thread::Builder::new().spawn_scoped(scope, move || {
                        phase1_chunk(items_chunk, warn_is_error, track_files, chunk_mask)
                    }) {
                        Ok(handle) => handles.push((idx, handle)),
                        Err(_) => {
                            spawn_failed = true;
                            slots[idx] = Some(phase1_chunk(
                                items_chunk,
                                warn_is_error,
                                track_files,
                                chunk_mask,
                            ));
                        }
                    }
                } else {
                    slots[idx] = Some(phase1_chunk(
                        items_chunk,
                        warn_is_error,
                        track_files,
                        chunk_mask,
                    ));
                }
            }
            for (idx, handle) in handles {
                // A panic here is a real bug (`phase1_chunk` only reads), so it is re-raised rather
                // than becoming a silently missing chunk.
                match handle.join() {
                    Ok(pass) => slots[idx] = Some(pass),
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
        });
        slots.into_iter().flatten().collect()
    } else {
        // One chunk: this *is* the serial path, not a second copy of it.
        vec![phase1_chunk(items, warn_is_error, track_files, admitted)]
    };

    // Admission and the merge are fused: both walk chunks in pass order, so a running `emitted`
    // carries exactly the start the deleted prefix-sum / `ChunkAdmitted` pair computed and then
    // immediately consumed.  This removes two `Vec`s per chunk, the intermediate representation,
    // and the O(chunks) prefix-sum pass; `phase1_matches_between_serial_and_chunked` is the gate.
    let mut out = Phase1Outcome {
        filtered: Vec::with_capacity(items.len()),
        files: FilesSeen::new(),
        errors: 0,
        warnings: 0,
        suppressed: 0,
        emitted_errors: 0,
        total_weight: 0,
    };
    // The serial shape (one chunk) is a move, not a union: `merge` would replay every distinct
    // file through the claim/alias state machine for nothing.  `pass.files` is then empty, so the
    // loop's `merge` below is a no-op.
    if passes.len() == 1 {
        out.files = std::mem::replace(&mut passes[0].files, FilesSeen::new());
    }
    let mut base = 0usize;
    let mut emitted = 0usize;
    for pass in &passes {
        let overlap = items.len().saturating_sub(base);
        let items_chunk = &items[base..base + overlap.min(chunk)];
        for (i, class) in pass.classified.iter().enumerate() {
            let Some(class) = class else {
                continue;
            };
            let budgeted = class.is_error || class.promoted;
            if budgeted {
                out.errors += 1;
            }
            let budget_dropped =
                budgeted && matches!(max_errors, Some(limit) if emitted >= limit);
            // The mask is authoritative for **rendering**, not just for admission: a
            // mask-false entry was never humanized (`humanize_and_emit_to`'s
            // keep-predicate), so it must never reach the renderer.  The mask aligns
            // with `items`, so the global index is `base + i` (the chunk is a slice of
            // `items`).  For the emitter's own agreeing mask this is byte-identical to
            // the old budget path; for a stricter caller-built mask it turns a
            // garbage render into honest suppression.
            if admitted.is_some_and(|m| !m[base + i]) || budget_dropped {
                out.suppressed += 1;
                continue;
            }
            if budgeted {
                emitted += 1;
            }
            if class.is_warning && !class.promoted {
                out.warnings += 1;
            }
            out.filtered.push(items_chunk[i].0);
            out.total_weight += class.weight;
            weights.push(class.weight);
        }
        // Per chunk: union only (no key-set rebuild), and `union_from` returns before the
        // representation promotion when the operand is empty — which is exactly the serial shape,
        // where `pass.files` was moved out above.  The old comment claimed an empty merge was a
        // no-op; it was not (it promoted `out.files` to Large and rebuilt the whole `IndexSet`).
        out.files.union_from(&pass.files);
        base += items_chunk.len();
    }
    // No key-set rebuild: `len()` reads the id and anonymous sets directly, so the
    // per-chunk unions above leave nothing stale.
    // `emitted` is the loop's own admission counter — exactly the budget consumed.  Re-deriving it
    // as `min(errors, limit)` is equivalent today but one edit away from divergence (e.g. if a
    // warning class ever became budget-eligible); take what the loop counted and pin the
    // equivalence in debug builds.
    out.emitted_errors = emitted;
    // The old form asserted `emitted == min(errors, limit)`, which holds only for the emitter's
    // own budget mask.  The `admitted` parameter's own doc promises that a *stricter*
    // caller-built mask is legal — it suppresses budgeted entries beyond what `max_errors`
    // requires — and on such a mask `emitted < min(errors, limit)` by design, so the assert fired
    // in debug on an input the function documents as supported.  The invariant true in both
    // cases is the one-way bound: the counter never exceeds the budget it was derived from.
    debug_assert!(
        emitted <= max_errors.map_or(out.errors, |limit| out.errors.min(limit)),
        "the admission counter ran ahead of `min(errors, limit)`"
    );
    out
}

impl<R: Renderer, M: MakeSink> Emitter<R, M> {
    pub fn new(renderer: R, make_sink: M, opts: DiagOpts) -> Self {
        let filter = DiagFilter::from_opts(&opts);
        // `host_parallelism` is the module's one source for this value (cached detection + the
        // thread-local override).  Calling the syscall directly here meant a pinned parallelism set
        // before construction was honoured by `humanize_slice_parallel` and ignored by this
        // emitter's own phases — the split the consolidation exists to close.
        let parallelism = crate::diagnostics::host_parallelism();
        Self {
            renderer,
            make_sink,
            opts,
            filter,
            filter_epoch: FILTER_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            shared: SharedRenderState::new(),
            runtime: PoolRuntime::new(parallelism),
            batch: BatchScratch::default(),
            file_index_cache: std::cell::RefCell::new(crate::smallvec::SmallVec::new()),
        }
    }

    /// Identity of this emitter's filter instance.
    ///
    /// `DiagCtxt` caches which diagnostics an emit already processed (including the ones the
    /// filter dropped), and that cache is filter-specific — see [`FILTER_EPOCH`].
    pub(crate) fn filter_epoch(&self) -> u64 {
        self.filter_epoch
    }

    /// Force a worker count (the test-reachable shape of the `available_parallelism`
    /// default).
    ///
    /// The parallel path is where the render-panic containment, the pool-retention
    /// invariant and the claim-order stitch live, and a 1-core runner would skip all
    /// three — the tests used to `return` early instead of exercising them.  The pools are
    /// rebuilt with the same budget formula `new` uses, so the per-worker pool slot stays
    /// in range (which `worker_jobs` now asserts in debug).
    #[cfg(test)]
    /// Pin the worker count (tests).
    ///
    /// This **also** sets the thread-local `host_parallelism` override and does **not** restore it:
    /// the batch paths (`humanize_slice_parallel`, `prebuild_chunk_len`) read that knob, so setting
    /// only `self.runtime.parallelism` would leave a "single-threaded" batch spawning humanize threads.  The
    /// consequence is that the override outlives the emitter — a caller that pins a count must reset
    /// it (`crate::diagnostics::set_host_parallelism_override(None)`) or every later batch on that
    /// thread inherits the pin.  Scoping it properly means threading the count through those two
    /// functions instead of a global; that is the right design and the reason this note exists.
    pub(crate) fn with_parallelism(mut self, workers: usize) -> Self {
        let workers = workers.max(1);
        // Actually set the override the doc above promises.  Without this the body only pinned
        // the emitter's own phases, so a batch "forced to one worker" still spawned the host
        // count of humanize threads — the doc's stated invariant was false.
        crate::diagnostics::set_host_parallelism_override(Some(workers));
        // One assignment resets every count-derived knob together (count, resident pool,
        // token, retirement, string pools).  The bundle makes "forgot one" a compile error
        // rather than the release bugs this comment used to describe; no batch can be in
        // flight across a builder call.
        self.runtime = PoolRuntime::new(workers);
        self
    }

    /// RAII form of [`Self::with_parallelism`]: pins `workers` for the guard's lifetime and restores
    /// **both** the thread's previous override and this emitter's own count-derived state on drop.
    ///
    /// `with_parallelism` deliberately leaks the thread-local (a builder has no end-of-scope);
    /// `scoped_parallelism` borrows the emitter, which is what makes restoring its pools, worker
    /// pool, token and retirement flag possible — nested scopes therefore compose in LIFO order.
    pub fn scoped_parallelism(&mut self, workers: usize) -> ParallelismGuard<'_, R, M> {
        let previous_override = crate::diagnostics::host_parallelism_override();
        let previous_runtime = std::mem::take(&mut self.runtime);
        let workers = workers.max(1);
        self.runtime = PoolRuntime::new(workers);
        crate::diagnostics::set_host_parallelism_override(Some(workers));
        ParallelismGuard {
            emitter: self,
            previous_override,
            previous_runtime,
        }
    }

    /// The per-worker string pools, built on first parallel use.
    ///
    /// See the field doc for why this is not seeded in [`Self::new`].
    fn string_pools(&self) -> &[crate::diagnostics::sink::BufferPool] {
        self.runtime
            .string_pools
            .get_or_init(|| build_string_pools(self.runtime.parallelism))
    }

    /// Line table for one source, reusing the cross-batch `(FileId, content
    /// hash)` cache.
    ///
    /// [`Self::emit`] used to pass no prebuilt table at all, so an LSP loop
    /// re-emitting diagnostics for one file rebuilt the whole line index per
    /// diagnostic — an O(source) scan per keystroke.  The batch path already
    /// fills this cache; a hit still needs `ptr`/`len`/`fingerprint` refreshed
    /// from *this* call's source, because the downstream lookups match prebuilt
    /// tables by address.
    fn prebuilt_for_single(
        &self,
        src: &str,
        file_id: Option<crate::ast::FileId>,
    ) -> SmallVec<[PreloadedSource; 1]> {
        // Contained for the same reason the batch path wraps its prebuild in
        // `build_prebuilt_contained`: `scan_line_starts_and_ascii_capped` has a **release**
        // `assert!(len <= u32::MAX)`, and this path let that panic escape `emit` and take the
        // whole LSP process with it.  Degrading to an empty prebuilt is safe rather than a
        // silent wrong answer — the render path rebuilds the table inside its own
        // `catch_unwind`, which is the documented "a fallback for the fallback must be total"
        // policy; the only cost is an O(source) rebuild.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.prebuilt_for_single_inner(src, file_id)
        }))
        .unwrap_or_default()
    }

    /// [`Self::prebuilt_for_single`]'s body, split out so the caller can contain a panic.
    fn prebuilt_for_single_inner(
        &self,
        src: &str,
        file_id: Option<crate::ast::FileId>,
    ) -> SmallVec<[PreloadedSource; 1]> {
        let ptr = src.as_ptr() as usize;
        let len = src.len();
        let fingerprint = source_fingerprint(src);
        // The hash is only meaningful when there is a `FileId` to key on *and* the
        // cache holds something to compare against; computing it unconditionally
        // put a full pass over the source on the single-emit (LSP) path for
        // diagnostics that could never hit.
        //
        // One scan, not two: the same-`(file, len)` entries are collected as the
        // candidates, and that single borrow answers both "is hashing worth it" and
        // "which entry matches".  The length is part of the cache key and costs
        // nothing to compare, while `source_content_hash` is a full O(n) pass; nearly
        // every real edit changes the length, so the hash is computed only when a
        // same-length candidate exists.  (`PreloadedSource` is `Arc`-backed, so the
        // clones are refcount bumps.)
        let mut candidates: SmallVec<[(usize, u64, Fingerprint); 2]> = SmallVec::new();
        if let Some(id) = file_id {
            for (idx, (f, ch, n, p)) in self.file_index_cache.borrow().iter().enumerate() {
                if *f == id && *n == len {
                    // `(idx, hash, fingerprint)` only: cloning every same-length candidate's
                    // `PreloadedSource` (four `Arc` bumps each) and discarding all but the winner
                    // was pure refcount churn on the hot single-emit path.
                    candidates.push((idx, *ch, p.tables.fingerprint()));
                }
            }
        }
        // Fingerprint prefilter.  `PreloadedSource::fingerprint` (up to eight 8-byte windows + length) is a
        // pure function of the content, so *inequality* soundly proves content inequality even
        // though equality does not prove identity — which is exactly the asymmetry a prefilter
        // needs.  When no same-length candidate shares the fingerprint, the full
        // `source_content_hash` pass cannot produce a hit, so it is skipped and the fused
        // `new_hashed` build computes the key in its own single pass: a warm **miss** then costs
        // 1×O(n) instead of 2×O(n).  That miss is the common shape for an active file — same-length
        // edits (rename to a same-length identifier, whitespace-only change) — while a warm *hit*
        // is unchanged (fingerprint match, then the full hash confirms).
        let fingerprint_may_match = candidates.iter().any(|(_, _, fp)| *fp == fingerprint);
        // Process-wide warm start (see `shared_index_shards`): another emitter in this process may
        // already hold exactly this table.  A shared hit is *evidence*, not proof — the fingerprint is
        // only a necessary condition — so it joins the candidate set and is confirmed by the same
        // content hash, which is what keeps a same-length edit from being served a stale table.
        let shared = file_id.and_then(|id| shared_lookup(id, len, fingerprint));
        let shared_may_match = shared.is_some();
        let mut hash: Option<u64> = None;
        let cached = if (candidates.is_empty() || !fingerprint_may_match) && !shared_may_match {
            None
        } else {
            let h = source_content_hash(src);
            hash = Some(h);
            // Require the fingerprint on the *winning* entry, not merely on some
            // candidate: a same-length hash collision whose fingerprint differs
            // must miss and fall through to the fused build.
            match candidates
                .into_iter()
                .find(|(_, ch, fp)| *ch == h && *fp == fingerprint)
            {
                Some((idx, _, _)) => {
                    // Promote the hit to the front.  The window is documented as "recent
                    // files", but a FIFO never reordered on a hit, so an LSP session touching
                    // more than 8 files evicted the very file it re-emits on every keystroke —
                    // and the miss costs a full `LineIndex::new` scan of that source.
                    let mut cache = self.file_index_cache.borrow_mut();
                    if idx < cache.len() {
                        let hit = cache.remove(idx);
                        // Clone the winner only — see the candidates note above.
                        let p = hit.3.clone();
                        cache.insert(0, hit);
                        Some(p)
                    } else {
                        // The index was collected from this same cache and nothing mutates it in
                        // between, so this is unreachable; falling back to the shared entry keeps
                        // it correct instead of panicking if that ever changes.
                        debug_assert!(false, "candidate index went stale during the lookup");
                        shared
                            .filter(|(shared_hash, _)| *shared_hash == h)
                            .map(|(_, p)| p)
                    }
                }
                None => shared
                    .filter(|(shared_hash, _)| *shared_hash == h)
                    .map(|(_, p)| p),
            }
        };
        let entry = match cached {
            // Carried from the cached entry **explicitly**: `starts`/`ascii`/
            // `char_prefixes`/`generation` all describe one `LineIndex` instance, and a
            // hash+len hit proves the content is byte-identical, so reusing them —
            // including the generation, which is that instance's id — is what the
            // cache is for.  `ptr`/`len`/`fingerprint` must come from *this* call's
            // buffer, which is why they are re-stamped.  The previous `..p` made the
            // carried set invisible, so a future field would be inherited by accident.
            Some(p) => PreloadedSource {
                ptr,
                // Content identity was proved by the hash+len hit, so the cached handle is
                // reusable as-is: its `len`/`fingerprint` are those of this identical content.
                tables: p.tables.clone(),
            },
            None => {
                // Fuse the line table and the cache key into one pass, exactly as
                // the batch path already does: a cold single emit used to scan the
                // source twice (`LineIndex::new` + `source_content_hash`).
                let (idx, computed) = match (file_id, hash) {
                    (Some(_), None) => {
                        let (idx, h) = LineIndex::new_hashed(src);
                        (idx, Some(h))
                    }
                    _ => (LineIndex::new(src), None),
                };
                let entry = PreloadedSource {
                    ptr,
                    tables: SharedSourceTables::of(&idx),
                };
                if let Some(id) = file_id {
                    // The hash fallback below cannot be a wasted pass: `hash` is `Some` only when
                    // the `cached` branch above computed it, and that branch either had candidates
                    // to compare it against or a shared entry to confirm — both of which read it.
                    // With `file_id == None` and no candidates the branch is skipped entirely
                    // (`shared_lookup` needs an id, so `shared_may_match` is false), so no
                    // FileId-less source pays for a hash nothing consumes.
                    // Same bound and eviction as the batch path: newest at the
                    // front, oldest dropped from the back, and a hit promotes to
                    // the front (see `lru_tables` in `render.rs` — a pure FIFO
                    // was the bug this mirrors' fix removed).
                    let mut cache = self.file_index_cache.borrow_mut();
                    if cache.len() >= 8 {
                        cache.pop();
                    }
                    let h = hash
                        .or(computed)
                        .unwrap_or_else(|| source_content_hash(src));
                    cache.insert(0, (id, h, len, entry.clone()));
                    // Publish for the process, so a second surface (stderr + an LSP publish, one
                    // emitter per format) reuses this construction instead of rebuilding it.
                    shared_insert(id, len, fingerprint, h, &entry);
                }
                entry
            }
        };
        let mut out: SmallVec<[PreloadedSource; 1]> = SmallVec::new();
        out.push(entry);
        out
    }

    /// Emit a single diagnostic through a fresh sink.
    ///
    /// This is the render boundary: `humanize()` materializes the
    /// structured `kind` (message/labels/help/suggestions) against the
    /// *current* i18n `Lang` right before rendering, so a diagnostic's
    /// language is never frozen at construction time.
    ///
    /// The sink is built fresh per call (that is the contract — a sink never
    /// outlives the batch method), but the reusable render state behind the
    /// `RenderCtx` — the `file://` URL cache and the grow-once section
    /// scratch — is hoisted onto the emitter, so an LSP-style loop does not
    /// pay a 16 KB scratch allocation or a fresh `canonicalize` per
    /// diagnostic.  Batch callers should still prefer [`Self::emit_all_iter`],
    /// which also shares the per-source line-index cache across the batch
    /// (newest-first, FIFO eviction — see `file_index_cache`).
    ///
    /// Note: `max_errors` is a *batch* budget — [`Self::emit`] enforces no
    /// cross-call limit, so an LSP-style loop must track its own if it needs
    /// one.  A filtered-out diagnostic returns before `begin`/`end`; batch
    /// paths always run them, so an empty-document renderer must use a batch
    /// API when it needs the header/footer for an empty set.
    ///
    /// Panic policy, identical to the batch paths: a panic in `humanize` **poisons** the
    /// diagnostic ([`Diagnostic::poison_for_render`] — placeholder message, derived state
    /// cleared, latch set) and it renders as a normal diagnostic, so the caller is never left
    /// with half-derived state; a panic in `render_into` becomes the renderer's
    /// internal-error placeholder (see [`Renderer::render_internal_error`]).  Either way one
    /// broken diagnostic never aborts an LSP batch.
    /// Close the document frame on an error path, then return the original failure.
    ///
    /// `begin`/`end` own document-level framing (a JSON array's brackets, an HTML page), and
    /// every batch entry used to `?` straight out of the first sink failure — so a structured
    /// document died unterminated.  A truncated-but-well-formed document is what a consumer can
    /// at least parse; `end`'s own error is swallowed because the sink is already failing.
    fn finish_batch_on_error<S: DiagnosticSink>(
        &self,
        sink: &mut S,
        err: io::Error,
    ) -> io::Result<()> {
        let _ = self.renderer.end(&mut *sink);
        // Best-effort flush: `sink.rs`'s partial-write contract promises the emitter flushes before
        // propagating a mid-batch error, so a sink whose `Drop` does not flush (any third-party
        // `io::Write`, which the blanket impl admits) still yields the bytes already buffered.
        // `try_flush`, not `flush`: the sink is already failing, and a blocking flush on a full
        // channel would hang the error path.  Both verdicts are swallowed — `err` is what the
        // caller must see.
        let _ = sink.try_flush();
        Err(err)
    }

    pub fn emit(&mut self, diag: &mut Diagnostic<'_>) -> io::Result<()> {
        if !self.filter.matches(diag) {
            return Ok(());
        }
        // The "no `Lang::set` during an emit" tripwire covered only the batch paths, but this
        // window also reads `Lang` at render time (level/category labels resolve through
        // `cached_label_static!`), so a concurrent `set` could put one diagnostic's message and
        // its labels in different languages — the hazard the tripwire names, for a batch of one.
        #[cfg(debug_assertions)]
        let _in_flight = crate::diagnostics::i18n::EmitInFlight::new();
        // `humanize` must run *before* the prebuilt lookup: it derives the primary
        // spans from the kind's labels, and `prebuilt_for_single` keys the line
        // table on the first span's file.  Use the same contained helper as every
        // batch path: it holds the `LangSnapshot` across both the failed derive and
        // `poison_for_render`, so the placeholder's `Poisoned { lang }` names the
        // language the derive actually ran under, not whatever a concurrent
        // `Lang::set` left behind.
        diag.humanize_contained();
        let mut sink = self.make_sink.make();
        // `sink.rs`'s contract is unconditional: the emitter flushes before propagating a
        // mid-batch error.  `finish_batch_on_error` covers the render path; `begin`/`end` are the
        // other two sink-touching `?`s, and they matter (a failure after the JSON `[` opener or a
        // good render would otherwise leave the bytes to `Drop`, whose errors are swallowed).
        // `try_flush`, not `flush`: the sink is already failing.
        if let Err(err) = self.renderer.begin(&mut sink) {
            let _ = sink.try_flush();
            return Err(err);
        }
        // Reuse the line table this emitter already built for the file, when it
        // has one: an LSP loop emits diagnostics for the same file repeatedly,
        // and the table is content-addressed, so a rebuild is pure waste.
        // A failed `humanize` used to skip this table, but `poison_for_render` deliberately
        // re-derives kind-derived spans ("visible degradation, never a wrong location"), so the
        // poisoned diagnostic *does* perform line lookups.  Gate on `has_primary` alone.
        // Span-less diagnostics are never line-queried, and they cannot even enter the
        // file-keyed cache (`file_id == None`), so building their table was pure
        // O(source) waste per emit — the batch path skips them for exactly this reason.
        // One `primary_ref()` for both consumers below: the accessor may materialize a sorted copy,
        // and this is the per-emit path ("each field, one accessor call" is the rule `human.rs`
        // states and the batch paths in json/short already follow).
        let primary = diag.spans.primary_ref();
        let has_primary = primary.first().is_some();
        let mut prebuilt = if has_primary {
            // `primary_ref()`, the same accessor the batch paths use: `spans()` is the
            // full collection, so keying the *file* cache off it could disagree with
            // the batch path for the same diagnostic and miss across the boundary.
            diag.source()
                .map(|src| self.prebuilt_for_single(src, primary.first().map(|s| s.file)))
                .unwrap_or_default()
        } else {
            SmallVec::new()
        };
        // `RenderCtx` binary-searches this slice (see `line_index`), and the
        // tier-0 hit path must not depend on the prebuild's emission order.
        // The single path always has exactly one entry (`prebuilt_for_single`), so this
        // is a one-element no-op there; it is load-bearing for the batch path, whose
        // tier-0 hit ordering must not depend on the prebuild's emission order.
        prebuilt.sort_unstable_by_key(|e| (e.ptr, e.tables.len()));
        let cx = if prebuilt.is_empty() {
            RenderCtx::hoisted(&self.opts, None, &self.shared)
        } else {
            RenderCtx::hoisted_with_prebuilt(&self.opts, None, &self.shared, &prebuilt)
        };
        // Reuse the hoisted scratch buffer: the rendered text is copied into the sink and dropped, so
        // a fresh `String` per diagnostic is a pure allocation/free in the documented LSP re-emit
        // loop.  `with_render_buf` makes the *access* fallible — a panic hook that emits through the
        // same emitter while unwinding re-enters this cell, and `borrow_mut` there panics inside
        // panic handling, which aborts the process (see its doc).
        //
        // Rendered in **both** outcomes: a humanize failure is repaired by `poison_for_render`, so
        // the diagnostic is still renderable (its placeholder message is the visible signal) and
        // only a *renderer* panic falls back to the flat placeholder.
        //
        // No `humanize()` here: the outer call either succeeded (latch set) or panicked into
        // `poison_for_render`, which also sets `humanized = true` — so the branch that used to sit
        // here was unreachable, and preserving it implied a live un-humanized shape that does not
        // exist.  The assertion names the two guaranteeing paths instead.
        let write_result = self.shared.with_render_buf(|buf| -> std::io::Result<()> {
            // **Outside** the containment: inside it, a tripped assert panics into `catch_unwind`
            // and degrades to the internal-error placeholder — the contract breach this guard exists
            // to catch would look like a weird render instead of a failed test.  The batch path's
            // twin assert sits outside containment and is loud, so the two guards for one invariant
            // agree on severity.  One relaxed bool read, no release cost.
            debug_assert!(
                diag.is_humanized(),
                "the outer humanize or `poison_for_render` must have set the latch"
            );
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.renderer.render_into(diag, &cx, buf);
            }))
            .is_ok();
            if !rendered {
                fill_internal_error(&self.renderer, buf);
            }
            sink.write_str(buf)
        });
        if let Err(err) = write_result {
            return self.finish_batch_on_error(&mut sink, err);
        }
        if let Err(err) = self.renderer.end(&mut sink) {
            let _ = sink.try_flush();
            return Err(err);
        }
        sink.flush()
    }

    /// Emit a batch of diagnostics plus a summary through a fresh sink.
    ///
    /// Honours [`DiagOpts::reverse_errors`] exactly like [`Self::emit_all_iter`].
    ///
    /// **`reverse_errors` + `max_errors`:** the gate admits the first `N`
    /// errors *in render order*, so reversing the batch keeps the last `N`
    /// errors of the original order and suppresses the first ones.  This is
    /// deliberate (the budget follows what the user sees first) but is spelled
    /// out here because "same set, reversed" would otherwise be the natural
    /// reading.
    /// The filter this emitter applies before rendering.
    ///
    /// Exposed so the collector can humanize only the diagnostics that will actually be
    /// rendered: filtering is a pure predicate over already-set fields (`code`,
    /// `file_name`, `category`), so it can run before humanization, and a build with a
    /// suppression list or a `max_errors` cap used to humanize every dropped diagnostic.
    pub(crate) fn filter(&self) -> &DiagFilter {
        &self.filter
    }

    /// Pair each diagnostic with **this emitter's own** filter verdict.
    ///
    /// The batch loop consumes the pair and has no access to the filter, so it cannot evaluate the
    /// predicate a second time or skip it: an entry point that already ran it (the collector does, so
    /// a rejected diagnostic pays no Fluent render) hands its own verdicts to
    /// [`Self::emit_all_prefiltered`] instead.  The filter is cloned into the closure because the loop
    /// needs `&mut self`; one clone per batch, and `DiagFilter` is a bitset plus `FxHashSet`.
    pub fn emit_all(&mut self, diags: &[Diagnostic<'_>]) -> io::Result<()> {
        // Verdicts, not a cloned filter: `DiagFilter` owns hash sets and memmem finders, so the old
        // `Self::screened(self.filter.clone(), ..)` re-allocated all of them per batch purely to keep
        // the borrow checker happy while `emit_ordered` took `&mut self`.
        //
        // Parallel pass, not a hand-written serial loop: this is the public `&[Diagnostic]` batch
        // entry, and it used to carry the third copy of "walk the batch evaluating the filter" —
        // the same serial stage the collector's `compute_verdicts_*` family exists to remove.  The
        // tripwire stays a separate debug-only sweep so the hot path is one shared implementation.
        let mut verdicts = std::mem::take(&mut self.batch.verdicts);
        crate::diagnostics::collector::compute_verdicts_into(
            diags,
            &self.filter,
            crate::diagnostics::collector::verdict_workers(diags.len()),
            &mut verdicts,
        );
        let result = self.emit_all_prefiltered(diags, &verdicts);
        self.batch.verdicts = verdicts;
        result
    }

    /// Emit a batch whose filter verdicts were **already computed** by the caller.
    ///
    /// `verdicts` is aligned with `diags`; the batch loop uses them instead of evaluating the filter,
    /// so the collector's pre-humanize pass and this loop agree by construction rather than by two
    /// functions calling the same predicate.  A length mismatch is refused by a release `assert_eq!`
    /// (a silent misalignment would drop or render the wrong diagnostics).
    pub fn emit_all_prefiltered(
        &mut self,
        diags: &[Diagnostic<'_>],
        verdicts: &[crate::diagnostics::FilterVerdict],
    ) -> io::Result<()> {
        // **Unconditional**: in release a short verdict slice silently truncated the output to its
        // length (`zip` stops at the shorter side), i.e. a batch emitted fewer diagnostics than it was
        // given — "the batch said nothing where the user expected errors" is the worst failure class
        // this subsystem names.  One compare per batch on a cold entry point.
        assert_eq!(
            diags.len(),
            verdicts.len(),
            "prefiltered emit needs one verdict per diagnostic"
        );
        let mut sink = self.make_sink.make();
        let iter = diags.iter().zip(verdicts.iter().copied());
        self.emit_ordered(iter, &mut sink, false, None)
    }

    /// [`Self::emit_all_prefiltered`] with the `max_errors` pre-pass mask already computed.
    ///
    /// The mask is what lets the collector skip humanizing budget-suppressed survivors without
    /// changing `phase1`'s counters: it still sees every diagnostic, and a kept-but-unadmitted one
    /// is recorded from level facts exactly as in `humanize_and_emit_to`.
    pub(crate) fn emit_all_prefiltered_admitted(
        &mut self,
        diags: &[Diagnostic<'_>],
        verdicts: &[crate::diagnostics::FilterVerdict],
        admitted: &[bool],
    ) -> io::Result<()> {
        assert_eq!(
            diags.len(),
            verdicts.len(),
            "prefiltered emit needs one verdict per diagnostic"
        );
        assert_eq!(
            diags.len(),
            admitted.len(),
            "the max_errors mask must be aligned with the batch"
        );
        let mut sink = self.make_sink.make();
        let iter = diags.iter().zip(verdicts.iter().copied());
        self.emit_ordered(iter, &mut sink, false, Some(admitted))
    }

    /// [`Self::emit_all_unfiltered`] with the `max_errors` pre-pass mask already computed.
    pub(crate) fn emit_all_unfiltered_admitted(
        &mut self,
        diags: &[Diagnostic<'_>],
        admitted: &[bool],
    ) -> io::Result<()> {
        assert!(
            self.filter.is_empty(),
            "emit_all_unfiltered_admitted requires an empty filter"
        );
        assert_eq!(
            diags.len(),
            admitted.len(),
            "the max_errors mask must be aligned with the batch"
        );
        let mut sink = self.make_sink.make();
        let iter = diags
            .iter()
            .map(|d| (d, crate::diagnostics::FilterVerdict::KEPT));
        self.emit_ordered(iter, &mut sink, false, Some(admitted))
    }

    /// Emit a batch known to have an **empty** filter: no verdict slice is built.
    ///
    /// [`Self::emit_all_prefiltered`] otherwise needs one `FilterVerdict` per diagnostic, and the
    /// collector would evaluate the predicate per diagnostic; with no filter configured both are
    /// pure overhead on the hottest emit path.  `FilterVerdict::KEPT` is supplied on the fly, so
    /// the batch still goes through the same [`Self::emit_ordered`] implementation.
    pub fn emit_all_unfiltered(&mut self, diags: &[Diagnostic<'_>]) -> io::Result<()> {
        // The contract is an **empty** filter; nothing else enforces it.  A caller that set
        // `--only-files` and then used this entry would render every diagnostic the filter should
        // have dropped — the module's named worst failure class.  Release `assert!`, not
        // `debug_assert!`: this file (and `error_code.rs`, and `SlotSet`) uses a release check for
        // exactly this "loud at the definition site" shape, and one bool per batch is free.
        assert!(
            self.filter.is_empty(),
            "emit_all_unfiltered requires an empty filter — use emit_all / emit_all_prefiltered"
        );
        let mut sink = self.make_sink.make();
        self.emit_all_unfiltered_to(diags, &mut sink)
    }

    /// [`Self::emit_all_unfiltered`] into a caller-owned sink.  Pre-humanized, exactly like
    /// [`Self::emit_all_prefiltered`].
    pub fn emit_all_unfiltered_to<S: DiagnosticSink>(
        &mut self,
        diags: &[Diagnostic<'_>],
        sink: &mut S,
    ) -> io::Result<()> {
        // Release `assert!`, same reason as `emit_all_unfiltered`'s guard.
        assert!(
            self.filter.is_empty(),
            "emit_all_unfiltered_to requires an empty filter — use emit_all / emit_all_prefiltered"
        );
        let iter = diags
            .iter()
            .map(|d| (d, crate::diagnostics::FilterVerdict::KEPT));
        self.emit_ordered(iter, sink, false, None)
    }

    /// Emit a `&mut` batch, humanizing it first with **one predicate evaluation per diagnostic**.
    ///
    /// [`Self::emit_all`] renders `&Diagnostic` and requires pre-humanized input, so every `&mut`
    /// entry point has to humanize before delegating.  `emit_all_to` and `emit_all_streaming_to` do
    /// that by hand, each evaluating the filter twice (once to decide what to humanize, again while
    /// emitting); this is the shared form: materialize the verdicts once, humanize only the
    /// survivors, and hand the verdicts to [`Self::emit_all_prefiltered`].
    ///
    /// Soundness: the filter reads pre-humanize fields only (the documented Phase-1 invariant), so a
    /// verdict computed before humanization is the verdict after it.
    pub fn emit_all_mut_humanized(&mut self, diags: &mut [Diagnostic<'_>]) -> io::Result<()> {
        let mut sink = self.make_sink.make();
        self.humanize_and_emit_to(diags, &mut sink, false)
    }

    /// Dispatch a double-ended diagnostic iterator through the batch loop in
    /// the configured order.  One home for the reverse/non-reverse split: the
    /// iterator and its reverse are distinct concrete types, so the branch
    /// cannot be erased, but it need not be repeated at every entry point.
    fn emit_ordered<'r, 'src, S, I>(
        &mut self,
        iter: I,
        sink: &mut S,
        streaming: bool,
        admitted: Option<&[bool]>,
    ) -> io::Result<()>
    where
        S: DiagnosticSink,
        'src: 'r,
        I: IntoIterator<Item = (&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict)>,
        I::IntoIter: DoubleEndedIterator,
    {
        let iter = iter.into_iter();
        if self.opts.reverse_errors {
            // `admitted` is built in **forward** order and `phase1_chunk` indexes it positionally, so
            // it cannot cross `.rev()`.  `admission_mask` already returns `None` for this shape; the
            // assert makes that contract local instead of depending on a guarantee two functions
            // away, where a future caller could mis-index the mask into suppressed-but-rendered
            // output.
            // Release-enforced: the mask is forward-ordered and cannot cross
            // `.rev()`.  A forward-suppressed entry was not humanized, so
            // forwarding the mask (or dropping it) would render it un-humanized.
            assert!(
                admitted.is_none(),
                "the max_errors pre-pass mask is forward-ordered and cannot be forwarded across `.rev()`"
            );
            self.emit_batch_iter(iter.rev(), sink, streaming, None)
        } else {
            self.emit_batch_iter(iter, sink, streaming, admitted)
        }
    }

    /// Emit a batch from any double-ended iterator of borrowed diagnostics —
    /// avoids cloning a `DiagCtxt`'s contents into a `Vec` just to pass a
    /// slice to [`Self::emit_all`].
    pub fn emit_all_iter<'r, 'src, I>(&mut self, diags: I) -> io::Result<()>
    where
        'src: 'r,
        I: IntoIterator<Item = &'r Diagnostic<'src>>,
    {
        self.emit_all_refs(diags, false)
    }

    /// Shared body of [`Self::emit_all_iter`] and [`Self::emit_all_streaming`].
    ///
    /// The two differ only in the `streaming` flag handed to the tail, so one implementation keeps
    /// a future change to the collection/verdict strategy from landing twice (the same
    /// drift-proofing this file applies to its tripwire and key writers).
    fn emit_all_refs<'r, 'src, I>(&mut self, diags: I, streaming: bool) -> io::Result<()>
    where
        'src: 'r,
        I: IntoIterator<Item = &'r Diagnostic<'src>>,
    {
        // Collected once so the verdicts can be built before `emit_ordered` borrows `self` mutably;
        // the alternative was cloning the whole filter (hash sets included) per batch.
        let diags: Vec<&'r Diagnostic<'src>> = diags.into_iter().collect();
        // Same chunked, steal-unit-parallel verdict pass the collector's `emit` uses.  The
        // worker count goes through `verdict_workers` (the necessity gate), never raw
        // `parallelism` — a 96-diagnostic publish at parallelism 8 would otherwise spawn three
        // threads for ~5 µs of predicate work.
        let mut verdicts = std::mem::take(&mut self.batch.verdicts);
        crate::diagnostics::collector::compute_verdicts_refs_into(
            &diags,
            self.filter(),
            crate::diagnostics::collector::verdict_workers(diags.len()),
            &mut verdicts,
        );
        let mut sink = self.make_sink.make();
        // Bind the emit result so the scratch is restored on **every** exit, including an I/O
        // error: `mem::take` leaves the field empty, and returning through `?`/early with the local
        // dropped would lose the grown capacity — the per-publish allocation this field exists to
        // remove.  Mirrors `emit_all`'s take/restore discipline.
        let result = {
            let iter = diags.iter().copied().zip(verdicts.iter().copied());
            self.emit_ordered(iter, &mut sink, streaming, None)
        };
        self.batch.verdicts = verdicts;
        result
    }

    /// Streaming batch emit: write diagnostics to the sink in batch order as
    /// soon as their render completes.  Intended for interactive/LSP sinks
    /// where first-token latency matters; ordinary compiler batches should
    /// use [`Self::emit_all_iter`].
    /// **Below the parallel gate the batch is rendered serially — but delivery timing is the
    /// sink's, not this function's.**  The serial path (`render_sequential`) still crosses the sink
    /// once per rendered diagnostic (`write_str`/`write_parts` inside the loop), so an unbuffered
    /// or channel sink already sees incremental delivery and first-token latency is one render.
    /// Only the default *buffered* factories defer bytes to the batch flush (`stderr_buffered`'s
    /// `BufWriter`, `CoalescingSink` at capacity), which is where "small batches look fully
    /// buffered" comes from.  The parallel gate below the threshold is deliberate (spawn cost
    /// dominates a small batch); the remaining latency gap is the buffered factories' flush
    /// policy, not a missing streaming path.
    pub fn emit_all_streaming<'r, 'src, I>(&mut self, diags: I) -> io::Result<()>
    where
        'src: 'r,
        I: IntoIterator<Item = &'r Diagnostic<'src>>,
    {
        self.emit_all_refs(diags, true)
    }

    /// Streaming emit to a caller-provided sink, mirroring
    /// [`Self::emit_all_to`] but consuming slots as they complete.
    ///
    /// Same delivery caveat as [`Self::emit_all_streaming`]: below the parallel gate the batch is
    /// rendered serially, and how much of it reaches the sink before the next render depends on the
    /// sink's buffering (per-diagnostic crossings; buffered factories flush at batch end).
    pub fn emit_all_streaming_to<S: DiagnosticSink>(
        &mut self,
        diags: &mut [Diagnostic<'_>],
        sink: &mut S,
    ) -> io::Result<()> {
        // Same contract and same reason as `emit_all_to`.
        // Humanize only what the filter keeps.  The filter reads pre-humanize data
        // (the Phase-1 invariant), so this cannot change which diagnostics survive —
        // it stops the dropped ones paying Fluent rendering, label derivation and
        // their allocations.  Same policy as `DiagCtxt::humanize_pending_for`, which
        // this path bypassed because it takes `&mut [Diagnostic]` directly.
        self.humanize_and_emit_to(diags, sink, true)
    }

    /// Escape hatch: write to a caller-provided sink without a `MakeSink`.
    ///
    /// Honours [`DiagOpts::reverse_errors`] exactly like [`Self::emit_all_iter`].
    pub fn emit_all_to<S: DiagnosticSink>(
        &mut self,
        diags: &mut [Diagnostic<'_>],
        sink: &mut S,
    ) -> io::Result<()> {
        // Self-sufficient, like `emit`: the lazy-humanization policy requires the
        // caller to run `DiagCtxt::humanize_pending` first, and taking `&mut` while
        // *not* using it made a contract violation silently render pre-materialization
        // spans and an empty message.  Idempotent — the latch makes this a `bool`
        // compare for already-humanized input.
        // Humanize only what the filter keeps.  The filter reads pre-humanize data
        // (the Phase-1 invariant), so this cannot change which diagnostics survive —
        // it stops the dropped ones paying Fluent rendering, label derivation and
        // their allocations.  Same policy as `DiagCtxt::humanize_pending_for`, which
        // this path bypassed because it takes `&mut [Diagnostic]` directly.
        self.humanize_and_emit_to(diags, sink, false)
    }

    /// The shared body of every `&mut` batch entry point: **one** predicate evaluation per diagnostic.
    ///
    /// The old shape evaluated the filter twice on these paths — once to decide which diagnostics to
    /// rendering the dropped ones) and again in `screened` — which is exactly the "one predicate
    /// evaluation per diagnostic" invariant the `FilterVerdict` machinery exists to hold.  With a
    /// populated filter (`--only-files` memmem scans, category masks) that doubled the per-diagnostic
    /// filter cost on the very paths those flags target.
    ///
    /// Soundness: the filter reads pre-humanize fields only (the documented Phase-1 invariant), so a
    /// verdict computed before humanization is the verdict after it.
    /// Admission mask for the `max_errors` budget, or `None` when the pre-pass does not apply.
    ///
    /// The budget is applied *after* humanization today, so a 100 000-diagnostic run capped at 100
    /// pays ~99 900 Fluent renders and label derivations for output that is provably never shown
    /// (1–5 µs each).  Admission depends only on level-derived facts, so it can be taken before
    /// humanizing: `mask[i]` is "the filter keeps it **and** the error budget admits it", and
    /// `phase1` records the rest from level facts (see `phase1_chunk`), so the two agree by
    /// construction.  `phase1` remains the authority for the counters.
    ///
    /// `None` (no budget, or `reverse_errors`, which consumes the budget from the other end and would
    /// need a second implementation of the ordering rule) keeps the previous
    /// "humanize everything the filter keeps" behaviour.
    pub(crate) fn admission_mask(
        &mut self,
        diags: &[Diagnostic<'_>],
        verdicts: &[crate::diagnostics::FilterVerdict],
    ) -> Option<Vec<bool>> {
        self.admission_mask_by(diags, |i| verdicts[i].keeps())
    }

    /// [`Self::admission_mask`] for a batch with an empty filter (no verdict slice exists).
    pub(crate) fn admission_mask_unfiltered(
        &mut self,
        diags: &[Diagnostic<'_>],
    ) -> Option<Vec<bool>> {
        self.admission_mask_by(diags, |_| true)
    }

    /// Hand an admission mask back to the batch scratch so the next publish reuses its allocation.
    pub(crate) fn recycle_admission(&mut self, mask: Vec<bool>) {
        self.batch.admitted = mask;
    }

    fn admission_mask_by(
        &mut self,
        diags: &[Diagnostic<'_>],
        keeps: impl Fn(usize) -> bool,
    ) -> Option<Vec<bool>> {
        let limit = self.opts.max_errors?;
        if self.opts.reverse_errors {
            return None;
        }
        let mut mask = std::mem::take(&mut self.batch.admitted);
        mask.clear();
        mask.resize(diags.len(), false);
        let mut emitted = 0usize;
        for (i, d) in diags.iter().enumerate() {
            if !keeps(i) {
                continue;
            }
            // Exactly `classify`'s derivation: a promoted warning counts against the budget as an
            // error (and not as a warning), which is what `phase1` consumes.
            let counts_against_budget = d.is_error() || (self.opts.warn_is_error && d.is_warning());
            if counts_against_budget {
                if emitted >= limit {
                    continue;
                }
                emitted += 1;
            }
            mask[i] = true;
        }
        Some(mask)
    }

    fn humanize_and_emit_to<S: DiagnosticSink>(
        &mut self,
        diags: &mut [Diagnostic<'_>],
        sink: &mut S,
        streaming: bool,
    ) -> io::Result<()> {
        // Reuse the batch scratch rather than allocating: a fresh `Vec` here was one malloc/free
        // plus a capacity regrow per LSP publish — precisely the per-publish path
        // `BatchScratch::verdicts` exists for (it was applied to `emit_all`/`emit_all_refs` but not
        // to this, their shared `&mut` body).  The result is bound before the restore so the
        // scratch returns on the error path too, matching `emit_all_refs`.
        let mut verdicts = std::mem::take(&mut self.batch.verdicts);
        // `verdict_workers`, not raw `parallelism`: the necessity gate belongs to the worker
        // formula, and this `&mut`/LSP entry is exactly the sub-gate batch shape (tens to low
        // hundreds per publish) where raw parallelism would spawn for nothing.
        crate::diagnostics::collector::compute_verdicts_into(
            diags,
            self.filter(),
            crate::diagnostics::collector::verdict_workers(diags.len()),
            &mut verdicts,
        );
        // Two-stage admission: budget-suppressed survivors are not humanized at all — `phase1`
        // records them from level facts, so nothing downstream reads their derived fields.
        let admitted = self.admission_mask(diags, &verdicts);
        crate::diagnostics::humanize_slice_parallel_with(
            diags,
            |_, i| match &admitted {
                Some(mask) => mask[i],
                None => verdicts[i].keeps(),
            },
            self.runtime.parallelism,
        );
        let iter = diags.iter().zip(verdicts.iter().copied());
        let result = self.emit_ordered(iter, sink, streaming, admitted.as_deref());
        self.batch.verdicts = verdicts;
        if let Some(mask) = admitted {
            self.batch.admitted = mask;
        }
        result
    }

    /// # Rejected / measurement-gated batch-path work
    ///
    /// * **Fusing the verdicts/items collections** (`emit_all` → `emit_all_prefiltered` →
    ///   `emit_batch_iter`): one allocation and one pass per batch, but it changes 3–4 private
    ///   signatures and the collector's shared-verdict handoff.  Gate on an LSP re-publish
    ///   profile.
    /// * **Byte-level owned sanitizer path** for the "i18n + one control byte" quadrant: a
    ///   lane-exact SWAR rewrite of the `chars()` replacement arm, behind the byte-identity fuzz
    ///   corpus first.
    /// * **Humanize/render pipelining**: a chunk-boundary latch across the collector's frontier
    ///   invariants; only if a 10⁵-batch profile shows humanize as a material fraction of wall
    ///   clock after the existing chunking.
    /// * **Generational `shared_index_shards` eviction** (clear-on-full wipes 64 warm tables):
    ///   ~10 lines, gated on an LSP-monorepo access profile.
    /// * **Batch-scratch hoisting for the parallel prologue** (`prebuild_entries`'s four
    ///   containers, `worker_jobs`, `phase1_chunk`'s `classified`): ~5 allocations per parallel
    ///   batch; needs the `'a` lifetime plumbing through `BatchScratch`.  Gate on an LSP
    ///   re-publish profile.
    /// * **Serial streaming below the parallel threshold — retired as a work item.**  The premise
    ///   was that the serial path renders the batch and writes once; it does not.  `render_sequential`
    ///   crosses the sink once per rendered diagnostic, so unbuffered/channel sinks already deliver
    ///   incrementally and no `force_streaming` path is needed.  What remains is the buffered
    ///   factories' flush policy (they hold bytes until batch end / capacity), which is a sink
    ///   decision, not an emitter one.
    /// * **P3 levers recorded, not taken:** an incremental `Traceback` tag set (pure recursion is
    ///   already O(1)); `Arc`-shared `SupersededView` (footprint arithmetic first); a rolling
    ///   source-content hash (driver-owned); the shard eviction above.
    fn emit_batch_iter<'r, 'src, S, I>(
        &mut self,
        iter: I,
        sink: &mut S,
        streaming: bool,
        admitted: Option<&[bool]>,
    ) -> io::Result<()>
    where
        S: DiagnosticSink,
        'src: 'r,
        I: Iterator<Item = (&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict)>,
    {
        // The hoisted scratch must return on **every** exit, including unwind: `phase1` can resume
        // a worker panic, and a debug tripwire can fire after the take.  A `Drop` guard cannot hold
        // `&mut self` across the body (the body re-borrows `self`), so restore around
        // `catch_unwind` — the same containment shape `render_window` already uses, one level up.
        let mut batch = std::mem::take(&mut self.batch);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.emit_batch_iter_inner(iter, sink, streaming, admitted, &mut batch)
        }));
        self.batch = batch;
        match result {
            Ok(result) => result,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn emit_batch_iter_inner<'r, 'src, S, I>(
        &mut self,
        iter: I,
        sink: &mut S,
        streaming: bool,
        admitted: Option<&[bool]>,
        batch: &mut BatchScratch,
    ) -> io::Result<()>
    where
        S: DiagnosticSink,
        'src: 'r,
        I: Iterator<Item = (&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict)>,
    {
        #[cfg(debug_assertions)]
        let _in_flight = crate::diagnostics::i18n::EmitInFlight::new();
        // Same partial-write contract as `emit`: every sink-touching `?` flushes best-effort
        // first (`try_flush`, because the sink is already failing).
        if let Err(err) = self.renderer.begin(sink) {
            let _ = sink.try_flush();
            return Err(err);
        }

        // Phase 1 counts *every* diagnostic — including those `max_errors` drops — so the summary
        // reflects the true total.  This is a deliberate divergence from rustc, whose summary is
        // bounded by `--error-limit`; the suppressed count is reported separately via
        // `render_suppressed_note`.
        //
        // The iterator is materialised once: Phase 1 needs the batch as a slice (its chunked passes
        // index into it) and the render phase needs the admitted subset in order.  That is not an
        // asymptotic cost — `filtered`/`weights` already held one entry per rendered diagnostic.
        let items: SmallVec<[(&'r Diagnostic<'src>, crate::diagnostics::FilterVerdict); 8]> =
            iter.collect();
        // The tripwire lives here, not at the call sites: this is the one place all four public
        // batch entries converge (`emit_all`, `emit_all_refs`, `emit_all_prefiltered`,
        // `emit_all_unfiltered_to`), and only two of them ran the sweep — the two that take a
        // caller-built verdict slice, which is exactly where an un-humanized-but-kept diagnostic was
        // invisible.
        //
        // The predicate must consult `admitted` when it is present: two-stage admission deliberately
        // leaves `max_errors` survivors **un-humanized** (`admission_mask` records them from level
        // facts only), so their verdict still keeps them while their derived fields were never built.
        // A filter-only predicate rejected that legitimate state — the same distinction the original
        // single-predicate helper had to make for collector-side suppression.
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            admitted.map_or(items.len(), |m| m.len()),
            items.len(),
            "the admission mask must align with the batch — a short mask would silently skip the \
             kept-implies-humanized tripwire exactly where an off-by-one hides"
        );
        #[cfg(debug_assertions)]
        for (i, (d, verdict)) in items.iter().copied().enumerate() {
            let kept = match admitted {
                Some(mask) => mask.get(i).copied().unwrap_or(false),
                None => verdict.keeps(),
            };
            debug_assert!(
                d.is_humanized() || !kept,
                "a diagnostic the filter keeps must be humanized — run `DiagCtxt::humanize_pending[_for]` first"
            );
        }
        batch.weights.clear();
        // `items.len()` is an upper bound, not the exact size: `weights` only ever gains
        // `filtered.len()` entries.  Sizing it after Phase 1 would mean a second pass or a resized
        // buffer on every batch; the over-reserve is one `usize` per *filtered-out* diagnostic, and
        // the buffer is pooled (the capacity is reused by every later batch), so it is paid once.
        batch.weights.reserve(items.len());

        // The distinct-file set feeds only the summary line, which is gated on
        // `errors > 0 || warnings > 0` — so tracking files for a batch of only Info/Note diagnostics
        // (or an all-filtered one) is pure waste: a `CompactString` per file plus the set machinery
        // for a count that is never printed.  The insert is therefore gated on the diagnostic
        // actually contributing to the counters.  Suppressed-by-`max_errors` diagnostics still count
        // (`errors` is incremented before the gate), so they still track their file and the printed
        // file count stays exactly what it was.
        let track_files = !self.opts.quiet;

        // Invariant: `DiagFilter::matches`, `is_error` and `is_warning` inspect only pre-humanize
        // data (code, error category, file id/name, level) — never the message — so evaluating them
        // before `humanize()` is sound and avoids Fluent lookups for filtered-out diagnostics.  If a
        // future filter predicate reads `message()`, it must move after `humanize()` in Phase 2.
        //
        // Phase 1 — classify, admit, merge — is **one** implementation for every batch size: below
        // its gate it runs as a single chunk, so the serial and chunked shapes cannot drift about a
        // counter.  `phase1` documents the prefix-sum argument that makes the `max_errors` gate
        // parallelisable at all.
        let Phase1Outcome {
            filtered,
            files,
            errors,
            warnings,
            suppressed,
            // The consumed budget is Phase 1's business; the summary renders `suppressed` instead.
            emitted_errors: _,
            total_weight,
        } = phase1(
            &items,
            self.opts.warn_is_error,
            track_files,
            admitted,
            self.opts.max_errors,
            self.runtime.parallelism,
            &mut batch.weights,
        );
        let num_renderable = filtered.len();

        // ── The humanize contract, enforced at the render boundary ──
        //
        // A kind-built diagnostic that reaches the renderer un-humanized has
        // **no labels, no help and no suggestions**: `labels()` returns an
        // empty slice (the debug assert fires, release degrades), so the
        // diagnostic renders with a message and *no annotations* — and the
        // JSON renderer serializes empty `labels`/`children` arrays, so a tool
        // silently loses data.  The message survives because
        // `display_message` has a total fallback; the annotations had none.
        //
        // The batch entry points take `&Diagnostic`, so the emitter cannot
        // humanize in place.  It *can* prepare a humanized copy: clone the
        // offending diagnostic, humanize the copy, and render that.  The clone
        // is paid only on the contract-violating path (a correctly driven
        // batch has nothing to clone), and it makes release behave like the
        // debug tripwire above instead of degrading.
        //
        // Kind-less diagnostics are excluded: they carry their message
        // literally and `humanize` is a no-op for them, so cloning them would
        // be pure cost on the ordinary path.
        //
        // The repair happens *after* the debug tripwire above, which fires on
        // the caller's mistake: in a debug build the developer gets the
        // "humanize first" panic, in release the user gets correct output.
        let owned = humanize_unrendered(&filtered);
        // `None` on the ordinary path: no clone, no second vector, no change
        // to the render inputs.
        let selected = if owned.is_empty() {
            None
        } else {
            Some(select_render_refs(&filtered, &owned))
        };
        let render_slice: &[&Diagnostic<'src>] = match &selected {
            Some(selected) => selected.as_slice(),
            None => filtered.as_slice(),
        };

        // ── Phase 2: render.  Parallel when the batch is large enough that
        //    thread-spawn overhead (~50 µs/thread) is amortised by the render
        //    work itself.  Small batches and single-core hosts stay serial.
        //    (`num_renderable` was tallied inside the Phase 1 loop — no extra
        //    O(n) pass here.)
        const PARALLEL_THRESHOLD: usize = 64;
        // A batch of trivial diagnostics (bare notes) can render faster than
        // the spawn/join cost even above the count threshold; require enough
        // total weight that the work actually amortises the threads.
        const WEIGHT_THRESHOLD: usize = 256;
        // Keep the worker count bounded so each worker handles at least this many
        // diagnostics on average; dynamic claiming eliminates fixed chunks.
        const MIN_CHUNK: usize = 16;
        let num_threads = self.runtime.parallelism;
        // Cap the spawn count: at the 64-diagnostic threshold this yields
        // 4 threads (≥16 diags each).  Without the cap, a 128-core host
        // would spawn 64 threads for one diagnostic each — ~3 ms of
        // `spawn`/`join` for work that barely amortises.
        let num_threads = num_threads.min((num_renderable / MIN_CHUNK).max(1));
        let pool_usable = !self.runtime.pool_retired.load(std::sync::atomic::Ordering::Relaxed);
        // A third-party sink or renderer can panic mid-render.  Catching and re-raising here restores
        // the pooled scratch first — the same shape `render_streaming` already uses around its
        // consumer loop — so the one remaining take/restore in this file is no longer the only
        // resource without an unwind story.  Phase 1's own chunk `resume_unwind` runs before this
        // point and is not covered.
        let render_window = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if streaming
                && pool_usable
                && num_renderable >= PARALLEL_THRESHOLD
                && total_weight >= WEIGHT_THRESHOLD
                && num_threads > 1
            {
                self.render_streaming(render_slice, batch, sink, num_threads)
            } else if pool_usable
                && num_renderable >= PARALLEL_THRESHOLD
                && total_weight >= WEIGHT_THRESHOLD
                && num_threads > 1
            {
                self.render_dynamic(render_slice, batch, sink, num_threads)
            } else {
                // Opportunistic content-keyed reuse, on the serial path too.
                //
                // This used to be gated on the cache already being non-empty, which
                // made the mechanism dead for workloads that never reach the parallel
                // threshold and never call `emit` (an LSP re-publish loop over a small
                // batch): it stayed cold forever and rescanned every source per batch.
                // The gate's premise was also wrong — the cold branch below uses the
                // fused `LineIndex::new_hashed`, so prebuilding is scan-neutral and
                // strictly better once a batch touches one file several times.
                // Entries only: this path never shares them across threads, so the
                // `SharedSources` wrapper (one `Arc` allocation + a refcount per entry)
                // was pure waste on the most common branch.
                let mut prebuilt = self.prebuild_entries(render_slice, &batch.weights);
                // Sorted for the tier-0 `binary_search` in `RenderCtx::line_index`.
                // The single path always has exactly one entry (`prebuilt_for_single`), so this
                // is a one-element no-op there; it is load-bearing for the batch path, whose
                // tier-0 hit ordering must not depend on the prebuild's emission order.
                prebuilt.sort_unstable_by_key(|e| (e.ptr, e.tables.len()));
                let cx =
                    RenderCtx::hoisted_with_prebuilt(&self.opts, None, &self.shared, &prebuilt);
                self.render_sequential(render_slice, sink, &cx)
            }
        }));
        let render_result = match render_window {
            Ok(result) => result,
            // The scratch is already back in `self`; re-raise so the diagnosis is preserved rather
            // than folded into a message-less `io::Error`.
            Err(payload) => std::panic::resume_unwind(payload),
        };
        if let Err(err) = render_result {
            return self.finish_batch_on_error(sink, err);
        }

        // ── Phase 3: trailer.  Always single-threaded. ─────────────────────
        // The suppressed note is a human-facing trailer: like the summary, it
        // is gated on `quiet`, which `HumanRenderer`'s note would otherwise
        // leak through (machine renderers return "" here anyway).
        if suppressed > 0 && !self.opts.quiet {
            // Into the batch's reused render buffer: the note is copied into the sink and
            // dropped, so a fresh `String` per batch was a pure allocation/free in the
            // documented LSP re-emit loop.  `render_suppressed_note_into` already existed; this
            // path just never called it.
            let note_result = self.shared.with_render_buf(|note| {
                self.renderer.render_suppressed_note_into(suppressed, note);
                sink.write_str(note)
            });
            if let Err(err) = note_result {
                return self.finish_batch_on_error(sink, err);
            }
        }
        if !self.opts.quiet && (errors > 0 || warnings > 0) {
            // Same reused buffer as the suppressed note: one `String` per batch was a pure
            // allocation/free in the documented LSP re-emit loop.
            let summary_result = self.shared.with_render_buf(|summary| {
                self.renderer
                    .render_summary_full_into(errors, warnings, files.len(), summary);
                sink.write_str(summary)
            });
            if let Err(err) = summary_result {
                return self.finish_batch_on_error(sink, err);
            }
        }

        if let Err(err) = self.renderer.end(sink) {
            let _ = sink.try_flush();
            return Err(err);
        }
        sink.flush()
    }

    /// Single-threaded batch renderer — the fallback for small batches and
    /// single-core hosts.  `filtered` contains only rendered diagnostics.
    fn render_sequential<S: DiagnosticSink>(
        &self,
        filtered: &[&Diagnostic<'_>],
        sink: &mut S,
        cx: &RenderCtx<'_>,
    ) -> io::Result<()> {
        let separator = self.renderer.render_separator();
        // Reuse the emitter-hoisted scratch buffer: `emit`'s own doc calls a
        // per-call `String` a pure allocation/free in the LSP re-emit loop,
        // and the serial batch path would otherwise pay exactly that per
        // batch.  `render_sequential` takes `&self`, so the hoisted buffer is
        // borrowable; the renderer never re-enters the emitter, so there is
        // no nested borrow.
        // One borrow **attempt** for the whole batch — `try_borrow_mut`, not `borrow_mut`: a panic
        // hook that emits through the same emitter while this guard is live re-enters here and
        // `borrow_mut()` would panic inside panic handling (process abort).  The single-diagnostic
        // path already defends this with `with_render_buf`; this is the same fallback, held for
        // the batch.  The contended branch is only reachable under that reentrancy.
        let mut held = self.shared.render_buf.try_borrow_mut().ok();
        let mut local = String::new();
        let buf: &mut String = match &mut held {
            Some(r) => &mut **r,
            None => &mut local,
        };
        let mut first = true;
        for diag in filtered.iter() {
            // Render boundary: materialize `kind` only for diagnostics we
            // are actually about to render.  Suppressed entries never get
            // here, so a filter-skipped diagnostic costs no Fluent lookup
            // and no derived strings.  `humanize` is idempotent, so an
            // already-materialized diagnostic is a free no-op here.
            // Render *before* deciding on the separator: the separator is
            // inserted between *rendered* diagnostics only, so a diagnostic
            // whose renderer emits nothing contributes no separator either —
            // exactly the dynamic renderer's stitcher semantics
            // (the two paths are byte-identical for every `Renderer`, not
            // just the built-ins).
            buf.clear();
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // No `humanize()` here: the batch entry points take
                // `&Diagnostic`, so humanization is the caller's step (see
                // `DiagCtxt::humanize_pending`) and the emitter cannot mutate a
                // diagnostic — hence no channel to desynchronise tallies.
                self.renderer.render_into(diag, &cx, buf);
            }));
            if rendered.is_err() {
                // Same panic containment as `emit` and the worker path: the
                // fallback's fallback must be global, and this was the one route
                // where a panic inside `render_internal_error` escaped into the
                // caller (aborting an LSP batch, or killing a pooled thread).
                fill_internal_error(&self.renderer, buf);
            }
            if buf.is_empty() {
                continue;
            }
            // One `write_parts` for separator + body, not two `write_str` crossings.  The bytes are
            // identical (a sink is a concatenation of writes) and nothing treats the per-`write_str`
            // framing as a contract (`channel_sink_write_parts_sends_one_message`); on the
            // unbuffered stderr path this is one `write(2)` instead of two per diagnostic, and on a
            // channel sink one allocation/send instead of two.  The separator is still not spliced
            // into `buf` — `insert_str(0, ..)` would memmove the whole rendered diagnostic.
            if first {
                first = false;
                sink.write_str(buf.as_str())?;
            } else if separator.is_empty() {
                sink.write_str(buf.as_str())?;
            } else {
                sink.write_parts(&[separator, buf.as_str()])?;
            }
        }
        Ok(())
    }

    /// Prebuild every distinct source's line tables once per batch and sort
    /// them by aggregate render weight, so resident workers preload their
    /// small LRU with the sources they are most likely to touch.
    /// [`Self::prebuild_sources`] without the shared-source wrapper.
    ///
    /// The serial path renders through one hoisted `RenderCtx` and throws the
    /// `Arc<SharedSources>` away, so building it was an allocation plus a refcount
    /// per entry on the *most common* path (every sub-threshold batch, every
    /// single-core host).
    /// Pass accounting, so the trade is not "optimized" away later: a **warm hit** costs one
    /// O(source) pass (the content hash), a **warm miss** costs two (hash, then `LineIndex::new`),
    /// and a cold build costs one fused pass (`new_hashed`).  Same-length edits — rename to a
    /// same-length identifier, whitespace-only change, the classic LSP keystroke shapes — land on
    /// the two-pass miss.  That is still the right order because the hit is the dominant case and
    /// it pays 1×: do not "fix" the miss by always building fused (that charges every hit for the
    /// build).  If a profile ever shows misses dominating, compute the hash and *keep* the fused
    /// tables speculatively, discarding them on a hit — one pass either way, hits pay the build.
    ///
    /// Build one source's table against a **snapshot** of the cross-batch cache.
    ///
    /// A free function (not a method) on purpose: the parallel phase must not touch
    /// `self.file_index_cache`, which is a `RefCell` and therefore neither `Sync` nor
    /// reachable from a scoped thread.  The snapshot is taken once, before fanning out.
    fn build_prebuilt(
        snapshot: &[(crate::ast::FileId, u64, usize, Prebuilt)],
        file_id: Option<crate::ast::FileId>,
        key: (usize, usize),
        src: &str,
    ) -> (u64, Prebuilt) {
        let fingerprint = crate::diagnostics::render::source_fingerprint(src);
        // Warm means "a hit is *possible*", which needs the length to match: the lookup
        // requires `n == key.1`, so keying on the id alone made every length-changing edit
        // (the common edit) pay `source_content_hash` *and* the fused `new_hashed` pass.
        // Fingerprint prefilter, same argument as `prebuilt_for_single_inner`: a candidate whose
        // fingerprint differs cannot be a content hit, so requiring a fingerprint match here turns
        // a warm **miss** (a same-length edit, the classic LSP keystroke shape) from
        // `source_content_hash` + `new_hashed` (2×O(n)) into the fused pass alone (1×O(n)).
        let warm = file_id.is_some_and(|id| {
            snapshot.iter().any(|(f, _, n, p)| {
                *f == id && *n == key.1 && p.tables.fingerprint() == fingerprint
            })
        });
        // Same process-wide warm start as the single-emit path; the hash below confirms it.
        let shared = file_id.and_then(|id| shared_lookup(id, key.1, fingerprint));
        let warm = warm || shared.is_some();
        let (prebuilt_idx, content_hash) = if warm {
            (None, source_content_hash(src))
        } else {
            let (idx, h) = LineIndex::new_hashed(src);
            (Some(idx), h)
        };
        let cached = file_id
            .and_then(|id| {
                snapshot.iter().find_map(|(f, h, n, p)| {
                    (*f == id
                        && *h == content_hash
                        && *n == key.1
                        && p.tables.fingerprint() == fingerprint)
                        .then(|| p.clone())
                })
            })
            .or_else(|| {
                shared
                    .filter(|(shared_hash, _)| *shared_hash == content_hash)
                    .map(|(_, p)| p)
            });
        let entry = if let Some(p) = cached {
            // The hit proves *content* identity, but `p`'s identity fields address a
            // previous batch's allocation; every downstream lookup matches by `(ptr, len)`,
            // so they are refreshed from this batch (`starts`/`char_prefixes` are
            // content-derived and stay valid).
            Prebuilt {
                ptr: key.0,
                // The hash+len hit proves content identity, so `p`'s opaque tables are
                // reusable as-is; only the pointer (allocation identity) is restamped.
                tables: p.tables.clone(),
            }
        } else {
            let idx = prebuilt_idx.unwrap_or_else(|| LineIndex::new(src));
            Prebuilt {
                ptr: key.0,
                tables: SharedSourceTables::of(&idx),
            }
        };
        // Publish to the process (the batch path's counterpart of the single-emit insert).
        if let Some(id) = file_id {
            shared_insert(id, key.1, fingerprint, content_hash, &entry);
        }
        (content_hash, entry)
    }

    /// Line tables for every distinct source in the batch, heaviest first.
    ///
    /// Three phases: a serial discovery pass (O(diagnostics) — it always was), the
    /// O(source) table builds **in parallel** for a multi-source batch, and a serial cache
    /// merge that preserves the serial version's insertion order exactly.  The build phase
    /// used to be serial too, so a cold multi-file batch paid Σ O(source) (a hash plus a
    /// line-start scan per file; ~20 ms for 100 × 100 KB) *before* any worker was
    /// dispatched — the parallelism the batch path exists for, minus its prologue.
    /// One prebuild job, with the emitter's containment policy applied.
    ///
    /// The rest of this module degrades a failing diagnostic to a placeholder and
    /// never aborts the emit ("a fallback for the fallback must be total"), but the
    /// prebuild phase used to `join().expect(...)`: a panic in
    /// `LineIndex::new_hashed` (its >4 GiB `assert!` is release-enforced) took the
    /// whole batch down.  Dropping the entry instead leaves the render path building
    /// the index per query — correct, just slower — and no `(hash, entry)` pair is
    /// produced, so nothing half-built can reach `file_index_cache`.
    fn build_prebuilt_contained(
        snapshot: &[(crate::ast::FileId, u64, usize, Prebuilt)],
        id: Option<crate::ast::FileId>,
        key: (usize, usize),
        src: &str,
    ) -> Option<(Option<crate::ast::FileId>, (usize, usize), u64, Prebuilt)> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (hash, entry) = Self::build_prebuilt(snapshot, id, key, src);
            (id, key, hash, entry)
        }))
        .ok()
    }

    /// How many entries one prebuild worker takes, or `None` for the serial path.
    ///
    /// The render path caps its workers and gates on total weight; the prebuild path
    /// used to spawn **one scoped thread per distinct source**, unbounded — a
    /// 1,000-file batch that then failed the render weight gate still paid 1,000
    /// spawn/join pairs and held 1,000 line tables at once.  Same policy as the
    /// render gate: gate on bytes, then chunk to the machine's parallelism.
    fn prebuild_chunk_len(len: usize, total_bytes: usize, workers: usize) -> Option<usize> {
        // A thread per file is worse than useless when each file is a few hundred
        // bytes: ~50 µs of spawn buys a table built in ~1 µs.
        if len < 2 || total_bytes < PREBUILD_MIN_TOTAL_BYTES {
            return None;
        }
        // One worker means the parallel arm would spawn a single scoped thread (~50 µs) to do what
        // the serial arm already does identically — the render path gates on `workers > 1` and this
        // one did not.  Symmetry is the fix.
        if workers < 2 {
            return None;
        }
        let workers = workers.min(len);
        Some(len.div_ceil(workers))
    }

    fn prebuild_entries(&self, filtered: &[&Diagnostic<'_>], weights: &[usize]) -> Vec<Prebuilt> {
        // A serial LSP batch usually covers one or two sources; a linear inline table avoids the
        // `FxHashMap` heap allocation and hashing for that dominant shape, spilling to the map
        // once a batch has more than `INLINE_SOURCES` distinct sources.  One `record` operation
        // answers "first sight with spans?", replacing the old map+flag lookup pair.
        const INLINE_SOURCES: usize = 4;
        enum SourceWeights {
            Inline(SmallVec<[((usize, usize), (usize, bool)); INLINE_SOURCES]>),
            Mapped(rustc_hash::FxHashMap<(usize, usize), (usize, bool)>),
        }
        impl SourceWeights {
            fn new() -> Self {
                Self::Inline(SmallVec::new())
            }

            /// Add `weight` for `key`; return `true` exactly on the first sighting that also has
            /// spans (the condition that creates a `pending` entry).
            #[inline]
            fn record(&mut self, key: (usize, usize), weight: usize, has_span: bool) -> bool {
                match self {
                    Self::Inline(entries) => {
                        if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| *k == key) {
                            slot.0 += weight;
                            if has_span && !slot.1 {
                                slot.1 = true;
                                return true;
                            }
                            return false;
                        }
                        if entries.len() < INLINE_SOURCES {
                            entries.push((key, (weight, has_span)));
                            return has_span;
                        }
                        let mut map: rustc_hash::FxHashMap<_, _> =
                            entries.iter().cloned().collect();
                        map.insert(key, (weight, has_span));
                        *self = Self::Mapped(map);
                        has_span
                    }
                    Self::Mapped(map) => {
                        let slot = map.entry(key).or_insert((0, false));
                        slot.0 += weight;
                        if has_span && !slot.1 {
                            slot.1 = true;
                            return true;
                        }
                        false
                    }
                }
            }

            #[inline]
            fn weight(&self, key: (usize, usize)) -> usize {
                match self {
                    Self::Inline(entries) => entries
                        .iter()
                        .find(|(k, _)| *k == key)
                        .map_or(0, |(_, (w, _))| *w),
                    Self::Mapped(map) => map.get(&key).map_or(0, |(w, _)| *w),
                }
            }
        }

        let mut source_weight = SourceWeights::new();
        // `(key, FileId, source)`, in first-appearance order — the order the cache merge
        // below must keep.
        let mut pending: SmallVec<
            [((usize, usize), Option<crate::ast::FileId>, &str); INLINE_SOURCES],
        > = SmallVec::new();
        for (i, diag) in filtered.iter().enumerate() {
            let Some(src) = diag.source() else {
                continue;
            };
            let key = (src.as_ptr() as usize, src.len());
            // A source with no span is never line-queried and could not enter the cache
            // (no `FileId`), so the fused build was pure O(source) waste.
            let has_span = diag.spans().first().is_some();
            if source_weight.record(key, weights[i], has_span) {
                pending.push((key, diag.spans.primary_ref().first().map(|s| s.file), src));
            }
        }
        if pending.is_empty() {
            return Vec::new();
        }

        let total_bytes: usize = pending.iter().map(|(_, _, src)| src.len()).sum();
        let built: Vec<(Option<crate::ast::FileId>, (usize, usize), u64, Prebuilt)> =
            match Self::prebuild_chunk_len(pending.len(), total_bytes, self.runtime.parallelism) {
                Some(chunk_len) => {
                    // Snapshot only on the fan-out path: `file_index_cache` is a `RefCell`, so the
                    // workers cannot consult it, and a mid-batch mutation would make the warm/cold
                    // decision depend on thread timing.  The serial arm borrows it directly, so
                    // the majority (sub-threshold) batches pay no clone at all.
                    let snapshot: Vec<(crate::ast::FileId, u64, usize, Prebuilt)> =
                        self.file_index_cache.borrow().iter().cloned().collect();
                    let chunk_count = pending.len().div_ceil(chunk_len);
                    let mut results: Vec<Option<Vec<_>>> =
                        (0..chunk_count).map(|_| None).collect();
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(chunk_count);
                        let mut spawn_failed = false;
                        for (idx, chunk) in pending.chunks(chunk_len).enumerate() {
                            let snapshot_slice = snapshot.as_slice();
                            let mut build_inline = || {
                                let mut part: Vec<_> = Vec::with_capacity(chunk.len());
                                for (key, id, src) in chunk {
                                    part.extend(Self::build_prebuilt_contained(
                                        snapshot_slice,
                                        *id,
                                        *key,
                                        src,
                                    ));
                                }
                                part
                            };
                            if !spawn_failed {
                                // `Builder::spawn_scoped`: OS spawn failure falls back to building
                                // this and remaining chunks inline instead of panicking the batch.
                                let spawned = {
                                    let chunk = chunk;
                                    let snapshot_slice = snapshot_slice;
                                    std::thread::Builder::new().spawn_scoped(scope, move || {
                                        let mut part: Vec<_> = Vec::with_capacity(chunk.len());
                                        for (key, id, src) in chunk {
                                            part.extend(Self::build_prebuilt_contained(
                                                snapshot_slice,
                                                *id,
                                                *key,
                                                src,
                                            ));
                                        }
                                        part
                                    })
                                };
                                match spawned {
                                    Ok(handle) => handles.push((idx, handle)),
                                    Err(_) => {
                                        spawn_failed = true;
                                        results[idx] = Some(build_inline());
                                    }
                                }
                            } else {
                                results[idx] = Some(build_inline());
                            }
                        }
                        for (idx, handle) in handles {
                            // A worker panic can only come from outside the contained job body,
                            // so treat it as "this chunk produced nothing" rather than aborting.
                            results[idx] = Some(handle.join().unwrap_or_default());
                        }
                    });
                    results.into_iter().flatten().flatten().collect()
                }
                None => {
                    let cache = self.file_index_cache.borrow();
                    pending
                        .iter()
                        .filter_map(|(key, id, src)| {
                            Self::build_prebuilt_contained(&cache[..], *id, *key, src)
                        })
                        .collect()
                }
            };

        let mut out: Vec<Prebuilt> = Vec::with_capacity(built.len());
        // One borrow for the whole merge: the per-entry `borrow_mut()`/drop pair was pure
        // `RefCell` traffic (the same "one borrow for the batch" precedent `render_sequential`
        // records), and nothing inside the loop touches the cache through another path.
        let mut cache = self.file_index_cache.borrow_mut();
        for (id, _key, hash, entry) in built {
            match id {
                // The cache takes ownership of one `Prebuilt`, so the worker list needs its own.
                Some(id) => {
                    out.push(entry.clone());
                    if cache.len() >= 8 {
                        cache.pop();
                    }
                    cache.insert(0, (id, hash, entry.tables.len(), entry));
                }
                // No `FileId` to key the cache on, so the entry moves straight into the worker
                // list: the clone here was four `Arc` bumps per entry for nobody.
                None => out.push(entry),
            }
        }
        drop(cache);
        // Only `[0, PRELOAD_SLOTS)` ever reaches the workers' preload (`prebuild_sources` takes
        // that prefix and then re-sorts the whole list by `(ptr, len)` for the tier-0 search), so
        // a full weight sort computed an O(n log n) arrangement for an O(1)-sized answer.
        // `select_nth_unstable_by_key` partitions the k heaviest into the prefix in O(n); only
        // that prefix needs the weight order.
        let weight_key = |entry: &Prebuilt| {
            std::cmp::Reverse(source_weight.weight((entry.ptr, entry.tables.len())))
        };
        if out.len() > PRELOAD_SLOTS {
            out.select_nth_unstable_by_key(PRELOAD_SLOTS, weight_key);
            out[..PRELOAD_SLOTS].sort_by_key(weight_key);
        } else {
            out.sort_by_key(weight_key);
        }
        out
    }

    /// [`Self::prebuild_entries`] plus the `Arc<SharedSources>` the parallel path
    /// shares across workers.
    ///
    /// **Two consumers, two orders, and they are different.**  `RenderCtx::line_index`'s
    /// tier-0 lookup is a `binary_search_by_key((ptr, len))`, so the list it searches
    /// must be sorted by that key; the worker LRU preload wants the batch's *heaviest*
    /// sources first.  `prebuild_entries` produces the weight order, so this captures
    /// its prefix for the preload and then sorts the list for the search.
    ///
    /// Before this split the weight order went straight to the workers, whose binary
    /// search then missed every entry it did not happen to find by luck.  That was
    /// *correct* — `binary_search` returning `Err` just rebuilds the table, and the
    /// fingerprint check covers a false `Ok` — but it silently turned the prebuild into
    /// dead weight, i.e. exactly the "silent, not loud" failure this cache stack exists
    /// to exclude.
    fn prebuild_sources(
        &self,
        filtered: &[&Diagnostic<'_>],
        weights: &[usize],
    ) -> (
        Vec<Prebuilt>,
        smallvec::SmallVec<[Prebuilt; PRELOAD_SLOTS]>,
        std::sync::Arc<SharedSources>,
    ) {
        let mut out = self.prebuild_entries(filtered, weights);
        let preload: smallvec::SmallVec<[Prebuilt; PRELOAD_SLOTS]> =
            out.iter().take(PRELOAD_SLOTS).cloned().collect();
        // Same key the tier-0 `binary_search` below uses; `sort_unstable` because
        // duplicate keys (one pointer, one length) are indistinguishable to it.
        out.sort_unstable_by_key(|e| (e.ptr, e.tables.len()));
        let shared = SharedSources::from_entries(&out);
        (out, preload, shared)
    }

    /// The per-batch shared state both parallel renderers hand to their workers.
    ///
    /// The two renderers' prologues were verbatim copies differing only in the
    /// `streaming` flag — precisely the hand-copied shape `return_buffer_to_pool` was
    /// created to remove, and the dynamic path's unused `Condvar` was residue of it.
    /// This keeps the invariant-dense literal (`Padded` slots, the pool borrow, the
    /// claim-order slice) in one place.
    fn make_batch_shared<'a, 'src>(
        &'a self,
        cells: &'a [&'a Diagnostic<'src>],
        prebuilt: &'a [Prebuilt],
        preload: &'a [Prebuilt],
        slots: &'a [Padded<std::sync::Mutex<Option<(String, usize)>>>],
        streaming: bool,
    ) -> BatchShared<'a, 'src, R> {
        BatchShared {
            next: std::sync::atomic::AtomicUsize::new(0),
            next_needed: std::sync::atomic::AtomicUsize::new(0),
            cancelled: std::sync::atomic::AtomicBool::new(false),
            cells,
            slots,
            slot_cv: std::sync::Condvar::new(),
            renderer: &self.renderer,
            opts: &self.opts,
            prebuilt,
            preload,
            string_pools: self.string_pools(),
            streaming,
        }
    }

    /// The worker jobs for one batch: one per worker, each with its own source/URL
    /// handles and its pool slot.
    ///
    /// Also deduplicated: both renderers built this vector line for line, and a drift
    /// here (a wrong `% pool_count`, a missed `Arc::clone`) is a data race, not a
    /// cosmetic bug.
    fn worker_jobs<'a, 'src>(
        shared: &'a BatchShared<'a, 'src, R>,
        shared_sources: &std::sync::Arc<SharedSources>,
        shared_urls: &crate::diagnostics::render::FileUrlMap,
        num_workers: usize,
        pool_count: usize,
    ) -> Vec<crate::pool::SendJob<'a>> {
        let mut jobs = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let sources = std::sync::Arc::clone(shared_sources);
            let urls = std::sync::Arc::clone(shared_urls);
            // The dispatcher reduces the index modulo the pool count and
            // `string_pools.len()` is that count, so the worker's pool slot is in
            // range by construction.
            // `worker_idx < num_workers <= pool_count` (the dispatcher takes
            // `min(parallelism, ..)` and `string_pools.len() == parallelism`), so the
            // `%` that used to sit here was a division per diagnostic that could only
            // return its own input.  Keep the bound as a debug assertion instead.
            debug_assert!(worker_idx < pool_count, "worker slot out of range");
            let worker_slot = worker_idx;
            jobs.push(crate::pool::SendJob::new(move || {
                worker_render_dynamic(shared, sources, urls, worker_slot)
            }));
        }
        jobs
    }

    /// Resident-pool dynamic-claim renderer.  Replaces the LPT bin split:
    /// claims are atomic, so a wrong weight model only changes claim order,
    /// never load balance.  Slots are indexed by original position and
    /// stitched in order, preserving byte-identical output.
    fn render_dynamic<S: DiagnosticSink>(
        &self,
        filtered: &[&Diagnostic<'_>],
        scratch: &mut BatchScratch,
        sink: &mut S,
        num_workers: usize,
    ) -> io::Result<()> {
        #[cfg(test)]
        PARALLEL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let separator = self.renderer.render_separator();
        let (prebuilt, preload, shared_sources) = self.prebuild_sources(filtered, &scratch.weights);
        let shared_urls = std::sync::Arc::clone(&self.shared.file_urls);
        let n = filtered.len();
        // No claim-order vector and no claim-order sort.  Claims are atomic
        // (`next.fetch_add`), so which worker renders which diagnostic is invisible: the stitch is by
        // slot index, which is why `render_streaming` has always used identity order.  The weight
        // *sum* still gates the parallel path (`emit_batch_iter`); the O(n log n) reordering that used
        // to fill this scratch vector was vestigial work — it did not even improve locality, since the
        // slice was read once per claim from cold memory.  The field is gone now, not just unused.
        // Borrow the slots in place: `mem::take` + re-assign was pure complexity, and
        // `render_streaming` already proves the in-place form works.  `prepare_slots` owns the
        // resize + the survived-a-claim tripwire, so this site cannot drift from it.
        scratch.prepare_slots(n);
        let slots = &mut scratch.slots;
        let pool = self.runtime.pool.get_or_init(|| {
            let (pool, token) = crate::pool::WorkerPool::new(self.runtime.parallelism);
            *self.runtime.pool_token.lock().unwrap_or_else(|e| e.into_inner()) = Some(token);
            pool
        });
        let mut permit = BatchPermit::take(&self.runtime.pool_token, &self.runtime.pool_retired);
        let token = permit
            .token
            .take()
            // Reentrancy policy: this `expect` is the loud half of it.  A panic hook that emitted
            // through *this* emitter while a parallel batch is in flight would find the token gone
            // and panic inside the hook.  The `render_buf` path defends the same shape with
            // `try_borrow_mut`; the batch path deliberately stays loud, because a nested batch would
            // also corrupt the claim counters and the slot stitch — silently rendering a partial
            // batch is worse than aborting.
            .expect("batch token is absent only while a batch is in flight (no reentrant emit)");
        // Scoped so the shared borrow of `slots` ends before the stitch, which reads
        // them through `&mut` (`get_mut`, no per-slot lock).  That is what makes reusing
        // the scratch's slot vector a win instead of trading one allocation for `n`
        // mutex round-trips.
        let _shared_wrap = crate::diagnostics::wrap::enter_shared_wrap();
        // One `OnceLock` load for the whole batch: the pools cannot change mid-batch (the builder
        // forms take `&mut`), and the stitch below used to re-resolve per recycled slot.
        let pools = self.string_pools();
        let pool_count = pools.len();
        {
            let shared = self.make_batch_shared(filtered, &prebuilt, &preload, &slots[..n], false);
            let jobs = Self::worker_jobs(
                &shared,
                &shared_sources,
                &shared_urls,
                num_workers,
                pool_count,
            );
            let finished = pool.submit(token, jobs).wait();
            permit.token = Some(finished);
        }
        // Stitch.  A sink error must not cost the batch its buffers: the previous `?` in this
        // loop returned before `scratch.slots = slots`, so the slot vector (up to n × 64 B,
        // per the pool measurement) was dropped *and* every already-filled slot's buffer went
        // to the allocator instead of its owner pool, forcing the next batch to re-allocate —
        // the exact disconnect `render_streaming`'s post-error drain already fixes on the
        // streaming path.  Now the first error is recorded, every slot is still recycled, and
        // the error is reported once the pool and the scratch are intact.
        let stitch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut first = true;
            let mut write_err: Option<io::Error> = None;
            for slot in &mut slots[..n] {
                let (mut buf, owner) = slot
                    .0
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("every claimed render slot must be filled before stitch");
                // Return the buffer even when the render was empty: dropping it here
                // evicted half the pool on an every-other-empty workload, forcing a
                // fresh allocation on the next pop — the churn the pool exists to
                // remove.  A cleared buffer is worth exactly as much as before.
                // After the first sink failure the remaining writes are doomed (a dead pipe / full
                // disk), so skip the attempt entirely — the buffer is still recycled below, which is
                // the part that must happen for every slot.
                if !buf.is_empty() && write_err.is_none() {
                    // Separator + body in **one** boundary crossing (same bytes; the per-`write_str`
                    // framing is not a contract).  Kept byte-identical to `render_sequential`'s
                    // stitcher, which the tests pin across both paths.
                    let written = if first {
                        first = false;
                        sink.write_str(&buf)
                    } else if separator.is_empty() {
                        sink.write_str(&buf)
                    } else {
                        sink.write_parts(&[separator, buf.as_str()])
                    };
                    if let Err(e) = written {
                        write_err = Some(e);
                    }
                }
                // Keep one oversize buffer per pool (bounded by
                // `POOL_OVERSIZE_CAP`): a single huge diagnostic used to evict its
                // size class from the pool permanently, so every later batch
                // re-allocated.
                pools[owner].recycle(std::mem::take(&mut buf));
            }
            // The slot vector lives in the scratch itself now (borrowed in place), so there is
            // nothing to hand back — and nothing an early `?` can drop.  See the note above.
            write_err
        }));
        let write_err = match stitch {
            Ok(err) => err,
            Err(payload) => {
                // Workers are joined, so `get_mut` is sound; every slot the loop had not reached
                // still holds a rendered buffer.  Recycling it before resuming keeps the next
                // batch's survived-slot tripwire from misattributing the residue — the same
                // drain-then-resume ordering `render_streaming` already uses.
                for slot in &mut slots[..n] {
                    if let Some((buf, owner)) =
                        slot.0.get_mut().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        pools[owner].recycle(buf);
                    }
                }
                std::panic::resume_unwind(payload)
            }
        };
        if let Some(e) = write_err {
            return Err(e);
        }
        Ok(())
    }

    /// Streaming renderer: workers claim in index order, the main thread
    /// consumes slots in index order and writes each completed diagnostic
    /// immediately.  The ordinary non-streaming path remains the default.
    fn render_streaming<S: DiagnosticSink>(
        &self,
        filtered: &[&Diagnostic<'_>],
        scratch: &mut BatchScratch,
        sink: &mut S,
        num_workers: usize,
    ) -> io::Result<()> {
        #[cfg(test)]
        PARALLEL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let separator = self.renderer.render_separator();
        let (prebuilt, preload, shared_sources) = self.prebuild_sources(filtered, &scratch.weights);
        let shared_urls = std::sync::Arc::clone(&self.shared.file_urls);
        let n = filtered.len();
        scratch.prepare_slots(n);
        let shared =
            self.make_batch_shared(filtered, &prebuilt, &preload, &scratch.slots[..n], true);
        let pool = self.runtime.pool.get_or_init(|| {
            let (pool, token) = crate::pool::WorkerPool::new(self.runtime.parallelism);
            *self.runtime.pool_token.lock().unwrap_or_else(|e| e.into_inner()) = Some(token);
            pool
        });
        let mut permit = BatchPermit::take(&self.runtime.pool_token, &self.runtime.pool_retired);
        let token = permit
            .token
            .take()
            // Reentrancy policy: this `expect` is the loud half of it.  A panic hook that emitted
            // through *this* emitter while a parallel batch is in flight would find the token gone
            // and panic inside the hook.  The `render_buf` path defends the same shape with
            // `try_borrow_mut`; the batch path deliberately stays loud, because a nested batch would
            // also corrupt the claim counters and the slot stitch — silently rendering a partial
            // batch is worse than aborting.
            .expect("batch token is absent only while a batch is in flight (no reentrant emit)");
        let _shared_wrap = crate::diagnostics::wrap::enter_shared_wrap();
        let pool_count = self.string_pools().len();
        let jobs = Self::worker_jobs(
            &shared,
            &shared_sources,
            &shared_urls,
            num_workers,
            pool_count,
        );
        let wait = pool.submit(token, jobs);
        // In-flight buffer guard.  The explicit `recycle` calls used to cover the success and
        // sink-error exits; a third-party `DiagnosticSink` may legally panic (the blanket
        // `impl<W: Write>` admits any `Write`), and that unwind dropped the taken buffer with the
        // frame — the one pooled buffer the post-loop cleanup cannot reach (it was already taken out
        // of its slot), discarded exactly when a re-publish wants it back.  Owning it in the guard
        // makes the recycle structural on every exit, unwinding included, so the two hand-written
        // `recycle` calls disappear with it.
        struct InFlight<'a> {
            pool: &'a crate::diagnostics::sink::BufferPool,
            buf: Option<String>,
        }
        impl InFlight<'_> {
            fn as_str(&self) -> &str {
                self.buf.as_deref().unwrap_or_default()
            }
        }
        impl Drop for InFlight<'_> {
            fn drop(&mut self) {
                if let Some(buf) = self.buf.take() {
                    self.pool.recycle(buf);
                }
            }
        }
        // The consumption loop runs **between** `submit` and `wait`, and it contains a panic point
        // (the `slot filled` expect).  The pool's teardown protocol is sound only if this frame
        // reaches `wait.wait()`: `BatchWait`'s drop alone does not join the workers, and the jobs
        // they keep popping borrow *this* frame.  Unwinding out of the loop would therefore run
        // erased `'static` jobs against freed stack memory — the exact published-UB class
        // `BatchToken` exists to remove, guarded until now only by a Drop impl in another file.
        // `catch_unwind` + an unconditional `wait` makes the invariant structural; the happy path
        // pays nothing (no panic ⇒ no unwinding).
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> io::Result<()> {
                let mut result: io::Result<()> = Ok(());
                let mut first = true;
                for cursor in 0..n {
                    let (mut buf, owner) = {
                        let mut slot = shared.slots[cursor]
                            .0
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        // Published *under the slot mutex, before the wait*: that ordering is what
                        // lets a worker that filled this slot see the matching value after its own
                        // acquire and wake us (see `next_needed`).  Skip the store when the slot is
                        // already filled — a fast consumer drains slots faster than workers fill
                        // them, and a filled slot has no waiter to publish to.
                        if slot.is_none() {
                            shared
                                .next_needed
                                .store(cursor, std::sync::atomic::Ordering::Relaxed);
                            while slot.is_none() {
                                slot = shared.slot_cv.wait(slot).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                        slot.take().expect("slot filled")
                    };
                    // Owned by the guard from here on: every exit below — the empty fast path, the
                    // sink-error `break`, and a panic inside a third-party sink — recycles through
                    // `Drop`, so the in-flight buffer can no longer be handed to the allocator at
                    // the one moment a re-publish wants it back.
                    let buf = InFlight {
                        pool: &shared.string_pools[owner],
                        buf: Some(buf),
                    };
                    // Same as the batch stitch: a fast consumer drains slots faster than
                    // workers fill them, so most buffers arriving here are empty — losing
                    // them to the allocator defeats the pool.
                    if buf.as_str().is_empty() {
                        continue;
                    }
                    // Separator + body in **one** crossing, like the two stitchers.  `?` here
                    // would skip the `wait.wait()` after the loop, so the batch token never
                    // returned, `BatchPermit::drop` saw `None` and **retired the pool for the
                    // emitter's lifetime** — one mid-publish disconnect silently degraded every
                    // later batch to serial — while the workers kept claiming and rendering into
                    // slots this thread would never read.  Hence the explicit error path.
                    let written = if first {
                        first = false;
                        sink.write_str(buf.as_str())
                    } else if separator.is_empty() {
                        sink.write_str(buf.as_str())
                    } else {
                        sink.write_parts(&[separator, buf.as_str()])
                    };
                    if let Err(err) = written {
                        // Tell the workers to stop: without this they keep claiming and
                        // rendering every remaining diagnostic into slots this thread will
                        // never read (an LSP sink whose client disconnected mid-publish is
                        // the real shape of that).
                        shared
                            .cancelled
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                        result = Err(err);
                        break;
                    }
                }
                result
            }));

        // Unconditional: this is the join that makes the borrow erasure sound, and it must happen
        // on every path including a panic between `submit` and here.
        let token = wait.wait();
        permit.token = Some(token);
        // A panic in the consumer is folded into the error path so the slot cleanup below still
        // runs (the workers are joined now, so filling a slot underneath us is impossible), and the
        // original payload is then resumed — containment must not swallow the diagnosis.
        let (result, panicked) = match outcome {
            Ok(result) => (result, None),
            Err(payload) => (Err(io::Error::other("render panicked")), Some(payload)),
        };
        // After a sink error the remaining slots still hold rendered buffers — including
        // the ones workers filled while the consumer was unwinding out of the loop
        // (`cancelled` is checked before a *claim*, not during a render).  They used to
        // drop with `shared`, handing the pool's warm buffers to the allocator at the
        // one moment a re-publish (an LSP client that reconnects) wants them back.
        //
        // Only after `wait.wait()`: the workers are joined, so nothing can fill a slot
        // underneath us.  Guarded on `result.is_err()` because the success path leaves
        // every slot empty and this loop is `n` uncontended lock/unlock pairs.
        if result.is_err() {
            for slot in shared.slots {
                let Some((buf, owner)) = slot.0.lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                shared.string_pools[owner].recycle(buf);
            }
        }
        // Resume **after** the drain, never before: the payload carries the diagnosis this
        // containment exists to preserve, and the drain must still run so the pool keeps its warm
        // buffers.  Bound-but-unread here would swallow an emitter protocol bug (the `slot filled`
        // expect) into a message-less `io::Error` — the "silent, not loud" failure class this
        // module hunts.  State is consistent when this unwinds: `permit.token` is restored and the
        // slots are empty.
        if let Some(payload) = panicked {
            std::panic::resume_unwind(payload);
        }
        result
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::ast::{FileId, Span};
    use crate::diagnostics::JsonRenderer;
    use crate::diagnostics::sink::{StringSink, string};

    /// The parallel prebuild feeds two consumers with **different** orders: the tier-0
    /// `binary_search_by_key((ptr, len))` in `RenderCtx::line_index`, and the worker LRU
    /// seed (heaviest source first).  The weight order used to go to both, so the binary
    /// search missed every entry it did not find by luck — correct (a miss just rebuilds)
    /// but silently pointless, which is the failure mode this cache stack exists to
    /// exclude.
    #[test]
    fn parallel_prebuild_sorts_for_the_search_and_keeps_weight_for_the_preload() {
        let id = FileId::DUMMY;
        let light = "a\nb\nc";
        let heavy = "a\nb\nc\nd\ne\nf\ng";
        let mut emitter = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let diags = vec![
            warn_diag()
                .with_span(Span::new(id, 1, 2))
                .with_source(light),
            warn_diag()
                .with_span(Span::new(id, 1, 2))
                .with_source(heavy),
        ];
        let refs: Vec<&Diagnostic<'_>> = diags.iter().collect();

        // Weight the second diagnostic so weight order and pointer order cannot
        // coincide by accident (whichever way the allocator ordered the two strings).
        let (prebuilt, preload, _shared) = emitter.prebuild_sources(&refs, &[1, 9]);

        let keys: Vec<(usize, usize)> = prebuilt.iter().map(|e| (e.ptr, e.tables.len())).collect();
        assert!(
            keys.windows(2).all(|w| w[0] <= w[1]),
            "the tier-0 binary search needs (ptr, len) order, got {keys:?}"
        );
        assert_eq!(preload.len(), 2, "every buildable source fits the seed");
        assert_eq!(
            preload[0].tables.len(),
            heavy.len(),
            "the preload prefix is chosen by weight, not by pointer order"
        );
    }

    fn warn_diag() -> Diagnostic<'static> {
        Diagnostic::warning("boom")
            .with_span(Span::new(FileId::DUMMY, 0, 1))
            .with_source("x")
    }

    /// The render-boundary repair: a kind-built diagnostic that reached the
    /// renderer un-humanized is humanized in a copy, so its labels survive.
    ///
    /// Without the repair the diagnostic rendered with its message (the
    /// `display_message` fallback) and **no** annotations — the silent data
    /// loss this path exists to prevent.
    ///
    /// The check is at the repair's own boundary, not at `emit_all`: the debug
    /// tripwire in `emit_batch_iter_inner` fires on the *caller's* mistake
    /// before the repair runs, so a debug-build end-to-end test would panic on
    /// the tripwire instead of exercising the repair.
    #[test]
    fn unrendered_kind_built_diagnostics_are_humanized_before_rendering() {
        use crate::diagnostics::kind::DiagnosticKind;
        let kind = DiagnosticKind::NameNotFound {
            name: "missing".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec::SmallVec::new(),
        };
        // The reference: what the diagnostic looks like when the caller did
        // its job (humanize first).
        let mut expected = Diagnostic::error_kind(kind.clone());
        expected.humanize();
        assert!(
            !expected.labels().is_empty(),
            "the kind must derive at least one label, or the test proves nothing"
        );

        // The actual: the same diagnostic, never humanized.
        let actual = Diagnostic::error_kind(kind);
        let filtered: Vec<&Diagnostic<'_>> = vec![&actual];

        let owned = humanize_unrendered(&filtered);
        assert_eq!(
            owned.len(),
            1,
            "the un-humanized diagnostic must get exactly one humanized copy"
        );
        assert!(
            !owned[0].labels().is_empty(),
            "the copy must carry the derived labels the original lost"
        );

        // And the repaired copy renders byte-identically to the humanized one.
        let selected = select_render_refs(&filtered, &owned);
        assert_eq!(selected.len(), 1);
        let opts = DiagOpts::default();
        let cx = crate::diagnostics::render::RenderCtx::new(&opts, None);
        let actual_out = JsonRenderer::new(false).render(selected[0], &cx);
        let expected_out = JsonRenderer::new(false).render(&expected, &cx);
        assert_eq!(
            actual_out, expected_out,
            "an un-humanized kind-built diagnostic must render exactly like a humanized one"
        );
        assert!(
            actual_out.contains("\"labels\""),
            "the rendered diagnostic must carry its labels: {actual_out}"
        );
    }

    /// The repair is **not** paid on the ordinary path: a correctly driven
    /// batch humanizes nothing extra and allocates no copies.
    #[test]
    fn the_repair_does_not_touch_humanized_diagnostics() {
        use crate::diagnostics::kind::DiagnosticKind;
        let mut diag = Diagnostic::error_kind(DiagnosticKind::NameNotFound {
            name: "missing".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec::SmallVec::new(),
        });
        diag.humanize();
        let filtered: Vec<&Diagnostic<'_>> = vec![&diag];
        assert!(
            humanize_unrendered(&filtered).is_empty(),
            "an already-humanized diagnostic must not be cloned"
        );
    }

    /// The verdict-free entry point must be byte-identical to the prefiltered one on a batch an
    /// empty filter keeps entirely: the collector now routes every unfiltered emit through it.
    #[test]
    fn unfiltered_emit_matches_prefiltered_bytes() {
        assert!(
            crate::diagnostics::DiagFilter::from_opts(&DiagOpts::default()).is_empty(),
            "the default options must produce the empty filter this path exists for"
        );
        let mut prefiltered_diags = [warn_diag(), warn_diag()];
        let mut prefiltered = StringSink::new();
        Emitter::new(
            JsonRenderer::new(false),
            || StringSink::new(),
            DiagOpts::default(),
        )
        .emit_all_to(&mut prefiltered_diags, &mut prefiltered)
        .unwrap();
        // `emit_all_to` humanized the batch; the verdict-free path takes pre-humanized input.
        let mut unfiltered = StringSink::new();
        Emitter::new(
            JsonRenderer::new(false),
            || StringSink::new(),
            DiagOpts::default(),
        )
        .emit_all_unfiltered_to(&prefiltered_diags, &mut unfiltered)
        .unwrap();
        assert_eq!(prefiltered.into_string(), unfiltered.into_string());
    }

    /// `scoped_parallelism`'s guard must expose the emitter (`Deref`/`DerefMut`), or no `emit*`
    /// call can type-check inside the scope (`E0499`: the guard's exclusive borrow stays live) and
    /// the documented "pins `workers` for the guard's lifetime" API is unusable.  Emit **inside**
    /// the scope through the guard and pin the restored state after drop.
    #[test]
    fn scoped_parallelism_guard_emits_inside_the_scope() {
        let mut diags = [warn_diag(), warn_diag()];
        let mut emitter = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let before = emitter.runtime.parallelism;
        let mut out = StringSink::new();
        {
            let mut guard = emitter.scoped_parallelism(2);
            assert_eq!(guard.runtime.parallelism, 2, "the guard pins the worker count");
            // Through `DerefMut`: this call is the whole point of the fix.
            guard.emit_all_to(&mut diags, &mut out).unwrap();
        }
        assert_eq!(
            emitter.runtime.parallelism, before,
            "dropping the guard must restore the emitter's own worker count"
        );
        assert!(
            !out.into_string().is_empty(),
            "the in-scope emit must render"
        );
    }

    /// Baseline for the batch constants (`PARALLEL_THRESHOLD`, `WEIGHT_THRESHOLD`, `MIN_CHUNK`,
    /// `PARALLEL_PHASE1_MIN`).  Single-sample smoke baseline: prints end-to-end batch wall-clock
    /// across (distinct sources) × (diagnostics), so a later run can diff and justify a constant
    /// change.  The `items` sweep includes 8192 so `PARALLEL_PHASE1_MIN` (phase 1 goes parallel only
    /// when `items.div_ceil(MIN) > 1`, i.e. `items > 4096`) is actually exercised — at 4096 it still
    /// yields one worker.  CI's `benchmark` job runs every `diagnostics::`-scoped ignored probe.
    #[test]
    #[ignore = "measurement only"]
    fn perf_emit_batch_shapes() {
        for &files in &[1usize, 2, 4, 8, 16] {
            // Sources are built per shape and borrowed by the diagnostics for this iteration, so
            // the probe needs no `Box::leak` (which this repository forbids as a design shortcut).
            let sources: Vec<String> = (0..files)
                .map(|f| format!("let a{f} = 1;\nlet b{f} = a{f} + 1;\nlet c{f} = b{f} * 2;\n"))
                .collect();
            for &items in &[64usize, 512, 4096, 8192] {
                let mut diags: Vec<Diagnostic<'_>> = (0..items)
                    .map(|i| {
                        let f = i % files;
                        Diagnostic::error("boom")
                            // 1-based: `FileId::from_raw(0)` is reserved for `Option<FileId>`.
                            .with_span(Span::new(FileId::from_raw(f as u32 + 1), 2, 3))
                            .with_source(sources[f].as_str())
                    })
                    .collect();
                let mut emitter =
                    Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
                let start = std::time::Instant::now();
                // `emit_all_mut_humanized` humanizes the batch itself; the `&[Diagnostic]` entries
                // require pre-humanized input and would trip the debug humanization assert here.
                emitter.emit_all_mut_humanized(&mut diags).unwrap();
                eprintln!(
                    "perf_emit_batch_shapes files={files} items={items}: {:?}/batch",
                    start.elapsed()
                );
            }
        }
    }

    fn emit(opts: DiagOpts) -> String {
        let mut diags = [warn_diag(), warn_diag()];
        let mut sink = StringSink::new();
        Emitter::new(JsonRenderer::new(false), string(), opts)
            .emit_all_to(&mut diags, &mut sink)
            .unwrap();
        sink.into_string()
    }

    /// Alternating file names must not allocate per diagnostic.
    ///
    /// `add_id_name` used to end with `last_pair = Some((id, CompactString::from(name)))`,
    /// so a batch alternating two files rebuilt and dropped a `CompactString` for *every*
    /// diagnostic — the exact pattern such a batch produces.  The memo now reuses its
    /// buffer (`clear` + `push_str`), which this counts.
    #[test]
    fn alternating_file_names_reuse_the_last_pair_buffer() {
        LAST_PAIR_ALLOCS.with(|c| c.set(0));
        let mut seen = FilesSeen::new();
        for i in 0..64 {
            seen.add_id_name(FileId::DUMMY, if i % 2 == 0 { "a.ps" } else { "b.ps" });
        }
        assert_eq!(
            LAST_PAIR_ALLOCS.with(std::cell::Cell::get),
            1,
            "the one-entry memo must reuse its buffer, not rebuild it per diagnostic"
        );
    }

    /// A single `emit` must reuse the line table a batch already built.
    ///
    /// The batch path fills `file_index_cache`; the single-diagnostic path (`emit`) used
    /// to pass no prebuilt table at all and rebuilt the whole line index per keystroke.
    /// `generation` is the `LineIndex` instance id, so equality proves the *same* table.
    #[test]
    fn a_single_emit_reuses_the_line_table_a_batch_cached() {
        let src = "a\nb\nc\nd\ne";
        let id = FileId::DUMMY;
        let mut emitter = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let mut diags = vec![
            warn_diag().with_span(Span::new(id, 2, 3)).with_source(src),
            warn_diag().with_span(Span::new(id, 4, 5)).with_source(src),
        ];
        let mut sink = StringSink::new();
        emitter.emit_all_to(&mut diags[..], &mut sink).unwrap();

        let batch = emitter.prebuild_entries(&[&diags[0]], &[1]);
        let single = emitter.prebuilt_for_single(src, Some(id));
        assert_eq!(batch.len(), 1);
        assert_eq!(single.len(), 1);
        assert_eq!(
            single[0].tables.generation(),
            batch[0].tables.generation(),
            "the single path must hit the batch's cached table instead of rebuilding it"
        );
    }

    /// A one-diagnostic emission is a **JSON array**, not a bare object.
    ///
    /// `JsonRenderer::render` lays a standalone object out at level 1 (no frame); `emit` streams
    /// `render_into` at `BATCH_LEVEL`, and the panic placeholder is rendered at `BATCH_LEVEL` too so
    /// it aligns with a neighbouring element.  Both layouts are coherent, and nothing pinned which
    /// one the transport uses — a future "emit should produce a bare object" edit would silently
    /// desynchronize the placeholder's indentation.
    #[test]
    fn a_single_diagnostic_is_streamed_inside_an_array_frame() {
        let src = "fn main() {}\n";
        for pretty in [false, true] {
            let mut diags = vec![
                warn_diag()
                    .with_span(Span::new(FileId::DUMMY, 1, 2))
                    .with_source(src),
            ];
            let mut sink = StringSink::new();
            Emitter::new(JsonRenderer::new(pretty), string(), DiagOpts::default())
                .emit_all_to(&mut diags, &mut sink)
                .unwrap();
            let out = sink.into_string();
            let trimmed = out.trim();
            assert!(
                trimmed.starts_with('[') && trimmed.ends_with(']'),
                "a single diagnostic must ride the batch array frame (pretty={pretty}): {out:?}"
            );
            assert!(
                trimmed.contains('{') && trimmed.contains('}'),
                "the object must be inside the frame: {out:?}"
            );
        }
    }

    /// The `anonymous → Id(A) → Id(A)` memo hit must still claim the anonymous spelling.
    ///
    /// The module documents this exact sequence as the bug the `anonymous_name_seen` probe fixes
    /// (one physical file counted as two in the summary), but only the non-memo paths were tested:
    /// deleting the probe would have passed the whole suite.  `insert` with the same id twice takes
    /// the `last_id() == Some(id)` branch, which is the path that used to return early.
    #[test]
    fn memo_path_still_claims_an_earlier_anonymous_name() {
        let id = FileId::DUMMY;
        let mut seen = FilesSeen::new();
        seen.insert("a.rs", None);
        seen.insert("b.rs", Some(id));
        seen.insert("a.rs", Some(id));
        assert_eq!(
            seen.len(),
            1,
            "one file registered under two spellings must collapse to one id"
        );
    }

    /// The pair-memo short-circuit in `insert` (the `last_id` arm, before `anonymous_name_seen`)
    /// relies on `anon ∩ claimed = ∅`.  The invariant holds because `last_pair` is written only by
    /// `add_id_name`, which records the pair first; `claim_anonymous` may leave the memo stale, which
    /// is harmless (the stale pair already names a recorded file); and `insert`'s `name_seen` guard
    /// stops a recorded name from being re-added anonymously.
    ///
    /// The short-circuit branch itself is behaviourally indistinguishable from `add_id_name`'s own
    /// memo check, so these assertions pin the *invariant* (in both the `Small` linear-scan and the
    /// `Large` set representations), not the branch's execution.
    #[test]
    fn a_claimed_name_is_not_also_anonymous() {
        use crate::ast::FileId;
        let id = FileId::from_raw(1);
        let mut seen = FilesSeen::new();
        seen.insert("a.rs", None);
        assert!(
            seen.anonymous_name_seen("a.rs"),
            "anonymous entry registered"
        );
        seen.insert("a.rs", Some(id));
        assert!(
            !seen.anonymous_name_seen("a.rs"),
            "claiming must remove the anonymous spelling"
        );
        assert_eq!(seen.len(), 1, "one physical file");
        // Re-observing the same pair exercises the `last_id` + pair-memo path; the count must stay 1.
        seen.insert("a.rs", Some(id));
        seen.insert("a.rs", Some(id));
        assert!(!seen.anonymous_name_seen("a.rs"));
        assert_eq!(seen.len(), 1);
        // `b.rs` sets the memo; `a.rs` must miss it and still land without resurrecting the entry.
        seen.insert("b.rs", Some(id));
        assert_eq!(seen.len(), 1);
        seen.insert("a.rs", Some(id));
        assert!(!seen.anonymous_name_seen("a.rs"));
        assert_eq!(seen.len(), 1);

        // The same shape from an anonymous start: a `b.rs` memo must not stop `a.rs`'s claim.
        let mut claim_after_other = FilesSeen::new();
        claim_after_other.insert("a.rs", None);
        claim_after_other.insert("b.rs", Some(id));
        claim_after_other.insert("a.rs", Some(id));
        assert!(
            !claim_after_other.anonymous_name_seen("a.rs"),
            "a memo for `b.rs` must not leave `a.rs` anonymous"
        );
        assert_eq!(claim_after_other.len(), 1);

        // `Large` representation: spill past `INLINE_FILES`, then claim the earlier anonymous name
        // (the invariant is the same, but the probe is a hash set rather than a linear scan).
        let mut large = FilesSeen::new();
        large.insert("a.rs", None);
        for i in 1..=5u32 {
            large.insert(&format!("f{i}.rs"), Some(FileId::from_raw(i)));
        }
        large.insert("a.rs", Some(FileId::from_raw(9)));
        assert!(
            !large.anonymous_name_seen("a.rs"),
            "Large-mode claim must clear the anonymous entry"
        );
        assert_eq!(large.len(), 6, "five ids plus the claimed file");
    }

    /// `BatchPermit::drop` retired the pool for the emitter's lifetime — one
    /// disconnect-shaped sink error silently degraded every later batch to serial — and the
    /// workers kept rendering into slots nobody would read.
    #[test]
    fn separator_write_failure_cancels_workers_and_keeps_the_pool() {
        struct FailAfter {
            budget: usize,
            writes: usize,
            flushes: usize,
            out: String,
        }
        impl std::io::Write for FailAfter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.writes >= self.budget {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "test sink budget exhausted",
                    ));
                }
                self.writes += 1;
                if let Ok(text) = std::str::from_utf8(buf) {
                    self.out.push_str(text);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.flushes += 1;
                Ok(())
            }
        }

        let mut diags: Vec<Diagnostic<'_>> = (0..512).map(|_| warn_diag()).collect();
        // One successful write (the first buffer), then the separator write fails.
        let mut sink = FailAfter {
            budget: 1,
            writes: 0,
            flushes: 0,
            out: String::new(),
        };
        let mut emitter = Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            DiagOpts::default(),
        )
        .with_parallelism(4);
        let result = emitter.emit_all_streaming_to(&mut diags, &mut sink);
        assert!(result.is_err(), "the sink error must surface");
        assert!(
            PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "the streaming path must actually have run"
        );
        assert!(
            !emitter.runtime.pool_retired
                .load(std::sync::atomic::Ordering::Relaxed),
            "a sink failure must not retire the pool for the emitter's lifetime"
        );
        assert!(
            sink.flushes > 0,
            "the mid-batch error path must flush: a sink whose Drop does not flush (any \
             third-party io::Write) would otherwise lose the bytes already written"
        );
    }

    /// A panic from the consumer side (a third-party sink) must drain the workers and re-raise, not
    /// wedge the streaming path or swallow the payload.
    ///
    /// The *error* path is pinned by `separator_write_failure_cancels_workers_and_keeps_the_pool`; the
    /// panic path (`catch_unwind` → drain → `resume_unwind`) had no test at all, even though it is the
    /// one that decides whether late worker fills are recycled and whether the diagnosis survives.
    #[test]
    fn a_consumer_panic_drains_the_workers_and_keeps_the_pool() {
        struct PanicOnWrite;
        impl std::io::Write for PanicOnWrite {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                panic!("test sink panicked");
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut diags: Vec<Diagnostic<'_>> = (0..512).map(|_| warn_diag()).collect();
        let mut emitter = Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            DiagOpts::default(),
        )
        .with_parallelism(4);
        let before = PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            emitter.emit_all_streaming_to(&mut diags, &mut PanicOnWrite)
        }));
        assert!(
            panicked.is_err(),
            "the sink panic must be re-raised, not folded into an error"
        );
        assert!(
            PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed) > before,
            "the streaming path must actually have run"
        );
        assert!(
            !emitter.runtime.pool_retired
                .load(std::sync::atomic::Ordering::Relaxed),
            "a consumer panic must not retire the pool for the emitter's lifetime"
        );

        // A later batch still renders completely: the drained workers are reusable and no slot is
        // wedged (the observable consequence of the drain).
        let mut out = crate::diagnostics::sink::StringSink::new();
        emitter
            .emit_all_streaming_to(&mut diags, &mut out)
            .expect("the second batch must succeed");
        assert!(!out.as_str().is_empty(), "the second batch emitted nothing");
    }

    /// `reverse_errors` + `max_errors` must admit the *last* diagnostics
    /// in render order, and the slot stitch must not disturb that order.
    #[test]
    fn reverse_errors_max_errors_emit_last_in_original_order() {
        let mut diags: Vec<Diagnostic<'static>> = (0..96)
            .map(|i| {
                Diagnostic::error(format!(
                    "error number {i} with a deliberately long message to carry weight"
                ))
                .with_span(Span::new(FileId::DUMMY, 0, 1))
                .with_source("line one\nline two\nline three\n")
            })
            .collect();
        let opts = DiagOpts {
            reverse_errors: true,
            max_errors: Some(1),
            ..DiagOpts::default()
        };
        let mut sink = StringSink::new();
        Emitter::new(JsonRenderer::new(false), string(), opts)
            .emit_all_to(&mut diags, &mut sink)
            .unwrap();
        let out = sink.into_string();
        assert!(out.contains("error number 95"), "{out}");
        assert!(!out.contains("error number 0 "), "{out}");
    }

    #[test]
    fn cross_batch_cache_rebuilds_for_middle_line_shift() {
        // Same FileId, same length, same first/last 8 bytes, but line starts
        // differ: the old first/last-8 fingerprint reused a stale table.
        let src1 = "HEADER00\na\nb\nTAIL0000";
        let src2 = "HEADER00\nab\n\nTAIL0000";
        assert_eq!(src1.len(), src2.len());
        assert_eq!(
            source_content_hash(src1) == source_content_hash(src2),
            false
        );

        let mk = |src: &'static str| -> Vec<Diagnostic<'static>> {
            (0..64)
                .map(|i| {
                    Diagnostic::warning(format!("{i} {}", "x".repeat(64)))
                        .with_span(Span::new(FileId::DUMMY, 11, 12))
                        .with_source(src)
                        .with_file_name("f.ps")
                })
                .collect()
        };
        let opts = DiagOpts::default();
        let mut emitter = Emitter::new(JsonRenderer::new(false), string(), opts);
        emitter.runtime.parallelism = 4;

        let mut first = mk(src1);
        let mut sink1 = StringSink::new();
        emitter.emit_all_to(&mut first, &mut sink1).unwrap();
        let out1 = sink1.into_string();
        assert!(out1.contains("\"line\": 3"), "{out1}");

        let mut second = mk(src2);
        let mut sink2 = StringSink::new();
        emitter.emit_all_to(&mut second, &mut sink2).unwrap();
        let out2 = sink2.into_string();
        assert!(
            out2.contains("\"line\": 2"),
            "stale cross-batch line table survived a middle edit: {out2}"
        );
    }

    /// Renders the message for "real" diagnostics and *nothing* for messages
    /// named "empty" — the minimal reproduction of the byte-identical
    /// parallel/sequential contract, with a visible separator so a stray
    /// `<sep><sep>` cannot hide.
    struct EveryOtherEmpty;

    impl Renderer for EveryOtherEmpty {
        fn render_into(&self, diag: &Diagnostic<'_>, _cx: &RenderCtx<'_>, out: &mut String) {
            if diag.message() != "empty" {
                out.push_str(diag.message());
            }
        }
        fn render_separator(&self) -> &str {
            "|"
        }
        fn render_summary(&self, _errors: usize, _warnings: usize) -> String {
            String::new()
        }
    }

    fn alternating_diags(n: usize) -> Vec<Diagnostic<'static>> {
        (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    Diagnostic::warning("full")
                } else {
                    Diagnostic::warning("empty")
                }
            })
            .collect()
    }

    /// The parallel stitcher must be byte-identical to the serial renderer
    /// even when individual diagnostics render empty: an empty render
    /// contributes no separator, whether it sits inside a chunk or *starts*
    /// one right after a non-empty chunk (the double-separator case).  The batch
    /// is large enough that both the count (≥ 64) and total-weight (≥ 256)
    /// gates pass, and the test asserts that the parallel path was actually
    /// entered on multi-core hosts — the previous 128 one-line diagnostics
    /// stayed under the weight threshold and silently tested the serial path.
    /// The process-wide table cache is keyed by `(FileId, len, fingerprint)` and reuses the
    /// construction — the property that makes a dual-surface process (stderr + an LSP publish, or
    /// one emitter per format) pay one `LineIndex` build per file instead of one per surface.
    #[test]
    fn shared_index_cache_is_keyed_by_length_and_fingerprint() {
        let src = "fn a() {\n    b();\n}\n";
        let id = crate::ast::FileId::from_raw(9001);
        let idx = crate::diagnostics::LineIndex::new(src);
        let fingerprint = crate::diagnostics::render::source_fingerprint(src);
        let published = Prebuilt {
            ptr: src.as_ptr() as usize,
            tables: SharedSourceTables::of(&idx),
        };
        shared_insert(id, src.len(), fingerprint, 0xabc, &published);

        let (hash, reused) =
            shared_lookup(id, src.len(), fingerprint).expect("a published table is visible");
        assert_eq!(hash, 0xabc, "the content hash travels with the table");
        assert_eq!(
            reused.tables.generation(),
            published.tables.generation(),
            "the table is reused rather than rebuilt"
        );
        assert!(
            shared_lookup(id, src.len() + 1, fingerprint).is_none(),
            "length is part of the key"
        );
        assert!(
            shared_lookup(id, src.len(), Fingerprint::from_hash(fingerprint.get() ^ 1)).is_none(),
            "fingerprint is part of the key, so a same-length edit cannot alias"
        );
    }

    /// Serial and parallel classification must agree **exactly**.
    ///
    /// The split exists because the classification is pure per diagnostic while the merge is not
    /// (`max_errors` admission depends on every earlier admit, `FilesSeen` is order-sensitive), so the
    /// merge consumes nothing but these values.  A disagreement here would silently change which
    /// diagnostics are admitted, the `suppressed` tally and the summary's file count — none of which
    /// any rendering test can see.  `N` is chosen so both branches run: `parallelism = 1` takes the
    /// serial path, `N.div_ceil(4096) = 2` with `parallelism = 4` takes the chunked one.
    #[test]
    fn phase1_matches_between_serial_and_chunked() {
        use crate::ast::Span;
        let opts = DiagOpts::default();
        let filter = DiagFilter::from_opts(&opts);
        const N: usize = 8192;
        let file = crate::ast::FileId::from_raw(77);
        let diags: Vec<Diagnostic<'_>> = (0..N)
            .map(|i| {
                let diag = if i % 3 == 0 {
                    Diagnostic::warning(format!("warn {i}"))
                } else {
                    Diagnostic::error(format!("err {i}"))
                };
                if i % 5 == 0 {
                    diag.with_span(Span::new(file, i as u32, i as u32 + 1))
                } else {
                    diag
                }
            })
            .collect();
        // The batch contract: entry points require humanized diagnostics (a kind-less one latches
        // without deriving anything, but the latch still has to be set).
        let mut diags = diags;
        for diag in &mut diags {
            diag.humanize();
        }
        let items: Vec<(&Diagnostic<'_>, crate::diagnostics::FilterVerdict)> = diags
            .iter()
            .map(|diag| (diag, filter.verdict(diag)))
            .collect();

        // One chunk is the serial shape (`phase1` runs the very same code with a single chunk);
        // four chunks is the chunked one, above the `PARALLEL_PHASE1_MIN` gate at this `N`.
        let mut serial_weights = Vec::new();
        let serial = phase1(&items, true, true, None, Some(4), 1, &mut serial_weights);
        let mut chunked_weights = Vec::new();
        let chunked = phase1(&items, true, true, None, Some(4), 4, &mut chunked_weights);

        assert_eq!(
            chunked.errors, serial.errors,
            "the error total is a sum of chunks"
        );
        assert_eq!(chunked.warnings, serial.warnings);
        assert_eq!(chunked.suppressed, serial.suppressed);
        assert_eq!(
            chunked.emitted_errors, serial.emitted_errors,
            "the serial prefix sum must hand each chunk exactly the budget the serial loop gave it"
        );
        assert_eq!(chunked.emitted_errors, 4, "the gate really fired");
        assert_eq!(chunked.total_weight, serial.total_weight);
        assert_eq!(chunked_weights, serial_weights);
        assert_eq!(
            chunked.files.len(),
            serial.files.len(),
            "the merged file set must agree with the serial one"
        );
        assert_eq!(chunked.filtered.len(), serial.filtered.len());
        for (chunked_diag, serial_diag) in chunked.filtered.iter().zip(serial.filtered.iter()) {
            assert!(
                std::ptr::eq(*chunked_diag, *serial_diag),
                "admission order must be identical"
            );
        }
        assert_eq!(
            chunked.filtered.len(),
            4,
            "exactly the budget passed the gate"
        );
    }

    /// Cross-emitter evidence for the process-wide table cache: a second emitter on the same source
    /// and `FileId` **reuses** the first one's table instead of rebuilding it.
    ///
    /// `generation` is the `LineIndex` instance id, so it only stays equal when the table itself was
    /// reused — a rebuild stamps a fresh generation even for byte-identical content.
    #[test]
    fn a_second_emitter_reuses_the_first_ones_line_table() {
        let src = "fn a() {\n    b();\n}\n";
        let id = crate::ast::FileId::from_raw(9101);
        let first = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let first = first.prebuilt_for_single(src, Some(id));
        let second = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let second = second.prebuilt_for_single(src, Some(id));
        let first = first.first().expect("one prebuilt entry");
        let second = second.first().expect("one prebuilt entry");
        assert_eq!(
            first.tables.generation(),
            second.tables.generation(),
            "the second emitter rebuilt a table the first had already published"
        );
    }

    /// Merging an empty set is identity — and it returns **before** the representation promotion.
    ///
    /// The old comment claimed the merge in the single-chunk path was "a no-op".  It was not: it
    /// promoted the receiver to `Large` (an `IndexSet` plus three hash containers, cloning every
    /// name) and rebuilt the key set, on every sub-`PARALLEL_PHASE1_MIN` batch — the LSP re-publish
    /// shape.  This pins the early return by representation *and* by length, which is what the claim
    /// never had.
    #[test]
    fn merging_an_empty_file_set_is_identity() {
        let mut seen = FilesSeen::new();
        seen.insert("a.ps", Some(crate::ast::FileId::from_raw(31)));
        seen.insert("b.ps", Some(crate::ast::FileId::from_raw(32)));
        let before = seen.len();
        assert!(
            matches!(seen.seen, FilesSeenInner::Small { .. }),
            "the fixture must stay inline"
        );
        seen.merge(&FilesSeen::new());
        assert_eq!(seen.len(), before, "an empty merge changed the count");
        assert!(
            matches!(seen.seen, FilesSeenInner::Small { .. }),
            "an empty merge promoted the receiver to Large"
        );
        // The alias bookkeeping survived the skipped merge: re-seeing an aliased id adds nothing.
        seen.insert("a.ps", Some(crate::ast::FileId::from_raw(31)));
        assert_eq!(
            seen.len(),
            before,
            "the aliased id must not count as a second file"
        );
    }

    /// The process-wide shard flushes at `SHARED_INDEX_SHARD_MAX`, and the entry that triggered the
    /// flush is inserted **right after** the clear.
    ///
    /// The doc promises exactly that ("the file that triggered the flush is inserted right after"),
    /// and nothing pinned it: a reordering would make a burst of distinct files lose the table it had
    /// just published, silently, with the next batch rebuilding it.
    #[test]
    fn the_shared_shard_flushes_at_its_cap_and_keeps_the_triggering_entry() {
        let id = crate::ast::FileId::from_raw(9200);
        let emitter = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        let prebuilt = emitter
            .prebuilt_for_single("fn a() {}\n", Some(id))
            .into_iter()
            .next()
            .expect("one prebuilt entry");
        // A **private** map, not the process-wide shard: the flush clears a shard, so pinning it
        // against the real one evicted other tests' cached tables and broke them.
        let mut shard: rustc_hash::FxHashMap<SharedIndexKey, (u64, Prebuilt)> =
            rustc_hash::FxHashMap::default();
        let last = SHARED_INDEX_SHARD_MAX;
        for k in 0..=last {
            shard_publish(
                &mut shard,
                (id.as_u32(), k, Fingerprint::from_hash(k as u128 + 1)),
                k as u64,
                &prebuilt,
            );
        }
        assert!(
            shard.contains_key(&(id.as_u32(), last, Fingerprint::from_hash(last as u128 + 1))),
            "the entry that triggered the flush must be present afterwards"
        );
        assert_eq!(
            shard.len(),
            1,
            "the flush empties the shard, then the triggering entry is inserted alone"
        );
    }

    /// A second emitter over the same diagnostic does **not** re-humanize it: `emit` runs through the
    /// `humanized_lang` latch, so the per-surface cost the cached-view finding names is already zero.
    /// The message's data pointer is the proof — a re-derive replaces the `String`.
    #[test]
    fn a_second_emitter_does_not_rehumanize() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _lang = acquire_test_lang_lock();
        Lang::set(Lang::En);
        let mut diag =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::NoSuchField {
                field_name: "width".into(),
                type_name: "Rect".into(),
                span: crate::ast::Span::new(crate::ast::FileId::from_raw(3), 0, 3),
            });
        let mut first = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        first.emit(&mut diag).expect("first emit");
        let ptr = diag.message_unchecked().as_ptr();
        let mut second = Emitter::new(JsonRenderer::new(false), string(), DiagOpts::default());
        second.emit(&mut diag).expect("second emit");
        assert_eq!(
            diag.message_unchecked().as_ptr(),
            ptr,
            "the second emitter re-humanized the diagnostic"
        );
    }

    /// `emit_all_mut_humanized` (the body behind `emit_diagnostics`) must humanize: `emit_all` renders
    /// `&Diagnostic` and requires pre-humanized input, and a kind-built diagnostic has neither a
    /// message nor labels until then.  Without it, debug builds tripped Phase 1's
    /// `debug_assert!(is_humanized)` and release builds rendered the message fallback with **no**
    /// labels at all (`labels()` has no fallback).
    #[test]
    fn emit_all_mut_humanized_restores_labels_for_kind_built_diagnostics() {
        // The lock only serializes against tests that *switch* languages; this one must not switch —
        // `Lang::set` asserts that no emit is in flight, and a concurrent emitter test in another
        // thread makes that assertion fire.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let mut diags = vec![
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::NoSuchField {
                field_name: "width".into(),
                type_name: "Rect".into(),
                span: crate::ast::Span::new(crate::ast::FileId::from_raw(3), 0, 3),
            })
            .with_source("wid th"),
        ];
        assert!(
            !diags[0].is_humanized(),
            "the fixture must start un-humanized or the test proves nothing"
        );
        let mut emitter = Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            DiagOpts::default(),
        );
        emitter
            .emit_all_mut_humanized(&mut diags)
            .expect("emit to an in-memory sink");
        assert!(diags[0].is_humanized());
        assert!(
            !diags[0].labels().is_empty(),
            "humanizing must restore the labels the renderer draws underlines from"
        );
    }

    #[test]
    fn human_parallel_matches_serial() {
        // `Lang` is process-global and the i18n tests flip it; without this lock the two modules
        // race when they run in one process, which showed up as this test's serial and parallel
        // outputs diverging (a summary slug rendered in a different language mid-batch).
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        const N: usize = 192;
        let mk = || -> Vec<Diagnostic<'static>> {
            (0..N)
                .map(|i| {
                    Diagnostic::error(format!("error {i} {}", "x".repeat(96)))
                        .with_code_str("E030")
                        .with_span(Span::new(FileId::DUMMY, 0, 1))
                        .with_source("fn main() { let x = 1; }\n")
                })
                .collect()
        };
        let opts = DiagOpts {
            quiet: true,
            ..DiagOpts::default()
        };
        let mut emitter = Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            opts.clone(),
        );
        emitter.runtime.parallelism = 4;
        let before = PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed);

        let mut parallel_diags = mk();
        let mut parallel_sink = StringSink::new();
        emitter
            .emit_all_to(&mut parallel_diags, &mut parallel_sink)
            .unwrap();
        let parallel = parallel_sink.into_string();
        if emitter.runtime.parallelism > 1 {
            assert!(
                PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed) > before,
                "the assertion must exercise the parallel glyph path"
            );
        }

        let mut serial_diags = mk();
        let refs: Vec<&Diagnostic<'static>> = serial_diags.iter().collect();
        let mut serial_sink = StringSink::new();
        let cx = RenderCtx::new(&opts, None);
        emitter
            .render_sequential(&mut { refs }, &mut serial_sink, &cx)
            .unwrap();
        let serial = serial_sink.into_string();
        assert_eq!(
            parallel, serial,
            "parallel glyph output diverged from serial"
        );
    }

    #[test]
    fn parallel_matches_sequential_when_renders_are_empty() {
        const N: usize = 512;
        let opts = DiagOpts::default();
        let mut emitter = Emitter::new(EveryOtherEmpty, string(), opts.clone());
        let before = PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed);

        let mut parallel_diags = alternating_diags(N);
        let mut sink = StringSink::new();
        emitter.emit_all_to(&mut parallel_diags, &mut sink).unwrap();
        let parallel = sink.into_string();

        if emitter.runtime.parallelism > 1 {
            assert!(
                PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed) > before,
                "test must exercise the parallel path, not the serial fallback"
            );
        }

        let mut serial_diags = alternating_diags(N);
        let serial_refs: Vec<&Diagnostic<'static>> = serial_diags.iter().collect();
        let mut serial_sink = StringSink::new();
        let cx = RenderCtx::new(&opts, None);
        emitter
            .render_sequential(&mut { serial_refs }, &mut serial_sink, &cx)
            .unwrap();
        let serial = serial_sink.into_string();

        let expected = std::iter::repeat("full")
            .take(N / 2)
            .collect::<Vec<_>>()
            .join("|");
        assert_eq!(serial, expected, "serial path regressed:\n{serial}");
        assert_eq!(parallel, serial, "parallel output diverged from serial");
    }

    /// Renders every message as `ok`, panicking on `boom`; used to pin the
    /// per-diagnostic unwind boundary in the resident-pool path.
    struct PanicOnBoom;

    impl Renderer for PanicOnBoom {
        fn render_into(&self, diag: &Diagnostic<'_>, _cx: &RenderCtx<'_>, out: &mut String) {
            assert!(diag.message() != "boom", "intentional render panic");
            out.push_str("ok");
        }
        fn render_separator(&self) -> &str {
            "|"
        }
        fn render_summary(&self, _errors: usize, _warnings: usize) -> String {
            String::new()
        }
    }

    /// Counts sink crossings, so "the serial path writes the batch once" can never quietly become
    /// the story again: `render_sequential` crosses the sink **once per rendered diagnostic**, and
    /// delivery timing belongs to the sink (buffered factories hold bytes until the batch flush; an
    /// unbuffered or channel sink sees them immediately).  The streaming docs state exactly this.
    #[test]
    fn serial_path_writes_once_per_diagnostic_not_once_per_batch() {
        #[derive(Default)]
        struct CountingWriter {
            writes: usize,
            bytes: String,
        }
        impl std::io::Write for CountingWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.bytes
                    .push_str(std::str::from_utf8(buf).expect("diagnostic output is UTF-8"));
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut diags = vec![
            Diagnostic::warning("first-line"),
            Diagnostic::warning("second-line"),
        ];
        let mut sink = CountingWriter::default();
        Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            DiagOpts::default(),
        )
        .emit_all_to(&mut diags, &mut sink)
        .unwrap();
        assert!(
            sink.writes >= 2,
            "the serial path must cross the sink per diagnostic, saw {} write(s)",
            sink.writes
        );
        assert!(sink.bytes.contains("first-line") && sink.bytes.contains("second-line"));
    }

    /// An un-humanized diagnostic the filter **drops** is the state `humanize_pending_for`
    /// deliberately leaves behind (the collector's pinned "filtered diagnostics are never paid
    /// for" contract).  Re-emitting that batch through `emit_all` must be accepted: the tripwire
    /// is "kept ⇒ humanized", not "everything humanized".
    #[cfg(debug_assertions)]
    #[test]
    fn emit_all_accepts_an_unhumanized_diagnostic_the_filter_drops() {
        use crate::diagnostics::kind::DiagnosticKind;
        let diags = vec![Diagnostic::error_kind(DiagnosticKind::NameNotFound {
            name: "missing".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec::SmallVec::new(),
        })];
        assert!(!diags[0].is_humanized(), "fixture must start un-humanized");
        let mut opts = DiagOpts::default();
        opts.only_files = vec!["never-matches.ps".into()];
        // `emit_all` is the borrow-only entry: unlike `emit_all_to`/`emit_all_mut_humanized` it
        // does NOT humanize for the caller, so the un-humanized state really reaches the tripwire.
        Emitter::new(crate::diagnostics::HumanRenderer::plain(), string(), opts)
            .emit_all(&diags)
            .unwrap();
    }

    /// The other half of the tripwire: an un-humanized diagnostic the filter **keeps** is the real
    /// hazard (it renders through `display_message`'s fallback and loses its labels), so the
    /// relaxed predicate must still fire.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "must be humanized")]
    fn emit_all_asserts_for_an_unhumanized_diagnostic_the_filter_keeps() {
        use crate::diagnostics::kind::DiagnosticKind;
        let diags = vec![Diagnostic::error_kind(DiagnosticKind::NameNotFound {
            name: "missing".into(),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec::SmallVec::new(),
        })];
        Emitter::new(
            crate::diagnostics::HumanRenderer::plain(),
            string(),
            DiagOpts::default(),
        )
        .emit_all(&diags)
        .ok();
    }

    #[test]
    fn dynamic_claims_isolate_render_panics() {
        let opts = DiagOpts::default();
        let mut emitter = Emitter::new(PanicOnBoom, string(), opts);
        // Forced: on a 1-core runner this used to `return`, so the only coverage of the
        // parallel path's invariants never ran.
        let mut emitter = if emitter.runtime.parallelism <= 1 {
            emitter.with_parallelism(4)
        } else {
            emitter
        };
        const N: usize = 512;
        let mut diags: Vec<Diagnostic<'static>> = (0..N)
            .map(|i| {
                if i % 128 == 0 {
                    Diagnostic::warning("boom")
                } else {
                    Diagnostic::warning("ok")
                }
            })
            .collect();
        let mut sink = StringSink::new();
        emitter.emit_all_to(&mut diags, &mut sink).unwrap();
        let out = sink.into_string();
        assert_eq!(out.matches("ok").count(), N - N / 128);
        assert_eq!(
            out.matches("diagnostic rendering panicked").count(),
            N / 128,
            "every failed diagnostic must get exactly one placeholder: {out}"
        );
    }

    /// A structured renderer that never overrides `render_internal_error`: in RELEASE its
    /// placeholder is the empty string, so the failed item must contribute neither body nor
    /// separator.  Every batch path renders before deciding on the separator and skips an empty
    /// body, so the stream stays parseable (`"item","item"`, never `"item",,"item"`).  In debug
    /// the default's `debug_assert!(!is_structured())` fires and `fill_internal_error` falls back
    /// to the flat-text constant, which is why this pin is release-only.
    struct StructuredNoPlaceholder;

    impl Renderer for StructuredNoPlaceholder {
        fn render_into(&self, diag: &Diagnostic<'_>, _cx: &RenderCtx<'_>, out: &mut String) {
            assert!(diag.message() != "boom", "intentional render panic");
            out.push_str("\"item\"");
        }
        fn render_separator(&self) -> &str {
            ","
        }
        fn is_structured(&self) -> bool {
            true
        }
        fn render_summary(&self, _errors: usize, _warnings: usize) -> String {
            String::new()
        }
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn structured_renderer_without_a_placeholder_leaves_no_dangling_separator() {
        let mut diags: Vec<Diagnostic<'static>> = vec![
            Diagnostic::warning("ok"),
            Diagnostic::warning("boom"),
            Diagnostic::warning("ok"),
        ];
        let opts = DiagOpts::default();
        let mut sink = StringSink::new();
        Emitter::new(StructuredNoPlaceholder, string(), opts)
            .emit_all_to(&mut diags, &mut sink)
            .unwrap();
        assert_eq!(
            sink.into_string(),
            "\"item\",\"item\"",
            "the empty placeholder must not leave a dangling separator"
        );
    }

    /// A permit that goes into `submit` and never comes back must retire
    /// the pool rather than leave an `expect` that panics on every later batch.
    #[test]
    fn lost_batch_permit_retires_the_pool() {
        let slot = std::sync::Mutex::new(None);
        let retired = std::sync::atomic::AtomicBool::new(false);
        {
            let permit = BatchPermit::take(&slot, &retired);
            assert!(permit.token.is_none());
            // Drop with no permit: the unwound-through-`submit` shape.
        }
        assert!(
            retired.load(std::sync::atomic::Ordering::Relaxed),
            "a swallowed permit must retire the pool instead of panicking later"
        );
    }

    /// A workload whose renders are mostly empty must not drain the buffer
    /// pool — the empty stitch used to drop the buffer to the allocator.
    #[test]
    fn empty_renders_keep_the_buffer_pool_resident() {
        let opts = DiagOpts::default();
        let mut emitter = Emitter::new(EveryOtherEmpty, string(), opts);
        // Below the parallel threshold the pools are never touched.
        // Forced: on a 1-core runner this used to `return`, so the only coverage of the
        // parallel path's invariants never ran.
        let mut emitter = if emitter.runtime.parallelism <= 1 {
            emitter.with_parallelism(4)
        } else {
            emitter
        };
        let mut diags = alternating_diags(512);
        let mut sink = StringSink::new();
        emitter.emit_all_to(&mut diags, &mut sink).unwrap();
        let resident: usize = emitter
            .string_pools()
            .iter()
            .map(crate::diagnostics::sink::BufferPool::len)
            .sum();
        assert!(
            resident > 0,
            "an every-other-empty batch must leave buffers pooled, not drop them"
        );
    }

    /// The oversize ceiling must keep the slot **usable** at every worker count.
    ///
    /// `recycle` classifies oversize as `capacity > POOL_SMALL_CAP` and then requires
    /// `capacity <= ceiling`; a ceiling at or below `POOL_SMALL_CAP` therefore retains nothing, which
    /// is exactly what `2 MiB / workers` degenerated to from 32 workers up — large-buffer churn
    /// silently returned on every high-core host.  Pin both halves: the floor keeps a buffer just
    /// above the small threshold retained, and the aggregate stays in the documented shape.
    #[test]
    fn oversize_ceiling_retains_a_large_buffer_at_every_worker_count() {
        use crate::diagnostics::sink::{BufferPool, PoolPolicy};
        for workers in [1usize, 4, 16, 17, 32, 64, 128, 256] {
            let ceiling = super::oversize_ceiling(workers);
            assert!(
                ceiling > super::POOL_SMALL_CAP,
                "workers={workers}: ceiling {ceiling} disables oversize retention entirely"
            );
            assert!(ceiling <= super::POOL_OVERSIZE_CAP);
            // A buffer just above the small threshold is classified oversize and must stick.
            let pool = BufferPool::with_policy(
                2,
                PoolPolicy::emitter(
                    super::POOL_BYTE_BUDGET_MIN * 2,
                    super::POOL_SMALL_CAP,
                    ceiling,
                ),
            );
            pool.recycle(String::with_capacity(super::POOL_SMALL_CAP + 1));
            assert_eq!(
                pool.len(),
                1,
                "workers={workers}: a {}-byte buffer was dropped",
                super::POOL_SMALL_CAP + 1
            );
            // Aggregate residency is bounded by the scaled target or the floor, whichever is larger.
            let aggregate = workers.saturating_mul(ceiling);
            assert!(
                aggregate <= (2 * 1024 * 1024).max(workers * super::POOL_OVERSIZE_CAP_MIN),
                "workers={workers}: aggregate oversize residency {aggregate} exceeds the documented bound"
            );
        }
        // The degeneration point is named, not incidental: at 32 workers the *old* formula produced
        // exactly `POOL_SMALL_CAP`, which is why the floor exists.
        assert_eq!(2 * 1024 * 1024 / 32, super::POOL_SMALL_CAP);
        // Pin the documented shape of the scaled band, not just its bounds: the full 1 MiB survives
        // only at `workers <= 2`; 3 and 4 are already scaled down; the floor takes over at 16.
        assert_eq!(super::oversize_ceiling(1), super::POOL_OVERSIZE_CAP);
        assert_eq!(super::oversize_ceiling(2), super::POOL_OVERSIZE_CAP);
        assert_eq!(super::oversize_ceiling(3), 2 * 1024 * 1024 / 3);
        assert_eq!(super::oversize_ceiling(4), 512 * 1024);
        assert_eq!(super::oversize_ceiling(16), super::POOL_OVERSIZE_CAP_MIN);
        assert_eq!(super::oversize_ceiling(128), super::POOL_OVERSIZE_CAP_MIN);
    }

    /// The `max_errors` pre-pass mask must change **nothing** Phase 1 produces.
    ///
    /// The pre-pass is an optimization: `phase1` consumed by the same budget is the authority.  This
    /// runs the identical batch twice — once masking the budget-suppressed entries (what
    /// `humanize_and_emit_to` passes after skipping their humanization) and once unmasked (what it
    /// passed before) — and requires identical counters, filtered set and weights.  Divergence here
    /// is the exact failure this pin exists for.
    #[test]
    fn pre_pass_mask_agrees_with_phase1() {
        use crate::diagnostics::FilterVerdict;
        let mut diags: Vec<Diagnostic<'static>> = (0..8)
            .map(|i| {
                if i % 4 == 3 {
                    Diagnostic::warning(format!("w{i}"))
                } else {
                    Diagnostic::error(format!("e{i}"))
                }
            })
            .collect();
        // `phase1` is the batch entry and requires humanized survivors; the pin compares the two
        // *classification inputs*, so humanize up front (the humanization skip itself is pinned by
        // `max_errors_suppressed_diagnostics_are_not_humanized`).
        for d in &mut diags {
            d.humanize();
        }
        let items: Vec<(&Diagnostic<'static>, FilterVerdict)> =
            diags.iter().map(|d| (d, FilterVerdict::KEPT)).collect();

        let mut unmasked_weights = Vec::new();
        let unmasked = phase1(&items, false, true, None, Some(2), 1, &mut unmasked_weights);

        // The mask a level-only pre-pass would build: the first two errors, everything else kept.
        let mut emitted = 0usize;
        let mask: Vec<bool> = diags
            .iter()
            .map(|d| {
                if d.is_error() {
                    if emitted >= 2 {
                        return false;
                    }
                    emitted += 1;
                }
                true
            })
            .collect();
        let mut masked_weights = Vec::new();
        let masked = phase1(
            &items,
            false,
            true,
            Some(&mask),
            Some(2),
            1,
            &mut masked_weights,
        );

        assert_eq!(masked.errors, unmasked.errors);
        assert_eq!(masked.warnings, unmasked.warnings);
        assert_eq!(masked.suppressed, unmasked.suppressed);
        assert_eq!(masked.emitted_errors, unmasked.emitted_errors);
        assert_eq!(masked.filtered.len(), unmasked.filtered.len());
        assert_eq!(
            masked
                .filtered
                .iter()
                .map(|d| d.stable_id())
                .collect::<Vec<_>>(),
            unmasked
                .filtered
                .iter()
                .map(|d| d.stable_id())
                .collect::<Vec<_>>(),
        );
        assert_eq!(masked_weights, unmasked_weights);
        // The distinct-file count is what the "N files" summary prints: the masked path must derive
        // the same `FilesSeen` key (primary span id, name-only only when no span exists yet) or the
        // summary silently changes between a masked and an unmasked run.
        assert_eq!(
            masked.files.len(),
            unmasked.files.len(),
            "the masked path must count the same distinct files"
        );
    }

    /// The masked pre-pass must derive the **same** file identity as the unmasked path even for
    /// kind-built diagnostics, whose `spans` stay empty until humanization.
    ///
    /// The older pin humanized every entry up front, so it could not build the shape that diverges:
    /// a budget-suppressed kind-built survivor.  Before the fix the masked branch read only `spans`,
    /// so that survivor registered `FileKey::Name("")` while its humanized twin registered
    /// `FileKey::Id(..)` — two kind-built errors on one file counted as **1 file unmasked and 2
    /// masked**, i.e. the "N files" summary depended on which entry point ran.  The kind already
    /// carries its primary span, so the masked branch reads it from there.
    #[test]
    fn masked_file_identity_matches_for_kind_built_diagnostics() {
        use crate::diagnostics::FilterVerdict;
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let mk = |m: &'static str| {
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: m.into(),
                found: "other".into(),
                span,
                found_span: None,
                reason: None,
                context: None,
            })
        };

        // Baseline: every entry humanized, budget 1, no mask.
        let mut base = vec![mk("int"), mk("int")];
        for d in &mut base {
            d.humanize();
        }
        let items: Vec<(&Diagnostic<'static>, FilterVerdict)> =
            base.iter().map(|d| (d, FilterVerdict::KEPT)).collect();
        let mut w = Vec::new();
        let unmasked = phase1(&items, false, true, None, Some(1), 1, &mut w);

        // Shipped shape: only the admitted entry is humanized; the suppressed one arrives raw.
        let mut diags = vec![mk("int"), mk("int")];
        diags[0].humanize();
        let mask = [true, false];
        let items: Vec<(&Diagnostic<'static>, FilterVerdict)> =
            diags.iter().map(|d| (d, FilterVerdict::KEPT)).collect();
        let mut w2 = Vec::new();
        let masked = phase1(&items, false, true, Some(&mask), Some(1), 1, &mut w2);

        assert_eq!(
            masked.files.len(),
            unmasked.files.len(),
            "a kind-built suppressed entry must count as the same file as its humanized twin"
        );
        assert_eq!(masked.files.len(), 1, "both errors live in one file");
    }

    /// A `max_errors`-suppressed diagnostic must never be humanized.
    ///
    /// Before the pre-pass, every filter survivor was humanized and only then dropped by the budget,
    /// so a 500-diagnostic publish capped at 10 paid ~490 Fluent renders (1–5 µs each) for output
    /// nobody sees.  This pins the new behaviour: the admitted error is humanized, the suppressed
    /// ones are not — and Phase 1 still records them from level facts, so the counters and the file
    /// summary are unchanged.
    #[test]
    fn max_errors_suppressed_diagnostics_are_not_humanized() {
        use crate::diagnostics::DiagOpts;
        let mut opts = DiagOpts::default();
        opts.max_errors = Some(1);
        let mut emitter = Emitter::new(JsonRenderer::new(false), string(), opts);
        let mut diags: Vec<Diagnostic<'static>> =
            (0..4).map(|i| Diagnostic::error(format!("e{i}"))).collect();
        emitter
            .emit_all_mut_humanized(&mut diags)
            .expect("emit with a capped budget");
        assert!(diags[0].is_humanized(), "the admitted error must render");
        for (i, d) in diags.iter().enumerate().skip(1) {
            assert!(
                !d.is_humanized(),
                "diagnostic {i} was suppressed by max_errors yet still humanized"
            );
        }
    }

    /// 5.5: the single-emit path (the LSP hot path) contains a render panic to a
    /// placeholder instead of unwinding into the caller.
    #[test]
    fn single_emit_contains_render_panics() {
        let mut emitter = Emitter::new(PanicOnBoom, string(), DiagOpts::default());
        let mut diag = Diagnostic::warning("boom");
        emitter
            .emit(&mut diag)
            .expect("a panic must not escape emit");
    }

    #[test]
    fn streaming_matches_sequential_output() {
        const N: usize = 512;
        let opts = DiagOpts::default();
        let mut emitter = Emitter::new(EveryOtherEmpty, string(), opts.clone());
        let before = PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let mut diags = alternating_diags(N);
        let mut sink = StringSink::new();
        emitter
            .emit_all_streaming_to(&mut diags, &mut sink)
            .unwrap();
        let streaming = sink.into_string();
        if emitter.runtime.parallelism > 1 {
            assert!(
                PARALLEL_CALLS.load(std::sync::atomic::Ordering::Relaxed) > before,
                "streaming test must exercise the parallel path"
            );
        }

        let mut serial_diags = alternating_diags(N);
        let serial_refs: Vec<&Diagnostic<'static>> = serial_diags.iter().collect();
        let mut serial_sink = StringSink::new();
        let cx = RenderCtx::new(&opts, None);
        emitter
            .render_sequential(&mut { serial_refs }, &mut serial_sink, &cx)
            .unwrap();
        assert_eq!(
            streaming,
            serial_sink.into_string(),
            "streaming output must be byte-identical to serial"
        );
    }

    /// `quiet` must gate the suppressed note exactly like the summary: the
    /// human-facing `= note: N additional errors suppressed` trailer used to
    /// leak through `--quiet`.
    #[test]
    fn quiet_gates_the_suppressed_note() {
        let opts = DiagOpts {
            quiet: true,
            max_errors: Some(1),
            ..DiagOpts::default()
        };
        let mut diags = [Diagnostic::error("first"), Diagnostic::error("second")];
        let mut sink = StringSink::new();
        Emitter::new(EveryOtherEmpty, string(), opts)
            .emit_all_to(&mut diags, &mut sink)
            .unwrap();
        let out = sink.into_string();
        assert_eq!(
            out, "first",
            "quiet must suppress the note and summary:\n{out}"
        );

        let opts = DiagOpts {
            quiet: false,
            max_errors: Some(1),
            ..DiagOpts::default()
        };
        let mut diags = [Diagnostic::error("first"), Diagnostic::error("second")];
        let mut sink = StringSink::new();
        Emitter::new(EveryOtherEmpty, string(), opts)
            .emit_all_to(&mut diags, &mut sink)
            .unwrap();
        let out = sink.into_string();
        assert!(
            out.contains("note: 1 additional error suppressed"),
            "non-quiet must still emit the note:\n{out}"
        );
    }

    /// `warn_is_error` promotes warnings into the error budget: the second
    /// warning is dropped by `max_errors` even though it renders at its
    /// original level.  Without the flag the budget is untouched.
    #[test]
    fn warnings_consume_the_error_budget_only_when_promoted() {
        let promoted = DiagOpts {
            warn_is_error: true,
            max_errors: Some(1),
            ..DiagOpts::default()
        };
        let out = emit(promoted);
        assert_eq!(
            out.matches("\"boom\"").count(),
            1,
            "promoted warning must be cut by max_errors:\n{out}"
        );

        let plain = DiagOpts {
            warn_is_error: false,
            max_errors: Some(1),
            ..DiagOpts::default()
        };
        let out = emit(plain);
        assert_eq!(
            out.matches("\"boom\"").count(),
            2,
            "plain warnings must not consume the error budget:\n{out}"
        );
    }

    #[test]
    fn files_seen_name_then_id_counts_one_file() {
        let mut seen = FilesSeen::new();
        seen.insert("a.rs", None);
        seen.insert("a.rs", Some(FileId::DUMMY));
        assert_eq!(seen.len(), 1, "logical file was counted twice");
    }

    /// The alias case both arms must handle the same way: a file rendered under
    /// two display names, where the second name is first seen on a span-less
    /// diagnostic and is then claimed by an `FileId` that is *already* present.
    /// The Small arm used to overwrite in place and report two files.
    #[test]
    fn files_seen_claim_onto_an_existing_id_dedups_in_both_modes() {
        // Small (inline) mode.
        let mut small = FilesSeen::new();
        small.insert("a.rs", Some(FileId::from_raw(1)));
        small.insert("b.rs", None);
        small.insert("b.rs", Some(FileId::from_raw(1)));
        assert_eq!(small.len(), 1, "Small mode double-counted one file");

        // Large mode: force the spill, then replay the same sequence.
        let mut large = FilesSeen::new();
        for i in 0..(INLINE_FILES + 2) {
            large.insert("filler.rs", Some(FileId::from_raw(0x100 + i as u32)));
        }
        large.insert("a.rs", Some(FileId::from_raw(1)));
        large.insert("b.rs", None);
        large.insert("b.rs", Some(FileId::from_raw(1)));
        let dedup_len = large.len();
        let mut large_ref = FilesSeen::new();
        for i in 0..(INLINE_FILES + 2) {
            large_ref.insert("filler.rs", Some(FileId::from_raw(0x100 + i as u32)));
        }
        large_ref.insert("a.rs", Some(FileId::from_raw(1)));
        assert_eq!(
            dedup_len,
            large_ref.len(),
            "claiming an existing id must not add an entry"
        );
    }

    #[test]
    fn files_seen_distinct_ids_with_same_name_stay_distinct() {
        let mut seen = FilesSeen::new();
        seen.insert("module.rs", Some(FileId::from_raw(1)));
        seen.insert("module.rs", Some(FileId::from_raw(2)));
        assert_eq!(seen.len(), 2, "distinct FileIds were merged by name");
    }

    #[test]
    fn files_seen_large_spill_preserves_last_and_claim() {
        let mut seen = FilesSeen::new();
        for i in 1..=6u32 {
            seen.insert(&format!("f{i}.rs"), Some(FileId::from_raw(i)));
        }
        assert_eq!(seen.len(), 6);
        // `last` memo must still hit after the Small→Large spill.
        seen.insert("f6.rs", Some(FileId::from_raw(6)));
        assert_eq!(seen.len(), 6);
        seen.insert("f3.rs", Some(FileId::from_raw(3)));
        assert_eq!(seen.len(), 6);
        // Anonymous entry spilled first, then claimed by a real id.
        seen.insert("anon.rs", None);
        assert_eq!(seen.len(), 7);
        seen.insert("anon.rs", Some(FileId::from_raw(7)));
        assert_eq!(seen.len(), 7, "wrong span-less claim in Large mode");
    }
}
