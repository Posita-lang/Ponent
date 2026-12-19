//! Pure diagnostic formatting.
//!
//! A [`Renderer`] knows the *output format* and nothing about I/O: it returns
//! `String`s and lets the emitter decide where they go.  Document-level
//! framing (HTML `<head>`, JSON array brackets) lives in `begin`/`end` so the
//! emitter stays format-agnostic.

use super::SharedSourceTables;
use crate::ast::FileId;
use mayber::MaybeRef;
use crate::diagnostics::glyph::SectionScratch;
use crate::diagnostics::sink::DiagnosticSink;
use crate::diagnostics::term::path_to_file_url;
use crate::diagnostics::{DiagOpts, Diagnostic, LineIndex};
use crate::smallvec::SmallVec;
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::cell::RefCell;
use std::io;
use std::sync::Arc;
use tap::Tap;

/// Slot index for the per-line [`glyph::LineColumns`] cache.
///
/// Both coordinates go in.  Keying on `line_no & 3` alone made "line 5 of file A" and "line 5 of
/// file B" compete for the *same* slot, so a batch alternating files evicted each other on every
/// row — the key comparison kept the answers correct, but the 4-slot cache degenerated to 1-way for
/// exactly the multi-file batch it exists for.  Mixing the line slice's address spreads distinct
/// `(file, line)` pairs the way the slots were meant to be used (same invariant `line_index` relies
/// on: every source is alive for the whole batch).
#[inline]
fn line_columns_slot(line_ptr: usize, line_no: usize) -> usize {
    // Fold HIGH address bits into the low slot bits.  The old `(line_ptr >> 4) & 3` used only bits
    // 4–5, so two independent line slices whose bases differ by a multiple of 64 collided whenever
    // their `line_no` matched — the multi-file batch this cache exists for degenerated to 1–2 ways
    // on long lines.  A multiplicative fold spreads every address bit; `^ line_no` keeps
    // consecutive lines of one source distinct (a bijection on the low bits for a fixed pointer),
    // and the full key is validated on access, so a collision only costs a rebuild.
    // The `u32` cast makes the truncation explicit: identical on 32- and 64-bit targets (the shift
    // already yields ≤32 bits), but the previous `as usize` read like a platform-dependent
    // narrowing that was not happening.
    let mixed = ((line_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
    // `^ line_no` alone fed only `line_no`'s low bits into the `& 3` mask, so lines 0/4/8 of one
    // source mapped to the same slot: three locators on one long file thrashed the cache to 1-way
    // (correct output, catastrophic slowness — a full `LineColumns::new` per query).  Folding the
    // line number through the same multiplicative spread (high bits of `n * K`, not `n` itself)
    // keeps consecutive lines distinct *and* breaks the 4-apart class;
    // `line_columns_slot_mixes_both_coordinates` pins both properties.
    let line_mixed = ((line_no as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32;
    ((mixed ^ line_mixed) as usize) & (LINE_COLUMNS_SLOTS - 1)
}

/// Cached line tables per ctx (`line_columns_slot` masks into this; currently 4).
///
/// The slot count and the array length are deliberately the same symbol: a literal `4` in the
/// `RenderCtx` field type would let a bump here produce an index past the array (a panic inside a
/// render), so the constant is referenced everywhere instead.
/// 4 is the measured default (primary + one distant label); 8 needs the N-line probe
/// (`perf_display_col_alternating_lines` extended past 2 lines) before it can be justified.
const LINE_COLUMNS_SLOTS: usize = 4;
// The mask math (`& (SLOTS - 1)`) is only a valid slot index for a power of two; a non-power
// silently aliases slots and halves the hit rate instead of failing.
static_assertions::const_assert!(LINE_COLUMNS_SLOTS.is_power_of_two());

/// Maximum number of distinct source files whose line tables are cached
/// across one batch (the per-thread LRU capacity).  Split from the parallel
/// preload count so the *serial* path can keep more files warm: a batch
/// alternating over 5+ files would otherwise thrash a 4-slot LRU, paying a
/// full `LineIndex::new` O(source_len) scan per miss.  The hit-path scan is a
/// `position()` over N small entries — at 16 that is trivial next to one
/// avoided scan.
pub(crate) const CACHE_SLOTS: usize = 16;
/// Largest source copied into the cross-emit stable line cache.  The cache
/// keeps a source copy so a hit can verify content equality — pointer-keyed
/// global caching would be unsound once a caller frees the buffer.
const STABLE_CACHE_MAX_SOURCE: usize = 512 * 1024;

/// How many prebuilt tables the parallel prebuild injects directly into each
/// worker's LRU.  Must not exceed [`CACHE_SLOTS`] (excess inserts would evict
/// each other); the const assertion pins the coupling that used to be a single
/// constant.  Sources beyond this reach workers via [`SharedSources`].
pub(crate) const PRELOAD_SLOTS: usize = 4;
static_assertions::const_assert!(PRELOAD_SLOTS <= CACHE_SLOTS);

/// Decision record for the remaining open questions in this module.
///
/// Recorded here (next to the constants they concern) so the next reader does not
/// re-derive them; each entry names the evidence, not just a verdict.
///
/// * **In-flight dedup of `SharedSources` builds — already covered, no change.**
///   A racing name pays one `canonicalize` because the map stores a `OnceLock`
///   per name (below), the *line-table* work is shared per batch through
///   [`SharedSources`], and across batches through the emitter's
///   `file_index_cache` (content-hash keyed).  A per-build in-flight cell would
///   add a second state machine on top of two that already exist.
/// * **Storing a hash instead of the source text in the stable tier — rejected as
///   a policy change.**  The stored text is what makes the tier's verification
///   *absolute*: a hash trades that for a probability, and the tier exists
///   precisely to be the one path that cannot serve the wrong file's tables.
///   Sources above `STABLE_CACHE_MAX_SOURCE` re-scan instead; the cost is
///   documented rather than hidden.
///
///   **Why the asymmetry with tier-0 is deliberate, not an oversight.**  Tier-0 and the shared
///   tier key on `(ptr, len)` under the documented batch-liveness invariant, so a `(ptr, len)`
///   match plus the fingerprint is already as strong as those tiers can be — there is no text to
///   compare against that would be cheaper than the rebuild.  The stable tier deliberately
///   *crosses* the allocation boundary (the source may be freed and the address reused between
///   emits), which is exactly why a hash-only check there would reintroduce the ABA class the
///   tier was built to close.  A per-emitter `(ptr, len)` cache with a fingerprint-only check is
///   therefore not "consistency with tier-0" — it is the rejected hash-tier design with a shorter
///   lifetime; it becomes defensible only if `source_fingerprint` sampled enough of the content
///   that the residual risk matched tier-0's, and even then the memcmp is the tier's reason to
///   exist.
/// * **A "tier 0.5" fingerprint-only tier — rejected** for the same reason: it is
///   the hash-tier idea with a smaller cache.
/// * **A monotone cursor for `linecol_display` — measurement-gated.**  The
///   `perf_linecol_display_repeated_queries` probe exists to answer whether
///   repeated queries re-walk the line; the cursor only pays if they do.
/// * **Sizing `PRELOAD_SLOTS` from batch metadata — measurement-gated.**  The
///   constant is 4 because that is the measured knee; sizing it dynamically
///   needs a benchmark at 0/4/8/16 distinct files, not an argument.
/// * **No action on the remaining open questions:** the two-tier cache split is
///   deliberate, and the perf probes are already
///   `#[cfg(all(test, not(feature = "shuttle")))]`.
///
/// One `OnceLock` per file name: concurrent workers racing on the same
/// name pay one `canonicalize`, not one each.
///
/// **Growth model (deliberate):** the map is hoisted on `SharedRenderState`, so it is bounded by
/// the session's file count rather than by renders (~200 bytes per *distinct spelling*:
/// `src/lib.rs` and `./src/lib.rs` are two entries and two `canonicalize`s).  At
/// [`FILE_URL_MAP_MAX`] one entry is evicted per insert — O(1), no write lock on the hit path —
/// so a pathological producer pays an occasional re-`canonicalize` instead of growing without
/// bound or hitting a permanent per-render `canonicalize` cliff.  The `debug_assert` in `file_url`
/// still turns that producer bug into a loud failure in debug builds.
pub(crate) type FileUrlMap =
    Arc<std::sync::RwLock<FxHashMap<String, Arc<std::sync::OnceLock<Arc<str>>>>>>;

/// One cached line index, keyed by source identity `(ptr, len)`.
struct CachedSourceIndex {
    ptr: usize,
    /// The opaque table handle: `starts`, `ascii`, `char_prefixes`, `generation`, `len` and the
    /// content fingerprint travel as one value, so no insertion site here can spell a mixed
    /// entry (the old four-loose-field re-assembly is gone).
    tables: SharedSourceTables,
}

/// Cross-emit line-index entry.  Unlike [`CachedSourceIndex`], the key is a
/// *content* fingerprint plus the stored source text: the source buffer may be
/// freed between `emit` calls, so a pointer key would be unsound.  Equality is
/// re-checked on every hit, making hash collisions a miss rather than wrong
/// line numbers.
struct StableSourceIndex {
    text: String,
    tables: SharedSourceTables,
}

/// Cheap content fingerprint: evenly spaced 8-byte windows plus the length.  The window count
/// scales with length — 8 for `len <= 64` (the windows then cover **every** byte), then one extra
/// window per 8 KiB up to 64 windows, i.e. up to ~512 sampled bytes spread across the body; the
/// sampling loop's geometry note below is the authoritative description.  Two *live* same-length
/// sources cannot share a `(ptr, len)` key by the liveness argument; the fingerprint only has to
/// distinguish a cached table from a *different* source that reused the allocation, which it does
/// with overwhelming probability outside the sampled windows.  Identical content (merged literals)
/// produces the same fingerprint — correct, since the tables would be identical anyway.
/// Window count and last legal window **start** for a source of `len` bytes.
///
/// One home for the sampling geometry, so the loop and its tests cannot disagree about where the
/// windows are.  The last window is anchored at `len - 8` rather than at `i * len / windows`: the
/// evenly spaced placement left the final `len / windows` bytes permanently unread (8 KiB on a
/// 512 KB source), and editing the end of a file is the most common same-length edit — exactly the
/// edit class the fingerprint exists to notice.
fn fingerprint_window_geometry(len: usize) -> (usize, usize) {
    let windows = if len <= 64 {
        8
    } else {
        64.min(8 + len / 8_192)
    };
    (windows, len.saturating_sub(8))
}

/// Content fingerprint, guaranteed non-zero.
///
/// Zero is reserved as the "unknown / cannot pointer-key" sentinel that producer-facing cache
/// entries must never carry; making it unrepresentable means such an entry cannot be constructed
/// at all instead of being refused at four call sites by convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fingerprint(std::num::NonZeroU128);

impl Fingerprint {
    /// Wrap a hash value; an exact zero is remapped to `1` so the invariant is absolute.
    #[inline]
    pub(crate) fn from_hash(h: u128) -> Self {
        let h = if h == 0 { 1 } else { h };
        Self(std::num::NonZeroU128::new(h).expect("remapped nonzero"))
    }

    #[inline]
    pub(crate) fn get(self) -> u128 {
        self.0.get()
    }
}

pub(crate) fn source_fingerprint(s: &str) -> Fingerprint {
    let b = s.as_bytes();
    let mut lo = 0xcbf2_9ce4_8422_2325u64;
    let mut hi = 0x9e37_79b9_7f4a_7c15u64;
    // One full 8-byte window per step, not eight byte feeds.  `Skip<Take<slice::Iter>>` happens to
    // be O(1) today (an undocumented `nth` specialization), but the per-byte form also does ~8x
    // the mixing work on a function that runs on every stable-tier emit miss.  Read the window as
    // one `u64` (the `copy_from_slice` of 8 bytes is a single unaligned load); zero-pad only a
    // window that runs past the end.  Padding cannot make two same-length sources agree on a byte
    // neither owns, because `len` is folded in separately and the padding is identical for both.
    let mut feed_u64 = |x: u64| {
        lo ^= x;
        lo = lo.wrapping_mul(0x0000_0100_0000_01b3);
        // Second lane with a different reduction shape, so the two cannot collude on the same byte
        // pairs.  One 64-bit lane was the *only* guard on tier-0 identity and, now, on the table
        // identity `LineIndex::from_shared` verifies; both treat equality as a hit, so a same-length
        // edit outside the sampled windows would mean wrong line numbers with no crash.
        hi = (hi.rotate_left(7) ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    };
    // Window count scales with length so a long source is sampled proportionally rather than at
    // 8 fixed points: 8 windows for `len <= 64` (they then cover every byte), then one extra
    // window per 8 KiB up to 64 windows (~512 sampled bytes).  Both ends are sampled —
    // `fingerprint_window_geometry` anchors the last window at `len - 8`, so the tail (the most
    // common same-length edit) is never a permanent gap.  Still O(1): at most 64 word feeds
    // against an avoided O(source_len) rescan.  `u64` arithmetic because `i * len` overflows
    // `usize` on a 32-bit target for sources above ~613 MB.
    let (windows, span) = fingerprint_window_geometry(b.len());
    let len = b.len() as u64;
    // `windows >= 8` by construction in `fingerprint_window_geometry`, so this cannot be
    // zero — the old `.max(1)` implied a `windows == 1` state that cannot exist.
    let denom = (windows - 1) as u64;
    for i in 0..windows {
        let at = (i as u64 * span as u64 / denom) as usize;
        let end = (at + 8).min(b.len());
        let mut word = [0u8; 8];
        word[..end - at].copy_from_slice(&b[at..end]);
        feed_u64(u64::from_le_bytes(word));
    }
    feed_u64(len);
    let fp = (u128::from(hi) << 64) | u128::from(lo);
    // `0` is the "unknown / cannot pointer-key" sentinel that the producer-facing entries
    // refuse; a real fingerprint landing on it is 2^-128, and the newtype remaps it to 1 so the
    // invariant is absolute.
    Fingerprint::from_hash(fp)
}

#[derive(Clone)]
pub(crate) struct PreloadedSource {
    pub ptr: usize,
    /// Opaque tables plus their content `(len, fingerprint)`.  `ptr` is the only identity field
    /// that must be stamped from the call site; everything describing the tables is inseparable.
    pub tables: SharedSourceTables,
}

/// Debug tripwire for the tier-0 binary search's construction invariant.
///
/// `prebuilt` is sorted once by `prebuild_sources`, and the lookup relies on it.  Checking
/// that here per `line_index` call was an O(P) scan per diagnostic in debug suites — the same
/// shape `DiagFilter`'s once-per-process `CHECKED` static exists to avoid.  The check now runs
/// at the two places `prebuilt` is installed.
///
/// **Release safety does not come from the binary search missing.**  `binary_search_by_key` on an
/// unsorted slice may return `Ok(pos)` for an element that is not the key match; the tier then
/// proceeds to the fingerprint comparison.  That comparison is the actual guard against serving a
/// wrong table — do not delete or narrow it on the grounds that "the list is sorted by
/// construction".  A same-length, same-fingerprint entry is the only way through, and the
/// `debug_assert` at the installation sites is what catches the producer bug before it can rely on
/// that 2⁻¹²⁸ backstop.
#[inline]
fn debug_assert_prebuilt_sorted(prebuilt: &[PreloadedSource]) {
    debug_assert!(
        prebuilt
            .windows(2)
            .all(|w| (w[0].ptr, w[0].tables.len()) <= (w[1].ptr, w[1].tables.len())),
        "prebuilt must be sorted by (ptr, len) for the tier-0 binary search"
    );
}

/// Cross-worker share of line tables for one parallel batch.
///
/// The per-worker LRU holds only [`CACHE_SLOTS`] sources; sources beyond that
/// would otherwise be re-scanned O(source_len) by *every* worker.  This map is
/// built once in the main thread (or grown lazily by whichever worker first
/// renders a source) and consulted by every worker, so each distinct source
/// builds at most once per batch.  It is dropped with the batch, so a
/// `(ptr, len)` key can never outlive its source.
pub(crate) struct SharedSources {
    map: std::sync::RwLock<FxHashMap<SourceKey, SharedSourceTables>>,
}

/// Identity of a source buffer: base pointer + length.
///
/// A named struct, not a `(usize, usize)` tuple: the two fields are both `usize`,
/// adjacent in every call, and a swapped pair is a *silent* wrong-key (it simply
/// never hits, or — worse — hits another buffer's entry when two allocations
/// happen to alias).  Named fields make the swap a type error instead.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SourceKey {
    pub ptr: usize,
    pub len: usize,
}

impl SharedSources {
    /// Build from pre-scanned `(ptr, len, starts, ascii, char_prefixes)`
    /// entries (the shape [`LineIndex::new`] + the accessors produce).
    pub(crate) fn from_entries(entries: &[PreloadedSource]) -> Arc<Self> {
        let mut map = FxHashMap::default();
        for e in entries {
            // `Fingerprint` is non-zero by construction, so the old "table built without source
            // text" sentinel cannot reach this producer-facing path at all.
            map.insert(
                SourceKey {
                    ptr: e.ptr,
                    len: e.tables.len(),
                },
                e.tables.clone(),
            );
        }
        Arc::new(SharedSources {
            map: std::sync::RwLock::new(map),
        })
    }
}

/// Scratch cell that either owns its value (a batch `RenderCtx`) or borrows a
/// longer-lived one from the `Emitter` (the single-diagnostic `emit` path), so
/// both shapes share the renderers' `cx.scratch.borrow_mut()` access pattern.
///
/// The ref-or-owned storage is [`mayber::MaybeRef`] — that crate exists for exactly this pair
/// (`&'a RefCell<T>` or `RefCell<T>`, one `Deref` target), so the two-variant enum that used to
/// live here is gone.  This newtype stays deliberately thin: it carries the *named* re-entrancy
/// panic on the single accessor, which is a renderer invariant rather than a container concern.
pub(crate) struct CtxCell<'a, T>(MaybeRef<'a, RefCell<T>>);

impl<'a, T> CtxCell<'a, T> {
    /// Owning shape, for a batch `RenderCtx`.
    pub(crate) fn owned(value: T) -> Self {
        Self(MaybeRef::Owned(RefCell::new(value)))
    }

    /// Borrowing shape, for state hoisted into `SharedRenderState`.
    pub(crate) fn borrowed(cell: &'a RefCell<T>) -> Self {
        Self(MaybeRef::Ref(cell))
    }

    /// Hand the value back when this cell owns it; `None` when it borrows a longer-lived one.
    pub(crate) fn into_owned(self) -> Option<T> {
        match self.0 {
            MaybeRef::Owned(cell) => Some(cell.into_inner()),
            MaybeRef::Ref(_) => None,
        }
    }

    pub(crate) fn borrow_mut(&self) -> std::cell::RefMut<'_, T> {
        // Both shapes reach the `RefCell` through `MaybeRef`'s single `Deref`, so the re-entry
        // check has one path rather than one per variant.
        let cell = &*self.0;
        // The section scratch is borrowed for exactly one render; a nested
        // render (foreign-file recursion) reaching it again is the invariant
        // violation.  `RefCell`'s generic "already borrowed" panic forces the
        // next person to bisect the borrow sites, so name the invariant here
        // (the check itself is the same flag test either way).
        cell.try_borrow_mut().unwrap_or_else(|_| {
            panic!(
                "section scratch re-entered: a renderer held the scratch borrow across a \
                 nested render"
            )
        })
    }
}

/// Context shared by every render call in a batch.
///
/// Carries configuration, the per-batch line-index LRU, the `file://` URL
/// cache, and section scratch.  Constructed once per batch — an owned ctx
/// allocates the ~16 KB `SectionScratch` and a URL map, so "free" would be
/// false; the hoisted [`Self::hoisted`] variant borrows both from the
/// emitter for the per-call path.
/// Whether the per-ctx line-index LRU needs a content fingerprint check on hit.
///
/// `RenderCtx::new` is public and may be reused after a caller frees and reallocates a source at
/// the same `(ptr, len)`, so it must verify every hit (`Verify`).  Batch-internal constructors
/// (`hoisted*`, `for_parallel_worker`) live for one emit/batch and every insertion they make is
/// content-verified, so they can trust their `(ptr, len)` entries (`BatchVerified`); debug builds
/// still run the tripwire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LruTrust {
    Verify,
    BatchVerified,
}

pub struct RenderCtx<'a> {
    pub opts: &'a DiagOpts,
    pub uri: Option<&'a str>,
    /// Trust level for the line-index LRU hit check (see [`LruTrust`]).
    lru_trust: LruTrust,
    /// Per-batch LRU of line indexes, most-recently-used first.
    ///
    /// Every `Diagnostic<'src>` in a batch borrows a source that is alive for
    /// the whole batch (`'src` outlives the call), so two distinct live
    /// sources can never share a `(ptr, len)` key: a hit always means the
    /// same source.  The cache is dropped with the ctx at the end of the
    /// batch, so no key can outlive its source.
    source_index: RefCell<SmallVec<[CachedSourceIndex; CACHE_SLOTS]>>,
    /// Per-batch display-column table for the location header's and the note
    /// locator's `byte offset → column` conversion, keyed by
    /// `(line_no, tab_width)`.
    ///
    /// That conversion walks the line prefix grapheme by grapheme, and a
    /// diagnostic performs it once for the header plus once per note locator.
    /// Measured on a 200 KB single line it costs ~55 ms per call in a debug
    /// build — roughly a hundred times a whole diagnostic's render — so one
    /// table per line per batch is what makes long-line sources tractable.
    ///
    /// **Four slots, not one.**  The single slot assumed "a render's sections sit
    /// on the same line range", but a diagnostic converts its primary span's line
    /// and then each label's line, so the dominant shape *alternates* two distant
    /// lines — and every alternation was a full `LineColumns::new` rebuild (~55 ms
    /// per call on a long line).  Slots are selected by
    /// `line_columns_slot(line_ptr, line_no)` — the line slice's address folded with the line
    /// number, because keying on `line_no` alone made two files' line 5 collide — and every access
    /// validates the full `(ptr, len, line_no, tab_width)` key, so a collision is only a miss that
    /// recomputes and there is no eviction policy to get wrong.
    line_columns: RefCell<
        [Option<(
            usize,
            usize,
            usize,
            usize,
            crate::diagnostics::glyph::LineColumns,
        )>; LINE_COLUMNS_SLOTS],
    >,
    /// Cross-emit content-verified cache, present only on the hoisted
    /// single-diagnostic path.  Entries carry a source copy so a hit cannot
    /// alias a freed/reused allocation.
    line_cache: Option<&'a RefCell<SmallVec<[StableSourceIndex; CACHE_SLOTS]>>>,
    /// Per-batch cache of `file://` URLs keyed by filename, so a batch of M
    /// diagnostics over one file pays one `canonicalize` (3–6 `stat`
    /// syscalls) instead of M.  Only touched on the interactive hyperlink
    /// path; machine formats never call [`Self::file_url`].  An
    /// `Arc<RwLock<…>>` so the workers of one parallel batch share a single
    /// cache — `canonicalize` runs once per batch per file, not once per
    /// worker per file (uncontended, the lock costs two atomic ops).
    ///
    /// Behind a `OnceLock` so the unhoisted constructor allocates nothing until
    /// a renderer actually asks for a hyperlink URL.
    file_urls: std::sync::OnceLock<FileUrlMap>,
    /// Per-batch scratch buffers reused across every `render_diagnostic_into`
    /// call made through this ctx, so the 13 `SectionScratch` buffers
    /// (`rendered`, `row_buf`, `connector`, `lanes`, `ranges_buf`, …) grow
    /// once on the first section and are reused by every later diagnostic
    /// instead of being dropped and reallocated per render.  Borrowed from a
    /// hoisted [`SharedRenderState`] on the single-diagnostic `emit` path
    /// ([`Self::hoisted`]); owned otherwise.  The render path is
    /// single-threaded per ctx and the borrow lives only for one render; it
    /// touches only this cell, so the `source_index`/`file_urls`/`shared`
    /// borrows the foreign-file path makes stay conflict-free.
    pub(crate) scratch: CtxCell<'a, SectionScratch>,
    /// Optional cross-worker share of line tables for a parallel batch (see
    /// [`SharedSources`]).  `None` on the serial path.
    shared: Option<Arc<SharedSources>>,
    /// Content-addressed tables prebuilt for this batch, consulted *before* the
    /// per-ctx LRU.  The serial path fills it opportunistically once
    /// `Emitter::file_index_cache` holds content keys: an LSP re-publish is the
    /// same file in a *new* source allocation, so all three `(ptr, len)` tiers
    /// miss and the whole file would be rescanned for every publish.
    /// Sorted by `(ptr, len)` at every construction site, so the tier-0 lookup
    /// is `binary_search` instead of a linear `find`.  The emitter's
    /// content-addressed cache grows across LSP publishes, so `P` can reach
    /// hundreds and every `line_index` call would otherwise pay the scan.
    prebuilt: Option<&'a [PreloadedSource]>,
}

/// Retained section scratches, so a parallel batch does not allocate a fresh ~16 KB scratch per
/// worker per batch.
///
/// `SectionScratch` is `!Sync`, so it cannot be a shared field of the batch — the pool gives each
/// worker exclusive ownership instead (take at start, return at the end).  The count matches the
/// largest worker set this process will run (`host_parallelism`, capped), and the byte bound keeps
/// one pathological render from pinning megabytes for the process lifetime.
const SCRATCH_POOL_MAX: usize = 8;

/// A scratch above this retained size is dropped rather than pooled: pooling it would trade one
/// allocation per batch for lifetime retention of a buffer sized by one diagnostic's source excerpt.
const SCRATCH_POOL_RETAIN_BYTES: usize = 256 * 1024;

fn scratch_pool() -> &'static std::sync::Mutex<Vec<SectionScratch>> {
    static POOL: std::sync::OnceLock<std::sync::Mutex<Vec<SectionScratch>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Take a scratch for one parallel worker (the serial path keeps the emitter-hoisted one).
pub(crate) fn take_pooled_scratch() -> SectionScratch {
    scratch_pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_else(SectionScratch::new)
}

/// Return a worker's scratch, emptied, if it is worth retaining.
pub(crate) fn return_pooled_scratch(mut scratch: SectionScratch) {
    scratch.reset();
    if scratch.retained_bytes() > SCRATCH_POOL_RETAIN_BYTES {
        return;
    }
    let mut pool = scratch_pool().lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < SCRATCH_POOL_MAX {
        pool.push(scratch);
    }
}

impl<'a> RenderCtx<'a> {
    /// Build a batch context.  One per batch: the per-source line index is
    /// reused across every `render` call made through this ctx.
    ///
    /// This is the *unhoisted* constructor: it allocates a fresh section scratch
    /// and URL map per ctx.  The hoisted forms (`hoisted`,
    /// `hoisted_with_prebuilt`) are `pub(crate)` because they need the emitter's
    /// `SharedRenderState`; an external caller that renders many diagnostics
    /// should therefore build **one** ctx and render them all through it rather
    /// than calling this per diagnostic.
    pub fn new(opts: &'a DiagOpts, uri: Option<&'a str>) -> Self {
        // The single chokepoint every renderer passes through.  `detect()` clamps and `Default` is
        // safe, but a struct-literal `DiagOpts` skips `clamp_layout`; the consumers that do
        // arithmetic *before* re-clamping (the `display_col` slot key, the wrap budget) would then
        // see an out-of-model value.  Debug-only, three integer compares.
        opts.debug_validate();
        Self {
            opts,
            uri,
            lru_trust: LruTrust::Verify,
            source_index: RefCell::new(SmallVec::new()),
            line_columns: RefCell::new([const { None }; LINE_COLUMNS_SLOTS]),
            line_cache: None,
            // Lazily allocated on the first hyperlink render: machine-format batches never
            // touch `file_url`, and the old `Arc::default()` paid one allocation per ctx.
            file_urls: std::sync::OnceLock::new(),
            scratch: CtxCell::owned(SectionScratch::new()),
            shared: None,
            prebuilt: None,
        }
    }

    /// Build a batch ctx whose `file://` URL cache and section scratch are
    /// hoisted into `shared` and survive across calls — the single-diagnostic
    /// [`crate::diagnostics::emitter::Emitter::emit`] path, which would
    /// otherwise pay a fresh 16 KB scratch allocation and a full
    /// `canonicalize` per diagnostic.  The per-source line-index LRU stays
    /// per-call on purpose: its `(ptr, len)` keys are only valid while the
    /// sources are alive, and a batch ctx is dropped with its batch.
    pub(crate) fn hoisted(
        opts: &'a DiagOpts,
        uri: Option<&'a str>,
        shared: &'a SharedRenderState,
    ) -> Self {
        // The production emit paths build their ctx here (not through `new`), so the model
        // validation has to be applied at every constructor: a struct-literal `DiagOpts` skips
        // `clamp_layout`, and these are exactly the paths whose consumers do arithmetic before
        // re-clamping.  Debug-only, three integer compares.
        opts.debug_validate();
        Self {
            opts,
            uri,
            lru_trust: LruTrust::BatchVerified,
            source_index: RefCell::new(SmallVec::new()),
            line_columns: RefCell::new([const { None }; LINE_COLUMNS_SLOTS]),
            line_cache: Some(&shared.line_cache),
            file_urls: std::sync::OnceLock::from(Arc::clone(&shared.file_urls)),
            scratch: CtxCell::borrowed(&shared.scratch),
            shared: None,
            prebuilt: None,
        }
    }

    /// [`Self::hoisted`] plus the content-addressed line tables `Emitter`
    /// prebuilt for this batch (see the `prebuilt` field).  Byte output is
    /// unaffected: the tables are exactly what `LineIndex::new` would build.
    pub(crate) fn hoisted_with_prebuilt(
        opts: &'a DiagOpts,
        uri: Option<&'a str>,
        shared: &'a SharedRenderState,
        prebuilt: &'a [PreloadedSource],
    ) -> Self {
        debug_assert_prebuilt_sorted(prebuilt);
        // Same model validation as `new`/`hoisted`: this is the serial batch path's constructor.
        opts.debug_validate();
        Self {
            opts,
            uri,
            lru_trust: LruTrust::BatchVerified,
            source_index: RefCell::new(SmallVec::new()),
            line_columns: RefCell::new([const { None }; LINE_COLUMNS_SLOTS]),
            line_cache: Some(&shared.line_cache),
            file_urls: std::sync::OnceLock::from(Arc::clone(&shared.file_urls)),
            scratch: CtxCell::borrowed(&shared.scratch),
            shared: None,
            prebuilt: Some(prebuilt),
        }
    }

    /// Display column of `byte_in_line` inside `line` (whose 0-based line number
    /// is `line_no`), sharing one [`LineColumns`] table per `(line, tab width)`
    /// for the whole batch.
    ///
    /// Table construction is currently infallible ([`LineColumns::new`] always
    /// returns a table); the single call site below is the seam where a future
    /// line representation that declines would plug in.  (This used to document a
    /// fallback that does not exist.)
    pub(crate) fn display_col_in_line(
        &self,
        line: &str,
        line_no: usize,
        byte_in_line: usize,
        tab_width: usize,
    ) -> usize {
        // The key must include *which* line, not merely its number.  A batch ctx
        // renders diagnostics over several files, so "line 5" of file A and
        // "line 5" of file B used to hit the same slot and the second one got the
        // first one's tab-expanded columns — silent, user-visible wrong headers.
        // `(ptr, len)` of the line slice identifies the buffer (all sources are
        // alive for the batch, the same invariant `line_index` already relies on),
        // and a re-published file gets a new allocation, hence a new pointer.
        let line_ptr = line.as_ptr() as usize;
        let line_len = line.len();
        // An empty line has no columns to compute, and distinct *literal* empty
        // slices share one static pointer — so the cache would be pure overhead
        // here and would alias two different files' blank lines whenever
        // `line_no` and `tab_width` agree.
        if line.is_empty() {
            return 0;
        }
        let mut slots = self.line_columns.borrow_mut();
        let slot_idx = line_columns_slot(line_ptr, line_no);
        if let Some((p, l, no, tab, cols)) = slots[slot_idx].as_ref()
            && *p == line_ptr
            && *l == line_len
            && *no == line_no
            && *tab == tab_width
        {
            return cols.display(byte_in_line);
        }
        let cols = crate::diagnostics::glyph::LineColumns::new(line, tab_width);
        let col = cols.display(byte_in_line);
        slots[slot_idx] = Some((line_ptr, line_len, line_no, tab_width, cols));
        col
    }

    /// The line index for `source`, built at most once per source per batch.
    ///
    /// The returned index borrows only `source`, so callers can hold it for
    /// the duration of a render without borrowing the ctx.
    /// The per-ctx LRU lookup, with its debug ABA tripwire and MRU promotion.
    ///
    /// Extracted so [`Self::line_index`] can consult it *first* and the other tiers can share
    /// one implementation: the inline copy that lived after tier 0 was both unreachable for
    /// prebuilt sources and a second place for the tripwire to drift.
    /// Debug tripwire for a cached table's content, checked where it *enters* the LRU.
    ///
    /// The hit path is once per diagnostic per render, and re-hashing there was an O(64-window) scan
    /// per diagnostic in debug suites — the same per-call shape `debug_assert_prebuilt_sorted` moved
    /// to its construction sites.  Every insertion below is content-verified (tier-0 fingerprint,
    /// shared-tier check, stable-tier text compare, or `SharedSourceTables::of` from this source), so
    /// one check at insertion covers every later hit.
    #[cfg(debug_assertions)]
    fn debug_assert_tables_fingerprint(tables: &SharedSourceTables, expected: Fingerprint) {
        // Takes the value the caller already content-verified.  Recomputing `source_fingerprint`
        // here paid an up-to-64-window scan per insertion for a comparison the caller could make
        // for free, and it contradicted the module's own "one content, one fingerprint" rule.
        debug_assert_eq!(
            tables.fingerprint(),
            expected,
            "(ptr,len) collision — line table belongs to a different source"
        );
    }

    fn lru_tables(&self, source: &str) -> Option<SharedSourceTables> {
        let ptr = source.as_ptr() as usize;
        let len = source.len();
        let mut cache = self.source_index.borrow_mut();
        let pos = cache
            .iter()
            .position(|c| c.ptr == ptr && c.tables.len() == len)?;
        // Debug ABA tripwire: see `debug_assert_tables_fingerprint` — the check runs at insertion,
        // not once per hit (a hit is the hot path).  `0` is the "unknown" sentinel `preload` sets for
        // tables built without source text; it is refused at every insertion site.
        // LRU: promote the hit to MRU so it survives eviction longest.  `rotate_right(1)` on
        // `[0..=pos]` is exactly "move `pos` to the front, shift `[0, pos)` right", i.e. what
        // `remove(pos) + insert(0, …)` did with half the moves: for the alternating-two-files
        // pattern this cache exists for, the hit sits at `pos == 1` and the promotion is one swap
        // instead of ~16 struct moves.
        // It is NOT `swap(0, pos)` (tried, WRONG for this policy): a hit on the tail would swap the
        // newest entry into the tail, so the next miss evicts the newest table while older ones
        // stay resident.
        if pos > 0 {
            cache[..=pos].rotate_right(1);
        }
        // Public `RenderCtx::new` can be reused after a caller frees and reallocates a source at
        // the same `(ptr, len)`, so it verifies content on every hit.  Batch-internal contexts
        // (`BatchVerified`) verify once at insertion and skip the per-diagnostic re-hash in
        // release; debug builds keep the tripwire everywhere.
        if self.lru_trust == LruTrust::Verify || cfg!(debug_assertions) {
            if cache[0].tables.fingerprint()
                != crate::diagnostics::render::source_fingerprint(source)
            {
                debug_assert!(
                    self.lru_trust == LruTrust::Verify,
                    "(ptr, len) ABA in a batch-verified LRU: the entry belongs to a different source"
                );
                cache.remove(0);
                return None;
            }
        }
        Some(cache[0].tables.clone())
    }

    pub(crate) fn line_index<'s>(&self, source: &'s str) -> LineIndex<'s> {
        let ptr = source.as_ptr() as usize;
        let len = source.len();
        // Tier 0: tables prebuilt from the content-addressed cache.  The pair is
        // exact for this batch — the prebuild recorded the pointer of the very
        // source string being rendered — *provided* the prebuilt list is this
        // batch's.  It is cross-batch data keyed by pointer, so a stale list can
        // see an address the allocator recycled for a different source; that is
        // the "wrong line numbers, no crash" failure mode this cache stack is
        // built to exclude.
        //
        // The fingerprint is therefore verified in **every** profile, not only
        // under `debug_assertions`: up to 64 windows (~512 sampled bytes) plus the length against
        // an avoided O(source_len) rescan.  A mismatch is treated as a miss (the
        // LRU/shared/rebuild path is always correct).
        //
        // The old condition also accepted `e.fingerprint == 0`, the "unknown"
        // sentinel `preload_line_index` documents for tables built without source
        // text.  That bypass voided this tier's central invariant: a recycled
        // allocation at the same `(ptr, len)` behind a sentinel entry returned
        // silently wrong line numbers in release.  Every *prebuilt* entry is built
        // from the source text (`source_fingerprint(source)` at the construction
        // sites), so a sentinel here is a producer bug: loud in debug, a miss
        // (never wrong output) in release.
        // Sortedness is a documented construction invariant, checked where `prebuilt` is
        // installed (`hoisted_with_prebuilt`, `for_parallel_worker`) rather than on every call:
        // the per-call form was an O(P) scan per diagnostic in debug suites.
        // The per-ctx LRU is consulted **first**, and that ordering is the point: tier 0
        // intercepts on *every* call for a prebuilt source, so with tier 0 ahead of it the LRU
        // hit path was unreachable for exactly those sources — the tier-0 backfill below ran per
        // render and could never produce a hit, each render re-paid the binary search + the
        // release-mode fingerprint + two `Arc` clones, and the worker preload's slots for prebuilt
        // sources were shadowed and never read.  The backfill's own comment states this design
        // ("an LRU hit skips the *tier-0* fingerprint"); the code did the opposite.  Note that
        // `from_shared` still fingerprints every hit as the ABA backstop — the saving here is
        // the tier-0 binary search and its compare, and now the fingerprint too: the LRU entry was
        // content-verified at insertion and this `RenderCtx` is batch-scoped, so
        // `from_shared_trusted` keeps the O(1) structural checks and the debug tripwire in
        // `lru_tables` but skips the re-hash (see its doc).
        //
        // Trusting the LRU here extends the same batch-scoped-liveness argument every other
        // backfill already relies on (shared/stable/rebuild entries), and tier 0's fingerprint
        // still runs on the first render of each batch — the LRU-cold moment where a stale
        // cross-batch pointer is possible.
        if let Some(tables) = self.lru_tables(source) {
            return LineIndex::from_shared_trusted(source, tables);
        }
        // One fingerprint for the tier-0 verification and the cold path below: on a *mismatch*
        // (the cross-batch recycled-pointer shape) the old chain computed it here and again at
        // `source_fp`, contradicting this module's "one content, one fingerprint" note.  It is
        // computed inside the arm, so a source with no prebuilt entry (the common serial path)
        // still pays nothing.
        let mut tier0_fp: Option<Fingerprint> = None;
        let tier0_hit = if let Some(prebuilt) = self.prebuilt {
            // `partition_point`, not `binary_search_by_key`: a duplicate `(ptr, len)` can exist
            // (a stale cross-batch entry beside the fresh one), and `binary_search` returns an
            // arbitrary member of the equal range.  If it returned the stale one, the tier missed
            // a correct entry that is also present.  The equal range is 0 or 1 long in practice,
            // so the scan is O(1) average.
            let key = (ptr, len);
            let lo = prebuilt.partition_point(|e| (e.ptr, e.tables.len()) < key);
            // One search, then a forward scan while the key stays equal.  The equal range is 0 or 1
            // long in practice, so this is O(1) and drops the second `partition_point` — two
            // searches over the same traversal, which this module's "one content, one traversal"
            // rule forbids.
            let hi = lo
                + prebuilt[lo..]
                    .iter()
                    .take_while(|e| (e.ptr, e.tables.len()) == key)
                    .count();
            if lo == hi {
                None
            } else {
                let fp = source_fingerprint(source);
                tier0_fp = Some(fp);
                prebuilt[lo..hi]
                    .iter()
                    .find(|e| e.tables.fingerprint() == fp)
                    .map(|e| (e, fp))
            }
        } else {
            None
        };
        if let Some((e, fp)) = tier0_hit {
            // Backfill the per-ctx LRU: without this every render re-pays the
            // tier-0 `find` plus the release-mode fingerprint.  An LRU hit is an O(CACHE_SLOTS)
            // scan that skips the tier-0 fingerprint and the re-hash (`from_shared_trusted`); the
            // entry is already content-verified here, so the LRU's debug tripwire invariant holds.
            {
                let mut cache = self.source_index.borrow_mut();
                // No remove branch: every backfill arm is reachable only after `lru_tables`
                // returned `None`, which *is* "no `(ptr, len)` entry exists".  The old
                // `if let Some(pos) = … { remove }` could never fire and implied the opposite,
                // mis-teaching the tiering to the next reader.
                if cache.len() >= CACHE_SLOTS {
                    cache.pop();
                }
                #[cfg(debug_assertions)]
                Self::debug_assert_tables_fingerprint(&e.tables, fp);
                cache.insert(
                    0,
                    CachedSourceIndex {
                        ptr,
                        tables: e.tables.clone(),
                    },
                );
            }
            return LineIndex::from_shared_with_fp(source, e.tables.clone(), fp);
        }
        // (The per-ctx LRU was consulted at the top of this function; reaching here means it
        // missed, so there is nothing left to check.)
        // Cross-worker share: a hit means some other worker (or the main
        // thread's prebuild) already paid the O(source_len) scan.  Backfill
        // the local LRU with the shared entry, so subsequent renders of the
        // same source stop taking the shared `RwLock` read — with more than
        // `CACHE_SLOTS` distinct sources per worker this is the difference
        // between one lock acquisition per source and one per render.
        //
        // One fingerprint for the shared-tier verification and both cold-path inserts; reused from the
        // tier-0 mismatch above when that arm already paid for it.  When the shared tier was
        // present and the stable tier disabled, the cold path used to compute it a second time
        // (here and at `rebuilt_fingerprint`), contradicting this module's own "one content, one
        // fingerprint" note.  Reached only after every hit tier returned, so a warm lookup pays
        // nothing.
        // Whether the stable tier runs for this source.  Bound here (it used to be restated as
        // two textually independent checks further down) because the fingerprint computation is
        // now gated on it.
        let stable_enabled = self.line_cache.is_some() && len <= STABLE_CACHE_MAX_SOURCE;
        // One fingerprint for the tiers that actually verify it: the tier-0/shared checks, the
        // stable tier's memcmp prefilter, and the debug tripwire.  A plain serial ctx in release
        // uses `from_shared_trusted` for its LRU hits and never reads the value, so it stores the
        // `0` sentinel instead of hashing 512 bytes for nothing (`preload_line_index` and
        // `from_entries` already refuse that sentinel, and debug builds always take the
        // `cfg!(debug_assertions)` arm so their tripwire keeps a real value).
        let need_fp =
            tier0_fp.is_some() || self.shared.is_some() || stable_enabled || cfg!(debug_assertions);
        let source_fp: Option<Fingerprint> = if need_fp {
            Some(tier0_fp.unwrap_or_else(|| source_fingerprint(source)))
        } else {
            None
        };
        if let (Some(shared), Some(fp)) = (&self.shared, source_fp) {
            // Poison is impossible-in-practice and harmless here: the guard
            // only ever spans infallible map operations, so a poisoned map's
            // contents are still valid.  Recovering instead of `expect` keeps
            // one panicking render from wedging the emitter for the rest of
            // the process.
            if let Some(e) = shared
                .map
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&SourceKey { ptr, len })
            {
                // The fingerprint is verified before the entry is trusted.  Passing the
                // *source's own* fingerprint here (as this path used to) made
                // `from_shared`'s release-mode check compare the source against itself — a
                // tautology — and stored that same value in the LRU, so every later
                // `lru_tables` tripwire on the entry was equally vacuous.  A mismatch is a
                // producer bug (the batch-liveness invariant was violated); it must degrade
                // to a fresh scan, never to wrong line numbers.
                let _ = fp;
                debug_assert_eq!(
                    e.fingerprint(),
                    fp,
                    "SharedSources entry belongs to a different source — \
                     batch-scoped lifetime violated"
                );
                if e.fingerprint() == fp {
                    let mut cache = self.source_index.borrow_mut();
                    if cache.len() >= CACHE_SLOTS {
                        cache.pop();
                    }
                    #[cfg(debug_assertions)]
                    Self::debug_assert_tables_fingerprint(e, fp);
                    // Insert first, then build the returned index from the cached entry.  Counting
                    // both orderings shows the same clone cost either way; the ordering is kept
                    // because building from the cache entry keeps the borrow scope in one place.
                    // Storing the entry's own tables keeps the LRU tripwire live.
                    cache.insert(
                        0,
                        CachedSourceIndex {
                            ptr,
                            tables: e.clone(),
                        },
                    );
                    let cached = &cache[0];
                    return LineIndex::from_shared_with_fp(
                        source,
                        cached.tables.clone(),
                        cached.tables.fingerprint(),
                    );
                }
            }
        }
        // One fingerprint for the whole cold path: the stable-tier check below and the rebuild's
        // stable-cache insert both need it, and computing it at each site contradicted this
        // module's own "one content, one fingerprint" note.  Gated on the tier actually being
        // enabled so a cache-less ctx pays nothing.
        // Bound once: the rebuild's stable-cache insert below used to re-state this condition as
        // two textually independent checks and then `expect` the fingerprint.  They agreed by
        // copy-edit, and the failure mode was a *release panic inside the render path* if either
        // side was ever tightened — the exact class this subsystem's containment policy forbids.
        // Bound once above; this is the same gate the fingerprint computation used.
        let cold_fingerprint = if stable_enabled { source_fp } else { None };
        if let Some(fingerprint) = cold_fingerprint {
            if let Some(cache_ref) = self.line_cache {
                let mut cache = cache_ref.borrow_mut();
                if let Some(pos) = cache.iter().position(|entry| {
                    entry.tables.fingerprint() == fingerprint
                        && entry.text.len() == len
                        && entry.text == source
                }) {
                    if pos > 0 {
                        // Same promotion as the per-ctx LRU: rotate, never `swap` (see `lru_tables`).
                        cache[..=pos].rotate_right(1);
                    }
                    let tables = cache[0].tables.clone();
                    drop(cache);
                    // Backfill the per-ctx LRU.  Scope, stated correctly: this
                    // saves the whole tier walk (including the O(len)
                    // `entry.text == source` memcmp, up to 512 KB) for **later
                    // renders through this same ctx** — i.e. multi-diagnostic
                    // batches.  On the single-emit path the ctx is fresh per call,
                    // so the backfill saves nothing there and each emit re-pays the
                    // memcmp; that floor is what `perf_line_index_lookup_tiers`
                    // measures, and the comment used to imply the backfill helped
                    // the per-call case too.  The entry is content-verified above,
                    // so the LRU tripwire invariant holds.
                    {
                        let mut lru = self.source_index.borrow_mut();
                        // Same reachability argument as the tier-0 backfill above: `lru_tables`
                        // returned `None`, so there is no entry to remove.
                        if lru.len() >= CACHE_SLOTS {
                            lru.pop();
                        }
                        #[cfg(debug_assertions)]
                        Self::debug_assert_tables_fingerprint(&tables, fingerprint);
                        lru.insert(
                            0,
                            CachedSourceIndex {
                                ptr,
                                tables: tables.clone(),
                            },
                        );
                    }
                    return LineIndex::from_shared_with_fp(
                        source,
                        tables,
                        // The fingerprint is already computed and content-verified above
                        // (`entry.tables.fingerprint() == fingerprint` && `entry.text == source`).
                        // Calling `from_shared` here re-derived it, contradicting the
                        // "one content, one fingerprint" invariant this function documents.
                        fingerprint,
                    );
                }
            }
        }
        let idx = LineIndex::new(source);
        // Publish to the cross-worker share (if any) before the LRU insert so
        // a worker rendering a 5th+ distinct source still shares its scan.
        // The losing racer must use the winner's Arcs; keeping its own would
        // retain a second full `starts`/prefix table until LRU eviction.
        // Debug builds used to hash the same source twice (once for the LRU entry,
        // once for the shared one); one up-to-64-byte fingerprint per rebuild makes
        // "one content, one fingerprint" locally obvious.
        let rebuilt_fingerprint = source_fp;
        let shared_and_fp = self.shared.as_ref().zip(rebuilt_fingerprint);
        let shared_entry = if let Some((shared, rebuilt_fp)) = shared_and_fp {
            let mut map = shared.map.write().unwrap_or_else(|e| e.into_inner());
            let key = SourceKey { ptr, len };
            // A **mismatched** entry is the one case where reusing the existing table is
            // wrong: the shared tier above rejected it, so adopting its `starts` here would
            // tag a foreign table with this rebuild's fingerprint — and every later LRU hit on
            // that entry would then pass the release guard and render the wrong lines.  Replace
            // it.  A matching entry is kept so a losing racer still adopts the winner's `Arc`s
            // (the memory argument in the comment above).
            let fresh = || SharedSourceTables::of(&idx);
            // One probe: an occupied entry with a matching fingerprint is adopted (a losing racer
            // still uses the winner's `Arc`s), a mismatched one is replaced, and a vacant one is
            // inserted.  The old get → insert → entry shape probed up to three times and kept two
            // branches agreeing about what "mismatch" means.
            let e = match map.entry(key) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    if e.get().fingerprint() != rebuilt_fp {
                        e.insert(fresh());
                    }
                    e.into_mut()
                }
                std::collections::hash_map::Entry::Vacant(e) => e.insert(fresh()),
            };
            e.clone()
        } else {
            SharedSourceTables::of(&idx)
        };
        let mut cache = self.source_index.borrow_mut();
        // Full: evict the LRU slot (the tail) to keep the cache bounded.
        if cache.len() >= CACHE_SLOTS {
            cache.pop();
        }
        // No tripwire here: the entry API above *is* the proof — an occupied entry whose fingerprint
        // differs is replaced, so `shared_entry.fingerprint() == rebuilt_fingerprint` holds by
        // construction and re-checking it only compared a value against itself.
        cache.insert(
            0,
            CachedSourceIndex {
                ptr,
                tables: shared_entry.clone(),
            },
        );
        // Same single gate as the read above — `cold_fingerprint.is_some()` **is**
        // `stable_enabled`, so this destructuring cannot miss and needs no `expect`.
        if let (Some(fingerprint), Some(cache_ref)) = (cold_fingerprint, self.line_cache) {
            {
                let mut cache = cache_ref.borrow_mut();
                if cache.len() >= CACHE_SLOTS {
                    cache.pop();
                }
                cache.insert(
                    0,
                    StableSourceIndex {
                        text: source.to_owned(),
                        tables: shared_entry,
                    },
                );
            }
        }
        idx
    }

    /// Attach the cross-worker line-table share for a parallel batch (see
    /// [`SharedSources`]).  After this, [`Self::line_index`] consults the
    /// shared map before building, and publishes anything it builds itself.
    pub(crate) fn set_shared_sources(&mut self, shared: Arc<SharedSources>) {
        self.shared = Some(shared);
    }

    /// One-shot constructor for a parallel worker context, wiring the shared
    /// line tables, the shared URL cache, and the preloaded LRU in a single
    /// call.  This exists so the three `set_*`/`preload` steps cannot be
    /// forgotten independently — a worker that got `set_shared_sources` but
    /// not `set_file_urls` still compiles and runs, it just silently pays a
    /// `canonicalize` per file (the failure mode that already fired once).
    pub(crate) fn for_parallel_worker(
        opts: &'a DiagOpts,
        uri: Option<&'a str>,
        shared_sources: Arc<SharedSources>,
        file_urls: FileUrlMap,
        preload: &[PreloadedSource],
        // The batch's content-addressed tables, sorted by `(ptr, len)` — the key the
        // tier-0 `binary_search` uses.  This used to be built and sorted by
        // `prebuild_sources` and then **never read** (only the 4-slot preload reached a
        // worker), so every worker's first touch of a source paid the `SharedSources`
        // RwLock plus a hash probe for a table the emitter already had.
        prebuilt: &'a [PreloadedSource],
        // A scratch from the process pool (`take_pooled_scratch`): the worker reuses the capacities a
        // previous batch's render grew instead of allocating a fresh set per batch.  The fresh one
        // `Self::new` built is empty (it allocates lazily), so replacing it is free.
        scratch: SectionScratch,
    ) -> Self {
        let mut cx = Self::new(opts, uri);
        cx.lru_trust = LruTrust::BatchVerified;
        cx.scratch = CtxCell::owned(scratch);
        cx.set_shared_sources(shared_sources);
        cx.set_file_urls(file_urls);
        // Validate the prebuild producer before seeding anything from it: a debug failure should be
        // attributed to `prebuild_sources`, not to the preload that happens to read the same
        // slices.
        debug_assert_prebuilt_sorted(prebuilt);
        // Both `preload` and `prebuilt` are installed before any render, and `line_index`
        // consults the per-ctx LRU *first*.  Their relative install order is therefore immaterial:
        // the seeded entries shadow the tier-0 entries by design (the LRU hit short-circuits the
        // tier-0 search).  `preload` and `prebuilt` may name the same sources — the LRU entry
        // shadows the tier-0 entry for the batch lifetime, which is the intended overlap.
        cx.preload_line_index(preload);
        cx.prebuilt = Some(prebuilt);
        cx
    }

    /// Hand the owned scratch back to the pool (the borrowed/hoisted shape owns nothing).
    ///
    /// Called once per worker at the end of its loop; the returned scratch is emptied before pooling,
    /// so no diagnostic's bytes can reach the next batch.
    pub(crate) fn recycle_scratch(self) -> Option<SectionScratch> {
        self.scratch.into_owned()
    }

    /// Replace the `file://` URL cache with a caller-supplied (shared) map —
    /// used by the parallel render path so all workers share one
    /// `canonicalize` per file per batch.
    pub(crate) fn set_file_urls(&mut self, urls: FileUrlMap) {
        self.file_urls = std::sync::OnceLock::from(urls);
    }

    /// Seed the cache with pre-built line tables, keyed by source identity
    /// like the LRU above.
    ///
    /// Used by the parallel render path: the *same* source is scanned once
    /// in the main thread and every worker then injects the shared
    /// `Arc<[u32]>` line-start table instead of each re-running the
    /// O(source_len) SWAR scan.  Each entry also shares one `char_prefixes`
    /// map (the hint is an `AtomicUsize` and a racy store can only cost a
    /// re-anchor, never a wrong answer), so a non-ASCII source's per-line
    /// sparse tables are built once per *batch*, not once per thread.
    /// Entries are inserted MRU-first from the tail of `entries`
    /// so the caller can pass its list in natural order.
    ///
    /// Order matters for hit rate: the seeded slots are the first `entries`, so a
    /// `reverse_errors` batch should pass its list in **render** order.  At most
    /// `PRELOAD_SLOTS` entries are consumed, heaviest-first, and `entries[0]` lands in the MRU slot
    /// while the tail of the list is evicted first once the slots fill.
    ///
    /// (This paragraph used to describe the *stable* tier — text retention above
    /// `STABLE_CACHE_MAX_SOURCE`, which is `line_cache`'s policy, not this preload's — and its
    /// preceding sentence was cut off mid-thought.  The preload seeds shared `Arc` tables; it
    /// stores no text and has no size policy of its own.)
    ///
    /// The first renders miss and backfill from the shared map.  `&mut self`
    /// (not `&self`) makes a mid-batch reseed a compile error — the pop-tail
    /// eviction below is live, so reseeding between renders would silently
    /// evict warm tables.
    pub(crate) fn preload_line_index(&mut self, entries: &[PreloadedSource]) {
        // The documented coupling (`PRELOAD_SLOTS <= CACHE_SLOTS`, excess inserts
        // would evict each other) is now executed: without this, an emitter
        // passing more than the seeded slots loses the tail entries silently.
        debug_assert!(
            entries.len() <= PRELOAD_SLOTS,
            "preload passed {} entries but only {PRELOAD_SLOTS} seeded slots exist — \
             the tail would be evicted before the first render",
            entries.len()
        );
        // Deterministic in *release* too: the assert above is debug-only, so a
        // caller passing more entries silently seeded the first slots and evicted
        // the tail mid-loop — the exact failure the message names.
        let entries = &entries[..entries.len().min(PRELOAD_SLOTS)];
        let mut cache = self.source_index.borrow_mut();
        for e in entries.iter().rev() {
            if cache.len() >= CACHE_SLOTS {
                cache.pop();
            }
            cache.insert(
                0,
                CachedSourceIndex {
                    ptr: e.ptr,
                    tables: e.tables.clone(),
                },
            );
        }
    }

    /// The `file://` URL for `name`, cached per batch so a batch of M
    /// diagnostics over one file pays one `canonicalize` instead of M.
    ///
    /// Callers gate this on `use_color && supports_hyperlinks() &&
    /// is_real_file_name(name)`; the cache itself is unconditional so the
    /// hit/miss logic stays here and the caller stays mechanical.
    /// The key is the *caller's spelling*, verbatim.  `src/lib.rs` and
    /// `./src/lib.rs` are therefore two entries and two `canonicalize` calls; the
    /// cache assumes a batch reports paths in a consistent form (the compiler
    /// does — it renders `SourceFile` names).  Normalizing here would cost a
    /// comparison on every lookup to save one syscall in a case that does not
    /// occur in-tree.
    pub(crate) fn file_url(&self, name: &str) -> Arc<str> {
        // One `OnceLock` per name.  The read lock covers the hit path and
        // the write lock is held only to obtain/insert the slot, never across
        // `canonicalize`; the per-name `OnceLock` serializes the expensive
        // syscall so a batch with W workers and F files pays F calls, not W·F.
        let file_urls = self.file_urls.get_or_init(Arc::default);
        let slot = {
            let map = file_urls.read().unwrap_or_else(|e| e.into_inner());
            map.get(name).map(Arc::clone)
        };
        let slot = match slot {
            Some(slot) => slot,
            None => {
                let mut map = file_urls.write().unwrap_or_else(|e| e.into_inner());
                // Double-checked locking: a racing worker may have inserted the slot between
                // the read-lock miss and here, and this re-check is what keeps the miss path
                // from building and dropping a key `String` for a slot that now exists — the
                // `else` branch below is the only place that allocates one.
                //
                // The map is keyed by the *verbatim* spelling.  It is bounded: at `FILE_URL_MAP_MAX` the
                // insert below evicts one arbitrary entry (O(1), no write lock on the hit path), so
                // a producer that mints a distinct spelling per diagnostic loses an occasional
                // cached URL instead of growing without bound.
                if let Some(slot) = map.get(name) {
                    Arc::clone(slot)
                } else if map.len() >= FILE_URL_MAP_MAX {
                    // At the bound, evict ONE entry instead of refusing to insert: refusing made
                    // every new spelling pay a `canonicalize` (3–6 `stat` calls) on every render
                    // for the rest of the process — an O(renders × filesystem) cliff, not the
                    // "correct output, slower" the doc claimed.  Evicting an arbitrary entry is
                    // O(1) and keeps the map bounded; exact LRU would need a write lock on the
                    // hit path, which costs more than it saves here.  The debug assert below stays
                    // as the producer-bug signal.
                    // Evict BEFORE the tripwire: the assert panics while holding this write lock,
                    // which poisons it, and the only reason the map stays usable is the
                    // `unwrap_or_else(|e| e.into_inner())` on every acquisition in this function.
                    // Evicting first means a debug build also leaves the map trimmed, so the
                    // recovery path is the same in debug and release.  Capture the PRE-eviction
                    // size for the message: reporting `map.len()` after the removal printed
                    // `FILE_URL_MAP_MAX - 1` while claiming the map "grew past" the bound, i.e. a
                    // diagnostic about the diagnostics system that contradicted itself.
                    let grew_to = map.len();
                    if let Some(victim) = map.keys().next().cloned() {
                        map.remove(&victim);
                    }
                    debug_assert!(
                        false,
                        "file_url map grew past a sane session bound ({} entries): a producer is \
                         minting distinct path spellings per render",
                        grew_to
                    );
                    Arc::clone(map.entry(name.to_string()).or_default())
                } else {
                    Arc::clone(map.entry(name.to_string()).or_default())
                }
            }
        };
        Arc::clone(slot.get_or_init(|| path_to_file_url(std::path::Path::new(name))))
    }
}

/// Hard bound on the verbatim-spelling `file://` URL map (see `RenderCtx::file_url`).
///
/// ~200 B per entry, so the cap is a ~20 MB worst case for a structure whose growth is documented
/// as acceptable-but-pathological.  Above it one entry is evicted per insert — O(1), and the hit
/// path keeps its read lock — so a pathological producer pays an occasional re-`canonicalize`
/// instead of either unbounded growth or a permanent per-render `canonicalize` cliff.  Debug
/// builds still report the producer bug via the `debug_assert` in `file_url`.
const FILE_URL_MAP_MAX: usize = 100_000;

/// Long-lived render state an [`crate::diagnostics::emitter::Emitter`] hoists
/// out of its per-call [`RenderCtx`]s: the `file://` URL cache and the
/// section scratch.  Both are keyed by / sized for content that stays valid
/// across calls (a name→URL mapping; grow-once buffers), unlike the
/// per-source line-index LRU whose `(ptr, len)` keys are only sound while
/// the sources are alive — that one stays per-batch.
pub struct SharedRenderState {
    pub(crate) file_urls: FileUrlMap,
    pub(crate) scratch: RefCell<SectionScratch>,
    /// Content-verified line tables that survive across `emit` calls.  Bounded
    /// by `CACHE_SLOTS`; entries over `STABLE_CACHE_MAX_SOURCE` are not copied.
    pub(crate) line_cache: RefCell<SmallVec<[StableSourceIndex; CACHE_SLOTS]>>,
    /// Grow-once scratch buffer for the single-diagnostic [`Emitter::emit`]
    /// path: the rendered text is copied into the sink and dropped, so one
    /// reused `String` avoids a heap allocation/free per diagnostic in an
    /// LSP-style re-emit loop.  Cleared before each render.
    pub(crate) render_buf: RefCell<String>,
}

// ── Auto-trait contract pin ────────────────────────────────────────────
// `SharedRenderState` is hoisted, *per-emitter* render state: the file:// URL
// map plus the grow-once section scratch, the cross-emit line cache, and the
// reused render buffer.  The last three are `RefCell` — lock-free interior
// mutability that is only sound single-threaded, and the reentrancy guard in
// `SharedRenderState::with_render_buf` (a `try_borrow_mut` that falls back to
// a fresh `String` on a re-entrant emit through the *same* emitter) depends on
// that.  Cross-worker sharing is done through the emitter's own locks and the
// pool's shared `Mutex` slots, NOT by sharing this struct.  Pin it `!Sync` so
// a refactor that swaps these `RefCell`s for locks — silently making the state
// shareable across threads — fails the build here, at the contract site, and
// forces a review of the reentrancy model (mirrors the guard `!Send` pins in
// `hir/query/ticket.rs`).
static_assertions::assert_not_impl_all!(SharedRenderState: Sync);

impl SharedRenderState {
    /// Run `f` with the hoisted render buffer, falling back to a fresh `String` if it is already
    /// borrowed.
    ///
    /// The borrow is held across `render_into`, so a panic hook (or a `Display` impl) that emits a
    /// diagnostic through the **same** emitter while unwinding would re-enter
    /// `RefCell::borrow_mut` and panic inside panic handling → process abort.  `sink.rs` documents
    /// the same reentrancy shape and `CtxCell::borrow_mut` already uses `try_borrow_mut` for it;
    /// `render_buf` was the last shared cell without the guard, and the producer's own policy says
    /// "a fallback for the fallback must be total".  The fallback pays one allocation on the
    /// pathological path only.
    pub(crate) fn with_render_buf<R>(&self, f: impl FnOnce(&mut String) -> R) -> R {
        match self.render_buf.try_borrow_mut() {
            Ok(mut buf) => {
                buf.clear();
                f(&mut buf)
            }
            Err(_) => {
                let mut fresh = String::new();
                f(&mut fresh)
            }
        }
    }

    pub(crate) fn new() -> Self {
        Self {
            file_urls: Arc::default(),
            scratch: RefCell::new(SectionScratch::new()),
            line_cache: RefCell::new(SmallVec::new()),
            render_buf: RefCell::new(String::new()),
        }
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// The slot index must depend on **both** coordinates.
    ///
    /// Version 1 keyed on `line_no & 3`, so two files' line 5 shared one slot; the key comparison in
    /// `display_col_in_line` kept the *answers* right, but the 4-way cache degenerated to 1-way for
    /// exactly the multi-file batch it exists for.  Pinned on synthetic integers — the function
    /// consumes integers only, so this is exact and cannot flake on allocator addresses.
    #[test]
    fn line_columns_slot_mixes_both_coordinates() {
        let p = super::line_columns_slot;
        // Consecutive line numbers of one source never share a slot (the `^` keeps them distinct,
        // which is what stops a one-file walk from evicting itself).
        for base in [0x1000usize, 0x1010, 0x1040, 0x2000, 0x7fff_ffff] {
            for no in [0usize, 1, 5, 9, 12345] {
                assert_ne!(p(base, no), p(base, no + 1), "base {base:#x} line {no}");
            }
        }
        // The old `mixed ^ line_no` fed only `line_no`'s low two bits into the `& 3` mask, so
        // lines four apart collided as a class — the shape that degraded this cache to 1-way on
        // a file with three locators on one long line.
        for base in [0x1000usize, 0x1010, 0x1040, 0x2000, 0x7fff_ffff] {
            for no in [0usize, 1, 2, 3, 5, 9, 100] {
                assert_ne!(
                    p(base, no),
                    p(base, no + super::LINE_COLUMNS_SLOTS),
                    "base {base:#x} line {no}: lines {LINE_COLUMNS_SLOTS} apart must differ"
                );
            }
        }
        // Bases a multiple of 64 apart used to collide as a *class* (bits 4–5 were the only
        // address bits in the mix).  A fixed line number over 32 such bases must reach every
        // slot; per-pair equality is a 1/4 coincidence and is not asserted.
        let mut seen = [false; super::LINE_COLUMNS_SLOTS];
        for k in 0..32usize {
            seen[p(0x1_0000 + k * 64, 5)] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "64-spaced bases must spread across all slots: {seen:?}"
        );
        // The mask keeps the index inside the slot array.
        for no in [0usize, 1, 2, 3, 4, 1023] {
            assert!(p(0x7fff_ffff, no) < super::LINE_COLUMNS_SLOTS);
        }
    }

    /// The eight windows overlap once `len <= 64`, so a short source is covered **byte for byte**:
    /// any single-byte edit must change the fingerprint.  Pins the coverage claim in the function
    /// doc (a longer source still has unsampled gaps, which is documented rather than tested).
    #[test]
    fn source_fingerprint_covers_short_sources_fully() {
        for len in 1usize..=64 {
            let a = "a".repeat(len);
            // Exhaustive, not sampled: the doc claims full coverage for `len <= 64`, so every
            // byte position must be visible (≤ 64×64 ≈ 2 K hashes — trivial) rather than three
            // representative positions.
            for at in 0..len {
                let mut b = a.clone().into_bytes();
                b[at] ^= 0x01;
                let b = String::from_utf8(b).unwrap();
                assert_ne!(
                    source_fingerprint(&a),
                    source_fingerprint(&b),
                    "len={len} edit at {at} must be visible"
                );
            }
        }
    }

    /// A long source is sampled proportionally: one 8-byte window per 8 KiB, capped at 64
    /// windows (~512 bytes spread across the whole body, instead of 64 bytes in three fixed
    /// places), with **both ends** anchored.  Pin the layout property (an edit at every sampled
    /// window start is visible), the tail in particular, and the known residual gap — so the doc's
    /// "overwhelming probability" stays scoped to *sampled* bytes rather than being silently
    /// widened into a full-coverage claim.
    #[test]
    fn source_fingerprint_samples_proportionally_for_long_sources() {
        // 500 KB reaches the 64-window cap (8 + 500_000/8_192 > 64), so the layout exercised here
        // is the one a large real source gets.
        let len = 500_000usize;
        let (windows, span) = super::fingerprint_window_geometry(len);
        let denom = windows - 1;
        let step = span / denom;
        let a = "x".repeat(len);
        for i in 0..windows {
            let at = i * span / denom;
            let mut b = a.clone().into_bytes();
            b[at] ^= 0x01;
            let b = String::from_utf8(b).unwrap();
            assert_ne!(
                source_fingerprint(&a),
                source_fingerprint(&b),
                "edit at sampled window {i} (offset {at}) must be visible"
            );
        }
        // The last byte must be sampled: `len - 1` sits inside the final anchored window.
        let mut tail = a.clone().into_bytes();
        tail[len - 1] ^= 0x01;
        assert_ne!(
            source_fingerprint(&a),
            source_fingerprint(&String::from_utf8(tail).unwrap()),
            "the tail byte is inside the anchored last window, not a permanent gap"
        );
        // KNOWN GAP: a byte strictly between two sampled windows changes no sampled byte.
        // Absolute confidence above `STABLE_CACHE_MAX_SOURCE`'s memcmp or for tier-0/shared comes
        // from the pointer-currency argument, not from this hash.
        let mut gap = a.clone().into_bytes();
        gap[step / 2] ^= 0x01;
        assert_eq!(
            source_fingerprint(&a),
            source_fingerprint(&String::from_utf8(gap).unwrap()),
            "the documented unsampled gap must stay a gap (do not claim full coverage)"
        );
    }

    #[test]
    fn source_fingerprint_samples_the_middle() {
        let a = "HEADER00\na\nb\nTAIL0000";
        let b = "HEADER00\nab\n\nTAIL0000";
        assert_eq!(a.len(), b.len());
        assert_ne!(source_fingerprint(a), source_fingerprint(b));
    }

    /// A `SharedSources` entry whose fingerprint does not match the rendered source must degrade
    /// to a fresh scan, never be trusted on `(ptr, len)` alone.
    ///
    /// Release-only: debug builds panic at the producer-bug tripwire in the tier, which is the
    /// other half of the same guarantee (loud in debug, correct in release).  Before the fix the
    /// tier passed the *source's own* fingerprint to `from_shared`, so its release-mode check
    /// compared the source against itself and could never fire.
    #[test]
    #[cfg(not(debug_assertions))]
    fn shared_tier_rejects_a_mismatched_fingerprint_in_release() {
        let opts = DiagOpts::default();
        let src = "a\nbb\nccc\ndddd\n";
        // Same `(ptr, len)` key, different content: the entry's table describes `other`, so
        // trusting it would yield a different line structure.
        let other = "x\nyy\nzzz\n";
        let wrong = LineIndex::new(other);
        assert_ne!(source_fingerprint(src), source_fingerprint(other));
        let entries = [PreloadedSource {
            ptr: src.as_ptr() as usize,
            tables: SharedSourceTables::from_scan_for_test(
                Arc::from(wrong.starts_arc().to_vec()),
                true,
                crate::diagnostics::LinePrefixTables::default(),
                9,
                src.len(),
                source_fingerprint(other),
            ),
        }];
        let mut cx = RenderCtx::new(&opts, None);
        cx.set_shared_sources(SharedSources::from_entries(&entries));
        let got = cx.line_index(src);
        let fresh = LineIndex::new(src);
        assert_eq!(
            got.starts_arc().as_ref(),
            fresh.starts_arc().as_ref(),
            "a mismatched shared entry must fall back to a fresh scan, never serve another \
             source's line table"
        );
        // The second call hits the LRU the rebuild backfilled.  Without replacing the
        // mismatched shared entry, that backfill would carry the foreign table under this
        // source's fingerprint and the release guard would then pass on wrong data.
        let again = cx.line_index(src);
        assert_eq!(
            again.starts_arc().as_ref(),
            fresh.starts_arc().as_ref(),
            "the rebuild must replace the mismatched shared entry, not reuse its table"
        );
    }

    /// The single-slot column cache must be keyed by the line *slice*, not just
    /// its line number.  Before that, two sources rendered through one batch ctx
    /// whose line 2 both had a leading tab run shared the slot, so the second
    /// diagnostic's header used the first file's tab-expanded columns — plausible
    /// output with no crash, the exact class this cache stack exists to exclude.
    #[test]
    fn display_col_in_line_is_keyed_by_the_line_slice() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        // Same line number, same tab width, different indent: the old key
        // `(line_no, tab_width)` matched across sources.
        let a = "\t\tcode_a";
        let b = "\tcode_b";
        let want_a = crate::diagnostics::glyph::LineColumns::new(a, 4).display(a.len());
        let want_b = crate::diagnostics::glyph::LineColumns::new(b, 4).display(b.len());
        assert_ne!(want_a, want_b, "the fixture must distinguish the two");

        assert_eq!(cx.display_col_in_line(a, 2, a.len(), 4), want_a);
        // Interleaved: this is the cross-source hit that used to alias.
        assert_eq!(cx.display_col_in_line(b, 2, b.len(), 4), want_b);
        assert_eq!(cx.display_col_in_line(a, 2, a.len(), 4), want_a);
    }

    /// Tier-0 pins.  A `fingerprint == 0` sentinel must degrade to a *miss*
    /// (never wrong numbers), and the binary-searched lookup must still resolve
    /// the right entry when two prebuilt sources share a length.
    #[test]
    fn prebuilt_tier_falls_back_on_a_sentinel_and_disambiguates_by_pointer() {
        let opts = DiagOpts::default();
        let a = "aa
bb
";
        let b = "cc
dd
ee
";
        assert_ne!(a.len(), b.len());
        let same_len_a = "x1
y2
";
        let same_len_b = "p1
q2
";
        assert_eq!(same_len_a.len(), same_len_b.len());

        let entry = |src: &str, fingerprint: Fingerprint| PreloadedSource {
            ptr: src.as_ptr() as usize,
            tables: SharedSourceTables::from_scan_for_test(
                Arc::from(LineIndex::new(src).starts_arc().to_vec()),
                true,
                crate::diagnostics::LinePrefixTables::default(),
                7,
                src.len(),
                fingerprint,
            ),
        };
        let mut prebuilt = vec![
            // An entry whose fingerprint cannot match any real source (the old 0 sentinel is now
            // remapped to 1 by `Fingerprint::from_hash`); it must never be trusted.
            entry(a, Fingerprint::from_hash(0)),
            entry(b, source_fingerprint(b)),
            entry(same_len_a, source_fingerprint(same_len_a)),
            entry(same_len_b, source_fingerprint(same_len_b)),
        ];
        prebuilt.sort_unstable_by_key(|e| (e.ptr, e.tables.len()));
        let shared = SharedRenderState::new();
        let cx = RenderCtx::hoisted_with_prebuilt(&opts, None, &shared, &prebuilt);

        // Sentinel → miss → rebuilt table (correct, just not prebuilt).
        assert_eq!(cx.line_index(a).line_of(a.len()), 2);
        // Correct entry at the right pointer.
        assert_eq!(cx.line_index(b).line_of(b.len()), 3);
        // Two entries of equal length must not be confused by the search.
        assert_eq!(cx.line_index(same_len_b).line_of(3), 1);
        assert_eq!(cx.line_index(same_len_a).line_of(3), 1);
    }

    /// The whole point of the cache: the second render of the same source
    /// reuses the first index's table (an `Arc` clone), not a rebuild.
    #[test]
    fn line_index_is_reused_for_the_same_source() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);

        let src = "a\nb\nc\nd\n";
        let first = cx.line_index(src);
        let second = cx.line_index(src);
        assert!(
            Arc::ptr_eq(first.starts_arc(), second.starts_arc()),
            "same source must reuse the cached line table",
        );

        // A different source is a different table — and, since the cache is
        // multi-slot, it does *not* evict the existing one.
        let other = "x\ny\n";
        let third = cx.line_index(other);
        assert!(
            !Arc::ptr_eq(first.starts_arc(), third.starts_arc()),
            "a different source must not alias the cached table",
        );
    }

    #[test]
    fn hoisted_line_index_is_reused_across_contexts() {
        let opts = DiagOpts::default();
        let shared = SharedRenderState::new();
        let src = "a\nb\nc\n";
        let first = {
            let cx = RenderCtx::hoisted(&opts, None, &shared);
            Arc::clone(cx.line_index(src).starts_arc())
        };
        let second = {
            let cx = RenderCtx::hoisted(&opts, None, &shared);
            Arc::clone(cx.line_index(src).starts_arc())
        };
        assert!(
            Arc::ptr_eq(&first, &second),
            "hoisted ctx must reuse the content-verified line table",
        );

        let changed = "a\nB\nc\n";
        let third = {
            let cx = RenderCtx::hoisted(&opts, None, &shared);
            Arc::clone(cx.line_index(changed).starts_arc())
        };
        assert!(
            !Arc::ptr_eq(&first, &third),
            "changed content must not alias the cached table",
        );
    }

    /// Multi-file alternation must keep every warm source in the cache — the
    /// exact case the old single slot rebuilt on every switch.
    #[test]
    fn line_index_keeps_multiple_sources_warm() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);

        let a = "a\nb\nc\n";
        let b = "x\ny\nz\n";

        let a1 = cx.line_index(a);
        let b1 = cx.line_index(b);
        // Alternate several times; every hit should reuse the primed table.
        let a2 = cx.line_index(a);
        let b2 = cx.line_index(b);
        let a3 = cx.line_index(a);
        let b3 = cx.line_index(b);

        assert!(Arc::ptr_eq(a1.starts_arc(), a2.starts_arc()));
        assert!(Arc::ptr_eq(a1.starts_arc(), a3.starts_arc()));
        assert!(Arc::ptr_eq(b1.starts_arc(), b2.starts_arc()));
        assert!(Arc::ptr_eq(b1.starts_arc(), b3.starts_arc()));
        assert!(!Arc::ptr_eq(a1.starts_arc(), b1.starts_arc()));
    }

    /// Exceeding `CACHE_SLOTS` distinct sources evicts the LRU one.  Pins
    /// the eviction *policy*, not just the presence of a multi-slot cache.
    #[test]
    fn line_index_evicts_the_least_recently_used() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);

        // Distinct lengths guarantee distinct `(ptr, len)` keys even if the
        // compiler deduplicates equal-length literals.
        let sources: Vec<String> = (0..=CACHE_SLOTS).map(|i| "a\n".repeat(i + 1)).collect();

        let first: Vec<LineIndex<'_>> = sources[..CACHE_SLOTS]
            .iter()
            .map(|s| cx.line_index(s))
            .collect();

        // Insert one more — `sources[0]` is the LRU and must be evicted.
        let extra = cx.line_index(&sources[CACHE_SLOTS]);
        assert!(
            !first
                .iter()
                .any(|f| Arc::ptr_eq(f.starts_arc(), extra.starts_arc())),
            "new source must not alias any existing cached table"
        );

        // `sources[1]` is still cached (it sits behind the just-inserted MRU entry, ahead of the LRU
        // tail that the next insert will evict).
        let refetch1 = cx.line_index(&sources[1]);
        assert!(
            Arc::ptr_eq(first[1].starts_arc(), refetch1.starts_arc()),
            "sources[1] should still be cached"
        );

        // `sources[0]` was evicted: rebuilding yields a fresh `Arc`.
        let refetch0 = cx.line_index(&sources[0]);
        assert!(
            !Arc::ptr_eq(first[0].starts_arc(), refetch0.starts_arc()),
            "sources[0] should have been evicted"
        );
    }

    /// The cache must never change the answer: a supplied index renders
    /// exactly like one built locally.
    #[test]
    fn supplied_index_matches_local_build() {
        use crate::ast::Span;
        use crate::diagnostics::glyph::GlyphRenderer;

        let src = "def a(x: Bool)\n  { set j = \"0xFFFF\"; return j; }\ndef main(){}\n";
        let diag = crate::diagnostics::Diagnostic::error("boom")
            .with_span(Span::new(FileId::DUMMY, 4, 9))
            .with_source(src)
            .with_file_name("<input>");

        let renderer = GlyphRenderer::new(false);
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let idx = cx.line_index(src);

        let local = renderer.render_diagnostic(&diag);
        let cached = renderer.render_diagnostic_with_index(&diag, Some(&idx));
        assert_eq!(local, cached);
    }
}

/// Formats diagnostics into strings.  Pure: no I/O.
///
/// `Sync` (not just `Send`) lets a batch be rendered on several scoped
/// threads that share `&R` — each thread carries its own `RenderCtx`, so no
/// renderer-internal state is ever mutated concurrently.
pub trait Renderer: Send + Sync {
    /// Called once per batch, before any diagnostics.
    ///
    /// `&mut dyn DiagnosticSink` (not `impl DiagnosticSink`) keeps `Renderer`
    /// dyn-compatible, so a runtime format selection can use
    /// `Box<dyn Renderer>`.  The vtable dispatch happens twice per batch —
    /// immeasurable against the render work.
    fn begin(&self, out: &mut dyn DiagnosticSink) -> io::Result<()> {
        // A no-op by design; `swallow!` is for discarded `Result`s, not for silencing a
        // parameter that the default simply does not use.
        let _ = out;
        Ok(())
    }

    /// Render one diagnostic into a caller-supplied buffer.
    ///
    /// **Required**, and the orientation is deliberate: the emitter's batch loop
    /// renders into one reused scratch buffer, so the buffered form is the hot
    /// path.  It used to be the *override* while [`render`](Self::render) was
    /// required — every renderer had to implement both (one duplicating the
    /// other), and a renderer that could only produce a `String` paid an extra
    /// full copy per diagnostic.  No sink I/O here; may `stat` the filesystem for
    /// hyperlink targets (`file_url`), cached once per file per batch.
    fn render_into(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>, out: &mut String);

    /// Render one diagnostic into a fresh `String`.
    ///
    /// Convenience for callers that need an owned value (tests, single-shot
    /// formatting).  Do **not** override it for "efficiency": implement
    /// [`render_into`](Self::render_into) instead, which is where the buffer reuse
    /// lives.  (`JsonRenderer` is the one legitimate override: a standalone object
    /// is laid out at nesting level 1, while a batch element sits at level 2, so
    /// it is a different layout and not a copy of the batch path.)
    fn render(&self, diag: &Diagnostic<'_>, cx: &RenderCtx<'_>) -> String {
        String::new().tap_mut(|out| self.render_into(diag, cx, out))
    }

    /// Text written between two adjacent rendered diagnostics in a batch.
    ///
    /// The human renderer inserts a blank line so successive diagnostics do
    /// not run together; JSON inserts a `,` (or `,\n` in pretty mode) so the
    /// array stays well-formed; HTML leaves the default empty separator.
    fn render_separator(&self) -> &str {
        ""
    }

    /// Whether this renderer emits a *machine-parsed* format.
    ///
    /// The placeholder below is flat text: correct for every human format and
    /// fatal for a structured one (prose inside a JSON array yields a stream no
    /// consumer can parse).  Until now "structured renderers must override
    /// `render_internal_error`" was prose only, so a new JSON/HTML renderer that
    /// forgot the override turned *one* broken diagnostic into *zero*
    /// parseable output for the whole batch.  Declaring the format makes the
    /// omission loud in debug and harmless in release.
    fn is_structured(&self) -> bool {
        false
    }

    /// Fill `out` with a placeholder for a diagnostic whose render panicked.
    ///
    /// A structured renderer must override this (it can emit a valid dummy
    /// element).  If one forgets, debug builds fail loudly and release builds emit
    /// *nothing* — omitting one item keeps the stream parseable, which is the
    /// lesser failure and the outcome the old docs described as preferred.
    fn render_internal_error(&self, out: &mut String) {
        debug_assert!(
            !self.is_structured(),
            "a structured renderer must override `render_internal_error`"
        );
        if !self.is_structured() {
            out.push_str(super::emitter::RENDER_PANIC_PLACEHOLDER);
        }
    }

    /// Render the summary line.  Empty string means "no summary".
    fn render_summary(&self, errors: usize, warnings: usize) -> String;

    /// Render the summary line with a distinct-file count for the
    /// "N errors in M files" overview.
    ///
    /// Default impl ignores `files` and delegates to [`render_summary`](Self::render_summary)
    /// so existing renderers keep working; human/HTML overrides include
    /// the file count while JSON keeps the empty summary (machine-consumed).
    fn render_summary_full(&self, errors: usize, warnings: usize, files: usize) -> String {
        let _ = files;
        self.render_summary(errors, warnings)
    }

    /// [`render_summary_full`](Self::render_summary_full) into an existing buffer.
    ///
    /// The emitter renders the summary once per batch into its reused scratch, so the
    /// `String`-returning form allocated a buffer purely to hand it over — the same treatment
    /// `render_suppressed_note_into` got, for the same reason.  The default keeps working for
    /// renderers whose summary is built by another `String`-returning layer; a renderer that can
    /// write directly overrides it.
    fn render_summary_full_into(
        &self,
        errors: usize,
        warnings: usize,
        files: usize,
        out: &mut String,
    ) {
        out.push_str(&self.render_summary_full(errors, warnings, files));
    }

    /// Render the "N errors suppressed" trailer when `max_errors` cut the
    /// batch short.  Empty string means "emit nothing".  Formats that are
    /// machine-consumed (JSON, LSP) override this to `""` so the trailer
    /// cannot corrupt the document.
    ///
    /// Routed through the i18n machinery so the count gets the locale's CLDR
    /// plural categories (Russian has one/few/many, not a binary —s).
    fn render_suppressed_note(&self, count: usize) -> String {
        String::new().tap_mut(|s| self.render_suppressed_note_into(count, s))
    }

    /// [`render_suppressed_note`](Self::render_suppressed_note) into an existing
    /// buffer.
    ///
    /// The i18n call already writes into a `String`, and the emitter renders into
    /// its own scratch/reused buffer, so the `String`-returning form allocated a
    /// second one purely to hand it over.  Fires whenever `max_errors` cuts a
    /// batch.
    fn render_suppressed_note_into(&self, count: usize, out: &mut String) {
        // rustc-style annotation prefixes (`= note:`) stay English by
        // convention; only the payload goes through Fluent.  This keeps the
        // terminal summary lexically stable for tools while localized counts
        // still follow CLDR plurals.
        out.push_str("  = note: ");
        // `render_into_slug_ref`, not `render_into`: this call site knows the key is a slug, and
        // the generic entry re-ran `is_ftl_slug`'s byte scan on a literal — the split exists for
        // exactly this ("the scan re-derived a known fact on every render"), and the fallback
        // behavior for a known slug is identical.
        // `render_into_count`, not `render_into_slug_ref` with a `to_string()`: this call site was
        // the last slug-with-count still paying format→`make_value`→`try_number` (a string→number
        // re-parse), and the total-failure fallback of the string form *drops the count* — the exact
        // "a fold marker must not lose its information" defect the native-count entry point exists
        // to fix (`fmt::push_fold_marker` already uses it one file over).  The native value also
        // gives CLDR the stronger form.
        crate::diagnostics::i18n::render_into_count("suppressed-note", "count", count as u64, out);
        out.push('\n');
    }

    /// Called once per batch, after all diagnostics and the summary.
    fn end(&self, out: &mut dyn DiagnosticSink) -> io::Result<()> {
        // No-op by design (see `begin`); not a discarded `Result`.
        let _ = out;
        Ok(())
    }
}

/// Measurement probes for the two decisions that must be *measured* before any
/// code: whether `linecol_display` re-walks the line per query (the
/// monotone-cursor optimization is only worth it if it does), and what the
/// serial batch prebuild actually costs (it is the candidate for `thread::scope`
/// parallelism).
///
/// `#[ignore]`d so ordinary runs stay fast; CI's `benchmark` job runs every
/// `diagnostics::`-scoped ignored probe and prints the numbers.  Nothing here
/// asserts a wall-clock threshold — shared runners are too noisy to gate on, and
/// the point is a recorded baseline, not a tripwire.
#[cfg(all(test, not(feature = "shuttle")))]
mod perf_probes {
    use super::*;

    fn line_of_len(n: usize) -> String {
        // Tab-indented so the display-column path (not the ASCII fast path) runs.
        let mut s = String::from("\t\t");
        s.push_str(&"x".repeat(n));
        s
    }

    /// Per-query cost of `linecol_display` under three access orders.
    ///
    /// The order matters: ascending offsets are the *best* case for a monotone
    /// cursor (each query advances it), so an ascending-only probe would bless the
    /// optimization even if random access stayed O(line length).  Real label
    /// offsets arrive in arbitrary order, so ascending / descending / shuffled are
    /// all measured and only a flat-vs-growing delta across *all three* justifies
    /// the cursor.
    #[test]
    #[ignore = "measurement only"]
    fn perf_linecol_display_repeated_queries() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        for len in [64usize, 512, 4096] {
            let src = line_of_len(len);
            let idx = cx.line_index(&src);
            let ascending: Vec<usize> = (0..16).map(|i| 2 + len * i / 16).collect();
            let mut descending = ascending.clone();
            descending.reverse();
            // Deterministic shuffle (fixed-seed LCG): no `rand` dependency and the
            // same order on every run, so successive measurements are comparable.
            let mut shuffled = ascending.clone();
            let mut state: u64 = 0x2545_F491_4F6C_DD1D;
            for i in (1..shuffled.len()).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = (state >> 33) as usize % (i + 1);
                shuffled.swap(i, j);
            }
            for (order, probes) in [
                ("ascending", &ascending),
                ("descending", &descending),
                ("shuffled", &shuffled),
            ] {
                // Warm the lazily-built per-line tables so the measurement is
                // steady state, which is what a batch actually sees.
                for &p in probes {
                    std::hint::black_box(idx.linecol_display(p));
                }
                let iters = 2_000;
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    for &p in probes {
                        std::hint::black_box(idx.linecol_display(p));
                    }
                }
                let ns = t.elapsed().as_secs_f64() * 1e9 / (iters * probes.len()) as f64;
                println!(
                    "[perf] linecol_display len={len:>5} {order:<10} x{}: {ns:.1} ns/query",
                    probes.len()
                );
            }
        }
    }

    /// Cross-line alternation: a diagnostic whose labels sit on two distant lines
    /// alternates the single `line_columns` slot, which (if it rebuilds per query)
    /// is the pattern that would justify a small multi-slot table.
    #[test]
    #[ignore = "measurement only"]
    fn perf_display_col_alternating_lines() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let a = line_of_len(4096);
        let b = line_of_len(4096);
        let cols = [("a", a.as_str()), ("b", b.as_str())];
        for &(name, line) in &cols {
            std::hint::black_box(cx.display_col_in_line(line, 0, 100, 4));
        }
        let iters = 20_000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            for &(_, line) in &cols {
                std::hint::black_box(cx.display_col_in_line(line, 0, 100, 4));
            }
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (iters * cols.len()) as f64;
        println!("[perf] display_col_in_line 2 alternating 4 KB lines: {ns:.1} ns/query");
    }

    /// Cost of each of the three `line_index` tiers, labelled by what it measures.
    ///
    /// The old version claimed to cover "the LRU hit path, the tier-0 prebuilt
    /// path, and the rebuild" but timed only the LRU loop, so a regression in
    /// `LineIndex::new` or in the tier-0 fingerprint check was invisible.
    #[test]
    #[ignore = "measurement only"]
    fn perf_line_index_lookup_tiers() {
        let opts = DiagOpts::default();
        let src = "a\nb\nc\n".repeat(4_000);
        let shared = self::SharedRenderState::new();
        let prebuilt = {
            let mut c = RenderCtx::hoisted(&opts, None, &shared);
            let idx = c.line_index(&src);
            [PreloadedSource {
                ptr: src.as_ptr() as usize,
                tables: SharedSourceTables::of(&idx),
            }]
        };

        // (a) LRU hit inside one ctx: no fingerprint, O(4) scan.
        let cx = RenderCtx::new(&opts, None);
        std::hint::black_box(cx.line_index(&src)); // cold: rebuild + publish
        let iters = 20_000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            std::hint::black_box(cx.line_index(&src));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!(
            "[perf] line_index (a) LRU hit          ({} B source): {ns:.1} ns/lookup",
            src.len()
        );

        // (b) tier-0 prebuilt: fresh ctx each iteration → binary search +
        // fingerprint + backfill + ctx construction (NOT a bare lookup).
        let iters = 20_000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            let mut c = RenderCtx::hoisted_with_prebuilt(&opts, None, &shared, &prebuilt);
            std::hint::black_box(c.line_index(&src));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!(
            "[perf] line_index (b) tier-0 + new ctx ({} B source): {ns:.1} ns/lookup",
            src.len()
        );

        // (c) full rebuild: fresh ctx per iteration, and the stable cache is CLEARED each time —
        // reusing `shared_cold` across iterations measured a stable-cache hit (fingerprint +
        // memcmp) from the second iteration on, mislabelling a rebuild probe, which is exactly the
        // mislabelling the doc above complains the old version had.
        let shared_cold = self::SharedRenderState::new();
        let iters = 2_000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            shared_cold.line_cache.borrow_mut().clear();
            let c = RenderCtx::hoisted(&opts, None, &shared_cold);
            std::hint::black_box(c.line_index(&src));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!(
            "[perf] line_index (c) rebuild          ({} B source): {ns:.1} ns/lookup",
            src.len()
        );
    }

    /// Gate for the deferred `short.rs` SWAR plain-run rewrite and for the
    /// `has_e2` gating fused into the control scanners.
    ///
    /// The numbers this prints are the *decision input*: the rewrite is only
    /// justified if the per-byte cost of the current per-char flatten loop is far
    /// above the sanitizer's SWAR cost on the same input, and the `has_e2` gate
    /// only pays if the gated `memchr` was a visible share of a non-ASCII render.
    /// Run in CI (or locally) with
    /// `cargo test --bin ponent --offline -- --ignored perf_ --nocapture`.
    #[test]
    #[ignore = "measurement only"]
    fn perf_sanitizers_by_content_class() {
        let cases: [(&str, String); 5] = [
            ("ascii", "a".repeat(4096)),
            ("cyrillic", "привет ".repeat(512)),
            ("cjk", "错误".repeat(1024)),
            // A bidi override forces the owned path; the `0xE2` gate is what
            // decides whether the probe runs at all.
            ("bidi", format!("{}x\u{202E}y", "a".repeat(4000))),
            ("controls", "a\u{1}b".repeat(1000)),
        ];
        for (name, s) in cases {
            let iters = 2_000u32;
            for (label, f) in [
                (
                    "sanitize_for_terminal",
                    crate::diagnostics::sanitize_for_terminal
                        as fn(&str) -> std::borrow::Cow<'_, str>,
                ),
                ("sanitize_for_terminal_multiline", |x| {
                    crate::diagnostics::sanitize_for_terminal_multiline(x)
                }),
                ("sanitize_for_terminal_flatten", |x| {
                    crate::diagnostics::sanitize_for_terminal_flatten(x)
                }),
            ] {
                // Warm any lazily-built state before timing.
                std::hint::black_box(f(&s));
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    std::hint::black_box(f(&s));
                }
                let ns_per_byte =
                    t.elapsed().as_secs_f64() * 1e9 / (f64::from(iters) * s.len() as f64);
                println!(
                    "[perf] {label:<32} {name:<9} {} bytes: {ns_per_byte:.4} ns/byte",
                    s.len()
                );
            }
        }
    }

    /// Per-render cost of the short renderer on a long clean message — the hot
    /// loop `push_sanitized_flattened` decodes char by char.  Compare with
    /// `perf_sanitizers_by_content_class`'s `ascii` row: both walk the same bytes.
    #[test]
    #[ignore = "measurement only"]
    fn perf_short_render_long_message() {
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        for len in [128usize, 1024, 4096] {
            let msg = "word ".repeat(len / 5 + 1);
            let diag = Diagnostic::error(msg.as_str()).with_file_name("src/lib.ps");
            let renderer = crate::diagnostics::renderers::short::ShortRenderer::new();
            let mut out = String::new();
            renderer.render_into(&diag, &cx, &mut out);
            out.clear();
            let iters = 2_000u32;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                out.clear();
                renderer.render_into(&diag, &cx, &mut out);
            }
            let ns_per_byte =
                t.elapsed().as_secs_f64() * 1e9 / (f64::from(iters) * f64::from(len as u32));
            println!("[perf] short render message len={len:>5}: {ns_per_byte:.4} ns/byte");
        }
    }
}
