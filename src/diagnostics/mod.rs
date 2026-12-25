//! Ponent diagnostic system.
//!
//! A comprehensive, multi-format diagnostic system modeled after:
//! - **rustc**: error codes (`E030`), `^`-underline annotations, `--explain`, suggestions
//! - **Zig**: `referenced by` call chains
//! - **Austral**: multi-format output (plain / JSON / HTML), error type classification
//! - **Vale**: per-pass error humanizers, structured error types

// ── i18n: translation macro ────────────────────────────────────
//
// Delegates to `i18n::render`: the message is a stable Fluent slug
// (`type-mismatch`) resolved from `locales/*.ftl` in the active
// language; unknown keys fall back verbatim to the key itself.
//
// Usage:
//   tr!("type-mismatch", expected = "Int<32>", found = "Bool")
#[macro_export]
macro_rules! tr {
    ($msg:literal $(, $($key:ident = $val:expr),+ $(,)?)?) => {{
        // SmallVec<[T; 4]> keeps the pair list on the stack for the common
        // case (≤4 args; all current call sites use 1–2).  The old Vec
        // allocated on the heap even for a single argument.
        //
        // Values are lifted into `Cow<'_, str>` via `TrValue`: a `&str`,
        // `Cow<'_, str>` or `String` argument converts without re-formatting
        // (borrowed values stay borrowed); any other `Display` value must be
        // wrapped in `DisplayArg(...)` so the allocation is explicit at the
        // call site.
        let pairs: $crate::smallvec::SmallVec<[(&'static str, std::borrow::Cow<'_, str>); 4]> = {
            let mut v: $crate::smallvec::SmallVec<[(&'static str, std::borrow::Cow<'_, str>); 4]> =
                $crate::smallvec::smallvec![];
            $(
                $(
                    v.push((
                        stringify!($key),
                        $crate::diagnostics::i18n::TrValue::into_cow($val),
                    ));
                )+
            )?
            v
        };
        $crate::diagnostics::i18n::render_slug($msg, &pairs)
    }};
}

/// Like [`tr!`], but yields a **lazy** [`DiagMessage::Slug`] instead of rendering
/// immediately.
///
/// [`tr!`] resolves against `Lang::current()` at the macro's call site, so a
/// message built with it is frozen in the construction-time language.  That is
/// correct for CLI chrome printed outside the emit pipeline (`--explain` headers,
/// error-code listings) and **wrong** for anything that reaches a `Diagnostic`,
/// `Subdiag` or `Suggestion` — those must resolve at the render boundary, which is
/// what this macro preserves.  There is no in-tree production call site of [`tr!`]
/// that feeds a diagnostic today; this macro exists so the correct form is the
/// easy one when one appears.
#[macro_export]
macro_rules! tr_slug {
    ($msg:literal $(, $($key:ident = $val:expr),+ $(,)?)?) => {{
        let pairs: $crate::smallvec::SmallVec<[(&'static str, std::borrow::Cow<'_, str>); 4]> = {
            let mut v: $crate::smallvec::SmallVec<[(&'static str, std::borrow::Cow<'_, str>); 4]> =
                $crate::smallvec::smallvec![];
            $(
                $(
                    v.push((
                        stringify!($key),
                        $crate::diagnostics::i18n::TrValue::into_cow($val),
                    ));
                )+
            )?
            v
        };
        $crate::diagnostics::DiagMessage::slug($msg, pairs)
    }};
}

pub(crate) mod ascii;
pub mod chain;
pub mod collector;
pub mod emitter;
pub mod error_code;
pub mod explain_server;
pub mod fix;
pub mod glyph;
pub mod i18n;
pub mod kind;
pub mod label;
pub mod level;
pub mod render;
pub mod renderers;
pub mod sink;
pub mod term;
pub(crate) mod wrap;

#[cfg(all(test, not(feature = "shuttle")))]
mod snapshots;

pub use chain::CallChain;
pub use collector::DiagCtxt;
pub use emitter::Emitter;
pub use error_code::{ErrCode, ErrorCategory};
pub use fix::{FixEdit, FixHints, FixSet, apply_fixes, apply_fixes_for_file, apply_verified_with};
pub use glyph::GlyphRenderer;
pub use i18n::DisplayArg;
pub use kind::{ComptimeReason, DiagnosticKind, Humanizer, TypeCtx};
pub use label::{AnnotationKind, Label, LabelText, Snippet, SourcePos};
pub use level::DiagnosticLevel;
pub use render::{RenderCtx, Renderer};
pub use renderers::{HtmlRenderer, HumanRenderer, JsonRenderer, ShortRenderer};
pub use sink::{DiagnosticSink, MakeSink, StringSink};

use crate::ast::FileId;
use crate::ast::Span;
use crate::smallvec::{SmallVec, smallvec};
use arrayvec::ArrayVec;
use compact_str::{CompactString, format_compact};
use covariant_vec::CovariantVec;
use std::borrow::Cow;
use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use swrite::{SWrite, swriteln};
use to_method::To as _;

// ── Diagnostic options (inspired by GHC's DiagOpts) ────────────────

/// Default target line width (display columns) for rendered diagnostics and
/// `--explain` text.  Matches rustc's default of 100.
pub const DEFAULT_MAX_WIDTH: usize = 100;

/// Constructor-default display file name.  Kept as one const so the constructor and the
/// synthetic/real classification cannot drift apart.
pub(crate) const DEFAULT_FILE_NAME: &str = "<input>";

/// Origin of a diagnostic's display file name.
///
/// Replaces the old `file_name_is_default: bool` plus repeated `<`-prefix sniffing:
/// the three legal states are explicit and consumers test one value instead of
/// re-deriving "is this a real path?" at each call site.  `with_file_name`/`set_file_name`
/// classify once at the builder boundary via [`is_real_file_name`]; the residual
/// heuristic (a real POSIX path beginning with `<` is classified synthetic) is
/// documented and pinned there rather than spread across consumers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileNameOrigin {
    Default,
    Synthetic,
    Real,
}

/// When to emit ANSI colour codes, mirroring `--color=auto/always/never`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorChoice {
    /// Probe the terminal (see [`term::detect_color`]); no codes when piped.
    #[default]
    Auto,
    /// Always emit colour codes, even when piped.
    Always,
    /// Never emit colour codes.
    Never,
}

/// `--color` value that is not one of `auto`/`always`/`never`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseColorError;

impl std::fmt::Display for ParseColorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expected one of `auto`, `always`, `never`")
    }
}

impl std::str::FromStr for ColorChoice {
    type Err = ParseColorError;

    /// Strict: an unknown spelling is an **error**, not `Auto`.
    ///
    /// The old inherent `from_str` mapped every typo (`--color=alwyas`) to `Auto`, i.e.
    /// silently made the answer depend on whether stdout is a tty — the "works on my
    /// terminal" bug class, at the one boundary where strictness is cheap.  (The CLI path
    /// in `main.rs` already rejected unknown values with `usage_error`; this removes the
    /// lenient twin that nothing called, so there is one parser and it is strict.)
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            _ => Err(ParseColorError),
        }
    }
}

impl ColorChoice {
    /// Resolve to a concrete `use_color` bit via [`term::detect_color`].
    pub fn resolve(self) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => term::detect_color(),
        }
    }
}

/// Diagnostic output format, centralising the CLI `--json` flag mapping so
/// every subcommand picks the same renderer for the same flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Human,
    Json,
}

impl OutputFormat {
    pub fn from_json_flag(json: bool) -> Self {
        if json { Self::Json } else { Self::Human }
    }
}

/// Centralized configuration for the diagnostic system.
///
/// Controls filtering, formatting, and display behaviour across all emitter
/// backends (terminal, HTML, JSON, etc.).
#[derive(Debug, Clone)]
pub struct DiagOpts {
    /// Maximum number of errors to report before stopping (`None` = unlimited).
    pub max_errors: Option<usize>,
    /// Treat all warnings as errors.
    pub warn_is_error: bool,
    /// Number of source-context lines to show above and below the primary span.
    ///
    /// Bounded by [`DiagOpts::MAX_CONTEXT_LINES`] through [`DiagOpts::clamp_layout`]: this drives
    /// O(context_lines) line copying and per-diagnostic memory in every renderer, so it belongs to
    /// the same model-boundary family as `tab_width`/`max_width`.
    pub context_lines: usize,
    /// Whether to emit ANSI colour codes (only relevant for terminal emitters).
    ///
    /// Sharp edge: [`DiagOpts::default`] hard-codes `use_color: true` while
    /// [`ColorChoice::default`] (defined in this module) is `Auto`.  Any caller that
    /// builds `DiagOpts::default()` *without* following up with
    /// [`DiagOpts::detect`] (or an explicit `--color` flag override) forces
    /// colour on even when stdout is a pipe.  This is intentional — the
    /// snapshot tests pin `DiagOpts::default()` output as colored — but it
    /// means batch callers must use `detect()` (or set `use_color` themselves)
    /// to get environment-correct behaviour.
    pub use_color: bool,
    /// Whether to emit Unicode box-drawing and highlight glyphs (only
    /// relevant for terminal emitters); `false` selects the ASCII charset.
    pub use_unicode: bool,
    /// Reverse the order in which errors are reported (most recent first).
    pub reverse_errors: bool,
    /// Target line width for rendered diagnostics (display columns).
    /// Messages longer than this are word-wrapped; continuation lines
    /// repeat the box prefix.  Matches rustc's default of 100.
    pub max_width: usize,
    /// Compact layout mode: drops the sub-box spacing and close rows and
    /// simplifies the sub-box header (`│  ┌─ file:1:1` → `│  file:1:1`).
    /// Off by default; the full box-drawing layout is unchanged.
    pub compact: bool,
    /// Terminal colour depth — controls whether 256-colour palette sequences
    /// are emitted or downgraded to the 16-colour ANSI palette.  Probed from
    /// `COLORTERM` / `TERM` by [`DiagOpts::detect`]; the default
    /// ([`ColorDepth::TwoFiftySix`]) matches the historical hard-coded
    /// behaviour.
    pub color_depth: term::ColorDepth,
    /// Tab stop width for display-column calculations.  Tabs expand to the
    /// next `tab_width`-column stop.  Defaults to 4 (matches the historical
    /// hard-coded `TAB_WIDTH`); projects using 2/8-space indents can override.
    pub tab_width: usize,
    /// Show only these diagnostic codes (exact, case-insensitive match against
    /// the **canonical** spelling; entries are canonicalized once when the
    /// filter is built).
    ///
    /// **A diagnostic with no code is excluded** — matching is keyed on the code,
    /// exactly as for `only_categories`.  `allow_codes` wins when a code appears
    /// in both lists, and the three `only_*` filters compose with AND.
    pub only_codes: Vec<CompactString>,
    /// Keep only diagnostics whose error code belongs to one of these
    /// categories.
    ///
    /// **A diagnostic with no code is excluded**, because a category is a
    /// property of the code: `Diagnostic::error("...")` built without
    /// `with_code` has nothing to classify.  `DiagnosticKind`-built
    /// diagnostics that carry a code participate normally.  Callers that need
    /// code-less findings to survive must not filter by category.
    pub only_categories: Vec<ErrorCategory>,
    /// Show only diagnostics whose display file name contains one of these
    /// patterns — **substring** match (via `memmem`), not glob or exact match.
    /// Unlike `only_codes`/`only_categories`, a code-less diagnostic *does*
    /// participate: the file name is independent of the code.
    ///
    /// Empty patterns are dropped when a filter is built; an empty pattern here is inert, not
    /// match-everything.
    pub only_files: Vec<CompactString>,
    /// Codes to *suppress*, rustc `-A`-style: a diagnostic whose code is in
    /// this list is filtered out (not rendered, not counted).  The name
    /// follows rustc's `-A`/`--allow` lint levels — an "allowed" diagnostic
    /// is permitted to fail silently.  For the opposite (show *only* these
    /// codes) use [`DiagOpts::only_codes`].
    pub allow_codes: Vec<CompactString>,
    pub quiet: bool,
    pub no_wrap: bool,
}

impl DiagOpts {
    /// Clamp the layout knobs at the model boundary.
    ///
    /// `DiagOpts`'s fields are public, so a caller can write `tab_width = 1 << 60` straight past
    /// [`detect`](Self::detect).  The renderers each clamp what they consume (`glyph` clamps the
    /// width to `[MIN_WIDTH, MAX_WIDTH]` and the tab stop to `>= 1`), but the *model*
    /// is the one place that can state one bound for every consumer, including the ones that do
    /// arithmetic before clamping (`LineIndex::display_col`'s slot key, the wrap budget).
    ///
    /// Rustc-compatible callers never hit either clamp: 32 columns is twice the widest plausible
    /// tab stop, and the renderer's ceiling is far past any real terminal.
    pub fn clamp_layout(&mut self) -> &mut Self {
        self.tab_width = self.tab_width.clamp(1, Self::MAX_TAB_WIDTH);
        // Floor and ceiling both come from the renderer: a width of 1 is precisely the
        // one-word-per-line degenerate shape this model clamp exists to prevent, and the
        // ceiling is the renderer's own binding clamp (`GlyphRenderer::MAX_WIDTH`).  Using
        // the same bounds at every layer is what "the model states one bound for every
        // consumer" means; `--explain` and the terminal renderers now agree everywhere.
        self.max_width = self.max_width.clamp(
            crate::diagnostics::glyph::GlyphRenderer::MIN_WIDTH,
            Self::MAX_LAYOUT_WIDTH,
        );
        // Not layout in the width sense, but the same threat model: a caller-supplied struct can
        // drive O(context_lines) per-diagnostic line copies in every renderer, so the model is the
        // only place that can declare the bound.
        self.context_lines = self.context_lines.min(Self::MAX_CONTEXT_LINES);
        self
    }

    /// Debug-build validation for callers that build a `DiagOpts` **by struct literal** and never
    /// call [`clamp_layout`](Self::clamp_layout).  [`detect`](Self::detect) clamps and [`Default`] is
    /// safe, but `DiagOpts { max_width: 1 << 40, ..Default::default() }` reaches consumers
    /// unclamped — and the renderers do re-clamp what they consume, so the gap is precisely the
    /// consumers that perform arithmetic *before* clamping (the `LineIndex::display_col` slot key
    /// and the wrap budget).  Renderer entry points call this under `debug_assertions`, the same
    /// arrangement as [`DiagFilter::debug_validate`].
    pub fn debug_validate(&self) {
        debug_assert!(
            (1..=Self::MAX_TAB_WIDTH).contains(&self.tab_width),
            "DiagOpts::tab_width {} is outside [1, {}] — clamp_layout was not applied",
            self.tab_width,
            Self::MAX_TAB_WIDTH
        );
        debug_assert!(
            (crate::diagnostics::glyph::GlyphRenderer::MIN_WIDTH..=Self::MAX_LAYOUT_WIDTH)
                .contains(&self.max_width),
            "DiagOpts::max_width {} is outside [{}, {}] — clamp_layout was not applied",
            self.max_width,
            crate::diagnostics::glyph::GlyphRenderer::MIN_WIDTH,
            Self::MAX_LAYOUT_WIDTH
        );
        debug_assert!(
            self.context_lines <= Self::MAX_CONTEXT_LINES,
            "DiagOpts::context_lines {} exceeds {} — clamp_layout was not applied",
            self.context_lines,
            Self::MAX_CONTEXT_LINES
        );
    }

    /// Build options with colour, width, and charset probed from the
    /// environment and terminal, suitable for a CLI's default before flag
    /// parsing.
    ///
    /// A `--color=always/never` flag should overwrite `use_color` afterwards;
    /// `max_width` likewise for `--width`.  [`term::supports_hyperlinks`]
    /// exists for the renderer-side follow-up that consumes it.
    pub fn detect() -> Self {
        let caps = term::TermCaps::detect();
        let mut opts = DiagOpts {
            use_color: caps.color,
            use_unicode: caps.unicode,
            // `max_width == 0` degenerates wrapping and tab expansion; a detected width of 0 means
            // "unknown", not "zero columns" — so fall back to the default width rather than
            // `max(1)`, which would hand every renderer the one-word-per-line degenerate shape the
            // comment warns about (`clamp_layout` would not rescue it: it clamps to
            // `[MIN_WIDTH, 8 * DEFAULT_MAX_WIDTH]`).
            max_width: if caps.width == 0 {
                DEFAULT_MAX_WIDTH
            } else {
                caps.width
            },
            color_depth: caps.depth,
            tab_width: crate::diagnostics::glyph::DEFAULT_TAB_WIDTH,
            ..Default::default()
        };
        opts.clamp_layout();
        opts
    }
}

impl DiagOpts {
    /// Widest accepted tab stop.  `tab_width * 2` still fits any display arithmetic below.
    pub const MAX_TAB_WIDTH: usize = 32;
    /// Widest accepted layout width (display columns).
    ///
    /// One bound for every consumer: this is the renderer's own effective ceiling
    /// (`GlyphRenderer::MAX_WIDTH`), so `--explain` and rendered diagnostics cannot
    /// disagree on width for a value in the gap above the renderer's clamp.
    pub const MAX_LAYOUT_WIDTH: usize = crate::diagnostics::glyph::GlyphRenderer::MAX_WIDTH;
    /// Largest accepted source-context window (lines above + below a span).
    ///
    /// 64 is already far past anything a reader acts on (the default is 2) and bounds the
    /// renderer-side copy at 2 × 64 lines per diagnostic.
    pub const MAX_CONTEXT_LINES: usize = 64;
}

impl Default for DiagOpts {
    fn default() -> Self {
        DiagOpts {
            max_errors: None,
            warn_is_error: false,
            context_lines: 2,
            use_color: true,
            use_unicode: true,
            reverse_errors: false,
            max_width: DEFAULT_MAX_WIDTH,
            compact: false,
            color_depth: term::ColorDepth::TwoFiftySix,
            tab_width: crate::diagnostics::glyph::DEFAULT_TAB_WIDTH,
            only_codes: Vec::new(),
            only_categories: Vec::new(),
            only_files: Vec::new(),
            allow_codes: Vec::new(),
            quiet: false,
            no_wrap: false,
        }
    }
}

/// A reusable filter: build once, then check many diagnostics.
///
/// [`Diagnostic::matches_filter`] rebuilds the filter per call (`O(filter_size)`
/// allocations); hoist it with [`DiagFilter::from_opts`] and use
/// [`Diagnostic::matches_filter_with`] when checking a batch.
///
/// The exact-match code filters (`allow_codes`, `only_codes`) are hashed once at
/// construction; `only_categories` is folded into a `u16` bitmask (one bit per
/// category, tested with a single `&`), and `only_files` holds `memmem::Finder`s
/// matched by substring.  Building this once per batch turns filter matching from
/// `O(diagnostics × filter_size)` into `O(filter_size + diagnostics)`; the common
/// empty-filter case builds three empty sets and an empty vec, so a diagnostic
/// pays no lookup work at all.
/// Registry slots as a 2048-bit map (not 512 — see `SLOT_WORDS`' doc).
///
/// Slots come from `CODE_TABLE`'s fixed `^[EW]\d{3}$` domain (`slot < 2048`), so a
/// bit test replaces the `u16` hashing a `FxHashSet` did on the per-diagnostic
/// path — no hasher, no probe, and a smaller `DiagFilter`.
/// `SLOT_BITS` is pinned by the shape-validation block in `error_code.rs` (a
/// `CODE_TABLE[i].slot < SLOT_BITS` const assert next to the code-shape checks), so a
/// registry that outgrows the bitmap is a build error rather than a runtime `insert` panic.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotSet([u64; SLOT_WORDS]);

/// 2048 bits, not 512.  `code_slot` maps `^[EW]\d{3}$` to `E000..E999 = 0..999` and
/// `W000..W999 = 1000..1999`, and the registry already carries `E601` and the `W` family,
/// so the former 512-bit map made `--allow E601` (and every `W` pattern) panic at
/// `SlotSet::insert`.  This size matches `CODE_INDEX_SLOTS`, i.e. the slot domain itself.
const SLOT_WORDS: usize = 32;
const SLOT_BITS: usize = SLOT_WORDS * 64;

impl SlotSet {
    fn insert(&mut self, slot: u16) {
        let slot = slot as usize;
        // `assert!`, not `debug_assert!` + a silent `if`: the table is static, so this is
        // unreachable in a correct build, but a registry refactor that yields an
        // out-of-range slot would otherwise filter silently in release — `--allow E030`
        // would stop suppressing and `only_codes` would start dropping diagnostics with no
        // signal at all.  Loud at the definition site, like the `Send + Sync` const-assert
        // and the 4 GiB scan assert.
        assert!(slot < SLOT_BITS, "registry slot {slot} exceeds the bitmap");
        self.0[slot / 64] |= 1u64 << (slot % 64);
    }

    #[inline]
    fn contains(&self, slot: u16) -> bool {
        let slot = slot as usize;
        slot < SLOT_BITS && self.0[slot / 64] >> (slot % 64) & 1 == 1
    }

    fn is_empty(&self) -> bool {
        self.0.iter().all(|w| *w == 0)
    }
}

/// One diagnostic's answer from a [`DiagFilter`], produced **once per emit**.
///
/// The collector evaluates the filter before humanizing (a rejected diagnostic must pay no Fluent
/// render) and the batch loop then needs the same answer.  A `pre_filtered` bit stored on the
/// diagnostic is not an option: it goes stale when the filter changes between emits, and a stale
/// bit renders a dropped diagnostic.  A verdict cannot outlive the call that
/// produced it, and the batch loop's only way to skip the predicate is to be handed these — so "the
/// filter runs once" is a property of the types rather than of two functions agreeing.
///
/// **Deliberate trust boundary:** a verdict is *not* bound to the `DiagFilter` instance that
/// produced it.  `emit_all_prefiltered` (public) consumes verdicts verbatim; the collector's
/// epoch machinery guards its own drop-cache, not that API.  A verdict computed under a different
/// filter could therefore be applied there — the contract is the caller's, and tagging verdicts
/// with the epoch would change a public type for a misuse shape the collector cannot hit.
///
/// **Versioned plan (gated, not taken):** the representation is one byte per diagnostic, so a
/// 10⁵-diagnostic batch moves 100 KB through the verdict pass and then the humanize predicate.  The
/// recorded replacement is a `VerdictSet` (`Vec<u64>` words, 64 predicates per word) that makes the
/// all-kept scan a few word compares and shrinks the collector's `verdict_scratch` 8×; changing it
/// versions this public type (the slice type is what `emit_all_prefiltered` exposes).  There is **no
/// profile yet**: `perf_verdict_pass_batch_shapes` (collector tests, run by CI's benchmark job)
/// times only the current representation, so it produces the baseline a future A/B would compare a
/// bitset prototype against — it cannot by itself decide the change.  Decision rule: adopt only if
/// an in-probe bitset prototype shows a real `ns/diag` win at 10⁵ that also moves the humanize
/// predicate's read side; this codebase does not take a representation change on intuition.
///
/// **Concrete prototype design** (so the gated A/B is cheap to run): `struct VerdictSet { words:
/// Box<[u64]>, all_kept: bool }`.  At 10⁵ diagnostics that is 1563 words ≈ 12.5 KB against 100 KB
/// today — the recorded 8× `verdict_scratch` shrink.  `all_kept` is a word-compare fold
/// (`w == !0`) computed once at construction; the reader is `(words[i / 64] >> (i % 64)) & 1`,
/// ~1 cycle like the byte read, so the win must come from cache footprint plus the second
/// predicate evaluation it removes — exactly why the decision rule measures both sides.  The
/// versioning cost is real: either a `VerdictSet` newtype or keep the public byte-slice API and
/// use the bitset internally for the collector's scratch only.  Differential-test the bit
/// indexing against the byte slice (the file's established oracle pattern) before benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterVerdict(bool);

impl FilterVerdict {
    /// The all-kept verdict: the unfiltered entry points supply this instead of allocating a
    /// one-bit-per-diagnostic slice.
    pub(crate) const KEPT: Self = Self(true);

    /// Build a verdict from a closure's `keep` answer — the index-driven twin of
    /// [`Self::KEPT`], used by the collector's keep-predicate entry points.
    #[must_use]
    pub(crate) const fn from_keep(keeps: bool) -> Self {
        Self(keeps)
    }

    /// The diagnostic survives this filter.
    #[must_use]
    pub const fn keeps(self) -> bool {
        self.0
    }
}

/// Multi-pattern matcher for `--only-files` substring patterns.
///
/// `memmem::Finder`'s SIMD constants win for the short lists this flag usually sees, but its cost
/// is one pass **per pattern**; an Aho-Corasick automaton is one pass regardless of count.  The
/// crossover is measured at ~8 patterns, so the choice is made once at filter construction and
/// both arms are pinned equivalent by `files_matcher_arms_agree_across_the_crossover`.
#[derive(Debug, Clone)]
enum FilesMatcher {
    Finders(Vec<memchr::memmem::Finder<'static>>),
    Automaton(Box<aho_corasick::AhoCorasick>),
}

impl Default for FilesMatcher {
    fn default() -> Self {
        Self::Finders(Vec::new())
    }
}

impl FilesMatcher {
    /// Patterns at or past this count use one automaton pass instead of N `memmem` passes.
    const AHO_MIN_PATTERNS: usize = 8;

    fn build(patterns: &[CompactString]) -> Self {
        let non_empty: Vec<&CompactString> =
            patterns.iter().filter(|pat| !pat.is_empty()).collect();
        // Automaton first: above the crossover it is the arm that will be kept, so building the
        // `memmem` finders first would allocate a vector only to drop it.  Finders remain the
        // fallback for short lists and for an automaton build failure (pattern-set size limits).
        if non_empty.len() >= Self::AHO_MIN_PATTERNS
            && let Ok(ac) =
                aho_corasick::AhoCorasick::new(non_empty.iter().map(|pat| pat.as_bytes()))
        {
            return Self::Automaton(Box::new(ac));
        }
        Self::Finders(
            non_empty
                .into_iter()
                .map(|pat| memchr::memmem::Finder::new(pat.as_bytes()).into_owned())
                .collect(),
        )
    }

    #[cfg(test)]
    fn finders(patterns: &[&str]) -> Self {
        Self::Finders(
            patterns
                .iter()
                .map(|pat| memchr::memmem::Finder::new(pat.as_bytes()).into_owned())
                .collect(),
        )
    }

    #[cfg(test)]
    fn automaton(patterns: &[&str]) -> Self {
        Self::Automaton(Box::new(
            aho_corasick::AhoCorasick::new(patterns.iter().copied()).expect("test patterns"),
        ))
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Finders(finders) => finders.is_empty(),
            Self::Automaton(_) => false,
        }
    }

    fn is_match(&self, haystack: &[u8]) -> bool {
        match self {
            Self::Finders(finders) => finders.iter().any(|finder| finder.find(haystack).is_some()),
            Self::Automaton(ac) => ac.is_match(haystack),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiagFilter {
    /// Code filters as **interned table slots** for every pattern that names a
    /// registry code, plus the verbatim uppercased spelling for patterns that do
    /// not.  Matching a diagnostic whose code is registered is then one bit test
    /// instead of hashing a string and possibly allocating an uppercased copy of
    /// it.
    allow_slots: SlotSet,
    allow_verbatim: rustc_hash::FxHashSet<CompactString>,
    only_slots: SlotSet,
    only_verbatim: rustc_hash::FxHashSet<CompactString>,
    /// Longest pattern in `allow_verbatim` — the *allow* list's own bound.
    ///
    /// A verbatim match compares the *whole* canonical spelling, so a diagnostic whose code is
    /// longer than every pattern cannot match — and `canonical()` on an untrusted spelling is
    /// attacker-controlled in length (`with_code_str` documents that it is safe for untrusted input).
    /// Without this bound, a filter turns `matches()` into O(code length) hashing plus, on the
    /// uppercase retry, an allocation and copy of the whole spelling — per diagnostic, in the emit
    /// loop.  This is the `MAX_CODE_CHARS` argument applied to *matching* rather than rendering.
    ///
    /// Kept per list: a long `--allow` pattern must not weaken the early length exit for the
    /// `--only` path (and vice versa).
    allow_verbatim_max_len: usize,
    /// Longest pattern in `only_verbatim` — see [`Self::allow_verbatim_max_len`].
    only_verbatim_max_len: usize,
    /// `ErrorCategory` bits (see [`ErrorCategory::mask_bit`]): one AND instead of a
    /// hash-and-probe per diagnostic, matching the `SlotSet` treatment of codes.
    only_category_mask: u16,
    /// Prebuilt substring matcher for `only_files`, and the *only* copy of that filter: `str::contains`
    /// runs a two-way setup per call on the per-diagnostic path, while the matcher pays it once at
    /// construction.  A parallel `Vec<String>` was kept in lockstep here and then never read, i.e. a
    /// second source of truth whose only future was to drift.
    only_files: FilesMatcher,
    /// Precomputed "no filter is set": the common unfiltered batch turns
    /// `matches` into one predictable branch instead of four `is_empty()`
    /// checks per diagnostic.
    is_empty: bool,
}

impl Default for DiagFilter {
    /// The derived `Default` produced `is_empty: false` with all four sets
    /// empty — the exact state the field exists to preclude.  Behaviour stayed
    /// correct (each guard fails), but the field's documented invariant is
    /// load-bearing for `matches`'s fast path, so it is constructed explicitly.
    fn default() -> Self {
        let filter = Self {
            allow_slots: SlotSet::default(),
            allow_verbatim: rustc_hash::FxHashSet::default(),
            only_slots: SlotSet::default(),
            only_verbatim: rustc_hash::FxHashSet::default(),
            allow_verbatim_max_len: 0,
            only_verbatim_max_len: 0,
            only_category_mask: 0,
            only_files: FilesMatcher::default(),
            is_empty: true,
        };
        #[cfg(debug_assertions)]
        filter.debug_validate();
        filter
    }
}

impl DiagFilter {
    /// Debug-only: `is_empty` is the summary `matches`'s fast path trusts, and the fields are
    /// private, so the two constructors below are the only places it can break.  Checking here
    /// validates **every** instance once, instead of one arbitrary instance per process.
    #[cfg(debug_assertions)]
    fn debug_validate(&self) {
        debug_assert!(
            self.is_empty
                == (self.allow_slots.is_empty()
                    && self.allow_verbatim.is_empty()
                    && self.only_slots.is_empty()
                    && self.only_verbatim.is_empty()
                    && self.only_category_mask == 0
                    && self.only_files.is_empty()),
            "DiagFilter::is_empty disagrees with the sets it summarises"
        );
    }
    /// Build the fast-match view from a [`DiagOpts`], once for reuse across
    /// many diagnostics.
    pub fn from_opts(opts: &DiagOpts) -> Self {
        // Codes are resolved case-insensitively everywhere else in the
        // codebase (`ErrCode::new`, `try_new`, `suggest_code`), and
        // `matches` compares against `ErrCode::code()` — which is the
        // canonical table spelling.  Collecting the raw CLI strings here made
        // `--allow e030` silently match nothing.  Canonicalize once at
        // construction; unknown codes stay verbatim so they still filter.
        // A pattern that names a registry code becomes its table slot; one that
        // does not keeps the uppercased spelling, so genuinely unknown codes
        // still filter.
        // Empty patterns are dropped, matching `only_files` below: a `--allow ""`
        // would otherwise admit an uppercased empty string into the verbatim set,
        // which no code equals — a filter that reports itself active while matching
        // nothing, instead of the caller's empty value being rejected as empty.
        let classify = |pats: &[CompactString]| {
            let mut slots = SlotSet::default();
            let mut verbatim: rustc_hash::FxHashSet<CompactString> =
                rustc_hash::FxHashSet::default();
            // `trim()` before the emptiness test: `--allow "e030 "` (a trailing space from a script)
            // produced a verbatim pattern no code equals — the same "reports itself active while
            // matching nothing" class the empty-drop exists for, one character later.  Only the code
            // lists are trimmed; `only_files` substrings may legitimately contain spaces.
            for pat in pats.iter().map(|p| p.trim()).filter(|p| !p.is_empty()) {
                match crate::diagnostics::error_code::lookup_uppercased(pat) {
                    Some(e) => {
                        slots.insert(e.slot);
                    }
                    None => {
                        // In-place uppercase: `CompactString::from(pat.to_ascii_uppercase())`
                        // allocated a `String` and then copied it into the
                        // `CompactString`.  This idiom already exists in
                        // `suggest_code`.
                        let mut upper = CompactString::from(pat);
                        upper.as_mut_str().make_ascii_uppercase();
                        verbatim.insert(upper);
                    }
                }
            }
            (slots, verbatim)
        };
        let (allow_slots, allow_verbatim) = classify(&opts.allow_codes);
        let (only_slots, only_verbatim) = classify(&opts.only_codes);
        let only_category_mask = opts
            .only_categories
            .iter()
            .fold(0u16, |mask, c| mask | c.mask_bit());
        // Empty patterns are dropped instead of admitted: a `memmem::Finder` for
        // the empty needle matches at position 0 of *every* file name, so
        // `--only-files ""` would silently become a no-op while `is_empty`
        // reported the filter active — ANDing a match-everything term against the
        // other filters instead of being rejected at the boundary.
        // One SIMD `memmem` pass per pattern for short lists; one Aho-Corasick pass for long ones
        // (the measured crossover is ~8 patterns).  The choice is made once here, and the two
        // arms are pinned equivalent by `files_matcher_arms_agree_across_the_crossover`.
        let only_files = FilesMatcher::build(&opts.only_files);
        let is_empty = allow_slots.is_empty()
            && allow_verbatim.is_empty()
            && only_slots.is_empty()
            && only_verbatim.is_empty()
            && only_category_mask == 0
            && only_files.is_empty();
        let allow_verbatim_max_len = allow_verbatim.iter().map(|p| p.len()).max().unwrap_or(0);
        let only_verbatim_max_len = only_verbatim.iter().map(|p| p.len()).max().unwrap_or(0);
        let filter = DiagFilter {
            allow_slots,
            allow_verbatim,
            only_slots,
            only_verbatim,
            allow_verbatim_max_len,
            only_verbatim_max_len,
            only_category_mask,
            only_files,
            is_empty,
        };
        #[cfg(debug_assertions)]
        filter.debug_validate();
        filter
    }

    fn code_matches(
        slots: &SlotSet,
        verbatim: &rustc_hash::FxHashSet<CompactString>,
        verbatim_max_len: usize,
        code: &crate::diagnostics::error_code::ErrCode,
    ) -> bool {
        // Registry codes: one `u16` lookup, no string hashing.
        //
        // **Cross-module contract** (lives in `error_code.rs`, pinned there by
        // `unknown_code_resolving_to_a_registered_spelling_has_an_entry`): for the
        // `Other` variant, `entry()` must return `Some` whenever the *uppercased*
        // spelling is registered — that is what makes rustc-style `-A e030` suppress
        // `ErrCode::unknown("e030")`.  If a future refactor made `entry()` return
        // `None` for every `Other`, the `verbatim` set below would still catch the
        // exact spelling, silently degrading case-insensitive filtering.
        if let Some(entry) = code.entry() {
            // A **registered** code: `classify` routes every pattern that names a
            // registry code into the slot set (`lookup_uppercased` finds it), so the
            // verbatim set can never hold a registered spelling — the hash and the
            // uppercase retry below provably cannot hit.  Skipping them saves a
            // hash lookup per code-bearing diagnostic whenever `--allow`/`--only-codes`
            // is armed.
            return slots.contains(entry.slot);
        }
        let canonical = code.canonical();
        // A verbatim pattern matches only on whole-string equality, so a longer spelling cannot hit:
        // skip the hash and the uppercase-retry allocation below.  (The slot path above is
        // length-independent and already ran.)
        if canonical.len() > verbatim_max_len {
            return false;
        }
        if verbatim.contains(canonical) {
            return true;
        }
        // `from_opts` stores every pattern uppercased.  Known and resolved
        // spellings are already canonical uppercase; only genuinely unknown
        // mixed-case spellings need one allocation, and unknown codes are
        // rare.  This replaces an O(filter_size) case-insensitive scan on the
        // per-diagnostic path.
        if canonical.bytes().all(|b| !b.is_ascii_lowercase()) {
            return false;
        }
        // Bound the one allocation this path can make: `verbatim_max_len` is caller-controlled
        // (`--allow <garbage>`), so without this a long unknown mixed-case code would heap-
        // allocate its own length per diagnostic in the emit loop.  Registry codes are <= 5
        // bytes and rustc-style ones <= 6; a >64-byte suppressible spelling is not a workload.
        // Exact matches above the bound were already answered by `verbatim.contains` above, so
        // this only gives up the *case-insensitive retry* for pathological spellings.
        const MAX_UPPERCASE_RETRY_BYTES: usize = 64;
        if canonical.len() > MAX_UPPERCASE_RETRY_BYTES {
            return false;
        }
        // Stack buffer, not `String`: codes are ≤ 5 bytes and the no-allocation
        // property is the whole point of replacing the old O(filter_size) scan.
        // Uppercasing ASCII keeps the slice valid UTF-8, so the `from_utf8`
        // cannot fail.
        // Sized from the bound, not a literal: any spelling the retry admits must stay on the stack,
        // which is the whole point of replacing the old O(filter_size) scan.
        let mut upper =
            smallvec::SmallVec::<[u8; MAX_UPPERCASE_RETRY_BYTES]>::with_capacity(canonical.len());
        upper.extend_from_slice(canonical.as_bytes());
        upper.make_ascii_uppercase();
        match std::str::from_utf8(&upper) {
            Ok(u) => verbatim.contains(u),
            // Unreachable (ASCII-only transform), but `false` is the safe answer.
            Err(_) => false,
        }
    }

    /// Whether `diag` passes this filter.
    /// Evaluate this filter once and return the answer as a [`FilterVerdict`].
    ///
    /// Identical to [`Self::matches`] — same implementation, one call — but the result carries its
    /// provenance to the batch loop that consumes it.
    #[must_use]
    pub fn verdict(&self, diag: &Diagnostic<'_>) -> FilterVerdict {
        FilterVerdict(self.matches(diag))
    }

    /// No predicate is configured: every diagnostic survives.
    ///
    /// Precomputed at construction (the `is_empty` field), so the unfiltered emit path is one
    /// predictable branch rather than four collection checks per batch.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.is_empty
    }

    /// Whether `diag` passes the filter — mirrors the original
    /// [`Diagnostic::matches_filter`] exactly, with hash lookups for the
    /// exact-match fields.
    pub fn matches(&self, diag: &Diagnostic<'_>) -> bool {
        // The `is_empty`/sets consistency invariant is checked at the two private-field
        // constructors (`Default` and `from_opts`, via `debug_validate`), not here: a per-call
        // check needed a process-global one-shot flag, which validated exactly one arbitrary
        // instance per process while costing a branch plus an atomic swap on every emit-loop
        // iteration.
        if self.is_empty {
            return true;
        }
        let code = diag.code();
        // Suppress list (rustc `-A` semantics): a code in `allow_codes` is
        // *dropped*.  Pinned by `allow_codes_suppresses_matching_diagnostics`.
        if (!self.allow_slots.is_empty() || !self.allow_verbatim.is_empty())
            && let Some(c) = code
            && Self::code_matches(
                &self.allow_slots,
                &self.allow_verbatim,
                self.allow_verbatim_max_len,
                c,
            )
        {
            return false;
        }
        // The category mask moves ahead of the code lookups: the four `only_*` tests are ANDed
        // rejections with no side effects, so the order is output-identical, and a diagnostic that
        // the mask rejects now skips `code_matches` on both lists instead of paying it twice.  The
        // allow (suppress) list stays first — it is the one check whose short-circuit must not be
        // preempted.  `search the mask` is one AND on registry data; the code paths do a slot test
        // plus potential hash/uppercase work.
        if self.only_category_mask != 0 {
            match code {
                Some(c) if self.only_category_mask & c.category().mask_bit() != 0 => {}
                _ => return false,
            }
        }
        if !self.only_slots.is_empty() || !self.only_verbatim.is_empty() {
            match code {
                Some(c)
                    if Self::code_matches(
                        &self.only_slots,
                        &self.only_verbatim,
                        self.only_verbatim_max_len,
                        c,
                    ) => {}
                _ => return false,
            }
        }
        if !self.only_files.is_empty() && !Self::files_match(&self.only_files, diag) {
            return false;
        }
        true
    }

    /// Whether `--only-files` matches *any* file this diagnostic displays.
    ///
    /// The primary display name alone is not enough: a diagnostic whose primary
    /// span's file is unknown (the default `<input>`) but which renders
    /// `┌─ other.rs` sections through `foreign_sources` names `other.rs` on
    /// screen, and a user reaching for `--only-files other.rs` expects that
    /// diagnostic.  `stable_id` already resolves its hashed file name the same
    /// way (`file_name_for`, which falls back to the foreign entries) precisely
    /// to avoid cross-file collisions — the filter was the one consumer that
    /// did not resolve, so a multi-file diagnostic could be silently dropped by
    /// a filter that reported itself active.
    ///
    /// The semantics are therefore "any file this diagnostic displays", not
    /// "the primary file".
    fn files_match(files: &FilesMatcher, diag: &Diagnostic<'_>) -> bool {
        if files.is_match(diag.file_name().as_bytes()) {
            return true;
        }
        diag.foreign_sources()
            .iter()
            .any(|(_, name, _)| files.is_match(name.as_bytes()))
    }
}

// ── Emission guarantee (inspired by rustc's ErrorGuaranteed) ─────

/// A token proving that a diagnostic (error or warning) has been emitted
/// (or intentionally suppressed).  `EmissionGuarantee::emitted()` means the
/// diagnostic was *actually* recorded; `EmissionGuarantee::suppressed()`
/// means it was filtered out (e.g. a warning when `can_emit_warnings` is
/// false).  Callers can call [`was_emitted`](Self::was_emitted) to
/// distinguish the two cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmissionGuarantee {
    _private: (),
    emitted: bool,
}

impl EmissionGuarantee {
    /// The emitted diagnostic was recorded.
    pub(crate) fn emitted() -> Self {
        EmissionGuarantee {
            _private: (),
            emitted: true,
        }
    }

    /// The diagnostic was suppressed (e.g. warning when warnings are off).
    pub(crate) fn suppressed() -> Self {
        EmissionGuarantee {
            _private: (),
            emitted: false,
        }
    }

    /// Returns `true` if the diagnostic was actually recorded.
    pub fn was_emitted(&self) -> bool {
        self.emitted
    }
}

/// A `Result` that guarantees a diagnostic (error or warning) has been
/// emitted on the `Err` path.  Analogous to rustc's `Result<T, ErrorGuaranteed>`
/// pattern — the `Err` variant carries an `EmissionGuarantee` proving that
/// the diagnostic was recorded, rather than carrying the diagnostic itself.
pub type DiagResult<T> = Result<T, EmissionGuaranteed>;

/// Opaque wrapper around `EmissionGuarantee` for use in `DiagResult`.
/// Functions that return `DiagResult<T>` produce an `EmissionGuaranteed`
/// on the error path, proving a diagnostic was emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmissionGuaranteed(EmissionGuarantee);

impl From<EmissionGuarantee> for EmissionGuaranteed {
    fn from(g: EmissionGuarantee) -> Self {
        EmissionGuaranteed(g)
    }
}

impl EmissionGuaranteed {
    /// Returns `true` when the diagnostic behind this error was actually recorded, and `false`
    /// when it was deliberately suppressed (a warning emitted while warnings are disabled).
    ///
    /// This is the distinction [`EmissionGuarantee::was_emitted`] describes; without it the
    /// wrapper would be opaque to exactly the callers of [`DiagResult`].
    pub fn was_emitted(&self) -> bool {
        self.0.was_emitted()
    }
}

/// A lazily-formatted diagnostic message, analogous to rustc's
/// `DiagMessage`: the message is DATA until a renderer commits to a
/// concrete string.
///
/// Two shapes:
/// - [`DiagMessage::Static`] — the full English text (or any pre-rendered
///   string), borrowed when possible (`Cow<'src, str>`), so fully static
///   messages allocate NOTHING.
/// - [`DiagMessage::Slug`] — a Fluent slug plus typed arguments, resolved
///   through the active language's bundle at materialization time.  Word
///   order lives in `locales/*.ftl`, not in `format!` templates.
///
/// Materialization is [`DiagMessage::render_into`] (buffer-reusing) /
/// [`DiagMessage::to_string`]; `Diagnostic::humanize` is the single
/// boundary where the collector commits.
/// The parts of a [`DiagMessage::Joined`].
///
/// Newtyped rather than a bare `Box<[DiagMessage]>` for one reason: the derived
/// `Drop` of a nested `Joined` recurses through the box, and `Joined` is a
/// public variant, so a caller-built deep nest that is *dropped* (not rendered)
/// overflows the stack — a process abort outside the emitter's `catch_unwind`.
/// Construction flattens the tree to depth one (the fixpoint in `From`), so the
/// derived drop is non-recursive and needs no worklist; the common flat case
/// still allocates nothing.
///
/// The `Option` is what lets [`Self::take`] move the parts out; a `Drop` type
/// cannot be destructured by move.
#[derive(Debug, Clone)]
pub struct JoinedParts<'src>(Option<Box<[DiagMessage<'src>]>>);

impl<'src> JoinedParts<'src> {
    /// Borrow the parts (empty only after a [`Self::take`]).
    #[inline]
    pub(crate) fn as_slice(&self) -> &[DiagMessage<'src>] {
        self.0.as_deref().unwrap_or(&[])
    }

    /// Move the parts out, leaving this handle empty.
    #[inline]
    pub(crate) fn take(&mut self) -> Box<[DiagMessage<'src>]> {
        self.0
            .take()
            .unwrap_or_else(|| Vec::new().into_boxed_slice())
    }
}

impl<'src> From<Box<[DiagMessage<'src>]>> for JoinedParts<'src> {
    /// Flatten nested compositions to a **fixpoint**, depth-first and in order.
    ///
    /// Every `JoinedParts` is built here (the tuple field is private and `joined` delegates), so
    /// doing it at construction makes "depth is 1" a property of the *type* rather than of one
    /// constructor call site: a one-level loop used to leave `joined(joined(joined(..)))` at depth
    /// 2, the render path recursed once per level, and `compute_stable_id` saw a deeper tag
    /// sequence for identical output.  A work stack keeps the cost linear in the subtree.
    ///
    /// The flatten is also what lets `JoinedParts` use the plain derived `Drop`: with no nesting,
    /// dismantling is a shallow drop rather than a recursive one.  The explicit worklist `Drop`
    /// that duplicated this invariant is gone (one invariant, one enforcement point).
    fn from(parts: Box<[DiagMessage<'src>]>) -> Self {
        // Flat fast path: a flat composition is the overwhelmingly common shape
        // (a comptime traceback, a humanizer's parts), and the worklist below
        // costs two allocations plus two full copies for it — `parts.into_vec()`
        // (allocation + copy) and the `flat` vector (allocation + copy) — before
        // `into_boxed_slice` shrinks it back.  A flat list needs no flattening at
        // all, and "depth is 1" stays a property of the *type* either way.
        if parts.iter().all(|p| !matches!(p, DiagMessage::Joined(_))) {
            return Self(Some(parts));
        }
        let mut flat: Vec<DiagMessage<'src>> = Vec::with_capacity(parts.len());
        let mut work = parts.into_vec();
        work.reverse();
        while let Some(part) = work.pop() {
            match part {
                DiagMessage::Joined(mut inner) => {
                    let boxed = inner.take();
                    work.extend(boxed.into_vec().into_iter().rev());
                }
                other => flat.push(other),
            }
        }
        Self(Some(flat.into_boxed_slice()))
    }
}

impl<'src> std::ops::Deref for JoinedParts<'src> {
    type Target = [DiagMessage<'src>];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}


#[derive(Debug, Clone)]
pub enum DiagMessage<'src> {
    Static(Cow<'src, str>),
    /// A Fluent slug (`locales/*.ftl` message id) with its arguments.
    /// `pairs` is ordered for deterministic rendering; keys must match
    /// the `$placeholders` in the .ftl entries.
    Slug {
        slug: &'static str,
        pairs: SmallVec<[(&'static str, Cow<'src, str>); 4]>,
    },
    /// Several messages rendered in order.
    ///
    /// Exists so a composed message can stay **lazy**: `Comptime` with a traceback
    /// used to render its base message eagerly (freezing it in whichever language was
    /// active at construction) and append a pre-built English header and frame list,
    /// which is the module's one documented mixed-language window.  With `Joined` the
    /// base slug, the header slug and every frame slug all resolve at the render
    /// boundary, i.e. in the language active *then*.
    Joined(JoinedParts<'src>),
}

impl<'src> DiagMessage<'src> {
    /// Static text, borrowing a `'static` string when possible.
    pub fn static_str(s: &'static str) -> Self {
        DiagMessage::Static(Cow::Borrowed(s))
    }

    /// Fluent slug with arguments (see [`DiagMessage::Slug`]).
    pub fn slug(slug: &'static str, pairs: SmallVec<[(&'static str, Cow<'src, str>); 4]>) -> Self {
        DiagMessage::Slug { slug, pairs }
    }

    /// Several messages rendered in order (see [`DiagMessage::Joined`]).
    ///
    /// Takes a `Vec` and boxes it: the variant contains `Self`, so it needs
    /// indirection, and one boxed slice is a single allocation with no per-part
    /// pointer chase.  The flatten buffer is sized by the **top-level** part count;
    /// a nested composition (`joined(vec![joined(long)])`) grows it once, amortized —
    /// sizing it for the whole subtree would need a recursive pre-pass whose own
    /// depth is user-controlled.
    pub fn joined(parts: Vec<DiagMessage<'src>>) -> Self {
        // The fixpoint flatten lives in `JoinedParts::from` (the single construction path), so
        // this is a plain delegation and cannot drift from it.
        DiagMessage::Joined(JoinedParts::from(parts.into_boxed_slice()))
    }

    /// Materialize into `out` (reusing its capacity across calls — the
    /// collector's hot path), routing slugs through the i18n bundle.
    ///
    /// **Recorded (architectural):** renderers could resolve slugs straight into the sink
    /// (`i18n::render_slug_ref_with` already writes into `&mut String`), which would remove one
    /// message allocation + copy per diagnostic and resolve at the true render boundary.  It
    /// collides with the `humanized` latch and the `&Diagnostic` batch contract, so it is a
    /// deliberate v2 of the humanize contract, not a tweak.
    pub fn render_into(&self, out: &mut String) {
        match self {
            DiagMessage::Static(s) => out.push_str(s),
            DiagMessage::Slug { slug, pairs } => {
                // `Slug` *is* the "this is a slug" tag, so the generic entry
                // point's `is_ftl_slug` scan only re-derived it.
                crate::diagnostics::i18n::render_into_slug_ref(slug, pairs, out);
            }
            DiagMessage::Joined(parts) => {
                // One `Lang::current()` load for the whole composition: a comptime traceback is
                // a flat ~88-part list, and per-part resolution was ~4 redundant context loads
                // per parameterized part.
                crate::diagnostics::i18n::render_joined_into(parts, out);
            }
        }
    }

    /// Consuming variant of [`render_into`](Self::render_into): moves
    /// `Slug`-pair arguments into the Fluent map instead of cloning them.
    /// Only callable when the caller owns the message (e.g. `humanize`,
    /// which gets a fresh `DiagMessage` from `humanize_into`).
    pub fn render_into_owned(self, out: &mut String) {
        match self {
            DiagMessage::Static(s) => out.push_str(&s),
            DiagMessage::Slug { slug, pairs } => {
                crate::diagnostics::i18n::render_into_slug(slug, pairs, out);
            }
            DiagMessage::Joined(mut parts) => {
                // Move the slice out so the parts are consumed rather than cloned
                // (the point of the owned variant); the language is resolved once
                // for the whole composition.
                crate::diagnostics::i18n::render_joined_into_owned(parts.take(), out);
            }
        }
    }

    /// Materialize into a fresh `String` (cold paths, tests).
    pub fn to_rendered(&self) -> String {
        let mut s = String::new();
        self.render_into(&mut s);
        s
    }

    /// Borrow the static text, if this message is a single static string.
    ///
    /// A `Joined` message returns `None` **even when every part is `Static`**: the parts live in
    /// separate `Cow`s with no contiguous byte range to borrow, so answering `Some` would need a
    /// fresh allocation — the opposite of what this accessor promises.  Callers that want the
    /// rendered text must go through `render_into`; the conservatism is structural, not a claim
    /// that a joined message has a language-dependent meaning.
    pub fn as_static(&self) -> Option<&str> {
        match self {
            DiagMessage::Static(s) => Some(s),
            DiagMessage::Slug { .. } | DiagMessage::Joined(_) => None,
        }
    }
}

impl Default for DiagMessage<'_> {
    fn default() -> Self {
        DiagMessage::Static(Cow::Borrowed(""))
    }
}

impl From<String> for DiagMessage<'_> {
    fn from(s: String) -> Self {
        DiagMessage::Static(Cow::Owned(s))
    }
}

impl From<&str> for DiagMessage<'_> {
    fn from(s: &str) -> Self {
        DiagMessage::Static(Cow::Owned(s.to_owned()))
    }
}

// NOTE: no `From<&'static str>` specialization — it conflicts with
// `From<&str>` (the impls overlap for every 'static input).  Zero-copy
// static text goes through the explicit `DiagMessage::static_str`
// constructor instead.

impl<'a> std::fmt::Display for DiagMessage<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DiagMessage::Static(s) => f.write_str(s),
            DiagMessage::Slug { slug, pairs } => {
                // The variant **is** the "known slug" tag, so route through the slug-tagged
                // renderer: `render` re-derives the tag with an `is_ftl_slug` byte scan on every
                // `Display`, which the `render_into` path already avoids.  One shape, one cost
                // model.
                f.write_str(&crate::diagnostics::i18n::render_slug(slug, pairs))
            }
            DiagMessage::Joined(parts) => {
                // Same one-language-resolution helper as `render_into`; writing `{part}` per part
                // re-resolved `Lang::current()` for every element of a comptime traceback.
                let mut buf = String::new();
                crate::diagnostics::i18n::render_joined_into(parts, &mut buf);
                f.write_str(&buf)
            }
        }
    }
}

/// A set of spans that a diagnostic points to, supporting multiple primary
/// locations.  Analogous to rustc's `MultiSpan`.  When there is a single
/// primary span, `primary` contains one element; for multiple (e.g. a
/// duplicate definition + the previous definition), both are primary.
/// Explicit state of the primary-span vector.
///
/// The vector is either in its canonical `Sorted` form (sorted and deduped,
/// no cached view) or `Unsorted` with an interior-mutable lazy sorted cache.
/// Keeping the cache inside the `Unsorted` variant makes "a cache exists only
/// while the vector is unsorted" unrepresentable in the `Sorted` state.
#[derive(Debug, Default)]
enum SpanState {
    #[default]
    Sorted,
    Unsorted {
        /// Cached sorted+deduped view, populated on the first
        /// `primary()`/`primary_ref()` read after a dirtying `push` (a
        /// boxed slice, not a clone of the inline `SmallVec`: the cache must
        /// not grow `Diagnostic` past its size guard).
        /// Interior mutability is safe here: `MultiSpan` only ever crosses
        /// threads by *move* (`&mut Diagnostic` chunks in the emitter's
        /// scoped threads need `Send`, not `Sync`, and
        /// `OnceLock<Box<[..]>>` stays `Send` *and* `Sync` — the latter is
        /// required because `Diagnostic` values are stored in the query
        /// cache (`FnBodyCheck`), whose storage is `Sync`).
        /// Invalidated by every `push`/`clear`.
        sorted_cache: std::sync::OnceLock<Box<[Span]>>,
    },
}

impl SpanState {
    fn is_sorted(&self) -> bool {
        matches!(self, SpanState::Sorted)
    }

    fn unsorted() -> Self {
        SpanState::Unsorted {
            sorted_cache: std::sync::OnceLock::new(),
        }
    }
}

#[derive(Debug, Default)]
pub struct MultiSpan {
    // Invariant: in `Sorted`, sorted by `(file, start, end)` ascending
    // (`Span`'s `Ord`), no duplicates. All mutation goes through `push`,
    // which preserves this.  In `Unsorted`, the vector is unsorted and may
    // contain duplicates; `primary()` sorts + dedups before returning.
    primary: SmallVec<[Span; 2]>,
    state: SpanState,
}

impl Clone for MultiSpan {
    fn clone(&self) -> Self {
        // `sorted_cache` is a pure function of `primary`; copying its boxed
        // slice makes cloning a diagnostic O(spans) and defeats the cache.
        // Recompute lazily if the clone is ever read in the dirty state.
        MultiSpan {
            primary: self.primary.clone(),
            state: match self.state {
                SpanState::Sorted => SpanState::Sorted,
                SpanState::Unsorted { .. } => SpanState::unsorted(),
            },
        }
    }
}

impl MultiSpan {
    pub fn new(span: Span) -> Self {
        MultiSpan {
            primary: smallvec![span],
            state: SpanState::Sorted,
        }
    }

    /// Insert a primary span, appending in O(1).
    ///
    /// Duplicates of the *tail* are ignored immediately; a duplicate of an
    /// earlier element is appended and removed by the deferred sort+dedup on
    /// the next [`primary`](Self::primary) / [`first`](Self::first) read, so
    /// the observable span set stays idempotent (safe for repeated
    /// `humanize`) while the `SmallVec` may transiently hold a duplicate.
    ///
    /// Compilers emit spans in ascending source order, so the fast path
    /// compares against the tail and appends in O(1).  An out-of-order span
    /// is appended in O(1) and the vector is marked `dirty`; the sort +
    /// dedup is deferred to the next [`primary`](Self::primary) or
    /// [`first`](Self::first) read, so a fully reverse-sorted push stream
    /// costs `O(n log n)` total instead of `O(n²)` memmoves.
    /// **`max_seen` is deliberately absent.**  Tracking the running maximum so
    /// an "ascending" push against a sorted-cached view avoids a re-sort does
    /// not work: the sorted view only exists while `dirty == true`, i.e. while
    /// `primary` is *unsorted*, and no append can restore sortedness there — the
    /// re-sort is required, not incidental.  In the one state where an ascending
    /// push is free (`dirty == false`, `primary` sorted), the tail **is** the
    /// maximum, so `last() > span` already decides it and a `max_seen` field
    /// would be a second copy of the same fact.  What does hold — and is pinned
    /// by `multispan_push_read_interleaving_keeps_the_view_exact` — is that
    /// repeated reads between pushes pay at most one sort.
    pub fn push(&mut self, span: Span) {
        // `push` is documented as idempotent (safe for a repeated `humanize`),
        // and a duplicate tail changes nothing — including the sorted view, so
        // it must not be dropped.  The old shape reset the cache before the
        // match and made the idempotent path re-sort on the next read.
        if self.primary.last() == Some(&span) {
            return;
        }
        // A real push invalidates any cached sorted view. In the `Unsorted`
        // state the cache is replaced in place; in `Sorted`, an out-of-order
        // append transitions to `Unsorted` with a fresh cache, while an
        // ascending append stays in `Sorted`.
        match &mut self.state {
            SpanState::Sorted => {
                if let Some(last) = self.primary.last()
                    && *last > span
                {
                    self.primary.push(span);
                    self.state = SpanState::unsorted();
                } else {
                    self.primary.push(span);
                }
            }
            SpanState::Unsorted { sorted_cache } => {
                self.primary.push(span);
                *sorted_cache = std::sync::OnceLock::new();
            }
        }
    }

    /// The earliest primary span, or `None` if empty.
    ///
    /// Complexity: `O(1)` when the set is clean; when `dirty`, `O(n log n)` once
    /// through [`primary_ref`] (which sorts *and caches*), then `O(1)` for every
    /// later call.  The old text described an `O(n)` min-scan that no longer
    /// exists — a reader optimizing against it would believe repeated `first()`
    /// calls were cheap-min when they are cached lookups.
    pub fn first(&self) -> Option<Span> {
        // Always route through `primary_ref`: it sorts once and caches when
        // dirty, and its clean arm carries the sortedness assertion.  The old
        // clean arm read `self.primary.first()` directly, so `first()`-only
        // consumers (`stable_id`, `augment`) silently skipped a load-bearing
        // invariant that `primary_ref` readers assert.  The clean path is a
        // `Cow::Borrowed` either way, so this costs one branch, not a sort.
        self.primary_ref().first().copied()
    }

    /// Clear all primary spans.
    pub fn clear(&mut self) {
        self.primary.clear();
        self.state = SpanState::Sorted;
    }

    /// Sort and dedup in place, returning the dirty set to its canonical clean form.
    ///
    /// The clean state is a plain sorted inline vector, so `primary_ref` takes its O(1) borrow
    /// arm and `Clone` shares the inline data — instead of the dirty path's per-read sort +
    /// `Box<[Span]>` + cache probe.  Batches call this once at their prep point; the dirty arm
    /// of `primary_ref` stays as the cold fallback for `&self` readers that skip prep.
    /// Idempotent.
    pub(crate) fn compact(&mut self) {
        if self.state.is_sorted() {
            return;
        }
        self.primary.sort_unstable();
        self.primary.dedup();
        self.state = SpanState::Sorted;
    }

    /// Return the spans in sorted order.
    ///
    /// When `dirty`, sorts + dedups once and caches the result in `sorted_cache` — repeated
    /// reads between pushes skip the `O(n log n)` re-sort; otherwise clones the already-sorted
    /// vector (inline for `n ≤ 2`, so no heap allocation in the common case).  This is the
    /// **owned** form; renderers must use [`Self::primary_ref`], which borrows (see its doc).
    ///
    /// Renderers must use [`Self::primary_ref`]: this routes through it and then
    /// `.collect()`s a `SmallVec`, which is the clone `primary_ref` exists to avoid — so
    /// using it in a per-span render loop pays one allocation per call for nothing.  It
    /// survives for callers that need an owned value (tests, one-shot inspection).
    pub fn primary(&self) -> SmallVec<[Span; 2]> {
        // Route through `primary_ref` so the sort/dedup/cache discipline has
        // exactly one implementation: a dirty span sorts once and both
        // accessors then read the cached view.
        self.primary_ref().iter().copied().collect()
    }

    /// The primary spans as a borrowed slice when possible, avoiding the
    /// [`SmallVec`] clone that [`primary`](Self::primary) performs even when
    /// the vector is already sorted (`!dirty`, the common case —
    /// [`push`](Self::push) keeps it in ascending order).  On a `dirty`
    /// read it either borrows the cached sorted view or owns a freshly
    /// sorted + deduped `Vec` (which is then cached, so subsequent dirty
    /// reads borrow too).  Callers that only iterate or read `len`/`first`
    /// pay no clone on the fast path.
    ///
    /// **Race fallback:** a thread that loses the `sorted_cache.set` race returns its own equally
    /// sorted+deduped owned view.  Both threads derive it from the same spans, so the two views are
    /// identical; `primary_ref_race_fallback_returns_the_same_sorted_view` pins that claim.
    pub fn primary_ref(&self) -> Cow<'_, [Span]> {
        match &self.state {
            SpanState::Sorted => {
                // The clean path is the per-span fast path *every* renderer takes, and its
                // whole contract is "already sorted + deduped" — asserted only on the
                // dirty→sorted transition before this.  A mutation path that ever leaves
                // `Sorted` with unsorted data would render sections out of order and
                // make `first()` return a non-earliest span, silently, in release.  Pin the
                // invariant at its read boundary; the closed mutation surface means this can
                // only fire on a real regression.
                debug_assert!(
                    self.primary.windows(2).all(|w| w[0] < w[1]),
                    "MultiSpan clean state must be sorted+deduped"
                );
                Cow::Borrowed(self.primary.as_ref())
            }
            SpanState::Unsorted { sorted_cache } => {
                if let Some(cached) = sorted_cache.get() {
                    // The cache is behind `&self`, so the borrowed view is exact.
                    return Cow::Borrowed(cached);
                }
                // `collect` on a `TrustedLen` iterator reserves exactly `len`, so the
                // `into_boxed_slice` below is a no-op; cloning the `SmallVec` first could
                // carry spare capacity and make it shrink (a second allocation).
                let mut out: Vec<Span> = self.primary.iter().copied().collect();
                out.sort_unstable();
                out.dedup();
                debug_assert!(
                    // Strict: the documented invariant is sorted **and deduped**, so
                    // a dropped `dedup()` must trip here rather than pass on `<=`.
                    out.windows(2).all(|w| w[0] < w[1]),
                    "MultiSpan::primary must be sorted by (file, start)"
                );
                // Cache the sorted view so repeated reads between pushes skip
                // the sort; the boxed-slice allocation is one small heap copy
                // against an `O(n log n)` sort per read.  Return a borrow of the
                // cache rather than cloning it: the cache lives behind `&self`,
                // so the borrow is exact and the dirty path costs no extra copy.
                match sorted_cache.set(out.into_boxed_slice()) {
                    Ok(()) => {
                        // Two threads may both compute and both attempt `set`; a
                        // successful `set` or the winner's value is visible here
                        // because `OnceLock` is acquire/release.
                        Cow::Borrowed(sorted_cache.get().expect("just set"))
                    }
                    // We lost the set race. Our sorted+deduped view is byte-identical to the winner's
                    // (`primary_ref_race_fallback_returns_the_same_sorted_view` pins that), and a failed
                    // `set` proves the lock is initialized — so borrow the winner's copy instead of keeping
                    // a second buffer alive for as long as the caller holds this view.
                    Err(_own) => Cow::Borrowed(sorted_cache.get().expect("winner just set")),
                }
            }
        }
    }
}

/// How confident we are that a suggestion is correct.
/// Inspired by rustc's `Applicability`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applicability {
    /// The suggestion can be applied automatically without review.
    MachineApplicable,
    /// The suggestion might be correct, but needs human review.
    MaybeIncorrect,
    /// The suggestion has placeholders that need to be filled in.
    HasPlaceholders,
    /// The applicability is unspecified.
    Unspecified,
}

impl Default for Applicability {
    /// `Unspecified` is the safe fallback: an auto-applied suggestion the
    /// author never classified (API misuse of the default) must not be
    /// treated as machine-applicable without review.
    fn default() -> Self {
        Applicability::Unspecified
    }
}

/// How a suggestion should be displayed.
/// Inspired by rustc's `SuggestionStyle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuggestionStyle {
    /// Show the suggestion inline with the diagnostic.
    #[default]
    ShowAlways,
    /// Show the suggestion code, but hide the message.
    ShowCode,
    /// Show the message, but hide the inline code.
    HideCodeInline,
    /// Hide the suggestion entirely from the user.
    HideCodeAlways,
    /// Completely hidden (only visible to tools, e.g. IDE).
    CompletelyHidden,
}

/// The JSON wire name of an [`Applicability`] variant.
pub fn applicability_name(app: Applicability) -> &'static str {
    match app {
        Applicability::MachineApplicable => "MachineApplicable",
        Applicability::MaybeIncorrect => "MaybeIncorrect",
        Applicability::HasPlaceholders => "HasPlaceholders",
        Applicability::Unspecified => "Unspecified",
    }
}

/// The JSON wire name of a [`SuggestionStyle`] variant.
pub fn suggestion_style_name(style: SuggestionStyle) -> &'static str {
    match style {
        SuggestionStyle::ShowAlways => "ShowAlways",
        SuggestionStyle::ShowCode => "ShowCode",
        SuggestionStyle::HideCodeInline => "HideCodeInline",
        SuggestionStyle::HideCodeAlways => "HideCodeAlways",
        SuggestionStyle::CompletelyHidden => "CompletelyHidden",
    }
}

/// The JSON wire name of an [`AnnotationKind`] variant.
pub fn annotation_kind_name(k: AnnotationKind) -> &'static str {
    match k {
        AnnotationKind::Primary => "Primary",
        AnnotationKind::Secondary => "Secondary",
        AnnotationKind::Note => "Note",
        AnnotationKind::Help => "Help",
    }
}

/// The JSON wire name of a [`chain::ChainEntryKind`] variant.
pub fn chain_entry_kind_name(k: chain::ChainEntryKind) -> &'static str {
    match k {
        chain::ChainEntryKind::Call => "Call",
        chain::ChainEntryKind::Inlined => "Inlined",
        chain::ChainEntryKind::Reference => "Reference",
        chain::ChainEntryKind::Defines => "Defines",
    }
}

/// One part of a suggestion: replace `span` with `replacement`.
///
/// A suggestion with more than one part is an **atomic grouped edit** — the shape rustc models as
/// `Substitution { parts }` and `cargo fix` consumes.  Partial application is the one failure mode
/// that still looks plausible in the output, so the model (and later the fix resolver) treats the
/// parts as one unit.
#[derive(Debug, Clone)]
pub struct SuggestionPart<'src> {
    pub span: Span,
    pub replacement: Cow<'src, str>,
}

/// A structured suggestion with confidence and style metadata.
#[derive(Debug, Clone)]
pub struct Suggestion<'src> {
    pub message: Cow<'src, str>,
    pub applicability: Applicability,
    pub style: SuggestionStyle,
    /// Ordered, non-overlapping parts of one **atomic** edit.
    ///
    /// Empty ⇒ message-only suggestion (a plain help line, the old `span: None, replacement: None`);
    /// one part ⇒ the classic `-`/`+` diff suggestion; several parts ⇒ a grouped fix that renderers
    /// show as one suggestion and `--fix` must apply all-or-nothing.
    ///
    /// `applicability` and `style` are per **suggestion**, not per part: "part 2 of 3 is
    /// maybe-incorrect" is not a representable state, because it would make the all-or-nothing
    /// guarantee unsound.
    ///
    /// **`Box<[..]>`, not an inline `SmallVec`:** `Diagnostic` has a hard 416-byte cap (it is
    /// memcpy'd per batch and must stay within a small number of cache lines), and the inline form of
    /// a `Span` + `Cow` part pushed it over.  The boxed slice is 16 bytes, so the cap gains headroom
    /// instead of losing it; the cost is one allocation per suggestion *that has parts*, on a path
    /// that already allocates its message and the suggestion vector.
    pub(crate) parts: Box<[SuggestionPart<'src>]>,
}

impl<'src> Suggestion<'src> {
    /// The parts of this suggestion (empty for a message-only suggestion).
    #[must_use]
    pub fn parts(&self) -> &[SuggestionPart<'src>] {
        &self.parts
    }

    /// The primary annotation span: the first part's, when there is one.
    #[must_use]
    pub fn span(&self) -> Option<Span> {
        self.parts.first().map(|p| p.span)
    }

    /// The primary replacement: the first part's, when there is one.
    #[must_use]
    pub fn replacement(&self) -> Option<&Cow<'src, str>> {
        self.parts.first().map(|p| &p.replacement)
    }

    /// Build a grouped (atomic) suggestion.
    ///
    /// # Panics
    /// In debug builds, if the parts are not sorted by `span.start` and pairwise disjoint, or if
    /// `parts` is empty (that is [`Diagnostic::with_suggestion`]).  The invariant is asserted at the
    /// single construction point because [`Self`] is `pub` and its fields are public.
    #[must_use]
    pub fn grouped(
        message: impl Into<Cow<'src, str>>,
        applicability: Applicability,
        style: SuggestionStyle,
        parts: impl IntoIterator<Item = SuggestionPart<'src>>,
    ) -> Self {
        let parts: Box<[SuggestionPart<'src>]> = parts.into_iter().collect();
        debug_assert!(
            !parts.is_empty(),
            "a grouped suggestion needs at least one part"
        );
        debug_assert!(
            parts
                .windows(2)
                .all(|w| w[0].span.end_as_usize() <= w[1].span.start_as_usize()
                    && w[0].span.file == w[1].span.file),
            "suggestion parts must be same-file, ordered and non-overlapping: {parts:?}"
        );
        Self {
            message: message.into(),
            applicability,
            style,
            parts,
        }
    }
}

impl<'src> std::fmt::Display for Suggestion<'src> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tag = match self.applicability {
            Applicability::MachineApplicable => "",
            Applicability::MaybeIncorrect => " (maybe incorrect)",
            Applicability::HasPlaceholders => " (has placeholders)",
            Applicability::Unspecified => "",
        };
        write!(f, "{}{}", self.message, tag)
    }
}

/// A segment of styled text, used in notes and help messages.
/// Inspired by rustc's `StringPart`.
#[derive(Debug, Clone)]
pub struct StringPart<'src> {
    pub content: Cow<'src, str>,
    pub style: StringPartStyle,
}

/// Whether a `StringPart` should be highlighted or rendered normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringPartStyle {
    Normal,
    Highlighted,
}

/// A sequence of styled text segments, used for rich diagnostic messages.
/// When rendered, highlighted segments are shown in a distinct color
/// (e.g. bright blue for type names) while normal segments use the default color.
#[derive(Debug, Clone)]
pub struct StyledString<'src>(pub Vec<StringPart<'src>>);

impl<'src> StyledString<'src> {
    pub fn new(parts: Vec<StringPart<'src>>) -> Self {
        StyledString(parts)
    }

    pub fn plain(text: impl Into<Cow<'src, str>>) -> Self {
        StyledString(vec![StringPart {
            content: text.into(),
            style: StringPartStyle::Normal,
        }])
    }

    pub fn highlighted(text: impl Into<Cow<'src, str>>) -> Self {
        StyledString(vec![StringPart {
            content: text.into(),
            style: StringPartStyle::Highlighted,
        }])
    }

    /// Render the styled string as plain text (without ANSI codes).
    pub fn to_plain(&self) -> String {
        self.0.iter().map(|p| p.content.as_ref()).collect()
    }
}

/// A complete compiler diagnostic (error, warning, help, note, or info).
///
/// Architecture inspired by multiple compilers:
/// - **rustc**: Error codes + `^`-underline annotations + suggestions + sub-diagnostics
/// - **Zig**: `referenced by` call chains for traceability
/// - **Austral**: Error type categorization + multi-format output
/// - **Vale**: Structured error variants per compiler pass
///
/// # Lazy humanization
///
/// When built from a structured [`DiagnosticKind`] via
/// [`Diagnostic::error_kind`] / [`fatal_kind`] / [`warning_kind`],
/// `message` / `labels` / `spans` / `help` / `suggestions` stay
/// unfilled until [`humanize`](Self::humanize) runs.  The constructors
/// deliberately skip that step so:
///
/// - **Filtered-out diagnostics pay nothing** — `DiagCtxt::emit` humanizes through
///   the emitter's own [`DiagFilter`] ([`DiagCtxt::humanize_pending_for`]), so a
///   `--only-files`/`--allow`/`--only-codes` run pays no Fluent render for a rejected
///   diagnostic.  What is *not* skipped: diagnostics dropped by `max_errors` (the budget
///   is applied while rendering, so the count is only known afterwards) and diagnostics
///   suppressed by `can_emit_warnings` (those are dropped at `push`, before this).
/// - **i18n language resolves at render time** — Fluent runs against
///   the *current* `Lang`, so a long-lived process (LSP) can
///   `Lang::set` between emits without freezing messages in the
///   language that happened to be active at construction.
///
/// Humanization is the *caller's* step for batches: [`Emitter::emit`] (the
/// single-diagnostic path) humanizes at its render boundary, but every batch entry
/// point renders `&Diagnostic` and cannot mutate, so it requires diagnostics that
/// have already been humanized (`DiagCtxt::humanize_pending`).  The `&mut` batch
/// variants (`emit_all_to`, `emit_all_streaming_to`) do it for you.  Reading these
/// fields before that boundary sees the constructor's defaults: an empty message and
/// a `None` primary span.
///
/// The `Send + Sync` claim (including [`MultiSpan`]'s interior `OnceLock` cache) is
/// pinned below by `static_assertions::assert_impl_all!`, which has better failure
/// messages than a hand-rolled const fn; the duplicate tripwire that lived here was
/// removed rather than left to drift.

/// Bounded `Debug`: shape and tallies, never the payload.
///
/// The derived impl printed `message`, every label, every child, and — worst — `source:
/// Option<&'src str>`, i.e. the full borrowed source text.  A context holding 1 000 diagnostics
/// each borrowing a 100 KB source then emitted ~100 MB into whatever `{:?}` fired, and a panic
/// hook is exactly where that happens by accident.  `sink.rs` writes the same kind of
/// size-reporting impls for that reason; this is the type they all point at.
impl std::fmt::Debug for Diagnostic<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // First 64 chars of the message, marked when truncated — enough to identify the
        // diagnostic in a log line, bounded regardless of message size.
        let mut head: String = self.message.chars().take(64).collect();
        if self.message.chars().nth(64).is_some() {
            head.push('…');
        }
        f.debug_struct("Diagnostic")
            .field("level", &self.level)
            .field("code", &self.code)
            .field("message", &head)
            .field("message_len", &self.message.len())
            .field("labels", &self.labels.len())
            .field("suggestions", &self.suggestions.len())
            .field("source_len", &self.attached_source().map(|(text, _)| text.len()))
            .field("kind", &self.kind.is_some())
            .field("call_chain", &self.call_chain.is_some())
            .finish_non_exhaustive()
    }
}

/// **Considered and rejected (§3.4): an SoA batch-render view.** Parallel arrays of
/// level/code/span/label fields would improve locality for 200+ diagnostic batches, but they
/// duplicate the type system's lifetime work, `Arc`-shared `kind`/`call_chain` fields resist SoA,
/// and the emitter's chunking already bounds each worker's working set.  Rejected until a profile
/// shows batch rendering bound by cache misses rather than by rendering logic.  **Reopening
/// condition (recorded):** the same benchmark run that executes `perf_verdict_pass_batch_shapes`
/// should report batch-render cache-miss counters at 10⁵; reopen only if misses — not render work —
/// dominate, since the verdict pass shrinking 8× does not change this trade by itself.
/// Lifecycle of a diagnostic's derived view (`message`/`labels`/`help`/`suggestions`).
///
/// Replaces the `humanized: bool` + `humanized_lang: u8` + `poisoned: bool` triple, whose
/// invalid combinations (`poisoned && !humanized`, `humanized` with the zero-language
/// sentinel) were excluded only by convention spread across `humanize`, `poison_for_render`,
/// `retry_humanize`, `with_kind`, `can_swap_views` and `labels_mut`.  Encoding the three
/// valid states as an enum makes those combinations unrepresentable and turns every
/// "has this been derived / for which language / is it the placeholder" question into one
/// `match` instead of a field combination the reader has to re-derive.
///
/// `kind_derived_labels` deliberately stays outside: it tracks the derived/user boundary of
/// `labels`, which is independent of the derive phase (a caller can insert through
/// `labels_mut` before or after `humanize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Derivation {
    /// Never derived, or reset by `with_kind`/`retry_humanize`: `message`/`labels` are
    /// caller-owned or still at the constructor defaults.
    Raw,
    /// A live `(kind, lang)` derive.
    Live { lang: u8 },
    /// The internal placeholder written by `poison_for_render` after a contained panic.
    /// Never a `(kind, lang)` derive, so it is never stored in `superseded`.
    Poisoned { lang: u8 },
}

impl Derivation {
    /// Whether the derived fields have been materialized (a poisoned placeholder counts:
    /// it *is* what the renderer will show).
    #[inline]
    fn is_humanized(self) -> bool {
        !matches!(self, Derivation::Raw)
    }

    /// The language the current view belongs to, `None` while `Raw`.
    #[inline]
    fn lang(self) -> Option<u8> {
        match self {
            Derivation::Raw => None,
            Derivation::Live { lang } | Derivation::Poisoned { lang } => Some(lang),
        }
    }

    /// The language of a *live* (non-placeholder) view.
    #[inline]
    fn live_lang(self) -> Option<u8> {
        match self {
            Derivation::Live { lang } => Some(lang),
            _ => None,
        }
    }
}

/// Attached source text plus an optional file anchor.
///
/// `Option<SourceAttachment>` has exactly the three legal states — none, text without a file
/// anchor, and anchored text — and the illegal "file anchor without text" state is unrepresentable.
/// `Some` uses the non-null pointer niche of `&str`, so the whole field is 24 bytes rather than
/// the 32-byte three-variant enum, keeping `Diagnostic` inside its 416-byte guard.
///
/// Ownership boundaries such as the loader's per-file cell need diagnostics
/// that outlive their borrowed source.  Those carry a single optional
/// `Arc<SharedSource>` (`shared_source` below, 8 bytes via pointer niche)
/// instead of widening this borrowed attachment; one shared allocation is
/// created per file and cloned across its diagnostics.
#[derive(Clone, Copy, Debug)]
struct SourceAttachment<'src> {
    text: &'src str,
    file: Option<crate::ast::FileId>,
}

/// Shared canonical source buffer retained across an ownership boundary.
#[derive(Debug)]
pub(crate) struct SharedSource {
    text: std::sync::Arc<str>,
    file: crate::ast::FileId,
}

impl SharedSource {
    pub(crate) fn new(
        text: std::sync::Arc<str>,
        file: crate::ast::FileId,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { text, file })
    }
}

/// Extra source buffers carried by a diagnostic.
///
/// `entries` are the historical per-file foreign sources used for multi-file
/// rendering.  `shared_primary` is the loader/ownership-boundary form of the
/// primary source: one `Arc<SharedSource>` shared by every diagnostic of a
/// file, so the diagnostic can outlive its per-file arena without copying the
/// source or leaking the owner.  Putting both behind the existing single
/// pointer field keeps `Diagnostic` within its 416-byte guard.
#[derive(Clone, Debug, Default)]
struct ForeignSources<'src> {
    shared_primary: Option<std::sync::Arc<SharedSource>>,
    entries: Vec<(crate::ast::FileId, Cow<'src, str>, &'src str)>,
}

pub struct Diagnostic<'src> {
    level: DiagnosticLevel,
    message: Cow<'src, str>,
    code: Option<ErrCode>,
    /// Structured error kind (Vale-style ADT).  When present, the humanizer
    /// can derive `message`, `labels`, and other fields automatically.
    /// Retained (never dropped) as the structured source of truth, so
    /// `humanize` can re-derive when the kind or the language changes.
    kind: Option<std::sync::Arc<DiagnosticKind<'src>>>,
    /// Primary spans (multiple for multi-location diagnostics).
    spans: MultiSpan,
    help: Option<Cow<'src, str>>,
    /// Structured suggestions with applicability and style metadata.
    suggestions: CovariantVec<'src, Suggestion<'src>, 1>,
    /// Multi-span annotations for source-context rendering
    labels: CovariantVec<'src, Label<'src>, 1>,
    /// Zig-style call chain tracing how the error was reached
    call_chain: Option<std::sync::Arc<CallChain<'src>>>,
    /// Retained source text for `^`-underline rendering, plus its optional file anchor.
    ///
    /// `source` and a primary span are independent fields, so a diagnostic could pair a span from
    /// file A with the text of file B and render coordinates from the wrong buffer — silently, and
    /// under A's name.  `human.rs`/`json.rs` gate on a remembered anchor file; `short.rs` (which has
    /// no anchor) had only a comment explaining why it could not check.  Encoding text and anchor
    /// in one `SourceAttachment` makes the pairing unrepresentable rather than convention-enforced:
    /// `None`/unanchored are the legacy migration-safe states, an anchored attachment is
    /// machine-checked by the renderers' `debug_assert!`.
    source: Option<SourceAttachment<'src>>,
    /// Source buffers beyond the borrowed primary attachment: historical
    /// per-file foreign entries plus the ownership-boundary shared primary
    /// source.  A single `Option<Arc<..>>` keeps the diagnostic footprint
    /// unchanged.
    foreign_sources: Option<std::sync::Arc<ForeignSources<'src>>>,
    /// Source file name displayed in the `┌─ <input>:1:1` location header.
    file_name: Cow<'src, str>,
    /// Origin of `file_name`: constructor default, caller-supplied synthetic name, or real path.
    /// Consumers test this one explicit value rather than re-deriving from the string.
    file_name_origin: FileNameOrigin,
    /// Child diagnostics (notes, help messages attached to this diagnostic).
    ///
    /// Measured, not assumed (`diagnostic_size_bounded` prints all three):
    /// `Diagnostic` is 392 bytes against a 416-byte guard, `Subdiag` is 88.  An
    /// inline-1 shape (`enum Children { None, One(Subdiag), Many(Vec<Subdiag>) }`)
    /// needs `max(88, 24) + 8 = 96` bytes where the `Vec` header uses 24, i.e.
    /// `392 - 24 + 96 = 464` — 48 bytes past the guard.  The `One(Box<Subdiag>)`
    /// variant that *would* fit (400 bytes) still heap-allocates, so it saves
    /// nothing.  Hence this stays a `Vec` and the "one note" case pays one
    /// allocation.
    children: Vec<Subdiag<'src>>,
    /// Related errors displayed alongside this diagnostic in a single merged box.
    related_errors: Vec<RelatedError<'src>>,
    /// Whether `spans` were set by a user-facing builder rather than left
    /// at the constructor default.  `humanize()` leaves them alone in that
    /// case instead of deriving fresh primary spans from the kind's labels.
    spans_user_set: bool,
    /// Whether `help` was set by a user-facing builder rather than derived
    /// from `kind`. `humanize()` leaves it alone in that case instead of
    /// silently overwriting it.
    help_user_set: bool,
    /// Whether `suggestions` were set by a user-facing builder; `humanize()`
    /// must not clear/replace them, matching the spans precedent.
    suggestions_user_set: bool,
    /// How many entries at the *front* of `labels` were derived from `kind`
    /// by the last [`humanize`](Self::humanize).  User labels appended after
    /// that block (`with_label`, `with_secondary_label`, `augment`) survive
    /// re-humanization: the derived block is truncated and re-derived in the
    /// new language, the user block is preserved.  Labels are kind-derived
    /// first, then user-added — the same order the builders establish, since
    /// user builders only ever append.
    kind_derived_labels: LabelBoundary,
    /// Lifecycle of the derived view.  See [`Derivation`].
    derivation: Derivation,
    /// Identity epoch of the installed `kind`, bumped by [`Self::with_kind`].  Stamped into every
    /// [`SupersededView`] so the restore path verifies the memo still describes the current kind;
    /// `with_kind`'s eager clear is the fast path, not the only protection.  A `u8` (wrapping)
    /// fits the size guard; `with_kind` clears every stored view, so a wrapped epoch can only be
    /// observed if a future mutator skips that clear more than 256 times.
    kind_epoch: u8,
    /// Views this diagnostic held before recent language switches — see [`SupersededView`].
    ///
    /// Keyed by language.  The restore path stores the view it replaces, so a two-language
    /// alternation is O(1) in both directions with one slot occupied at a time; the remaining
    /// slots are what keep a longer rotation warm.  The count is derived from `N_LANGS`, so
    /// "hold every language except the live one" is the whole rule: a fourth language widens the
    /// memo automatically by one boxed slot, and the `Diagnostic` size guard below is the real
    /// tripwire if that growth no longer fits.
    superseded: [Option<Box<SupersededView<'src>>>; SUPERSEDED_SLOTS],
    /// Cached result of [`stable_id`](Self::stable_id). `0` means "not yet computed".
    ///
    /// `compute_stable_id` feeds its digest through a word-at-a-time mixer (the FNV-1a
    /// walk this comment used to cite is retired) and steers an exact `0` to `1`, so the
    /// sentinel collides only with a full 64-bit avalanche output — a ~2⁻⁶⁴ coincidence
    /// per diagnostic, and even then the only consequence is recomputing on every call,
    /// which still yields a consistent result.  See [`Self::invalidate_stable_id`].
    stable_id_cache: AtomicU64,
}

// `Diagnostic` must stay `Send + Sync`: the emitter's batch path ships `&mut [Diagnostic]`
// chunks to workers, and `compute_verdicts_by`'s parallel branch shares `&Diagnostic` across
// `thread::scope` workers through a `F: Sync` verdict closure.  That only compiles today
// because the borrow checker happens to accept it — nobody pins the surface.  A future `Rc`
// or `RefCell` field would break the claim silently and surface at some distant `spawn` site,
// not at the type.  Pinning it here turns "Diagnostic is parallel-shareable" from a doc
// claim into a build-failure point that points at the definition.
static_assertions::assert_impl_all!(Diagnostic<'static>: Send, Sync);
// `Diagnostic::kind()` and friends hand out references to these, and they are `Arc`-shared into
// every diagnostic a worker renders.  Pinning only `Diagnostic` left the guarantee open one type
// over: a future `Rc`/`RefCell` interior field in the kind or the call chain would break `Sync`
// at some distant generic instantiation instead of here.
static_assertions::assert_impl_all!(crate::diagnostics::kind::DiagnosticKind<'static>: Send, Sync);
static_assertions::assert_impl_all!(crate::diagnostics::chain::CallChain<'static>: Send, Sync);
static_assertions::assert_impl_all!(MultiSpan: Send, Sync);

/// Stored language views = every language except the live one.
///
/// The completeness argument for this cache is `live + stored == N_LANGS`: hold all of them and
/// no rotation re-derives.  Deriving the count from `N_LANGS` rather than hard-coding it means a
/// fourth language widens the memo automatically instead of silently falling back to a re-derive
/// per switch; the price is one more boxed slot (8 bytes) in `Diagnostic`, which the size guard
/// below is the real tripwire for.
const SUPERSEDED_SLOTS: usize = crate::diagnostics::i18n::N_LANGS - 1;
// `Derivation::Live/Poisoned` store the language discriminant in a `u8`
// (`Lang::current() as u8`).  A 257th language would silently truncate discriminants, so two
// languages alias and the superseded-view memo serves the wrong language's view.  `i18n.rs`
// already pins `N_LANGS` against the byte range (next to the discriminants themselves); this pin
// exists because the *dependent* type lives here, so widening `Lang` must fail at least once in
// this file rather than only at a distance.  `i18n.rs` pins the non-zero discriminants and the
// byte-range width; this pin restates the dependent-type obligation where the type lives.
const _: () = assert!(
    crate::diagnostics::i18n::N_LANGS <= u8::MAX as usize + 1,
    "Derivation's language tag is a u8: it cannot represent every language discriminant"
);

/// How many of [`Diagnostic::labels`] came from the kind's last derive.
///
/// The boundary is normally a *count* (kind-derived labels first, user labels appended after),
/// which stays exact only while every mutation is an append.  A caller that inserts before or
/// inside the derived block through [`Diagnostic::labels_mut`] makes the count lie: the next
/// `humanize` would treat inserted user labels as derived (dropping them) and re-append a real
/// derived tail (duplicating it).  `labels_mut` therefore records [`Self::Unknown`], and `humanize`
/// reconciles by **language-invariant identity** — `(span, kind)` — instead of position, never by
/// [`Label::dedup_key`] (which embeds the *localized* message, so a language switch between the
/// surgery and the re-derive would duplicate every derived label).  A derived label re-derives to
/// the same `(span, kind)` and is dropped and rebuilt in the current language, while every label
/// whose `(span, kind)` the fresh block does not produce is user data and survives.
///
/// This used to be a `u32` whose `u32::MAX` value meant "unknown", which made a two-state machine
/// look like an integer: readers had to know the sentinel, `humanize` had to clamp before using it
/// as a length, the invalid state was representable as `Exact(u32::MAX)`, and the memo guard below
/// relied on `len == u32::MAX` being impossible.  The enum makes the two states the only two
/// states; it costs 4 bytes of the `Diagnostic` size guard's headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LabelBoundary {
    /// `labels[..n]` are the derived block; everything after is user data.
    Exact(u32),
    /// `labels_mut()` surgery invalidated the positional boundary: reconcile by `(span, kind)`.
    Unknown,
}

/// One previous materialization of a diagnostic's kind-derived view.
///
/// `humanize` is already free in the same language (`Derivation`'s same-language latch blocks it) and impossible for the
/// batch entry points (they take `&Diagnostic`), so the only repeat left was switching **back** —
/// `En -> Zh -> En` re-ran Fluent for every diagnostic on the third step.  Two per-language slots
/// bound that to a single extra view per language a diagnostic has ever visited, and the `Box`
/// keeps the footprint at two pointers inside the `Diagnostic` size guard.
///
/// Only the language-dependent fields are stored.  `spans` are derived from the *kind's* label spans,
/// which are language-invariant `Span` data, so a restore leaves them alone (they are already
/// populated by the first derivation).
///
/// `children`/`related_errors` are **not** kind-derived: `Humanizer` exposes `message`,
/// `labels`, `help` and `suggestions` only, and `children` are populated exclusively by the
/// user-facing `with_*_note`/`with_*_help` builders.  They are therefore language-invariant
/// and need no memo slot.  If a future `Humanizer` method ever derives them, it must be added
/// here (and to `displace_view`/`install_view`) or a switch-back will mix languages.
#[derive(Clone, Debug)]
/// **Recorded (gated, not taken):** this memo dedups superseded views across *languages* per
/// diagnostic; nothing dedups humanized text across *diagnostics*.  At rustc-scale batches the
/// message text repeats heavily (thousands of the same kind with the same argument values), so a
/// sharded `(lang, kind identity bytes) → Arc<str>` intern consulted in `humanize`'s slug arm
/// before the Fluent render would turn rendering into O(distinct findings).  Gated because it is
/// high-churn and needs measurement first: `DiagnosticKind::feed_identity` already supplies the
/// identity bytes for free, but the lifetime shift (`'src Cow` → interned `Arc<str>`), LRU
/// eviction to bound retention, and the humanize latch interaction are not free.  Profile at 10⁵
/// with realistic kind repetition (the same measured-decision discipline as the `VerdictSet`
/// gate) before adopting.
struct SupersededView<'src> {
    /// The language this view was derived for.
    lang: u8,
    /// Identity epoch of the kind this view was derived from; a mismatch on restore means the
    /// view describes an older kind and must be dropped rather than served.
    kind_epoch: u8,
    message: Cow<'src, str>,
    labels: CovariantVec<'src, Label<'src>, 1>,
    help: Option<Cow<'src, str>>,
    suggestions: CovariantVec<'src, Suggestion<'src>, 1>,
    kind_derived_labels: LabelBoundary,
}

impl<'src> Clone for Diagnostic<'src> {
    fn clone(&self) -> Self {
        Diagnostic {
            level: self.level,
            message: self.message.clone(),
            code: self.code.clone(),
            kind: self.kind.clone(),
            spans: self.spans.clone(),
            help: self.help.clone(),
            suggestions: self.suggestions.clone(),
            labels: self.labels.clone(),
            call_chain: self.call_chain.clone(),
            source: self.source,
            file_name: self.file_name.clone(),
            file_name_origin: self.file_name_origin,
            children: self.children.clone(),
            related_errors: self.related_errors.clone(),
            foreign_sources: self.foreign_sources.clone(),
            spans_user_set: self.spans_user_set,
            help_user_set: self.help_user_set,
            suggestions_user_set: self.suggestions_user_set,
            kind_derived_labels: self.kind_derived_labels,
            derivation: self.derivation,
            kind_epoch: self.kind_epoch,
            // Reset, not clone: `SupersededView` is an optimization, never a second source of truth
            // (`three_language_rotation_is_lossless` pins that any view is reconstructible byte for
            // byte).  Deep-copying it made cloning a multi-language humanized diagnostic O(view) —
            // message, labels, help and suggestions per stored language — which is exactly what
            // `MultiSpan::clone` refuses to do with `sorted_cache`.
            superseded: std::array::from_fn(|_| None),
            stable_id_cache: AtomicU64::new(self.stable_id_cache.load(Ordering::Relaxed)),
        }
    }
}

/// Convert a diagnostic into an owning, detached `'static` diagnostic.
///
/// Used at ownership boundaries that cannot return borrows tied to a
/// self-referential owner (the loader's per-file cell and workspace
/// type-check staging).  All text is made owned, the source buffer attachment
/// is dropped (the caller re-attaches a source from its own lifetime), and
/// parse/checker-only fields that are never present on these paths are
/// validated in debug builds and dropped.  Structured kinds are preserved.
pub(crate) fn diagnostic_into_owned_detached(d: Diagnostic<'_>) -> Diagnostic<'static> {
    let Diagnostic {
        level,
        message,
        code,
        kind,
        spans,
        help,
        suggestions,
        labels,
        call_chain,
        source: _,
        file_name,
        file_name_origin,
        children,
        related_errors,
        foreign_sources,
        spans_user_set,
        help_user_set,
        suggestions_user_set,
        kind_derived_labels,
        derivation: _,
        kind_epoch: _,
        superseded,
        stable_id_cache: _,
    } = d;
    // A real `assert!`, not `debug_assert!`: the two invariants below protect
    // *user-visible output*.  A diagnostic that crossed the ownership boundary
    // with a call chain lost its "referenced by" section; one with foreign
    // sources lost its multi-file sections (or rendered them against the wrong
    // buffer).  In release those were silent losses — a correct-looking
    // diagnostic with a section missing — which this subsystem treats as its
    // worst class.  The same precedent as `SlotSet::insert`'s release assert
    // (loud at the definition site) and `cached_slot_string`'s deliberate
    // release guard.
    assert!(
        call_chain.is_none(),
        "owned-detached diagnostics must not carry call chains"
    );
    assert!(
        foreign_sources.is_none(),
        "owned-detached diagnostics must not carry foreign source tables"
    );
    // `superseded` is a pure optimization (a language-memo cache), so a breach
    // there costs nothing but a re-derive: debug-only is the right strength.
    debug_assert!(
        superseded.iter().all(Option::is_none),
        "owned-detached diagnostics must be raw, not language-memoized"
    );
    Diagnostic {
        level,
        message: Cow::Owned(message.into_owned()),
        code,
        kind: kind.map(|k| Arc::new(diagnostic_kind_into_owned((*k).clone()))),
        spans,
        help: help.map(|h| Cow::Owned(h.into_owned())),
        suggestions: suggestions
            .into_iter()
            .map(suggestion_into_owned)
            .collect::<Vec<_>>()
            .into(),
        labels: labels
            .into_iter()
            .map(label_into_owned)
            .collect::<Vec<_>>()
            .into(),
        call_chain: None,
        source: None,
        file_name: Cow::Owned(file_name.into_owned()),
        file_name_origin,
        children: children.into_iter().map(subdiag_into_owned).collect(),
        related_errors: related_errors.into_iter().map(related_into_owned).collect(),
        foreign_sources: None,
        spans_user_set,
        help_user_set,
        suggestions_user_set,
        kind_derived_labels,
        derivation: Derivation::Raw,
        kind_epoch: 0,
        superseded: std::array::from_fn(|_| None),
        stable_id_cache: AtomicU64::new(0),
    }
}

fn label_text_into_owned(text: LabelText<'_>) -> LabelText<'static> {
    match text {
        LabelText::Text(text) => LabelText::Text(Cow::Owned(text.into_owned())),
        LabelText::Slug(slug) => LabelText::Slug(slug),
        LabelText::Slug1(slug, arg) => LabelText::Slug1(slug, Cow::Owned(arg.into_owned())),
        LabelText::SlugN(slug, pairs) => LabelText::SlugN(
            slug,
            pairs
                .into_iter()
                .map(|(key, value)| (key, Cow::Owned(value.into_owned())))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
    }
}

fn label_into_owned(label: Label<'_>) -> Label<'static> {
    Label {
        span: label.span,
        message: label_text_into_owned(label.message),
        kind: label.kind,
    }
}

fn suggestion_part_into_owned(part: SuggestionPart<'_>) -> SuggestionPart<'static> {
    SuggestionPart {
        span: part.span,
        replacement: Cow::Owned(part.replacement.into_owned()),
    }
}

fn suggestion_into_owned(suggestion: Suggestion<'_>) -> Suggestion<'static> {
    Suggestion {
        message: Cow::Owned(suggestion.message.into_owned()),
        applicability: suggestion.applicability,
        style: suggestion.style,
        parts: suggestion
            .parts
            .into_iter()
            .map(suggestion_part_into_owned)
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    }
}

fn styled_into_owned(styled: StyledString<'_>) -> StyledString<'static> {
    StyledString(
        styled
            .0
            .into_iter()
            .map(|part| StringPart {
                content: Cow::Owned(part.content.into_owned()),
                style: part.style,
            })
            .collect(),
    )
}

fn subdiag_into_owned(sub: Subdiag<'_>) -> Subdiag<'static> {
    Subdiag {
        level: sub.level,
        message: sub.message.map(|m| Cow::Owned(m.into_owned())),
        styled_message: sub.styled_message.map(styled_into_owned),
        span: sub.span,
        labels: sub
            .labels
            .into_iter()
            .map(label_into_owned)
            .collect::<Vec<_>>()
            .into(),
    }
}

fn related_into_owned(related: RelatedError<'_>) -> RelatedError<'static> {
    RelatedError {
        code: related.code,
        message: Cow::Owned(related.message.into_owned()),
        span: related.span,
        label: related.label.map(|l| Cow::Owned(l.into_owned())),
    }
}

fn diagnostic_kind_into_owned(kind: DiagnosticKind<'_>) -> DiagnosticKind<'static> {
    use DiagnosticKind as K;
    match kind {
        K::TypeMismatch {
            expected,
            found,
            span,
            found_span,
            reason,
            context,
        } => K::TypeMismatch {
            expected: Cow::Owned(expected.into_owned()),
            found: Cow::Owned(found.into_owned()),
            span,
            found_span,
            reason: reason.map(|r| Cow::Owned(r.into_owned())),
            context,
        },
        K::NoSuchField {
            field_name,
            type_name,
            span,
        } => K::NoSuchField {
            field_name: Cow::Owned(field_name.into_owned()),
            type_name: Cow::Owned(type_name.into_owned()),
            span,
        },
        K::ArgumentTypeMismatch {
            callee,
            param_name,
            expected,
            found,
            span,
            param_span,
        } => K::ArgumentTypeMismatch {
            callee: Cow::Owned(callee.into_owned()),
            param_name: Cow::Owned(param_name.into_owned()),
            expected: Cow::Owned(expected.into_owned()),
            found: Cow::Owned(found.into_owned()),
            span,
            param_span,
        },
        K::NameNotFound {
            name,
            span,
            suggestions,
        } => K::NameNotFound {
            name: Cow::Owned(name.into_owned()),
            span,
            suggestions,
        },
        K::DuplicateDefinition {
            name,
            this_span,
            original_span,
        } => K::DuplicateDefinition {
            name: Cow::Owned(name.into_owned()),
            this_span,
            original_span,
        },
        K::ContractNonBool {
            clause,
            found,
            span,
        } => K::ContractNonBool {
            clause: Cow::Owned(clause.into_owned()),
            found: Cow::Owned(found.into_owned()),
            span,
        },
        K::ImplMissingMethod {
            trait_name,
            method_name,
            impl_span,
            trait_span,
        } => K::ImplMissingMethod {
            trait_name: Cow::Owned(trait_name.into_owned()),
            method_name: Cow::Owned(method_name.into_owned()),
            impl_span,
            trait_span,
        },
        K::Comptime {
            kind,
            span,
            traceback,
        } => K::Comptime {
            kind,
            span,
            traceback,
        },
    }
}

impl<'src> Diagnostic<'src> {
    /// Convert into an owning, detached `'static` diagnostic.
    ///
    /// See [`diagnostic_into_owned_detached`].  This consumes `self` rather
    /// than cloning so callers on ownership boundaries avoid a second copy.
    pub(crate) fn into_owned_detached(self) -> Diagnostic<'static> {
        diagnostic_into_owned_detached(self)
    }

    /// Convert into an owning `'static` diagnostic while retaining the source
    /// attachment as a shared [`Arc<str>`] canonical buffer.
    ///
    /// Used at ownership boundaries that cannot return borrows tied to a
    /// self-referential owner (the loader's per-file cell).  The source bytes
    /// are the owner's canonical allocation, so no copy is made; diagnostics
    /// that did not carry source text stay unattached.  An unanchored source is
    /// anchored to `file`, which restores the renderers' span/file pairing
    /// check across the loader boundary.
    pub(crate) fn into_owned_with_source(
        self,
        shared: std::sync::Arc<SharedSource>,
    ) -> Diagnostic<'static> {
        let had_source = self.source.is_some()
            || self
                .foreign_sources
                .as_deref()
                .is_some_and(|sources| sources.shared_primary.is_some());
        let mut owned = diagnostic_into_owned_detached(self);
        if had_source {
            owned.foreign_sources = Some(std::sync::Arc::new(ForeignSources {
                shared_primary: Some(shared),
                entries: Vec::new(),
            }));
        }
        owned
    }

    // ── Read-only accessors ─────────────────────────────────────────
    pub fn level(&self) -> DiagnosticLevel {
        self.level
    }
    pub fn message(&self) -> &str {
        debug_assert!(
            self.kind.is_none() || self.derivation.is_humanized(),
            "read message() before humanize()"
        );
        &self.message
    }
    pub(crate) fn message_unchecked(&self) -> &str {
        &self.message
    }

    /// Has this diagnostic been through [`Self::humanize`]?
    ///
    /// The batch entry points render `&Diagnostic` and never mutate, so they
    /// `debug_assert!` this in their filtering phase: a caller that skipped
    /// `DiagCtxt::humanize_pending` used to get silently wrong output (files keyed on
    /// pre-materialization spans, an empty message), which is the one failure mode
    /// this subsystem keeps re-discovering.
    #[inline]
    pub(crate) fn is_humanized(&self) -> bool {
        self.derivation.is_humanized()
    }

    /// The message a renderer should show, with the release-mode fallback applied.
    ///
    /// The legitimate path pays one bool read and returns a borrow.  Only a
    /// diagnostic that skipped `humanize()` — the contract breach the batch entry
    /// points can merely `debug_assert!`, because they take `&Diagnostic` — takes the
    /// kind-rendering arm.  Routing the renderers through this turns "empty
    /// user-visible diagnostic in release" into degraded-but-correct output, which is
    /// this subsystem's stated worst-case policy ("a fallback for the fallback must be
    /// total"); `unhumanized_fallback` already existed and was consumed by `Display`
    /// alone, so the batch path shipped nothing.
    #[inline]
    pub(crate) fn display_message(&self) -> std::borrow::Cow<'_, str> {
        if self.derivation.is_humanized() {
            return std::borrow::Cow::Borrowed(&self.message);
        }
        match self.unhumanized_fallback() {
            Some(fallback) => std::borrow::Cow::Owned(fallback),
            // No kind means it was built with a literal message, which is already
            // what `self.message` holds.
            None => std::borrow::Cow::Borrowed(self.message_unchecked()),
        }
    }

    /// The message to print for a kind-built diagnostic that was never humanized.
    ///
    /// `Some` only for that (contract-violating) shape; `Display` uses it as a
    /// release-mode fallback so a skipped `humanize()` cannot ship an empty
    /// user-visible message.  `None` on every legitimate path, so the hot path pays
    /// one `Option` check and no allocation.
    ///
    /// `message()` deliberately does **not** use this: it returns `&str`, so a
    /// fallback would have to leak or cache the rendering.  `Display` is the
    /// user-facing surface, which is why the guarantee lives there.
    pub(crate) fn unhumanized_fallback(&self) -> Option<String> {
        if self.derivation.is_humanized() {
            return None;
        }
        let kind = self.kind.as_deref()?;
        let mut out = String::new();
        kind.message().render_into_owned(&mut out);
        if out.is_empty() {
            // A kind whose slug is missing from every bundle renders nothing; make
            // the breach visible instead of empty.
            out.push_str("<unhumanized diagnostic>");
        }
        Some(out)
    }
    pub fn code(&self) -> Option<&ErrCode> {
        self.code.as_ref()
    }
    pub fn kind(&self) -> Option<&DiagnosticKind<'src>> {
        self.kind.as_deref()
    }
    pub fn spans(&self) -> &MultiSpan {
        &self.spans
    }
    pub fn help(&self) -> Option<&str> {
        // Match `display_message`'s totality policy: a contract breach degrades, it
        // does not abort a batch.  Debug builds catch the breach loudly at the accessor;
        // in release an un-humanized kind-built diagnostic simply has no help yet.
        debug_assert!(
            self.kind.is_none() || self.derivation.is_humanized(),
            "read help() before humanize()"
        );
        self.help.as_deref()
    }
    pub fn suggestions(&self) -> &[Suggestion<'src>] {
        // Same totality policy as `help()`.
        debug_assert!(
            self.kind.is_none() || self.derivation.is_humanized(),
            "read suggestions() before humanize()"
        );
        &self.suggestions
    }
    pub fn labels(&self) -> &[Label<'src>] {
        // Same totality policy as `help()`: degraded (no underlines), not a panic
        // outside the emitter's per-diagnostic catch_unwind.
        debug_assert!(
            self.kind.is_none() || self.derivation.is_humanized(),
            "read labels() before humanize()"
        );
        &self.labels
    }

    /// The files this diagnostic's labels point at.
    ///
    /// Unlike [`labels`](Self::labels) this accessor does **not** require the
    /// diagnostic to be humanized: it reads the raw label vector, so a
    /// kind-built diagnostic that has not been derived yet still reports the
    /// files its (already attached) labels name.  That matters for the
    /// workspace driver, which registers a **foreign source** for every file
    /// a diagnostic mentions — a cross-file label in a not-yet-humanized
    /// diagnostic would otherwise be invisible, and the renderer could not
    /// draw the foreign section.
    ///
    /// The list may repeat a file (one entry per label); the caller decides
    /// whether it wants the distinct set.
    pub(crate) fn label_spans(&self) -> impl Iterator<Item = crate::ast::Span> + '_ {
        self.labels.iter().map(|lbl| lbl.span)
    }
    pub fn call_chain(&self) -> Option<&CallChain<'src>> {
        self.call_chain.as_deref()
    }
    /// The attached source text and optional file anchor, regardless of
    /// whether the attachment is borrowed or shared across an owner boundary.
    fn attached_source(&self) -> Option<(&str, Option<crate::ast::FileId>)> {
        if let Some(source) = self.source {
            return Some((source.text, source.file));
        }
        self.foreign_sources
            .as_deref()
            .and_then(|sources| sources.shared_primary.as_deref())
            .map(|shared| (shared.text.as_ref(), Some(shared.file)))
    }

    /// Foreign source entries (excluding the shared primary source), exposed
    /// to renderers that iterate cross-file sections.
    pub(crate) fn foreign_sources(
        &self,
    ) -> &[(crate::ast::FileId, std::borrow::Cow<'src, str>, &'src str)] {
        self.foreign_sources
            .as_deref()
            .map(|sources| sources.entries.as_slice())
            .unwrap_or(&[])
    }

    pub fn source(&self) -> Option<&str> {
        self.attached_source().map(|(text, _)| text)
    }
    pub fn file_name(&self) -> &str {
        &self.file_name
    }
    pub fn children(&self) -> &[Subdiag<'src>] {
        &self.children
    }
    pub fn children_mut(&mut self) -> &mut Vec<Subdiag<'src>> {
        &mut self.children
    }
    pub fn related_errors(&self) -> &[RelatedError<'src>] {
        &self.related_errors
    }

    // ── Mutable accessors ───────────────────────────────────────────
    pub fn labels_mut(&mut self) -> &mut CovariantVec<'src, Label<'src>, 1> {
        // Exact-count surgery (add one label, remove another) would otherwise satisfy
        // `labels.len() == kind_derived_labels` and let the next switch-back serve a memo that
        // predates the edits.  Invalidate unconditionally; a re-derive is cheap and correct.
        self.clear_superseded();
        // The derived/user boundary is a COUNT, and positional reasoning breaks the moment a
        // caller inserts before or inside the derived block — an inserted user label would be
        // silently dropped as "derived", and the old derived tail re-appended as "user"
        // (duplicated).  Poison the count so the next `humanize` reconciles by `(span, kind)` —
        // language-invariant identity, not the localized `dedup_key` — instead of position; see
        // `LabelBoundary::Unknown`.
        self.kind_derived_labels = LabelBoundary::Unknown;
        &mut self.labels
    }
    pub fn related_errors_mut(&mut self) -> &mut Vec<RelatedError<'src>> {
        &mut self.related_errors
    }
    /// Attach the file segment this diagnostic came from.
    ///
    /// Takes `&'src str`, not `Option`: a diagnostic's source identifies *which
    /// file segment* it came from, and a wrong one is structurally
    /// undetectable at emission time (a wrong snippet looks exactly like a
    /// right one).  Keeping the "source was cleared" state unrepresentable is
    /// the only reliable defence, so there is deliberately no path that sets it
    /// back to `None`.
    ///
    /// This setter **overwrites** (builders legitimately set a fixture source and then override it)
    /// and drops the `(source, source_file)` pairing, which described the old buffer.  First-attach
    /// wins is enforced where a second producer could otherwise race the first: the single
    /// producer-side attach point,
    /// [`DiagCtxt::attach_source`](crate::diagnostics::collector::DiagCtxt::attach_source)'s
    /// `is_none` guard.
    pub fn set_source(&mut self, source: &'src str) {
        // Overwrite, and drop the pairing: the `(source, source_file)` pair described the *old*
        // buffer, so keeping it would let the renderers' span/file assert validate a mismatch it
        // cannot see.  First-attach-wins is a property of the single producer-side attach point
        // (`DiagCtxt::attach_source`), not of this setter: builder chains legitimately set a fixture
        // default and then override it, and a guard here silently ignored the override.
        self.source = Some(SourceAttachment {
            text: source,
            file: None,
        });
    }

    /// [`Self::set_source`] for a producer that also knows which file `source` is.
    ///
    /// The renderers `debug_assert!` the span/file pairing when this is recorded; the plain
    /// [`Self::set_source`] leaves it unknown, which is the migration-safe default.
    pub fn set_source_for(&mut self, file: crate::ast::FileId, source: &'src str) {
        self.source = Some(SourceAttachment {
            text: source,
            file: Some(file),
        });
    }

    /// The file `source` belongs to, when the producer recorded it (see
    /// [`Self::set_source_for`]).
    #[must_use]
    pub fn source_file(&self) -> Option<crate::ast::FileId> {
        self.attached_source().and_then(|(_, file)| file)
    }
    pub fn set_file_name(&mut self, file_name: impl AsRef<str>) {
        // Deliberately `AsRef<str>`, not `Into<Cow<'src, str>>`: the `Cow` form
        // would let a borrowed rename stay borrow-free, but it forces every
        // caller's *signature chain* to name `'src` (three E0621 sites in
        // `main.rs`), so the cure costs more than the copy it saves — a rename
        // happens once per diagnostic, while the lifetime plumbing would be
        // permanent.  `with_file_name` remains the borrow-preserving
        // constructor for callers that do know the lifetime.
        self.file_name = Cow::Owned(file_name.as_ref().to_owned());
        self.file_name_origin = if is_real_file_name(self.file_name.as_ref()) {
            FileNameOrigin::Real
        } else {
            FileNameOrigin::Synthetic
        };
        // `stable_id` hashes the file name, so a rename must invalidate a
        // previously computed id (otherwise a stale id keyed to the old name
        // is returned, reintroducing cross-file collisions).
        self.invalidate_stable_id();
    }

    /// Mark the current spans as deliberately set, so a later [`humanize`]
    /// keeps them instead of rebuilding them from the primary labels.
    ///
    /// [`humanize`]: Self::humanize
    pub(crate) fn mark_spans_user_set(&mut self) {
        self.spans_user_set = true;
    }

    pub fn with_foreign_source(
        mut self,
        file: FileId,
        name: impl Into<Cow<'src, str>>,
        source: &'src str,
    ) -> Self {
        let sources = self
            .foreign_sources
            .get_or_insert_with(std::sync::Arc::default);
        let sources = std::sync::Arc::make_mut(sources);
        if !sources.entries.iter().any(|(f, _, _)| *f == file) {
            sources.entries.push((file, name.into(), source));
        }
        // `stable_id` hashes `file_name_for(first span)`, which resolves through
        // `foreign_sources` whenever the primary name is not real (the constructor's
        // `<input>` default) — so a new foreign entry can change the id.
        self.invalidate_stable_id();
        self
    }

    pub fn source_for_file(&self, file: FileId) -> Option<&str> {
        // Only answer from the primary side when it actually carries text: a producer may attach spans
        // without a source, and a foreign entry for the *same* file is a legal coexistence — returning
        // early here silently hid text that exists.
        if self.spans().first().is_some_and(|s| s.file == file)
            && let Some((source, _)) = self.attached_source()
        {
            return Some(source);
        }
        self.foreign_sources()
            .iter()
            .find(|(f, _, _)| *f == file)
            .map(|(_, _, s)| *s)
    }

    /// Whether this diagnostic carries a caller-supplied, real file name (not the constructor
    /// default and not a synthetic `<...>` placeholder).
    ///
    /// The explicit default/synthetic/real state is classified once at the builder boundary;
    /// consumers only test `Real`.
    fn has_real_file_name(&self) -> bool {
        self.file_name_origin == FileNameOrigin::Real
    }

    pub fn file_name_for(&self, file: FileId) -> Option<&str> {
        // As with `source_for_file`: an unset name defaults to `<input>`, which is not an answer for a
        // real file — fall through to the registered foreign entry instead.
        if self.spans().first().is_some_and(|s| s.file == file) && self.has_real_file_name() {
            return Some(self.file_name());
        }
        self.foreign_sources()
            .iter()
            .find(|(f, _, _)| *f == file)
            .map(|(_, n, _)| n.as_ref())
    }

    /// A deterministic identifier derived from `(code, first primary span,
    /// message, file_name)`, for tools to deduplicate / track diagnostics
    /// across runs.  `file_name` participates so identical code/spans/messages
    /// in different files do not collide.
    ///
    /// **`level` is deliberately excluded**: an error and a warning that share
    /// code, span and message are the same *finding* at two severities, and a
    /// `set_level` escalation should not change its identity (which is why
    /// `set_level` is absent from the invalidation list below).  Consumers that
    /// need to distinguish them must key on `(stable_id, level)`.
    ///
    /// Computed once with a word-at-a-time mixer (**single accumulator**, unlike
    /// `content_hash_of`'s four independent lanes — the four fields feed one digest sequentially, so
    /// there is no lane structure to exploit, and the `AtomicU64` cache below makes this a
    /// once-per-diagnostic cost; the per-byte FNV-1a walk this doc used to cite is retired) and
    /// cached in an [`AtomicU64`]; when the
    /// inputs are unchanged, a second call is just a relaxed load. Every
    /// entry point that can mutate the fields above
    /// ([`with_code`](Self::with_code), [`with_code_str`](Self::with_code_str),
    /// [`with_span`](Self::with_span), [`with_additional_span`](Self::with_additional_span),
    /// [`augment`](Self::augment), [`humanize`](Self::humanize),
    /// [`set_file_name`](Self::set_file_name),
    /// [`with_foreign_source`](Self::with_foreign_source), and
    /// [`adorn_with_span`](Self::adorn_with_span)) clears the cache via
    /// [`invalidate_stable_id`](Self::invalidate_stable_id), so callers
    /// always see a value consistent with the current inputs.
    ///
    /// **Lifecycle:** the id is stable *after* the first `humanize()`.  For a
    /// kind-built diagnostic the constructor's primary span is `None`; the first
    /// derive fills it in from the kind's labels, so that one call changes a hashed
    /// input.  Every later derive (e.g. an LSP language switch) changes nothing
    /// hashed — the message identity comes from the kind's slug and arguments, and
    /// the spans are language-invariant structural data.  A tool that dedups on this
    /// id must therefore read it at or after the render boundary (where the emitter
    /// has humanized), not from a freshly constructed diagnostic.
    ///
    /// **Asymmetry, stated:** the hash covers `(canonical code, first sorted span, message
    /// identity, file name)`; it deliberately excludes user `labels`, `children`,
    /// `related_errors` and the call chain.  Two diagnostics identical on the hashed inputs but
    /// different in those presentation fields therefore share an id.  That is correct for
    /// finding-tracking (the finding *is* the same) and wrong for output-tracking (the rendered
    /// box differs); an output-tracking consumer must key on the full rendered form instead.
    pub fn stable_id(&self) -> u64 {
        let cached = self.stable_id_cache.load(Ordering::Relaxed);
        if cached != 0 {
            // Debug-only oracle: cache coherence is maintained by convention across every mutator
            // (`invalidate_stable_id`).  A missed invalidation would silently return a stale id,
            // the exact cross-run dedup corruption this accessor exists to prevent.  Recomputation
            // is allocation-free and idempotent, so this is a pure debug tax.
            #[cfg(debug_assertions)]
            {
                let recomputed = self.compute_stable_id();
                debug_assert_eq!(
                    cached, recomputed,
                    "stable_id cache is stale: a mutator of a hashed field did not call invalidate_stable_id"
                );
            }
            return cached;
        }
        let id = self.compute_stable_id();
        self.stable_id_cache.store(id, Ordering::Relaxed);
        id
    }

    #[inline]
    fn compute_stable_id(&self) -> u64 {
        // Word-at-a-time mixer in the same *family* as `content_hash_of`, but single-lane
        // (one accumulator) rather than that function's four independent lanes: the four fields
        // feed one digest in sequence, there is no per-lane parallelism to exploit, and the
        // `AtomicU64` cache makes this a once-per-diagnostic cost.  The reason FNV-1a was retired
        // applies unchanged: it paid one loop-carried multiply *per byte*, so a 200-byte message was
        // 200 dependent multiplies before the diagnostic could be deduped.  This mixes 8 bytes per
        // step with an `h ^= h >> 29` avalanche, cutting the dependency chain by ~8x on the dedup
        // path.
        //
        // Swapping the core is allowed by this accessor's own contract ("a
        // cross-*run* key, not a persisted one"); what must NOT change is the
        // length-prefix discipline below, which is the fix for the NUL-boundary
        // collision, so it is preserved verbatim — and the tail is additionally
        // tagged with its own length so `"a\0"` and `"a"` cannot collapse into
        // one zero-padded word.
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h: u64 = K ^ 0x2545_F491_4F6C_DD1D;
        let feed_bytes = |h: &mut u64, bytes: &[u8]| {
            let mut chunks = bytes.chunks_exact(8);
            for chunk in &mut chunks {
                let w = u64::from_le_bytes(chunk.try_into().expect("chunks_exact(8)"));
                *h = (*h ^ w).wrapping_mul(K);
                *h ^= *h >> 29;
            }
            let rem = chunks.remainder();
            if !rem.is_empty() {
                let mut buf = [0u8; 8];
                buf[..rem.len()].copy_from_slice(rem);
                let w = u64::from_le_bytes(buf) ^ (1u64 << (rem.len() * 8));
                *h = (*h ^ w).wrapping_mul(K);
                *h ^= *h >> 29;
            }
        };
        // A macro wrapper because the closure needs `&mut h`, which a second
        // closure could not borrow alongside it.
        macro_rules! feed_bytes {
            ($bytes:expr) => {
                feed_bytes(&mut h, $bytes)
            };
        }
        // Every variable-length field is length-prefixed rather than
        // NUL-separated: a message containing `\0` used to shift the field
        // boundaries, so `message = "a\0b", file = "c"` hashed identically to
        // `message = "a", file = "b\0c"` and two distinct diagnostics collapsed
        // in a tool's dedup set — exactly the failure `stable_id` exists to
        // prevent.  (This changes every stable id once; the field is a
        // cross-*run* key, not a persisted one.)
        // A macro, not a second closure: `feed` already borrows `h` mutably.
        macro_rules! feed_field {
            ($field:expr) => {{
                let field: &str = $field;
                feed_bytes!(&(field.len() as u64).to_le_bytes());
                feed_bytes!(field.as_bytes());
            }};
        }
        match self.code() {
            Some(c) => {
                feed_bytes!(&[1u8]);
                // `canonical`, not `code`: the latter echoes the verbatim
                // spelling for `ErrCode::unknown("e030")`, while
                // `PartialEq`/`Hash` treat it as `E030`.  Hashing the verbatim
                // form would let two `==` diagnostics emit different ids,
                // breaking the dedup contract this accessor exists for.
                feed_field!(c.canonical());
            }
            None => feed_bytes!(&[0u8]),
        }
        match self.spans().first() {
            Some(span) => {
                feed_bytes!(&[1u8]);
                // **Not** `span.file`: `FileId` is process-local (assignment varies with file-set
                // order and LSP re-opens), so hashing it made the same finding carry different
                // ids across runs — the opposite of this accessor's cross-run contract.
                //
                // What is hashed instead is the *name* that file resolves to, through the same
                // accessor the renderers use.  Relying on `self.file_name()` below alone was not
                // enough: it is the constructor default `<input>` unless a producer set it, and an
                // `augment`ed diagnostic can carry a span whose file's name lives in
                // `foreign_sources`.  Two diagnostics from different files then hashed identically
                // and merged in a tool's dedup set — the failure this accessor exists to prevent.
                // Ids change once (the accessor's documented latitude).
                match self.file_name_for(span.file) {
                    Some(name) => feed_field!(name),
                    None => feed_bytes!(&[0u8]),
                }
                feed_bytes!(&span.start.to_le_bytes());
                feed_bytes!(&span.end.to_le_bytes());
            }
            None => feed_bytes!(&[0u8]),
        }
        // Feed the message's *identity*, not its rendering.
        //
        // For a kind-built diagnostic the identity is the Fluent slug plus its
        // argument values — every one of them language-invariant — so `Lang::set`
        // (the LSP re-translation contract) cannot change a `stable_id`.  Hashing
        // the rendered text made the same finding emitted under `En` in one run and
        // `Zh` in another carry two different ids, i.e. the exact silent
        // double-report this accessor exists to prevent; the doc only reasoned
        // about excluding `level`.
        //
        // Manually built diagnostics have no slug, so they keep hashing their text
        // (there is nothing more stable to hash).  This changes every kind-built id
        // once — allowed by the accessor's own contract ("a cross-*run* key, not a
        // persisted one"), the same latitude the length-prefix fix used.
        // **Comptime tracebacks and `total`/`dropped`:** the traceback is a bounded window
        // (`kind::Traceback`), and this walk hashes the *message* the window produces — the frame
        // slugs plus the marker.  `Traceback::len()`/`dropped()` are deliberately **not** hashed:
        // eliding more of a stack whose retained window and marker are identical cannot change a
        // single rendered byte, and this accessor's contract is that two diagnostics which render
        // the same share an id (dedup would otherwise split one finding by stack depth alone).
        // Hashing the counts would be the regression, not the fix.
        let mut fed_message_identity = false;
        if let Some(kind) = self.kind.as_deref() {
            // An explicit work stack, so the walk is recursive in behaviour but linear in
            // code.  The previous hand-nested arms fed a *nested* `Joined`'s tag and bare
            // slug names only — dropping its pairs and its `Static` parts — so two
            // diagnostics differing solely in an inner slug's argument values (or inner
            // text) hashed identically and silently merged in a tool's dedup set.  `joined`
            // is public, so `joined(vec![joined(vec![...])])` is constructible, which made
            // that a real collision class; ids at depth >= 2 change once, the same latitude
            // as the length-prefix fix.
            //
            // The variant tags (`0`/`1`/`2`) and the length prefixes are exactly the ones the
            // inline arms used, so this refactors the walk, not the encoding.  Parts are
            // pushed reversed so they are fed in order.
            // **Resolved:** `kind.message()` for a `Comptime` with a traceback *did* build the
            // whole `Joined` (`Vec` + boxed slice) per `compute_stable_id`, and the walk hashed
            // the locale-owned bullet `Static`.  `DiagnosticKind::feed_identity` now walks the
            // message data structurally (slugs + argument values) and overrides the `Comptime`
            // arm with a locale-independent frame-list encoding, so neither cost remains; the
            // structural arms are byte-equivalent to the generic walk at a fixed locale
            // (`structural_identity_feeding_matches_the_generic_walk`).
            // One source of truth: `DiagnosticKind::feed_identity` walks the message data
            // (slugs + argument values), and overrides the Comptime arm to hash its traceback
            // frame-by-frame — without materializing the `Joined` and without the locale-owned
            // bullet.  Ids change once (the accessor's contract: a cross-*run* key).
            kind.feed_identity(&mut |bytes| feed_bytes(&mut h, bytes));
            fed_message_identity = true;
        }
        if !fed_message_identity {
            // `message_unchecked`, not `message()`: `stable_id` is a public
            // accessor with no documented humanize precondition, so it must not
            // debug-panic on a kind-built diagnostic read before `humanize()`.
            feed_field!(self.message_unchecked());
        }
        // The file NAME (not `FileId`, which is process-local) so two
        // diagnostics with identical code/span/message in different files do
        // not collide and silently suppress each other in a tool's dedupe
        // set.  `set_file_name`/`with_file_name` therefore invalidate the
        // cache: a caller that reads the id, renames, and reads again must see
        // a new id keyed to the new name, not the stale one.
        feed_field!(self.file_name());
        // The JSON renderer reserves one `id` for its internal-error placeholder
        // (`INTERNAL_ERROR_ID`).  A real id that happens to equal it — the hash
        // is unbounded, so ~2^-64 per diagnostic — would make a tool that
        // dedups or suppresses by `id` merge a genuine diagnostic with the
        // placeholder.  Steer the collision away deterministically rather than
        // asserting: this accessor must stay total.
        // The `!h` argument below is total *for the first steer*, but the zero-steer after it
        // maps an exact-0 hash to `1`.  If the reserved id were ever `1`, that remains the one
        // reachable collision: case-analysis gives `h != IEI` → output `h` (or `1` when `h == 0`)
        // and `h == IEI` → `!IEI ≠ 1`, so the hole is exactly `INTERNAL_ERROR_ID == 1`.  Pin it
        // here so a future constant change fails the build instead of silently merging a real
        // diagnostic with the JSON placeholder in downstream dedup sets.
        const _: () = assert!(
            crate::diagnostics::renderers::json::INTERNAL_ERROR_ID != 1,
            "stable_id's zero-steer maps an exact-0 hash to 1; 1 must not be the reserved placeholder id"
        );
        let h = if h == crate::diagnostics::renderers::json::INTERNAL_ERROR_ID {
            // Complement, not `^ 1`: `h ^ 1` is total *unless* `INTERNAL_ERROR_ID == 1`, in which
            // case `h == 1 -> 0` and the zero-steer below restores `1` — right back onto the
            // placeholder.  `!h` is total for every input: `!h == 0` only at `h == u64::MAX`
            // (steered to `1`), and `!h == INTERNAL_ERROR_ID` has no solution.
            !h
        } else {
            h
        };
        // `0` is the cache's "not computed" sentinel (`stable_id_cache`), so it must never be
        // stored: an avalanche output of exactly 0 (2^-64) would otherwise be recomputed on every
        // call, contradicting the field doc's "steers an exact 0 to 1" promise.  Ordered after the
        // `INTERNAL_ERROR_ID` steer so a `0` produced by that xor is also steered.
        if h == 0 { 1 } else { h }
    }

    /// Clears the [`stable_id`](Self::stable_id) cache.
    ///
    /// Every mutator that changes `code`, the first primary span, `message`,
    /// **`file_name`**, or **`foreign_sources`** must call this.  The hashed file
    /// name comes from `file_name_for(first span)`, which falls back to
    /// `foreign_sources` when the primary name is the `<input>` default (or the
    /// span's file differs), so a foreign-source change is a hashed-input change
    /// even when `file_name` itself is untouched.  Entry points that only touch
    /// fields not covered by the hash (`source`, `level`, `labels`,
    /// `related_errors`, `children`, `suggestions`, `help`, `call_chain`) do not
    /// need to — the cache is naturally immune to those changes.
    ///
    /// `file_name` belongs in the *covered* list: the id hashes the file *name*
    /// (not the `FileId`) so identical diagnostics in different files stay
    /// distinct in a tool's dedup set.  An earlier version of this comment listed
    /// it as unhashed while `set_file_name`/`with_file_name` correctly
    /// invalidated — exactly the reading that would reintroduce the cross-file
    /// collision.  `kind` is special-cased: `with_kind` invalidates because
    /// `humanize` turns the kind into the hashed message.
    #[inline]
    fn invalidate_stable_id(&mut self) {
        self.stable_id_cache.store(0, Ordering::Relaxed);
    }

    /// Whether this diagnostic passes the filter described by `opts`.
    ///
    /// Builds a [`DiagFilter`] from `opts` on every call, which is O(filter_size)
    /// allocations.  For checking many diagnostics against the same options
    /// (e.g. inside a loop), build the filter once with
    /// [`DiagFilter::from_opts`] and call [`matches_filter_with`] instead.
    ///
    /// [`matches_filter_with`]: Diagnostic::matches_filter_with
    pub fn matches_filter(&self, opts: &DiagOpts) -> bool {
        DiagFilter::from_opts(opts).matches(self)
    }

    /// Whether this diagnostic passes a pre-built [`DiagFilter`].
    ///
    /// Loop-safe counterpart of [`Diagnostic::matches_filter`]: the caller builds the filter
    /// once and reuses it across many diagnostics, so the per-diagnostic cost is O(1) hash
    /// lookups rather than O(filter_size) allocations.
    pub fn matches_filter_with(&self, filter: &DiagFilter) -> bool {
        filter.matches(self)
    }
}

/// A child diagnostic attached to a parent `Diagnostic`.
/// Inspired by rustc's `Subdiag` — used for notes, help, or secondary
/// labels that are logically part of the same diagnostic group.
#[derive(Debug, Clone)]
pub struct Subdiag<'src> {
    pub level: DiagnosticLevel,
    /// Plain-text form of the message.
    ///
    /// `None` when the message exists only as [`styled_message`]
    /// ([`styled_message`]: Self::styled_message) — the plain form is then
    /// derived on demand by [`plain_message`](Self::plain_message) instead of
    /// being materialized at construction time.
    pub message: Option<Cow<'src, str>>,
    /// Optional styled version of the message, with highlighted parts.
    /// When present, the glyph renderer uses this instead of the plain
    /// `message` to render rich text with color highlights.
    pub styled_message: Option<StyledString<'src>>,
    /// Optional source span for the child.  Retained for tooling and other
    /// backends; the human renderer renders only the message, so this is
    /// currently carried but not drawn.
    pub span: Option<Span>,
    /// Child labels.  Retained for tooling and other backends; the human
    /// renderer renders only the message, so these are currently carried
    /// but not drawn.
    pub labels: CovariantVec<'src, Label<'src>, 1>,
}

/// A related error displayed alongside the primary diagnostic in a single
/// merged box.  Each related error has its own error code, message, and
/// optional source span — for example, a type mismatch [E030] aggregated
/// into a duplicate definition [E019] diagnostic.
#[derive(Debug, Clone)]
pub struct RelatedError<'src> {
    pub code: Option<ErrCode>,
    pub message: Cow<'src, str>,
    pub span: Option<Span>,
    /// Optional label for the related span.  Retained for tooling and other
    /// backends; the human renderer shows only `message`/`code`.
    pub label: Option<Cow<'src, str>>,
}

impl<'src> Subdiag<'src> {
    /// Create a new sub-diagnostic.
    pub fn new(level: DiagnosticLevel, message: impl Into<Cow<'src, str>>) -> Self {
        Subdiag {
            level,
            message: Some(message.into()),
            styled_message: None,
            span: None,
            labels: CovariantVec::new(),
        }
    }

    /// Plain-text message, borrowing the stored form when present and
    /// deriving it from [`styled_message`](Self::styled_message) otherwise.
    pub fn plain_message(&self) -> Cow<'_, str> {
        match (&self.message, &self.styled_message) {
            (Some(message), _) => Cow::Borrowed(message.as_ref()),
            (None, Some(styled)) => Cow::Owned(styled.to_plain()),
            (None, None) => Cow::Borrowed(""),
        }
    }

    /// Create a note sub-diagnostic.
    pub fn note(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Note, message)
    }

    /// Create a help sub-diagnostic.
    pub fn help_sub(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Help, message)
    }

    /// Attach a source span to this sub-diagnostic.
    pub fn with_span(mut self, span: Span) -> Self {
        self.span = Some(span);
        self
    }

    /// Add a label to this sub-diagnostic.
    pub fn with_label(mut self, span: Span, label: impl Into<LabelText<'src>>) -> Self {
        self.labels.push(Label::new(span, label));
        self
    }
}

thread_local! {
    /// Pins this thread's batch parallelism (tests, and `Emitter::with_parallelism`).
    static PARALLELISM_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Threads available for a diagnostic batch — detected **once per process**.
///
/// One source for every consumer.  `humanize_slice_parallel` kept a static `OnceLock`, while
/// `Emitter::new`, `Emitter::with_parallelism` and `prebuild_chunk_len` each called
/// `std::thread::available_parallelism()` themselves, so any new policy (a cgroup-aware limit, say)
/// would have to be implemented three times and could land in one place and not the others.  The
/// thread-local override exists because the emitter's forced worker count must move *both* knobs:
/// a batch forced to one worker that still spawns humanize threads is not "forced to one thread".
///
/// `available_parallelism` is a `sched_getaffinity` syscall on Linux and a process's affinity mask
/// does not change under it, so the detection is cached; the override is checked first and is cheap.
pub(crate) fn host_parallelism() -> usize {
    static AVAILABLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(pinned) = PARALLELISM_OVERRIDE.with(std::cell::Cell::get) {
        return pinned;
    }
    *AVAILABLE
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get))
}

/// Pin this thread's batch parallelism; `None` restores detection (see [`host_parallelism`]).
pub(crate) fn set_host_parallelism_override(threads: Option<usize>) {
    PARALLELISM_OVERRIDE.with(|cell| cell.set(threads.map(|n| n.max(1))));
}

/// The current thread's pinned batch parallelism, if any.
///
/// Exists so an RAII guard can restore the *previous* value rather than blindly clearing it (a
/// nested pin would otherwise drop the outer one).
pub(crate) fn host_parallelism_override() -> Option<usize> {
    PARALLELISM_OVERRIDE.with(std::cell::Cell::get)
}

/// Humanize a slice in parallel above a shared threshold.
///
/// `keep` selects which diagnostics are humanized — the emitter's `&mut` entry points pass their
/// `DiagFilter`, the collector passes `|_| true`.  Both sites used to carry their own copy of the
/// threshold, the chunking formula and a cached `available_parallelism`, which is exactly the
/// drift this helper removes.
///
/// Sound for the reasons the collector documents: `Lang` is a process-global atomic, the chunks
/// are disjoint `&mut`, every per-diagnostic cache is diagnostic-local, and each `humanize` goes
/// through [`Diagnostic::humanize_contained`], so one broken diagnostic costs a placeholder
/// instead of the batch.  Output is order-independent by construction — each call touches only
/// its own diagnostic — so the split cannot change a byte.
/// The `keep` predicate runs on worker threads and **must be total**: a panic in it propagates
/// and unwinds the whole emit, unlike a render panic (which `humanize_contained` turns into a
/// placeholder).  Wrapping it in `catch_unwind` would convert a caller bug into silent output
/// loss, so the contract is stated rather than contained.
/// Returns whether some diagnostic the `keep` predicate **rejected** is still un-humanized.
///
/// That summary is fused into the same traversal instead of costing a second walk: the collector's
/// `humanize_pending_for` needs exactly this bit to decide whether the contiguous frontier can be
/// trusted, and it used to re-scan the whole suffix for it right after this call had already visited
/// every element.  One predicate evaluation per diagnostic, one pass.
pub(crate) fn humanize_slice_parallel<'a, F>(diags: &mut [Diagnostic<'a>], keep: F) -> bool
where
    F: Fn(&Diagnostic<'a>, usize) -> bool + Sync,
{
    humanize_slice_parallel_with(diags, keep, host_parallelism())
}

/// [`humanize_slice_parallel`] with the worker count passed in.
///
/// **Deferred (P2-6):** every batch still pays `threads × (spawn + scope teardown)`
/// (~50 µs/thread, per this function's own pricing).  A process-global parked worker pool
/// would remove that floor and let `PARALLEL_HUMANIZE_MIN` drop, but it is a lifecycle
/// rewrite (park/shutdown, per-job panic capture, a wedged `keep` predicate must degrade to
/// this scoped path, not stall future batches) and compounds with the verdict parallelization.
/// Scheduled as its own effort; `thread::scope` stays the fallback under `shuttle`.
///
/// The emitter's parallel batch knows the count it is using (`Emitter::parallelism`), and reading it
/// back through a thread-local override leaked that pin into every later batch on the thread.  Taking
/// the count as an argument is the fix; the delegating wrapper keeps the collector's call sites and
/// the process-wide default working.
/// Steal unit for the parallel humanize / verdict passes.
///
/// The chunk must be a **work-stealing unit**, not a spawn unit.  `len.div_ceil(threads)` produced
/// exactly `threads` chunks and spawned exactly `threads` workers, so each worker popped one chunk
/// and exited: the claim loop never redistributed anything, and one heavy chunk still set the batch
/// wall clock — the tail-imbalance the claim loop was written to fix.  A fixed unit makes both
/// passes converge on `total_work / workers`, while the spawn count stays capped at `workers`
/// (spawn pricing is what the parallel gates bound).
pub(crate) const PARALLEL_STEAL_UNIT: usize = 32;

/// [`PARALLEL_STEAL_UNIT`]-sized mutable chunks with their absolute offsets.
pub(crate) fn steal_units_mut<T>(slice: &mut [T]) -> Vec<(usize, &mut [T])> {
    slice
        .chunks_mut(PARALLEL_STEAL_UNIT)
        .enumerate()
        .map(|(i, s)| (i * PARALLEL_STEAL_UNIT, s))
        .collect()
}

/// [`PARALLEL_STEAL_UNIT`]-sized lockstep chunks of an immutable input and its mutable output.
pub(crate) fn steal_units_pair<'a, T, U>(
    input: &'a [T],
    output: &'a mut [U],
) -> Vec<(&'a [T], &'a mut [U])> {
    // Release assert: `zip` would silently stop at the shorter side, dropping the tail units from
    // the pass with no signal — the "silently wrong output, no crash" class this subsystem refuses
    // everywhere else (`SlotSet::insert`, `MultiSpan::primary_ref`).  One `usize` compare per batch.
    assert_eq!(
        input.len(),
        output.len(),
        "steal units must stay index-aligned"
    );
    input
        .chunks(PARALLEL_STEAL_UNIT)
        .zip(output.chunks_mut(PARALLEL_STEAL_UNIT))
        .collect()
}

/// Run the humanize loop over one work unit, returning whether any rejected diagnostic in it
/// stayed un-humanized.  The worker closure, the zero-spawned drain, and the serial outer arm all
/// call this one definition so their behaviour cannot drift.
fn humanize_chunk<'a, F>(slice: &mut [Diagnostic<'a>], base: usize, keep: &F) -> bool
where
    F: Fn(&Diagnostic<'a>, usize) -> bool,
{
    let mut dropped_unhumanized = false;
    for (i, diag) in slice.iter_mut().enumerate() {
        if keep(diag, base + i) {
            diag.humanize_contained();
        } else if !diag.is_humanized() {
            dropped_unhumanized = true;
        }
    }
    dropped_unhumanized
}

pub(crate) fn humanize_slice_parallel_with<'a, F>(
    diags: &mut [Diagnostic<'a>],
    keep: F,
    workers: usize,
) -> bool
where
    // The index parameter is the diagnostic's position **within `diags`**: the collector's verdict
    // slice is aligned to a superset range, so the predicate needs to know which diagnostic it is
    // answering for.  Every other caller ignores it with `_`.
    F: Fn(&Diagnostic<'a>, usize) -> bool + Sync,
{
    // Armed here as well as in the emitter: the collector calls this directly, and a `Lang::set`
    // between the chunks' humanize and the emit's render is the same mixed-language hazard.
    #[cfg(debug_assertions)]
    let _in_flight = crate::diagnostics::i18n::EmitInFlight::new();
    /// A spawn costs ~50 µs, so chunking pays only once the unit count is well past it.
    const PARALLEL_HUMANIZE_MIN: usize = 64;
    /// Where this pass actually goes parallel.
    ///
    /// `PARALLEL_HUMANIZE_MIN` is only a **necessary** floor: the claim loop needs `units / 2 >= 2`
    /// units to keep two workers busy, i.e. `ceil(len / PARALLEL_STEAL_UNIT) >= 4`, i.e.
    /// `len >= 3 * UNIT + 1` (= 97).  For `len ∈ [MIN, 96]` there is one unit per worker, so the
    /// batch stays serial through the `else` below.  Naming the derived constant is what stops the
    /// next tuning pass from "fixing" the comparison and silently reopening that window — a comment
    /// defending an interaction does not survive an edit, a constant does.
    const PARALLEL_EFFECTIVE_MIN: usize =
        3 * PARALLEL_STEAL_UNIT + 1;
    const _: () = assert!(
        PARALLEL_HUMANIZE_MIN <= PARALLEL_EFFECTIVE_MIN,
        "the derived cutoff must not be below its necessary floor"
    );
    let threads = if diags.len() >= PARALLEL_EFFECTIVE_MIN {
        // Gate on the **work granularity** ([`PARALLEL_STEAL_UNIT`]), not on the spawn cutoff: a
        // 100-diagnostic batch has 4 steal units and (say) 8 workers, but `len / MIN == 1` ran it
        // single-threaded — the claim loop never got units to balance.  Two units per worker keeps
        // the worst case at one idle worker.
        //
        // **The effective serial cutoff is `3 * PARALLEL_STEAL_UNIT + 1` (97), not
        // `PARALLEL_HUMANIZE_MIN` (64):** parallelism needs `units / 2 >= 2` ⇒ `ceil(len/32) >= 4`
        // ⇒ `len >= 97`; `units / 2 == 1` for `len ∈ [64, 96]`, so `MIN` is only a *necessary*
        // floor, not the point where parallelism begins.  That window is handled by the outer
        // `else` below (the direct per-diagnostic serial loop); `threads > 1` here therefore
        // implies `threads >= 2`, and there is no second serial path.  This note exists so the
        // next person tuning the constant does not "fix" the comparison and silently
        // reintroduce the loss window.
        let units = diags.len().div_ceil(PARALLEL_STEAL_UNIT);
        workers.min(units / 2).max(1)
    } else {
        1
    };
    if threads > 1 {
        let keep = &keep;
        // **Chunk stealing** over fixed-size units, not a static partition.  Humanize cost varies
        // with message length and kind complexity (the render path already carries a weight model
        // for exactly this reason), so `len.div_ceil(threads)` slices gave one heavy chunk that set
        // the batch wall clock while the other workers idled — and because that shape also produced
        // exactly `threads` chunks, no worker ever claimed a second one and the claim loop was dead
        // weight.  With [`PARALLEL_STEAL_UNIT`] chunks a worker that finishes early pops the next
        // unit; the spawn count stays capped at `workers`/`threads`, and the lock is off every
        // per-diagnostic path (one pop per unit, at most `len / 32` of them).
        let units = steal_units_mut(diags);
        // `threads` is already `min(units / 2)` with a floor of 1, and this arm only runs for
        // `threads > 1`, so it is `>= 2` here and can never exceed `units.len()` (the old
        // `.min(units.len())` and an inner serial branch were both dead).
        let chunks_mutex = std::sync::Mutex::new(units);
        let chunks: &std::sync::Mutex<_> = &chunks_mutex;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            // `Builder::spawn_scoped`, not `scope.spawn`: the latter panics on an OS spawn
            // failure, so a diagnostic dump under memory pressure would abort instead of
            // degrading.  If a spawn fails, the workers already running drain the shared queue
            // (the unit list is claimed under a mutex), so breaking is a correct degradation, not a
            // partial batch.  Only the zero-spawned case needs the serial drain below.
            let mut spawned = 0usize;
            for _ in 0..threads {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut dropped_unhumanized = false;
                    loop {
                        let claimed = chunks.lock().unwrap_or_else(|e| e.into_inner()).pop();
                        let Some((base, slice)) = claimed else {
                            break;
                        };
                        dropped_unhumanized |= humanize_chunk(slice, base, keep);
                    }
                    dropped_unhumanized
                }) {
                    Ok(handle) => {
                        handles.push(handle);
                        spawned += 1;
                    }
                    Err(_) => break,
                }
            }
            let mut dropped_unhumanized = false;
            for handle in handles {
                // `join`'s panic is re-raised rather than folded into `false`: `humanize_contained`
                // already contains render panics, so anything reaching here is a real bug and must
                // not become a silently-clean batch.
                match handle.join() {
                    Ok(chunk_dropped) => dropped_unhumanized |= chunk_dropped,
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            if spawned == 0 {
                // No worker ever started: run the same loop on this thread over the untouched
                // claim list, so the batch is still fully processed.
                loop {
                    let claimed = chunks.lock().unwrap_or_else(|e| e.into_inner()).pop();
                    let Some((base, slice)) = claimed else {
                        break;
                    };
                    dropped_unhumanized |= humanize_chunk(slice, base, keep);
                }
            }
            dropped_unhumanized
        })
    } else {
        humanize_chunk(diags, 0, &keep)
    }
}

impl<'src> Diagnostic<'src> {
    // ── Constructors ───────────────────────────────────────────────

    pub fn new(level: DiagnosticLevel, message: impl Into<Cow<'src, str>>) -> Self {
        Diagnostic {
            level,
            message: message.into(),
            code: None,
            kind: None,
            spans: MultiSpan::default(),
            help: None,
            suggestions: CovariantVec::new(),
            labels: CovariantVec::new(),
            call_chain: None,
            source: None,
            file_name: DEFAULT_FILE_NAME.into(),
            file_name_origin: FileNameOrigin::Default,
            children: Vec::new(),
            related_errors: Vec::new(),
            foreign_sources: None,
            derivation: Derivation::Raw,
            kind_epoch: 0,
            superseded: std::array::from_fn(|_| None),
            spans_user_set: false,
            help_user_set: false,
            suggestions_user_set: false,
            kind_derived_labels: LabelBoundary::Exact(0),
            stable_id_cache: AtomicU64::new(0),
        }
    }

    pub fn error(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Error, message)
    }

    pub fn fatal(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Fatal, message)
    }

    pub fn warning(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Warning, message)
    }

    /// Create an error diagnostic from a structured [`DiagnosticKind`].
    ///
    /// # Lazy humanization
    ///
    /// `message` / `labels` / `spans` / `help` / `suggestions` stay
    /// unfilled until [`humanize`](Self::humanize) runs.  The constructor
    /// deliberately skips that step so:
    ///
    /// - **Filtered-out diagnostics pay nothing** — those dropped by
    ///   `max_errors` or suppressed warnings (`can_emit_warnings = false`)
    ///   are never humanized.
    /// - **i18n language resolves at render time** — Fluent runs against
    ///   the *current* `Lang`, so a long-lived process (LSP) can
    ///   `Lang::set` between emits without freezing messages in the
    ///   language that happened to be active at construction.
    ///
    /// Humanization is the *caller's* step for batches: [`Emitter::emit`] (the
    /// single-diagnostic path) humanizes at its render boundary, but every batch entry
    /// point renders `&Diagnostic` and cannot mutate, so it requires diagnostics that
    /// have already been humanized (`DiagCtxt::humanize_pending`).  The `&mut` batch
    /// variants (`emit_all_to`, `emit_all_streaming_to`) do it for you.  Reading these
    /// fields before that boundary sees the constructor's defaults: an empty message and
    /// a `None` primary span.
    /// `kind` is retained (never dropped) as the structured source of
    /// truth so `humanize()` can re-run if the kind is replaced.
    pub fn error_kind(kind: DiagnosticKind<'src>) -> Self {
        let mut diag = Self::new(DiagnosticLevel::Error, "");
        diag.kind = Some(std::sync::Arc::new(kind));
        diag
    }

    /// Create a fatal diagnostic from a structured [`DiagnosticKind`].
    ///
    /// See [`error_kind`](Self::error_kind) for the lazy-humanization
    /// contract: derived fields stay unfilled until `humanize()` runs.
    pub fn fatal_kind(kind: DiagnosticKind<'src>) -> Self {
        let mut diag = Self::new(DiagnosticLevel::Fatal, "");
        diag.kind = Some(std::sync::Arc::new(kind));
        diag
    }

    /// Create a warning diagnostic from a structured [`DiagnosticKind`].
    ///
    /// See [`error_kind`](Self::error_kind) for the lazy-humanization
    /// contract: derived fields stay unfilled until `humanize()` runs.
    pub fn warning_kind(kind: DiagnosticKind<'src>) -> Self {
        let mut diag = Self::new(DiagnosticLevel::Warning, "");
        diag.kind = Some(std::sync::Arc::new(kind));
        diag
    }

    pub fn help_diag(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Help, message)
    }

    pub fn note(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Note, message)
    }

    pub fn info(message: impl Into<Cow<'src, str>>) -> Self {
        Self::new(DiagnosticLevel::Info, message)
    }

    // ── Builder methods ────────────────────────────────────────────

    /// Set the primary source span for this diagnostic.
    ///
    /// Spans set here are preserved across [`humanize`](Self::humanize);
    /// they are not overwritten by spans derived from a `kind`.
    ///
    /// This replaces the whole span list, dropping any spans previously added
    /// by [`with_additional_span`](Self::with_additional_span); call
    /// `with_span` first when combining the two.
    pub fn with_span(mut self, span: Span) -> Self {
        self.spans = MultiSpan::new(span);
        self.spans_user_set = true;
        self.invalidate_stable_id();
        self
    }

    /// Add a secondary primary span (for multi-location diagnostics).
    ///
    /// Like [`with_span`](Self::with_span), this survives `humanize`.
    pub fn with_additional_span(mut self, span: Span) -> Self {
        self.spans.push(span);
        self.spans_user_set = true;
        // Restore the sorted/deduped invariant *where it breaks*. Compacting only at derivation time
        // left a post-humanize append unsorted forever, because the language latch short-circuits the
        // next derivation — every reader then re-sorted per read, the cost the batch prep exists to remove.
        self.spans.compact();
        self.invalidate_stable_id();
        self
    }

    /// Set the error code (e.g. `ErrCode::TypeMismatch` → `E030`).
    pub fn with_code(mut self, code: ErrCode) -> Self {
        self.code = Some(code);
        self.invalidate_stable_id();
        self
    }

    /// Convenience: set error code by string (backward compat).
    ///
    /// Prefer `with_code(ErrCode::new(...))` for the new API.
    ///
    /// Unlike `ErrCode::new`, this never panics on an unknown code: the code
    /// is validated against the table and, if absent, stored as-is so
    /// `title()` / `category()` / `explain()` fall back to their generic
    /// "unknown" values.  Safe for untrusted or dynamically-built strings.
    pub fn with_code_str(mut self, code: impl AsRef<str>) -> Self {
        let code = code.as_ref();
        // An empty code is neither "code-less" nor a code: `ErrCode::unknown("")` made
        // `Display` print empty brackets (`[ ERROR] …`) and gave the diagnostic a filter
        // identity (`allow_codes` containing `""`) that no CLI spelling can produce.
        // Code-less is a well-defined state; this maps the degenerate spelling onto it.
        self.code = if code.is_empty() {
            None
        } else {
            Some(match ErrCode::try_new(code) {
                Ok(ec) => ec,
                Err(e) => ErrCode::unknown(e.0.into_owned()),
            })
        };
        self.invalidate_stable_id();
        self
    }

    /// Add a help message.
    pub fn with_help(mut self, help: impl Into<Cow<'src, str>>) -> Self {
        self.help = Some(help.into());
        // User help survives `humanize`; kind-derived help fills only
        // when the caller has not supplied its own.
        self.help_user_set = true;
        self
    }

    /// Add a single suggestion with the default (`Unspecified`) applicability
    /// and `ShowAlways` style.
    ///
    /// Classify via [`with_suggestion_style`](Self::with_suggestion_style)
    /// when the applicability is known (e.g. compiler-derived fixes).
    pub fn with_suggestion(mut self, suggestion: impl Into<Cow<'src, str>>) -> Self {
        self.suggestions.push(Suggestion {
            message: suggestion.into(),
            applicability: Applicability::default(),
            style: SuggestionStyle::ShowAlways,
            parts: Box::default(),
        });
        self.suggestions_user_set = true;
        self
    }

    /// Add a suggestion with explicit applicability and style.
    pub fn with_suggestion_style(
        mut self,
        suggestion: impl Into<Cow<'src, str>>,
        applicability: Applicability,
        style: SuggestionStyle,
    ) -> Self {
        self.suggestions.push(Suggestion {
            message: suggestion.into(),
            applicability,
            style,
            parts: Box::default(),
        });
        self.suggestions_user_set = true;
        self
    }

    /// Add a **structural** suggestion: a source span plus its replacement
    /// text.  The glyph renderer emits this as a two-line diff inside the
    /// source section, prefixed with a dim `√` (U+221A SQUARE ROOT,
    /// MachineApplicable) or `?` (MaybeIncorrect) applicability glyph on
    /// each diff line.  Single-line spans only: multi-line spans fall back
    /// to the text-only suggestion path.
    pub fn with_span_suggestion(
        mut self,
        span: Span,
        replacement: impl Into<Cow<'src, str>>,
        message: impl Into<Cow<'src, str>>,
        applicability: Applicability,
    ) -> Self {
        self.suggestions.push(Suggestion {
            message: message.into(),
            applicability,
            style: SuggestionStyle::ShowAlways,
            parts: [SuggestionPart {
                span,
                replacement: replacement.into(),
            }]
            .into_iter()
            .collect(),
        });
        self.suggestions_user_set = true;
        self
    }

    /// Replace suggestions list.
    pub fn with_suggestions(mut self, suggestions: Vec<Suggestion<'src>>) -> Self {
        self.suggestions = suggestions.into();
        self.suggestions_user_set = true;
        self
    }

    /// Add a labeled sub-span for multi-span highlighting.
    ///
    /// **Decision, pinned by `user_primary_labels_do_not_extend_the_derived_spans`:** a user label
    /// does *not* contribute to [`MultiSpan`](crate::diagnostics::MultiSpan) when `humanize` derives
    /// the span set from the kind.  Only the kind's own `Primary` labels populate it; user labels are
    /// drawn but never widen the section's span set.  This is a choice, not an oversight — including
    /// them would make a section's headers depend on decorative labels a caller added for
    /// highlighting, and would silently change output for every type-built diagnostic that also
    /// carries a user label.  Callers that want the span set to include their span use
    /// [`with_span`](Self::with_span), which also disables derivation.
    pub fn with_label(mut self, span: Span, label: impl Into<LabelText<'src>>) -> Self {
        self.labels.push(Label::new(span, label));
        self
    }

    /// Add a secondary (tilde-underline) label.
    pub fn with_secondary_label(mut self, span: Span, label: impl Into<LabelText<'src>>) -> Self {
        self.labels.push(Label::secondary(span, label));
        self
    }

    /// Attach a related error to be displayed alongside this diagnostic
    /// in a single merged box (e.g. a type mismatch aggregated into a
    /// duplicate definition diagnostic).
    pub fn with_related(mut self, err: RelatedError<'src>) -> Self {
        self.related_errors.push(err);
        self
    }

    /// Attach a call chain (Zig-style `referenced by`).
    pub fn with_call_chain(mut self, chain: CallChain<'src>) -> Self {
        self.call_chain = Some(std::sync::Arc::new(chain));
        self
    }

    /// Attach source text for `^`-underline rendering.
    ///
    /// The source is borrowed from the caller (e.g. the driver's source
    /// buffer), so no copy is made.
    pub fn with_source(mut self, source: &'src str) -> Self {
        // Overwrite (builder semantics: the last attach in the chain wins) and drop the pairing,
        // which described the previous buffer.  A guard here broke the fixture idiom
        // `warn_diag().with_source(real_src)` — the helper's own source silently survived, so the
        // batch built a table for one buffer while the single path looked up another.
        self.source = Some(SourceAttachment {
            text: source,
            file: None,
        });
        self
    }

    /// [`Self::with_source`] for a producer that also knows which file `source` is — see
    /// [`Self::set_source_for`] for why the pairing is recorded.
    pub fn with_source_for(mut self, file: crate::ast::FileId, source: &'src str) -> Self {
        self.source = Some(SourceAttachment {
            text: source,
            file: Some(file),
        });
        self
    }

    /// Set the source file name for the `┌─ <file>:1:1` location header.
    pub fn with_file_name(mut self, file_name: impl Into<Cow<'src, str>>) -> Self {
        self.file_name = file_name.into();
        self.file_name_origin = if is_real_file_name(self.file_name.as_ref()) {
            FileNameOrigin::Real
        } else {
            FileNameOrigin::Synthetic
        };
        self.invalidate_stable_id();
        self
    }

    /// Set the structured diagnostic kind (Vale-style ADT).
    ///
    /// When present, the humanizer can derive `message`, `labels`, and other
    /// fields from the kind's structured data, producing more precise error
    /// messages than a flat string.
    ///
    /// **Interaction with user-set fields (deliberate):** the `spans_user_set` / `help_user_set` /
    /// `suggestions_user_set` flags are sticky, so a span attached before this call survives — and
    /// now points at the *previous* kind's coordinates while the message comes from the new kind.
    /// That is the documented cost of write-once provenance (the same reason `set_source` is
    /// write-once); a caller that re-kinds a diagnostic must re-attach the span (`with_span`) or
    /// clear the user block.  Nothing here silently rewrites a user-owned location.
    pub fn with_kind(mut self, kind: DiagnosticKind<'src>) -> Self {
        self.kind = Some(std::sync::Arc::new(kind));
        // A new kind gets a new identity epoch: a stored view stamped with the old epoch is
        // rejected on restore even if an eager `clear_superseded` is ever missed.
        self.kind_epoch = self.kind_epoch.wrapping_add(1);
        // A new kind must be materialized by the next `humanize()`, and the
        // cached `stable_id` (hashed over `(code, span, message)`) is stale
        // until then — invalidate it exactly like every other mutator.
        // `Raw` also clears the placeholder state: a new kind re-derives from scratch.
        self.derivation = Derivation::Raw;
        // A stored view describes the **old** kind; the switch-back path in `humanize` checks
        // only `can_swap_views()` + the cached language, so without this a re-kind followed by a
        // language round-trip serves the old kind's message while `kind()` is the new one.
        self.clear_superseded();
        self.invalidate_stable_id();
        self
    }

    /// Add a highlighted note child (styled text with type/name highlights).
    ///
    /// The plain-text form is derived lazily by
    /// [`Subdiag::plain_message`], so a note that is never rendered (filtered
    /// out by `max_errors` / `only_codes`, say) never allocates it.
    pub fn with_highlighted_note(mut self, styled: StyledString<'src>) -> Self {
        self.children.push(Subdiag {
            level: DiagnosticLevel::Note,
            message: None,
            styled_message: Some(styled),
            span: None,
            labels: CovariantVec::new(),
        });
        self
    }

    /// Add a highlighted help child (styled text with type/name highlights).
    pub fn with_highlighted_help(mut self, styled: StyledString<'src>) -> Self {
        self.children.push(Subdiag {
            level: DiagnosticLevel::Help,
            message: None,
            styled_message: Some(styled),
            span: None,
            labels: CovariantVec::new(),
        });
        self
    }

    /// `humanize` with this crate's containment policy applied.
    ///
    /// `Emitter::emit` already wraps its single-diagnostic humanize in `catch_unwind` and
    /// documents "the same policy as the batch paths" — which was false: the batch entry
    /// points (`emit_all_to`, `emit_all_streaming_to`) and `DiagCtxt::humanize_pending*`
    /// let a panic abort the entire emit.  Worse, `humanize` mutates before it can fail (it
    /// drains `labels` and `mem::take`s `message`), so the abort also left the batch
    /// half-derived.
    ///
    /// One broken diagnostic now costs one placeholder line, which is the subsystem's
    /// stated worst case ("a fallback for the fallback must be total").  This family has
    /// already shipped one panic on a `pub` path (`stable_id`'s fixed stack), so the
    /// exposure is not hypothetical.
    pub(crate) fn humanize_contained(&mut self) {
        // Hold the language across both the derive and `poison_for_render`: the placeholder's
        // `Derivation::Poisoned { lang }` must name the language the failed derive ran under,
        // not whatever a concurrent `Lang::set` left behind.
        let snapshot = crate::diagnostics::i18n::LangSnapshot::enter(
            crate::diagnostics::i18n::Lang::current(),
        );
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.humanize())).is_err() {
            self.poison_for_render();
        }
        drop(snapshot);
    }

    /// Make a diagnostic renderable after `humanize` panicked mid-way.
    ///
    /// Deliberately **total**: every field `humanize` can have touched before the panic is
    /// overwritten, so no half-derived state survives (a drained label list, a `mem::take`n
    /// message, a stale derived-label count).  Spans and user-set structural fields are left
    /// alone — they are the diagnostic's identity — and the placeholder message is what makes
    /// the failure visible instead of empty.
    ///
    /// **Why `labels` keeps only the user tail:** `humanize` stages the fresh derived
    /// block into a scratch vector and splices it into `self.labels` only after
    /// `for_each_label` completes.  A panic inside `for_each_label` therefore leaves
    /// `self.labels` untouched (old derived block + user tail, old boundary intact).
    /// This function drops only the old derived prefix according to
    /// [`LabelBoundary::Exact`], preserving caller-supplied user labels; `Unknown`
    /// cannot distinguish the two by position, so it keeps all of them and lets the
    /// next reconcile decide identity.  The label surgery is not allocation-only —
    /// `for_each_label` renders and allocates per label — and the pinned test below
    /// covers this contained-panic path.
    fn poison_for_render(&mut self) {
        const PLACEHOLDER: &str = "<internal: diagnostic humanization panicked>";
        // A view stored before the panic describes fields this function is about to overwrite;
        // serving it on a switch-back would undo the recovery below.  The totality contract covers
        // this slot too.
        self.clear_superseded();
        self.derivation = Derivation::Poisoned {
            lang: crate::diagnostics::i18n::Lang::current() as u8,
        };
        self.message = Cow::Borrowed(PLACEHOLDER);
        // User labels are caller data of the same class as user help/suggestions.  With the
        // scratch-staged derive, a panicking `for_each_label` leaves `self.labels` untouched
        // (old derived block + user tail, old boundary intact), so drop only the old derived
        // prefix and keep the user tail.  `Unknown` cannot distinguish the two by position;
        // keeping all of them preserves user data and the next reconcile handles identity.
        match self.kind_derived_labels {
            LabelBoundary::Exact(n) => {
                let keep_from = (n as usize).min(self.labels.len());
                if keep_from > 0 {
                    let mut user: CovariantVec<'src, Label<'src>, 4> = CovariantVec::new();
                    for lbl in self.labels.drain(keep_from..) {
                        user.push(lbl);
                    }
                    self.labels.clear();
                    for lbl in user.drain(..) {
                        self.labels.push(lbl);
                    }
                }
                self.kind_derived_labels = LabelBoundary::Exact(0);
            }
            LabelBoundary::Unknown => {}
        }
        // User-set help/suggestions carry their own provenance flags and are exactly the
        // "structural fields left alone" this function's contract promises: `humanize` never
        // overwrites them (its derive arms are flag-guarded and `can_swap_views` is false for
        // them), so there is no half-derived user state to repair.  Clearing them silently
        // discarded the caller's `with_help(...)`/`with_span_suggestion(...)` data on the panic
        // path, contradicting the doc above.
        if !self.help_user_set {
            self.help = None;
        }
        if !self.suggestions_user_set {
            self.suggestions.clear();
        }
        // Spans: leaving them alone is right only for `spans_user_set` (the caller's identity).
        // For a **kind-derived** set it is the one non-total field in this function's contract —
        // `with_kind` can swap the kind after a successful `humanize`, so the poisoned render would
        // draw the *new* kind's placeholder over the *old* kind's source locations.  Re-derive from
        // the current kind's span fields (`primary_spans` — field reads, not the eager label
        // renderer: this runs inside panic containment).
        if !self.spans_user_set {
            self.spans.clear();
            if let Some(kind) = self.kind.as_ref() {
                for span in kind.primary_spans() {
                    self.spans.push(span);
                }
            }
            // Match `humanize`'s batch-prep contract: renderers read via the O(1)
            // clean borrow, so a poisoned diagnostic must not render through the
            // per-read sort + `Box` allocation for its whole lifetime.
            self.spans.compact();
        }
        // The id hashes the message, so it must be recomputed rather than left describing
        // text that no longer exists.
        self.invalidate_stable_id();
    }

    /// Clear the poison latch and re-derive from `kind`.
    ///
    /// [`poison_for_render`](Self::poison_for_render) latches both the placeholder *and* the
    /// language it was poisoned under, so a same-language `humanize` short-circuits and recovery
    /// otherwise needs a language switch or `with_kind`.  That is right for the deterministic-panic
    /// case the latch exists for, but a transient locale-state failure (a bundle swapped out
    /// mid-render) is not deterministic.  The locale-data owner can call this to clear the latch
    /// and try again; a genuinely deterministic panic simply re-poisons.
    pub(crate) fn retry_humanize(&mut self) {
        // A kind-less "retry" would be permanently meaningless: `humanize`'s no-kind arm re-latches
        // `humanized = true` without touching `message`, so the `"<internal: diagnostic
        // humanization panicked>"` placeholder would survive the retry silently and forever.  Today
        // that is unreachable — `poison_for_render` is only reached from `humanize_contained`
        // wrapping a panic in `humanize`, and the no-kind path performs no fallible work — but the
        // invariant lives two functions away, so pin it here.
        debug_assert!(
            self.kind.is_some(),
            "retry_humanize is meaningless without a kind: the placeholder would persist"
        );
        self.derivation = Derivation::Raw;
        // `clear_superseded`, not a `[None, None]` literal: the literal only type-checks while
        // `N_LANGS == 3`, so a fourth language would have failed to compile *here*, far from the
        // language registry — the wrong-place tripwire the field's `from_fn` derivation exists to
        // avoid.
        self.clear_superseded();
        self.humanize_contained();
    }

    /// Take the stored view for `lang`, if one is held **for the current kind epoch**.
    fn take_superseded(&mut self, lang: u8) -> Option<Box<SupersededView<'src>>> {
        for slot in &mut self.superseded {
            if slot.as_ref().is_some_and(|v| v.lang == lang) {
                let view = slot.take()?;
                if view.kind_epoch == self.kind_epoch {
                    return Some(view);
                }
                // The memo describes an older kind: drop it and let the caller re-derive.
                return None;
            }
        }
        None
    }

    /// Remember `view`; keeps the two most recently stored languages.
    fn store_superseded(&mut self, view: SupersededView<'src>) {
        if let Some(slot) = self
            .superseded
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|v| v.lang == view.lang))
        {
            *slot = Some(Box::new(view));
            return;
        }
        self.superseded.rotate_right(1);
        self.superseded[0] = Some(Box::new(view));
    }

    fn clear_superseded(&mut self) {
        self.superseded = std::array::from_fn(|_| None);
    }

    /// Whether any language view is currently remembered (test observable).
    #[cfg(test)]
    fn has_superseded(&self) -> bool {
        self.superseded.iter().any(|s| s.is_some())
    }

    /// Move the language-sensitive view out, for [`Self::store_superseded`] or a memo slot.
    ///
    /// One operation instead of a hand-written multi-field `take` block at each switch site: the field
    /// set lives in `SupersededView`, so a newly added language-sensitive field cannot be forgotten in one
    /// place and leave one language's text next to another's labels.
    fn displace_view(&mut self, lang: u8) -> SupersededView<'src> {
        SupersededView {
            lang,
            kind_epoch: self.kind_epoch,
            message: std::mem::take(&mut self.message),
            labels: std::mem::take(&mut self.labels),
            help: std::mem::take(&mut self.help),
            suggestions: std::mem::take(&mut self.suggestions),
            kind_derived_labels: self.kind_derived_labels,
        }
    }

    /// Install a stored view: the exact inverse of [`Self::displace_view`].
    fn install_view(&mut self, view: SupersededView<'src>) {
        self.message = view.message;
        self.labels = view.labels;
        self.help = view.help;
        self.suggestions = view.suggestions;
        self.kind_derived_labels = view.kind_derived_labels;
    }

    /// Run the humanizer on `self.kind` (if present) to populate `message`,
    /// `labels`, `help`, and `suggestions` from the structured data.
    ///
    /// Idempotent for a fixed language: a `None` kind latches `humanized`
    /// and repeated calls short-circuit, so the emitter rendering the same
    /// batch twice pays nothing.  `with_kind` resets the latch so a
    /// re-kind'ed diagnostic is re-derived.
    ///
    /// The latch is keyed to the current [`Lang`] as well: a diagnostic
    /// humanized in one language re-derives `message`/`labels`/`help` in
    /// the new language when the process language changes between emits —
    /// the LSP re-translation contract documented on
    /// [`error_kind`](Self::error_kind).  The `kind` is retained (never
    /// dropped) as the structured source of truth that makes this possible;
    /// the one-`clone`-per-humanize cost replaces the old take-and-drain,
    /// which froze the rendered language forever and left `kind()` empty.
    ///
    /// Until this runs, `message` / `labels` / `spans` / `help` /
    /// `suggestions` of a `*_kind`-built diagnostic hold their
    /// constructor defaults.  The [`Emitter`] calls this at its render
    /// boundary; direct readers of those fields must call it themselves.
    ///
    /// **Spans, help and suggestions share one precedent** — the `spans_user_set`
    /// / `help_user_set` / `suggestions_user_set` flags: once a builder supplies
    /// one, `humanize` preserves it and the kind fills only the fields still
    /// unset.  So attaching the kind first and the span/help second is the
    /// supported builder ordering, and a `with_help` survives a later `with_kind`
    /// too (the flags are sticky).  This is not an "exception" for spans: it is
    /// the rule for every user-owned field, and the kinds derive only what no
    /// caller claimed.  Overwriting user help here silently lost data once
    /// already (the user-help regression the inline comment records).
    ///
    /// `message` is **kind-owned** as well: text passed to a message-taking
    /// constructor (`Diagnostic::error("…")`) is a placeholder that this call
    /// replaces with the kind-derived wording.  Stated because it is a decision,
    /// not an accident: `help`/`suggestions`/`spans` carry `*_user_set` flags so
    /// a deliberate override survives, but for `message` the kind *is* the
    /// wording, and a flag would make every kind-built diagnostic keep its stale
    /// placeholder forever (with no way to say "derive it").  Pinned by
    /// `humanize_replaces_a_constructor_message`.
    pub fn humanize(&mut self) {
        // Freeze the language for this whole derive.  `kind.message()`/`labels()`/`help()`
        // re-read `Lang::current()` inside the generated accessors, so without this a
        // concurrent `Lang::set` could render the message and the labels in different
        // languages — release-silent, and exactly the hazard `EmitInFlight` only asserts
        // about in debug.
        let snapshot = crate::diagnostics::i18n::LangSnapshot::enter(
            crate::diagnostics::i18n::Lang::current(),
        );
        let lang = snapshot.lang() as u8;
        if self.derivation.is_humanized() {
            // No kind: message/labels were set manually — there is nothing
            // to re-resolve in another language.  Same language: the latch
            // holds and the call is free.
            if self.kind.is_none() || self.derivation.lang() == Some(lang) {
                return;
            }
            // Switch **back** to a view we still hold: restore it instead of re-running Fluent.  The
            // guards are structural (see `can_swap_views`), so a stored view can never be served for
            // a diagnostic whose overlays changed since it was taken.
            // Match the stored view's language **before** taking it: taking on a mismatch dropped
            // the memo and then re-stored a fresh clone — one Box alloc + full message/label clone
            // per mismatched switch on En→Ru→Zh cycling.
            if self.can_swap_views()
                && let Some(cached) = self.take_superseded(lang)
            {
                // Store the view being REPLACED as well.  Without this the slots only ever held
                // the outgoing language, so every second switch re-derived and the field doc's
                // "two slots hold both sides of an alternation" was false.  Same move discipline
                // as the forward path: every field is overwritten immediately below.
                let outgoing_lang = self
                    .derivation
                    .live_lang()
                    .expect("can_swap_views implies a live view");
                let outgoing = self.displace_view(outgoing_lang);
                self.store_superseded(outgoing);
                self.install_view(*cached);
                self.derivation = Derivation::Live { lang };
                return;
            }
            // Remember the view this switch replaces, so switching back is free.  Only when the
            // diagnostic is a pure `(kind, lang)` function; otherwise there is nothing safe to
            // store, and the memo is cleared.
            if self.can_swap_views() {
                // MOVE, not clone: the re-derive below overwrites every one of these fields
                // (`can_swap_views` guarantees no user block: labels are all kind-derived,
                // `help`/`suggestions` are not user-set, and `message` is kind-owned).  Cloning
                // built a cache out of data about to be discarded — ~4 allocations + copies on
                // every cold switch, and a warm En↔Zh alternation pays it on each forward switch.
                // The derive still owns `self`, so nothing can read the moved-out state except the
                // buffer-reuse path, which now finds a default `Cow` and allocates one fresh
                // `String` — a net trade of ~4 clones for one allocation.  Under a panic the
                // poison latch overwrites all four fields and drops the stored view, so totality
                // is unchanged.
                let outgoing_lang = self
                    .derivation
                    .live_lang()
                    .expect("can_swap_views implies a live view");
                let view = self.displace_view(outgoing_lang);
                self.store_superseded(view);
            } else {
                self.clear_superseded();
            }
        }
        // Only the *first* derive can change something `stable_id` hashes: it fills
        // in the derived primary span (the constructor default is `None`), while a
        // re-derive under another language changes nothing hashed at all — the
        // kind-built id is computed from the kind's slug+args, its structural label
        // spans (language-invariant `Span` data) and the untouched code/file name.
        // The old condition invalidated unconditionally, so every LSP language switch
        // paid a full FNV recompute per diagnostic for an identical value — the exact
        // waste the neighbouring no-kind rationale already rejected.
        //
        // `Poisoned` deliberately does **not** invalidate: `compute_stable_id` feeds
        // `kind.feed_identity()`, never the rendered message, so the placeholder text a
        // contained panic installs cannot reach an id.  `poison_recovery_invalidates_…`
        // pins that (the placeholder id already equals a peer's).
        if self.kind.is_some() && !self.derivation.is_humanized() {
            self.invalidate_stable_id();
        }
        let Some(kind) = self.kind.as_deref() else {
            // No kind: message/labels were set manually.  Latch so later
            // calls skip the `kind` lookup entirely.
            self.derivation = Derivation::Live { lang };
            return;
        };
        // `kind` stays installed throughout — no `mem::take`, no restore guard.  This is a plain
        // **borrow**, not an `Arc` clone: all four accessors return owned (or `'src`) data, so the
        // borrow ends at the last read below and needs neither the clone's atomic increment nor its
        // matching decrement.  Under a batch that shares kinds (cloned diagnostics, an LSP
        // re-derive across workers) those two RMWs contended on the kind's control block for every
        // diagnostic, and the `drop(kind_arc)` this replaced was immediately after the reads — the
        // clone bought nothing.  The `RestoreKindOnDrop` guard that used to live here protected a
        // region that cannot panic from machinery (`humanize_into`) that is no longer on this path.
        // A `Comptime` with a traceback is the one kind whose `message()` materializes a `Joined`
        // (a `Vec`, a boxed slice and a `Cow` shell per part) that this function immediately
        // consumes; stream it straight into the reusable buffer instead.
        let stream_comptime = matches!(
            kind,
            DiagnosticKind::Comptime { traceback, .. } if !traceback.is_empty()
        );
        let message = if stream_comptime {
            None
        } else {
            Some(kind.message())
        };
        // Skipped when the caller overrode the field: `help()` runs the payload cap,
        // `join_with_or` and the Fluent `did_you_mean` chain (several allocations) and
        // `suggestions()` builds a vector — both were then discarded by the
        // `help_user_set`/`suggestions_user_set` guards below.
        let help = if self.help_user_set {
            None
        } else {
            kind.help()
        };
        let suggestions = if self.suggestions_user_set {
            // `suggestions()` yields an owned `Vec`; the guard below discards it, so
            // skipping the derive means never building it in the first place.
            Vec::new()
        } else {
            kind.suggestions()
        };
        // No `drop(kind_arc)`: the borrow above ends here on its own (every accessor returned owned
        // data), which is the point of not cloning the `Arc`.
        // Static messages move straight into `message`: a borrowed static
        // stays borrowed (zero allocation), an owned one is moved — only
        // the Fluent-slug path needs the render buffer.
        self.message = match message {
            // A borrowed static needs no allocation. An *owned* static is this kind's eagerly built
            // text: dropping it in place would throw away the previous language's capacity, which is
            // exactly the churn the reuse arm below exists to remove.
            Some(DiagMessage::Static(Cow::Borrowed(text))) => Cow::Borrowed(text),
            slug_or_none => {
                // Reuse the previous owned buffer: an LSP language switch
                // re-humanizes every diagnostic, and each render used to
                // allocate a fresh `String` and drop the old one.
                let mut buf = match std::mem::take(&mut self.message) {
                    Cow::Owned(mut s) => {
                        s.clear();
                        s
                    }
                    Cow::Borrowed(_) => String::new(),
                };
                match slug_or_none {
                    Some(DiagMessage::Static(Cow::Owned(text))) => buf.push_str(&text),
                    Some(other) => other.render_into_owned(&mut buf),
                    None => kind.render_message_into(&mut buf),
                }
                Cow::Owned(buf)
            }
        };
        // Populate `spans` from the primary labels so the source-context
        // renderer knows which lines to display — but only when the spans
        // are still the constructor default.  Spans attached by a builder
        // (`with_span`, `with_additional_span`, `augment`,
        // `adorn_with_span`) were set deliberately and are preserved.
        // Spans are derived from the *same* label vector the block below
        // consumes, so the population is folded into that loop (see
        // `derive_spans`) instead of walking the labels twice.
        let derive_spans = !self.spans_user_set;
        if derive_spans {
            self.spans.clear();
        }
        // Build the fresh derived block in a scratch buffer FIRST: `for_each_label` renders and
        // allocates per label, and streaming straight into `self.labels` meant a panic mid-derive
        // left a partial derived block while the drained user tail was dropped with the unwinding
        // local.  With the scratch buffer `self.labels` (old derived + user tail) survives the
        // panic untouched, and `poison_for_render` only drops the old derived prefix.
        let mut fresh: CovariantVec<'src, Label<'src>, 1> = CovariantVec::new();
        {
            let spans = &mut self.spans;
            kind.for_each_label(&mut |lbl| {
                if derive_spans && matches!(lbl.kind, AnnotationKind::Primary) {
                    spans.push(lbl.span);
                }
                fresh.push(lbl);
            });
        }
        debug_assert!(
            fresh.len() <= (u32::MAX - 1) as usize,
            "kind derives more labels than the counter can represent"
        );
        let fresh_len = fresh.len();
        // Labels: replace exactly the previous kind-derived block and
        // re-append user labels after the fresh block — kind-derived first,
        // then user-added (`with_label` / `with_secondary_label` /
        // `augment` only ever append), the order the builders establish.
        // Truncating just the derived block makes re-humanization on a
        // language change idempotent: derived labels refresh, user labels
        // neither duplicate nor vanish.  (The boundary counter is a `u32`,
        // so it cannot saturate at 255 — the `debug_assert!` above pins the
        // real bound at `u32::MAX - 1`.  Kinds derive a handful of labels, so
        // even that is unreachable in practice.  `min` below also tolerates
        // external mutation through `labels_mut()` that shrank the vector
        // under our bookkeeping.)
        // Inline capacity 4, not 1: the staging vector holds only the user-added
        // tail, and an LSP language switch re-humanizes every diagnostic, so a
        // `^`+`~` pair (the common two-label shape) paid a heap allocation per
        // re-humanize.  This is a local type, so it does not touch `Diagnostic`'s
        // 384-byte footprint.
        let mut user: CovariantVec<'src, Label<'src>, 4> = CovariantVec::new();
        let reconcile_unknown = matches!(self.kind_derived_labels, LabelBoundary::Unknown);
        if reconcile_unknown {
            // `labels_mut` surgery invalidated the positional boundary.  Move every old label
            // aside; keep only those the fresh block did not produce.  Reconciliation is by
            // **language-invariant** identity — `(span, kind)` — not by `dedup_key`: `dedup_key`
            // embeds the (localized) message, so a language switch between `labels_mut()` and this
            // call would make every old-language derived label match no fresh one, keep it as "user
            // data", and then append the new-language derived block — duplicated labels in two
            // languages, silently.  A kind-derived label's `(span, kind)` is identical across
            // languages, so a current label matching a fresh one on that pair is the derived label:
            // drop it and rebuild.  Every other label is user data that must survive.  Counts are
            // tiny, so the pairwise scan needs no set allocation.  Documented consequence: a user
            // label added or edited at a derived label's `(span, kind)` is folded into the derived
            // block, so its custom message is replaced by the localized derived one — an accepted
            // user-data loss, not a visual no-op.
            for lbl in self.labels.drain(..) {
                if !fresh
                    .iter()
                    .any(|f| f.span == lbl.span && f.kind == lbl.kind)
                {
                    user.push(lbl);
                }
            }
        } else {
            // Only `Exact` names a length; `min` tolerates external mutation through `labels_mut()`
            // that shrank the vector under our bookkeeping.
            let prev_derived = match self.kind_derived_labels {
                LabelBoundary::Exact(n) => (n as usize).min(self.labels.len()),
                LabelBoundary::Unknown => 0,
            };
            for lbl in self.labels.drain(prev_derived..) {
                user.push(lbl);
            }
        }
        // Splice the stale buffer back to the fresh derived block, then re-append the user tail;
        // `clear` keeps the old allocation's capacity.
        self.labels.clear();
        for lbl in fresh.drain(..) {
            self.labels.push(lbl);
        }
        self.kind_derived_labels = LabelBoundary::Exact(fresh_len as u32);
        for lbl in user.drain(..) {
            self.labels.push(lbl);
        }
        // help/suggestions are re-derived from `kind` on every humanize: a
        // diagnostic can be re-kind'ed, and guarded rebuilding would keep
        // k1's derived notes on a diagnostic that no longer is k1.  Caller-
        // supplied help/suggestions are preserved, matching the spans
        // precedent — overwriting them silently lost user data.
        if !self.help_user_set {
            self.help = help;
        }
        if !self.suggestions_user_set {
            // Reuse the suggestions allocation across re-humanization
            // (language switches in an LSP re-derive every diagnostic).
            self.suggestions.clear();
            self.suggestions
                .extend(suggestions.into_iter().map(|s| Suggestion {
                    message: s,
                    // `humanize_into` yields plain strings with no
                    // per-suggestion classification, so these are *not* known
                    // to be mechanically applicable.  `Unspecified` is the
                    // crate's documented safe default: an auto-apply pass must
                    // not treat them as machine-applicable without review.
                    applicability: Applicability::Unspecified,
                    style: SuggestionStyle::ShowAlways,
                    parts: Box::default(),
                }));
        }
        // Batch prep: this diagnostic is about to be rendered (or inspected), and `spans` may
        // have been left dirty by builder pushes.  Compacting here is one in-place sort at
        // derivation time instead of a `Box<[Span]>` allocation plus a cache probe on each of
        // the renderer's per-span reads.  Idempotent, so a re-humanize on a language switch pays
        // the `!dirty` early return.
        self.spans.compact();
        self.derivation = Derivation::Live { lang };
    }

    // ── Query methods ──────────────────────────────────────────────

    /// Whether this diagnostic's kind-derived view is a **pure function of `(kind, lang)`**.
    ///
    /// False once the caller has added labels or overridden help/suggestions: those overlays live in
    /// the very fields [`SupersededView`] restores, so reusing a stored view would silently drop them.
    /// Checked on both store and restore, which is what makes the memo safe without an invalidation
    /// sweep through every builder.
    fn can_swap_views(&self) -> bool {
        // A poisoned view is the internal placeholder, not a `(kind, lang)` derive: storing it
        // would make a language round-trip resurrect it (see `Derivation::Poisoned`).
        matches!(self.derivation, Derivation::Live { .. })
            && !self.help_user_set
            && !self.suggestions_user_set
            && matches!(
                self.kind_derived_labels,
                LabelBoundary::Exact(n) if n as usize == self.labels.len()
            )
    }

    pub fn is_error(&self) -> bool {
        self.level.is_error()
    }

    pub fn is_warning(&self) -> bool {
        matches!(self.level, DiagnosticLevel::Warning)
    }

    /// Change the severity of this diagnostic.
    ///
    /// This is the single place through which severity changes should flow, so
    /// that any state derived from `level` (now or in the future) is kept
    /// consistent.  Used by [`DiagCtxt`](crate::diagnostics::DiagCtxt)'s
    /// downgrade helpers.
    pub fn set_level(&mut self, level: DiagnosticLevel) {
        self.level = level;
    }

    /// Get the main location string for display.
    pub fn location_string(&self) -> String {
        let mut out = String::new();
        self.write_location_into(&mut out);
        out
    }

    /// [`location_string`](Self::location_string) into an existing buffer.
    ///
    /// `Display` for the diagnostic already writes straight into the formatter;
    /// this is the same treatment for the "at …" fragment that renderers write
    /// once per span.
    pub fn write_location_into(&self, out: &mut String) {
        use swrite::{SWrite, swrite};
        if let Some(s) = self.spans.first() {
            swrite!(out, "at {s}");
        }
    }

    /// Merge context from another diagnostic into `self`.
    ///
    /// If `other` has a span, source, labels, or a call chain and `self`
    /// does not yet have them, they are copied over.  This is useful for
    /// progressively enriching a diagnostic as it passes through compiler
    /// passes (the "context augmentation" pattern inspired by Austral).
    pub fn augment(&mut self, other: &Diagnostic<'src>) {
        // Copy **every** primary span, not just the first: `augment` exists for
        // context augmentation, and multi-location diagnostics (duplicate
        // definition + previous definition, built with `with_additional_span`)
        // are exactly where it is used.  Keeping only `first()` silently dropped
        // every location after the anchor.
        let other_primary = other.spans.primary_ref();
        if self.spans.first().is_none()
            && let Some(&first_span) = other_primary.first()
        {
            self.spans = MultiSpan::new(first_span);
            for &span in &other_primary[1..] {
                self.spans.push(span);
            }
            self.spans_user_set = true;
            self.invalidate_stable_id();
        }
        // The file name is the third part of the coordinate system the spans above now point
        // into, so it moves with them.  `augment` used to copy spans and `(source, source_file)`
        // but never the name: a diagnostic still carrying the constructor default `<input>` then
        // rendered `┌─ <input>:LINE:COL` over `file.rs` coordinates — silently, because the
        // renderers' pairing check compares source-with-file and `<input>` matched, and because
        // `stable_id` hashed `<input>` as well, so distinct files collapsed in a dedup set.
        // `--only-files` filtering was wrong for the same reason.
        if !self.has_real_file_name() && other.has_real_file_name() {
            self.file_name = other.file_name.clone();
            self.file_name_origin = other.file_name_origin;
            // `stable_id` hashes the file name (see `invalidate_stable_id`'s coverage note).
            self.invalidate_stable_id();
        }
        let other_shared = other
            .foreign_sources
            .as_deref()
            .and_then(|sources| sources.shared_primary.clone());
        let self_has_shared = self
            .foreign_sources
            .as_deref()
            .is_some_and(|sources| sources.shared_primary.is_some());
        if self.source.is_none() && !self_has_shared {
            // The whole attachment (text + anchor) moves as one value: the illegal
            // `(no text, some anchor)` pair is unrepresentable, and `augment` is precisely the
            // cross-pass path where spans and sources come from different diagnostics — adopting
            // the pair keeps the renderers' span/file assert armed.
            self.source = other.source;
            if let Some(shared) = other_shared {
                let sources = self
                    .foreign_sources
                    .get_or_insert_with(std::sync::Arc::default);
                std::sync::Arc::make_mut(sources).shared_primary = Some(shared);
            }
        }
        if self.call_chain.is_none() {
            self.call_chain.clone_from(&other.call_chain);
        }
        // Merge labels that aren't already present.  The straightforward
        // scan is O(self × other) in the label counts; the keyed set is
        // O(self + other).  The threshold guards *both* sides: a small
        // `self` merged with a large `other` would otherwise scan the
        // growing `to_add` on every iteration and degrade to O(|other|²).
        // Small merges on both sides keep the allocation-free scan (the
        // common case is one or two labels).
        //
        // **Identity here is `dedup_key()` (span + structural message identity), deliberately
        // unlike `humanize`'s post-surgery reconciliation, which uses `(span, kind)`.**  Do not
        // "unify" them: onto `dedup_key` would drop the provenance distinction `(span, kind)`
        // encodes, and onto `(span, kind)` would silently suppress deliberately-distinct user
        // labels that differ only in message.  `dedup_key` used to embed the *localized* text, so
        // augmenting two diagnostics whose labels differed only in language produced duplicates;
        // it is `LabelIdentity` now, i.e. slug + argument values, so a cross-language merge
        // collapses correctly.
        //
        // `to_add` collects first: the key set borrows `self.labels`, so it
        // must be dropped before the pushes.
        if !other.labels.is_empty() {
            // Inline capacity 16 covers the **scan** branch's admitted range: `to_add` collects
            // from `other` alone, and that branch only runs when `other.labels.len() <= 16`, so
            // `to_add <= 16` and stays inline.  The keyed branch handles larger label sets and
            // may spill past 16; that is acceptable, the spill happens only outside the fast band.
            let mut to_add: SmallVec<[&Label<'src>; 16]> = SmallVec::new();
            // Threshold 16, not 8: the scan path allocates nothing, and an LSP
            // re-emit merges two `^`+`~`-scale label sets (≤ 6) far more often than
            // it builds a 16-element set.  32 would make the O(n·m) scan carry
            // `&str` comparisons for 1024 pairs, which is where the keyed path
            // starts winning.
            if self.labels.len() <= 16 && other.labels.len() <= 16 {
                for lbl in &other.labels {
                    // `to_add` is checked too: a duplicate *within* `other`
                    // must not be added twice (the scan sees earlier pushes).
                    if !self
                        .labels
                        .iter()
                        .chain(to_add.iter().copied())
                        .any(|l| l.dedup_key() == lbl.dedup_key())
                    {
                        to_add.push(lbl);
                    }
                }
            } else {
                let mut seen: rustc_hash::FxHashSet<(
                    FileId,
                    u32,
                    u32,
                    crate::diagnostics::label::LabelIdentity<'_>,
                )> = self.labels.iter().map(Label::dedup_key).collect();
                for lbl in &other.labels {
                    if seen.insert(lbl.dedup_key()) {
                        to_add.push(lbl);
                    }
                }
            }
            for lbl in to_add {
                self.labels.push(lbl.clone());
            }
        }
        if let Some(other_sources) = other
            .foreign_sources
            .as_deref()
            .map(|sources| sources.entries.as_slice())
        {
            // No intermediate `Vec`: `other_sources` borrows `other` (a shared
            // reference to a *different* diagnostic), so mutating ours inside the
            // loop is fine — `Arc::make_mut` may clone **our** set, which the
            // borrow does not touch.  (An earlier draft cloned the tuples first; that
            // shape is gone, and the sentence describing it only contradicted this one.)
            // One `make_mut` for the whole loop, not one per tuple: the old form
            // re-checked the strong count on every iteration, and its dedup was an
            // O(n·m) scan — the same quadratic shape the labels merge above was
            // explicitly reworked away from.  Same both-sides threshold: small
            // merges keep the allocation-free scan (0–2 foreign sources is the
            // common case), larger ones use a keyed set.
            let self_sources = self
                .foreign_sources
                .get_or_insert_with(|| {
                    std::sync::Arc::new(ForeignSources::default())
                });
            let self_sources = std::sync::Arc::make_mut(self_sources);
            if self_sources.entries.len() <= 8 && other_sources.len() <= 8 {
                for (file, name, source) in other_sources.iter() {
                    if !self_sources.entries.iter().any(|(f, _, _)| f == file) {
                        self_sources.entries.push((*file, name.clone(), *source));
                    }
                }
            } else {
                let mut seen: rustc_hash::FxHashSet<crate::ast::FileId> =
                    self_sources.entries.iter().map(|(f, _, _)| *f).collect();
                for (file, name, source) in other_sources.iter() {
                    if seen.insert(*file) {
                        self_sources.entries.push((*file, name.clone(), *source));
                    }
                }
            }
        }
        // `foreign_sources` is a hashed input (through `file_name_for`), so the id can
        // change here even when neither the span-copy nor the file-name-copy branch ran.
        // Invalidate unconditionally at the end rather than only in those branches.
        self.invalidate_stable_id();
    }
}

/// Wrap a function that may produce a diagnostic, augmenting any errors
/// it emits with the given span and source context.
///
/// This is the Ponent equivalent of Austral's `adorn_error_with_span`:
/// instead of catching exceptions, the closure receives a `&mut DiagCtxt`
/// and any diagnostics it pushes are augmented with `span` and `source`.
///
/// # Convention
///
/// This function **augments the last diagnostic** pushed to `ctxt` when the
/// closure returns `Err`.  It relies on the invariant that the diagnostic
/// produced by the failing closure is the most recent one in the context.
/// If the closure pushes multiple diagnostics, only the last one is
/// augmented — earlier ones are left untouched.
///
/// This is an intentional design choice: the "root cause" diagnostic is
/// typically the last one pushed, and augmenting it with the outer call
/// site's span/source is the most useful behaviour.  Callers that push
/// multiple diagnostics before failing should order them so that the
/// one needing augmentation is last.
///
/// # Guarantee
///
/// `EmissionGuaranteed` can only be obtained by calling `DiagCtxt::push()`.
/// Note, however, that `push` may return a *suppressed* guarantee without
/// recording anything — a warning pushed while `can_emit_warnings` is false.
/// Therefore a growing diagnostic count is *not* guaranteed on the `Err`
/// path; augmentation is applied only when the closure actually grew the
/// context (diagnostic count strictly larger than before the call), so a
/// pre-existing diagnostic is never silently re-spanned by an unrelated
/// failure.
///
/// # Example
/// ```ignore
/// adorn_with_span(ctxt, span, source, |ctxt| {
///     check_something(ctxt)?;
///     Ok(())
/// });
/// ```
pub fn adorn_with_span<'src, T>(
    ctxt: &mut DiagCtxt<'src>,
    span: Span,
    source: Option<&'src str>,
    f: impl FnOnce(&mut DiagCtxt<'src>) -> Result<T, EmissionGuaranteed>,
) -> Result<T, EmissionGuaranteed> {
    let before = ctxt.len();
    let result = f(ctxt);
    // If the closure failed, augment the last diagnostic with context.
    if result.is_err() {
        // The closure may have returned `Err` from a *suppressed* warning
        // push (which records nothing) — or from a check that failed without
        // pushing at all.  In both cases augmenting the last diagnostic would
        // touch an *earlier, unrelated* one and corrupt its span/source, so
        // augment only when the closure actually grew the context.
        //
        // `augment_last_diagnostic` is the collector's purpose-built mutator:
        // this call site needs the span/source fields, and a raw
        // `&mut Diagnostic` would also expose level rewrites that silently
        // desynchronise the O(1) severity tallies.
        if ctxt.len() > before {
            ctxt.augment_last_diagnostic(span, source);
        }
    }
    result
}

// ── ErrCode is now a string-based code — use `ErrCode::E030` ──
// The old `from_str` method with enum variants was removed in favour of
// the lookup table in `error_code.rs`.  Any string is accepted as a code.

// ── Display ───────────────────────────────────────────────────────

impl fmt::Display for Diagnostic<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `Display` reads `self.message` directly, while every message
        // accessor enforces the humanize precondition.  A kind-built
        // diagnostic rendered before `humanize()` would otherwise silently
        // print an empty message; make that contract violation loud in debug
        // builds instead.
        debug_assert!(
            self.kind.is_none() || self.derivation.is_humanized(),
            "Display on a kind-built Diagnostic before humanize(): message is empty"
        );
        // `canonical`, not `code`: filtering (`--allow`/`--only-codes`) and
        // `stable_id` both key on the canonical spelling, so printing the
        // verbatim one made `unknown("e030")` render as `e030` while behaving
        // as `E030` — the same logical diagnostic looking like two.
        let code_str = self.code.as_ref().map(|c| c.canonical()).unwrap_or("?");
        // `label_upper` is the per-language cached Unicode-uppercased label: the
        // old `label().to_uppercase()` allocated a fresh `String` per render for
        // a value fully determined by `(level, language)`.
        let level_str = self.level.label_upper();

        // The `debug_assert` above is compiled out in release, so a caller that
        // skipped `humanize()` would print `[E030 ERROR]` with **no message** — a
        // user-visible error that says nothing, and only in release.  Fall back to
        // the kind's own message (the source `humanize` would have rendered), and
        // keep the assert so CI still fails loudly on the contract breach.
        let fallback = self.unhumanized_fallback();
        let msg: &str = fallback.as_deref().unwrap_or(&self.message);

        // Write the span straight into the formatter instead of
        // `format!("at {s}")` into a temporary — same bytes, no allocation.
        match self.spans.first() {
            Some(span) => writeln!(f, "[{code_str} {level_str}] {msg} at {span}")?,
            None => writeln!(f, "[{code_str} {level_str}] {msg}")?,
        }

        // Labels.  `underline_char` is an `Option` because `Help` has no
        // underline; this flat text form keeps its historical single space for
        // that case (the glyph renderer supplies the `| help:` form instead).
        for lbl in &self.labels {
            writeln!(
                f,
                "  {}--> {}: {}",
                lbl.underline_char().unwrap_or(' '),
                lbl.span,
                lbl.message.resolve()
            )?;
        }

        // Call chain
        if let Some(ref chain) = self.call_chain
            && !chain.is_empty()
        {
            write!(
                f,
                "{}",
                chain.render(false, self.attached_source().map(|(text, _)| text), &self.file_name)
            )?;
        }

        // Help
        if let Some(help) = &self.help {
            writeln!(f, "help: {}", help)?;
        }

        // Suggestions
        for suggestion in &self.suggestions {
            writeln!(f, "suggestion: {}", suggestion)?;
        }

        Ok(())
    }
}

/// Render the `--explain` output for a given error code string.
/// When `use_color` is true, output includes syntax highlighting and ANSI
/// colors; otherwise the body is plain text with no color codes.
pub fn explain_error_code(code_str: &str, use_color: bool) -> String {
    // Share the process-wide probe the emit paths use (one `OnceLock` load)
    // instead of re-running `detect_color_depth` per `--explain` call — the two
    // surfaces describe the same terminal, so they must not be able to disagree.
    let opts = detected_opts();
    // All three terminal-dependent parameters come from the same snapshot now.
    // This wrapper used to forward `color_depth` and then hardcode the *other*
    // two, so `--width` narrowed diagnostics while `--explain` bodies stayed at
    // 100 columns — two surfaces describing one configuration, disagreeing.
    explain_error_code_with_depth(
        code_str,
        use_color,
        opts.color_depth,
        opts.max_width,
        opts.tab_width,
    )
}

/// Whether an `--explain` body line is a code/example line.
///
/// The `CODE_TABLE` text format is "two spaces or one tab of indentation means
/// code", and that contract was only half enforced: a tab-indented example fell
/// through to the prose path, where it was word-wrapped and syntax-highlighted
/// as ordinary text (visually breaking the example).  Both spellings are
/// accepted here so a future entry cannot be mis-rendered by an invisible
/// indentation choice.
#[inline]
fn explain_line_is_code(line: &str) -> bool {
    // The documented contract is **two spaces or one tab** — the `CODE_TABLE`
    // format's own indentation.  The previous predicate accepted a *single*
    // leading space, so a hand-edited body with one-space indentation rendered
    // as an unwrapped, backgrounded "code" line and broke the column
    // alignment the whole page shares.  The leniency was invisible precisely
    // because every registered body happened to be well-formed.
    (line.starts_with("  ") || line.starts_with('\t')) && !line.trim().is_empty()
}

/// Like [`explain_error_code`] but with an explicit colour depth, wrap width
/// and tab width, so the caller can share a probed [`term::ColorDepth`] and a
/// configured `--width`/`--tab-width` across multiple calls.
///
/// All three parameters are forwarded by [`explain_error_code`] as well: this
/// variant used to hardcode [`DEFAULT_MAX_WIDTH`] for wrapping, so `--width`
/// narrowed the diagnostic surface but not `--explain` output; the forwarded
/// parameters close that disagreement.
pub fn explain_error_code_with_depth(
    code_str: &str,
    use_color: bool,
    color_depth: term::ColorDepth,
    max_width: usize,
    tab_width: usize,
) -> String {
    use std::fmt::Write;

    // Use `try_new` to validate the code exists in the lookup table.
    let code = match ErrCode::try_new(code_str) {
        Ok(code) => code,
        Err(_) => {
            // `code_str` is untrusted (CLI input) and is echoed into terminal
            // output, so sanitize the copy shown while using the raw string
            // for suggestion matching.
            let error_label = DiagnosticLevel::Error.label();
            let unknown_msg = crate::diagnostics::i18n::fluent::unknown_error_code(
                sanitize_for_terminal(code_str),
            );
            return if use_color {
                format!(
                    "\x1b[1;31m{error_label}\x1b[0m {unknown_msg}\n\
                     {}",
                    suggest_code(code_str, true),
                )
            } else {
                // No `[E000]` placeholder: `E000` is asserted absent from the
                // registry, so printing it would invite users to look up (or
                // report) a code that cannot exist.
                format!(
                    "{error_label} {unknown_msg}\n{}",
                    suggest_code(code_str, false),
                )
            };
        }
    };
    // The explanation body dominates the output; pre-size from it so the
    // buffer is not regrown repeatedly while it is written.  Colourised code
    // lines add a background + reset pair (and sometimes highlight escapes) per
    // line — ~16 bytes — which the old `+ 128` did not cover, so a code-heavy
    // body regrew several times on the `--explain` hot path.
    //
    // **Pricing (what this estimate does and does not model).**  The count pass and the `16`
    // bytes/line cover the dominant fixed per-code-line cost (background + reset).  Two sources
    // are deliberately *not* modeled: syntax-highlight escapes (data-dependent, several runs per
    // line) and prose re-wrapping at `max_width` (a long paragraph can expand into many lines).
    // The estimate is therefore a **lower bound**; a highlight- or wrap-dense body still grows
    // amortized.  Modelling either exactly would duplicate `highlight_code`/the wrapper in the
    // sizing pass, which is strictly more work than the growth it would avoid.  Raising the flat
    // constant would only move an unmeasured threshold; the count pass is kept because it removes
    // the per-line cost that actually dominates real bodies.
    let explain = code.explain();
    // Exact pre-size, at the cost of one counting pass — **kept deliberately**.
    // The alternative is `with_capacity(len + 256)` plus amortized growth.  The
    // trade was priced, not assumed: the pass is one allocation-free line scan
    // over a body already in cache, while the alternative pays a realloc **and
    // a copy of the whole multi-KB buffer** whenever a code-heavy body (the
    // `--explain` display case) exceeds the flat slack by even one escape
    // sequence.  One pass beats one copy.  That the count duplicates work
    // `push_explain_body` could fold in is true, but that fold would put the
    // sizing *inside* the writer, which cannot reserve ahead of its first
    // line.
    let extra = if use_color {
        explain
            .lines()
            .filter(|l| explain_line_is_code(l))
            .count()
            .saturating_mul(16)
    } else {
        0
    };
    let mut out = String::with_capacity(explain.len() + 128 + extra);

    // ── Header ──
    if use_color {
        swriteln!(
            out,
            "\x1b[1m{code}:\x1b[0m \x1b[36m{title}\x1b[0m",
            code = code.code(),
            title = code.title(),
        );
    } else {
        swriteln!(out, "{}: {}", code.code(), code.title());
    }
    swriteln!(out);

    // ── Body: parse explanation text, highlight code blocks, wrap text ──
    push_explain_body(
        &mut out,
        explain,
        use_color,
        color_depth,
        max_width,
        tab_width,
    );

    let explicit = crate::diagnostics::error_code::related_codes_of(code.code());
    let related: &[&'static str] = if explicit.is_empty() {
        crate::diagnostics::error_code::category_siblings_of(code.code(), 4)
    } else {
        explicit
    };
    if !related.is_empty() {
        swriteln!(out);
        // Localized *chrome* over registry-English data: `see_also` is Fluent-resolved, while the
        // header title and body above and the entry titles below come from the generated
        // `CODE_TABLE` (English, code-adjacent data).  That split is deliberate — localizing ~450
        // bodies would need per-code Fluent keys and a much larger bundle — and is pinned by
        // `explain_chrome_is_localized_but_the_body_is_registry_english`.  Do not localize only
        // one half and ship a mixed-language body.
        let see_also = crate::diagnostics::i18n::fluent::see_also();
        if use_color {
            out.push_str("\x1b[1m");
            out.push_str(&see_also);
            out.push_str("\x1b[0m\n");
        } else {
            out.push_str(&see_also);
            out.push('\n');
        }
        for rel in related {
            out.push_str("  ");
            out.push_str(rel);
            if let Some(entry) = crate::diagnostics::error_code::lookup(rel) {
                out.push_str("  ");
                out.push_str(entry.title);
            }
            out.push('\n');
        }
    }

    out
}

/// Render an explanation body into `out`, forming the second half of
/// [`explain_error_code_with_depth`]'s output.
///
/// Extracted so the line-classification rules (which code line opens or closes
/// a block, when a blank line separates) can be exercised against synthetic
/// bodies.  Before this, the only reachable inputs were the registered
/// `CODE_TABLE` bodies, and every one of them happens to place a blank line
/// immediately before each code block — which is exactly how the separator bug
/// fixed alongside this extraction survived.
///
/// Separator contract: a code block is preceded by exactly one blank line,
/// *unless* the preceding output line already is blank (the source's own blank
/// then does the separating).  This requires tracking the previous output line,
/// and clearing the flag whenever a line is emitted — a sticky `prev_blank`
/// silently disabled the separator for every block after the first one.
/// Display width of `line` as the explain page lays it out: a tab advances to the next `tab_width` stop
/// and a wide character occupies two columns.
///
/// Counting code points (the previous behaviour) let a CJK line through at roughly twice the intended
/// width, so it soft-wrapped in the terminal and broke the column alignment the page shares with every
/// rendered diagnostic.
fn explain_line_width(line: &str, tab_width: usize) -> usize {
    use unicode_width::UnicodeWidthChar;
    let mut columns = 0usize;
    for ch in line.chars() {
        if ch == '\t' {
            columns += tab_width - (columns % tab_width);
        } else {
            columns += ch.width().unwrap_or(0);
        }
    }
    columns
}

/// The longest prefix of `line` that fits in `budget` display columns.
fn explain_line_prefix(line: &str, budget: usize, tab_width: usize) -> &str {
    use unicode_width::UnicodeWidthChar;
    let mut columns = 0usize;
    for (index, ch) in line.char_indices() {
        let next = if ch == '\t' {
            columns + (tab_width - (columns % tab_width))
        } else {
            columns + ch.width().unwrap_or(0)
        };
        if next > budget {
            return &line[..index];
        }
        columns = next;
    }
    line
}

fn push_explain_body(
    out: &mut String,
    explain: &str,
    use_color: bool,
    color_depth: term::ColorDepth,
    max_width: usize,
    tab_width: usize,
) {
    use std::fmt::Write;

    // `--width` / `--tab-width` are caller-supplied and reach a public entry
    // point directly.  A bare `.max(1)` prevented only the division by zero, not
    // the degenerate shape: width 1 is one-word-per-line, which is precisely what
    // `clamp_layout` exists to prevent, and `clamp_layout`'s comment says "using one
    // floor at every layer is what 'the model states one bound for every consumer'
    // means".  Use the same bounds here so the guarantee does not depend on every
    // caller remembering.
    let max_width = max_width.clamp(
        crate::diagnostics::glyph::GlyphRenderer::MIN_WIDTH,
        DiagOpts::MAX_LAYOUT_WIDTH,
    );
    let tab_width = tab_width.clamp(1, DiagOpts::MAX_TAB_WIDTH);

    let mut in_code_block = false;
    // Dark background for code blocks: 256-colour dark gray, or reverse on
    // 16-colour terminals.
    let code_bg = if color_depth.supports_256() {
        "\x1b[48;5;236m"
    } else {
        "\x1b[7m"
    };
    const RESET: &str = "\x1b[0m";

    // Starts `true`: the caller writes a blank line after the header before
    // handing over the body, so a body that *opens* with a code block already
    // has its separating blank.  Starting `false` doubled that blank.
    let mut prev_blank = true;
    for line in explain.lines() {
        let trimmed = line.trim();
        if explain_line_is_code(line) {
            // Code/example line — apply syntax highlighting + background
            if !in_code_block {
                if !prev_blank {
                    swriteln!(out);
                }
                in_code_block = true;
            }
            let mut truncated = String::new();
            let highlighted = {
                // Code lines are emitted with a two-column indent and no wrapping, so a long
                // example soft-wraps in the terminal and breaks the column alignment the whole
                // explain page (and every rendered diagnostic) shares.  Truncate to the content
                // budget with an ellipsis, the same contract prose already honours.
                let budget = max_width.saturating_sub(2).max(1);
                let code: &str = if explain_line_width(line, tab_width) > budget {
                    truncated.push_str(explain_line_prefix(
                        line,
                        budget.saturating_sub(1),
                        tab_width,
                    ));
                    truncated.push('…');
                    truncated.as_str()
                } else {
                    line
                };
                crate::diagnostics::glyph::highlight_code(code, use_color)
            };
            if use_color {
                swriteln!(out, "  {code_bg}{highlighted}{RESET}");
            } else {
                swriteln!(out, "  {highlighted}");
            }
            // A code line was emitted, so the previous output line is not blank.
            prev_blank = false;
        } else if trimmed.is_empty() {
            in_code_block = false;
            swriteln!(out);
            prev_blank = true;
        } else {
            if in_code_block {
                in_code_block = false;
                swriteln!(out);
            }
            // Regular text — wrap at the shared diagnostic width so the
            // explain text and rendered diagnostics agree on one width.
            for seg in crate::diagnostics::wrap::wrap_optimal(line, max_width, tab_width) {
                out.push_str(seg.as_ref());
                out.push('\n');
            }
            // Prose was emitted (at least one non-blank line).
            prev_blank = false;
        }
    }
}
fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

/// Damerau-Levenshtein (OSA) edit distance between `a` and `b`.
///
/// Three-row rolling DP: O(min(|a|, |b|)) auxiliary space, O(|a|·|b|) time.
/// Counts an adjacent transposition (`lne`↔`len`, `E003`↔`E030`) as a single
/// edit, where plain Levenshtein scores 2 — the radius-1 `suggest_code` scan
/// otherwise silently drops the most common keyboard typo.  Error codes are
/// four characters, so this is effectively constant-time.
///
/// Every buffer (the two char slices and the three rows) lives inline on the
/// stack for the realistic sizes — codes are ≤ 5 chars — so a call allocates
/// nothing; a longer needle spills to the heap via `SmallVec` rather than
/// being rejected, keeping the function total.
fn osa_distance(a: &str, b: &str) -> usize {
    const INLINE: usize = 8;
    let mut a: SmallVec<[char; INLINE]> = a.chars().collect();
    let mut b: SmallVec<[char; INLINE]> = b.chars().collect();
    // Keep the shorter string on the `a` side so the DP rows stay small.
    if a.len() > b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return m;
    }
    let mut prev_prev: SmallVec<[usize; INLINE]> = smallvec![0; n + 1];
    let mut prev: SmallVec<[usize; INLINE]> = (0..=n).collect();
    let mut curr: SmallVec<[usize; INLINE]> = smallvec![0; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if a[j - 1] == b[i - 1] { 0 } else { 1 };
            let mut d = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            if i >= 2 && j >= 2 && a[j - 1] == b[i - 2] && a[j - 2] == b[i - 1] {
                d = d.min(prev_prev[j - 2] + 1);
            }
            curr[j] = d;
        }
        std::mem::swap(&mut prev_prev, &mut prev);
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

/// OSA distance restricted to the ≤ 1 question: `Some(d)` with `d ∈ {0, 1}`
/// when the Damerau-Levenshtein (OSA) distance of `a` and `b` is at most 1,
/// `None` when it is ≥ 2.
///
/// The full DP answers a Boolean question with `O(|a|·|b|)` work; for
/// `max_dist == 1` — every realistic code typo, since `suggest_code`'s radius
/// is `max(1, needle_len / 3)` and codes are ≤ 5 chars — the answer is a
/// 4-case check: equality (0), same length with exactly one substitution
/// (1), same length with one adjacent transposition (1), or length differing
/// by one with the shorter a subsequence-with-one-hole of the longer (1).
/// Comparison is over `char`s, matching [`osa_distance`]'s semantics for
/// non-ASCII needles.
///
/// `None` from this function does *not* pin the distance to ≥ 2 for needles
/// longer than 8 chars by itself — callers with `max_dist > 1` must fall
/// back to [`osa_distance`] (which `suggest_code` does).
/// Production callers route through [`osa_dist_le_1_prepared`] (both scan branches collect the
/// needle once); this wrapper is the differential oracle.  Marked the way `format_code_ranges` and
/// `has_c1_sequence` are: unmarked it is either a `dead_code` warning in release builds or an
/// accidental-deletion hazard for the oracle.
#[cfg_attr(not(test), allow(dead_code))]
fn osa_dist_le_1(a: &str, b: &str) -> Option<usize> {
    const INLINE: usize = 8;
    let a: SmallVec<[char; INLINE]> = a.chars().collect();
    osa_dist_le_1_prepared(&a, b)
}

/// [`osa_dist_le_1`] with the needle's chars already collected.
///
/// The 452-entry scan ran this once per table code, and the wrapper re-collected (and
/// re-allocated) the same needle 452 times per `--explain` typo.  This is the same body —
/// the split only moves the needle's collection to the caller.
fn osa_dist_le_1_prepared(a: &[char], b: &str) -> Option<usize> {
    // Every table code is ≤ 5 chars, so an 8-char inline buffer covers the other side
    // without a heap allocation.
    const INLINE: usize = 8;
    let b: SmallVec<[char; INLINE]> = b.chars().collect();
    if a == b.as_slice() {
        return Some(0);
    }
    let (s, l) = if a.len() <= b.len() {
        (a, b.as_slice())
    } else {
        (b.as_slice(), a)
    };
    match l.len() - s.len() {
        0 => {
            // Same length: either one substitution or one adjacent
            // transposition of the two differing positions.
            let mut d0 = 0usize;
            let mut d1 = 0usize;
            let mut n = 0usize;
            for i in 0..s.len() {
                if s[i] != l[i] {
                    if n >= 2 {
                        return None;
                    }
                    if n == 0 {
                        d0 = i;
                    } else {
                        d1 = i;
                    }
                    n += 1;
                }
            }
            match n {
                1 => Some(1), // substitution
                2 if d1 == d0 + 1 && s[d0] == l[d1] && s[d1] == l[d0] => {
                    Some(1) // transposition
                }
                _ => None,
            }
        }
        1 => {
            // One insertion/deletion: the shared prefix, then the tail of
            // the longer string must equal the tail of the shorter.
            let mut i = 0;
            while i < s.len() && s[i] == l[i] {
                i += 1;
            }
            if l[i + 1..] == s[i..] { Some(1) } else { None }
        }
        _ => None,
    }
}

/// Summarise the known error codes as contiguous ranges, e.g.
/// `E001–E004, E007, W113`.  Derived from `CODE_TABLE` so the fallback help
/// text cannot drift out of sync as codes are added.
///
/// `CODE_TABLE` is a compile-time constant, so the rendered summary is
/// computed once and cached; recomputing it copies, sorts, and formats the
/// whole table on every unknown-code explanation otherwise.
fn known_code_ranges() -> &'static str {
    // Generated, not built: this used to allocate a `Vec<&str>` of every registry
    // code and sort it at first use, for text that is fully determined at build
    // time.  `KNOWN_CODE_RANGES` is emitted by `tools/codegen` and pinned against
    // the runtime formatter below (`known_code_ranges_match_the_runtime_formatter`),
    // so the two implementations cannot drift silently.
    crate::diagnostics::error_code::KNOWN_CODE_RANGES
}

/// Summarise code strings as contiguous numeric ranges (see
/// [`known_code_ranges`]).  Split out so the ordering can be tested with
/// synthetic codes the current table does not contain.
#[cfg_attr(not(test), allow(dead_code))]
fn format_code_ranges(codes: &[&str]) -> String {
    // Test-only by design: production reads the generated `KNOWN_CODE_RANGES`, and this
    // is the runtime oracle that `known_code_ranges_match_the_runtime_formatter` pins it
    // against (so the generator cannot encode a different range table than the runtime
    // formatter produces).  Marked like its siblings (`build_line_sparse`,
    // `has_c1_sequence`): unmarked it is either a `dead_code` warning in release builds or
    // an accidental-deletion hazard for the oracle.
    let mut keyed: Vec<(u8, u64, &str)> = codes
        .iter()
        .map(|&c| {
            (
                c.as_bytes().first().copied().unwrap_or(b'?'),
                c.get(1..)
                    .and_then(|s| s.parse::<u32>().ok())
                    .map(u64::from)
                    .unwrap_or(u64::MAX),
                c,
            )
        })
        .collect();
    keyed.sort_unstable();
    let codes: Vec<&str> = keyed.into_iter().map(|(_, _, c)| c).collect();
    let numeric = |c: &str| {
        c.get(1..)
            .and_then(|s| s.parse::<u32>().ok())
            .map(u64::from)
    };
    // Build the result in place.  The old shape pushed a `String` per code (or
    // per range) into a `Vec` and joined it — one allocation per element plus
    // the join copy, for text that is *already* borrowed.
    //
    // `itoa` is deliberately not used here even though the parts look numeric:
    // the emitted text is the registry's spelling (`E030`, zero-padded to three
    // digits), and `itoa::Buffer::format` renders `30`.  Re-deriving the digits
    // from the parsed value would change the output for every padded code, and
    // pushing the original `&str` is strictly cheaper than re-formatting a number
    // we already parsed.  (The real `itoa` win in this subsystem is
    // `renderers::fmt::push_uint`, which formats actual numbers.)
    let mut out = String::with_capacity(codes.len().saturating_mul(9));
    let mut i = 0;
    while i < codes.len() {
        let start = codes[i];
        let prefix = start.get(..1).unwrap_or("?");
        let mut end = start;
        while i + 1 < codes.len() {
            let next = codes[i + 1];
            if next.get(..1).unwrap_or("?") != prefix {
                break;
            }
            match (numeric(end), numeric(next)) {
                (Some(a), Some(b)) if a.checked_add(1) == Some(b) => {
                    end = next;
                    i += 1;
                }
                _ => break,
            }
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(start);
        if start != end {
            out.push('–');
            out.push_str(end);
        }
        i += 1;
    }
    out
}

/// Insert `(dist, prefix, code)` into a fixed-size top-3 by
/// `(dist asc, prefix desc, code asc)` — the ranking `suggest_code` pins.
///
/// Tie-break at the boundary: when `top` is already full, an entry that ties
/// all three incumbents is **dropped** ("first encountered wins at the
/// boundary") — it is not re-sorted into the full `(dist asc, prefix desc,
/// code asc)` order by evicting the worst incumbent.  Only an entry
/// *strictly better* than some incumbent takes its slot (`position` finds the
/// first strictly-better position; `pos == 3` means no incumbent is worse, so
/// the entry is discarded).
#[inline]
fn insert_top3<'a>(
    top: &mut ArrayVec<(usize, usize, &'a str), 3>,
    dist: usize,
    prefix: usize,
    code: &'a str,
) {
    let entry = (dist, prefix, code);
    let pos = top
        .iter()
        .position(|t| {
            entry.0 < t.0
                || (entry.0 == t.0 && (entry.1 > t.1 || (entry.1 == t.1 && entry.2 < t.2)))
        })
        .unwrap_or(top.len());
    if pos < 3 {
        if top.is_full() {
            top.pop();
        }
        top.insert(pos, entry);
    }
}

/// Whether `a` (4 digit bytes) with exactly one deletion equals `b`
/// (3 digit bytes) — i.e. `b` is a subsequence of `a` obtained by deleting
/// one character.  One forward mismatch scan + one tail compare: no DP.
fn digits_match_with_one_deletion(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), 4);
    debug_assert_eq!(b.len(), 3);
    let mut i = 0;
    while i < 3 && a[i] == b[i] {
        i += 1;
    }
    // Deleting `a[i]` splices the tail over the mismatch; when the loop
    // exhausts (first three digits equal), the deletion is at the end.
    a[i + 1..] == b[i..]
}

/// Whether `nb` has the registry code shape (`[EW]` + 3–4 digits).
///
/// The three callers (`suggest_code`, `suggest_top3_scan`, `suggest_top3_direct`)
/// route between the direct-address enumeration and the table scan on this
/// decision; three hand-copied predicates were one registry change away from
/// disagreeing, and the differential test compares *outputs*, so a drift that
/// happened to agree on the tested inputs would survive.
fn is_shaped_needle(nb: &[u8]) -> bool {
    matches!(nb.len(), 4 | 5)
        && matches!(nb.first(), Some(b'E' | b'W'))
        && nb[1..].iter().all(u8::is_ascii_digit)
}

/// A 3-char shaped needle (`E03`): distance ≤ 1 to a 4-char code is exactly one inserted
/// digit, so its neighbourhood is enumerable like the 4/5-char shapes.
fn is_shaped_three(nb: &[u8]) -> bool {
    nb.len() == 3
        && matches!(nb.first(), Some(b'E' | b'W'))
        && nb[1..].iter().all(u8::is_ascii_digit)
}

/// Generate a "did you mean?" suggestion for an unknown error code.
///
/// Uses OSA (Damerau-Levenshtein) edit distance against every entry in `CODE_TABLE`
/// and returns up to three closest candidates within a small radius
/// (scaled by input length).  Comparison is case-insensitive so a
/// lowercase typo like `e030` still matches `E030`.
///
/// Ranking, in order of priority:
///   1. smaller edit distance
///   2. longer common prefix with the input (so `E03` → `E030`, not `E003`)
///   3. lexicographically smaller code (stable, deterministic output)
///
/// **Considered and rejected:** (a) a first-char × length bucket index over
/// the 452-entry non-shaped scan — its own 4-comparison filter is already below timing resolution
/// for a single CLI `--explain` typo; (b) banded OSA (Ukkonen width `2r+1`) for `max_dist ≥ 2`,
/// which only applies to ≥6-char non-shaped needles and whose call frequency is near zero.
/// Revisit only if `suggest_code` ever leaves the cold path (e.g. an LSP "unknown code" hover),
/// at which point the bucket index is the cheap first step.
fn suggest_code(input: &str, use_color: bool) -> CompactString {
    // Normalise case so `e030` matches the canonical `E030`.
    let mut needle = CompactString::from(input);
    needle.as_mut_str().make_ascii_uppercase();
    let needle_len = needle.chars().count();
    // Longer inputs tolerate a slightly wider search radius; short ones
    // stay tight so we don't suggest unrelated codes.
    let max_dist = std::cmp::max(1, needle_len / 3);
    // Top-3 by (dist asc, prefix desc, code asc) via fixed-size insertion
    // sort — avoids the `Vec` + `O(n log n)` sort for a 3-element result.
    let nb = needle.as_bytes();
    let bucketed = is_shaped_needle(nb) || is_shaped_three(nb);
    let top = if bucketed {
        suggest_top3_direct(&needle)
    } else {
        suggest_top3_scan(&needle, max_dist, needle_len)
    };

    let candidates: ArrayVec<&str, 3> = top.iter().map(|(_, _, code)| *code).collect();

    if candidates.is_empty() {
        let help_label = DiagnosticLevel::Help.label();
        if use_color {
            format_compact!(
                "\x1b[1;34m{help_label}\x1b[0m: {valid_codes}\n       {hint}",
                valid_codes =
                    crate::diagnostics::i18n::fluent::help_valid_codes(known_code_ranges()),
                hint = crate::diagnostics::i18n::fluent::run_explain_hint_example(),
            )
        } else {
            format_compact!(
                "{help_label}: {valid_codes}\n       {hint}",
                valid_codes =
                    crate::diagnostics::i18n::fluent::help_valid_codes(known_code_ranges()),
                hint = crate::diagnostics::i18n::fluent::run_explain_hint_example(),
            )
        }
    } else {
        let help_label = DiagnosticLevel::Help.label();
        let did_you_mean = crate::diagnostics::i18n::fluent::did_you_mean({
            // Each candidate is quoted individually and the *conjunction* is
            // localized; `join("` or `")` baked English "or" in.  The missing-bundle guard
            // lives once in `join_with_or` (presence assert), so this composition site and
            // `join_with_or`'s own callers share one check instead of output-equality tests.
            let mut it = candidates.iter();
            let first = Cow::Owned(format!("`{}`", it.next().expect("non-empty")));
            crate::diagnostics::i18n::join_with_or(first, it.map(|c| Cow::Owned(format!("`{c}`"))))
        });
        let hint = crate::diagnostics::i18n::fluent::run_explain_hint_detail();
        if use_color {
            format_compact!("\x1b[1;34m{help_label}\x1b[0m: {did_you_mean}\n       {hint}")
        } else {
            format_compact!("{help_label}: {did_you_mean}\n       {hint}")
        }
    }
}

/// The general candidate scan: OSA distance against the (prefiltered) table,
/// plus the first-char bucketing shortcut for `[EW]\d{3,4}` needles.  In
/// production this only serves needles that do NOT match the registry shape
/// (short/long/non-EW/non-digit input); the shape-needle bucketed branch is
/// retained as the reference implementation that
/// `suggest_code_direct_matches_scan` differentially tests against
/// [`suggest_top3_direct`].
fn suggest_top3_scan(
    needle: &str,
    max_dist: usize,
    // #14: the caller already counts the needle's chars; recomputing it per
    // scan was a second full pass on every `--explain` typo.
    needle_len: usize,
) -> ArrayVec<(usize, usize, &'static str), 3> {
    // Top-3 by (dist asc, prefix desc, code asc) via fixed-size insertion
    // sort — avoids the `Vec` + `O(n log n)` sort for a 3-element result.
    let mut top: ArrayVec<(usize, usize, &str), 3> = ArrayVec::new();
    let nb = needle.as_bytes();

    // ── First-char bucketing ─────────────────────────────────────
    // The registry is validated to `^[EW]\d{3}$`, so a 4-char needle that
    // itself matches that shape can only match entries in one of two
    // buckets:
    //
    //   * same-prefix (`E###` vs `E###`): up to `max_dist` edits anywhere;
    //     run `osa_distance` on the whole code.
    //
    //   * cross-prefix (`E###` vs `W###`): a single prefix substitution
    //     consumes the *entire* `max_dist == 1` budget, so the 3-digit
    //     remainder must be an **exact** match — no OSA pass needed.
    //
    // No other prefixes exist, so the cross-prefix remainder check plus
    // the same-prefix OSA pass covers every match, halving the OSA calls.
    // `needle_len == 4` forces `max_dist == 1` (4/3 == 1); so does
    // `needle_len == 5` — but a 5-char needle can only match a 4-char code
    // at distance 1 by a *pure insertion* (the length delta already spends
    // the whole budget), so its same-prefix branch is an exact
    // delete-one-digit test and its cross-prefix branch can never match
    // (substitution + insertion = distance 2 > max_dist).  Extending the
    // bucket to 5 keeps an `E0308`-shaped typo from walking the whole table
    // through the full rolling DP.  Non-shape needles (shorter, longer,
    // non-EW prefix, non-digit body) fall through to the unrestricted scan
    // below.
    let bucketed = is_shaped_needle(nb);
    if bucketed {
        let same_prefix = nb[0];
        let rest = &needle[1..];
        // Collected once for the whole 452-entry scan (see `osa_dist_le_1_prepared`).
        let needle_chars: SmallVec<[char; 8]> = needle.chars().collect();
        for e in crate::diagnostics::error_code::CODE_TABLE.iter() {
            let eb = e.code.as_bytes();
            if eb[0] != same_prefix {
                // Cross-prefix: for a 4-char needle a prefix substitution
                // consumes the whole `max_dist == 1` budget, so the digits
                // must match exactly; for a 5-char needle substitution +
                // insertion is distance 2 — never within budget.
                if needle_len == 4 && eb[0] == (if same_prefix == b'E' { b'W' } else { b'E' }) {
                    if &e.code[1..] != rest {
                        continue;
                    }
                    let prefix = common_prefix_len(&needle, e.code);
                    insert_top3(&mut top, 1, prefix, e.code);
                }
                continue;
            }
            // The table is validated to `^[EW]\d{3}$`, so every code is
            // exactly 4 bytes — `debug_assert_eq!` pins it.
            debug_assert_eq!(eb.len(), 4, "CODE_TABLE codes must be 4 bytes");
            let dist = if needle_len == 4 {
                // `max_dist == 1` here, so ask the ≤ 1 question directly: a
                // ~4-compare check instead of the full rolling DP.
                match osa_dist_le_1_prepared(&needle_chars, e.code) {
                    Some(d) => d,
                    None => continue, // distance ≥ 2 > max_dist
                }
            } else {
                // `max_dist == 1` and the needle is one digit longer, so the
                // only surviving edit is a single insertion into the code:
                // the code's digits must be the needle's digits minus one.
                if !digits_match_with_one_deletion(rest.as_bytes(), &e.code.as_bytes()[1..]) {
                    continue;
                }
                1
            };
            if dist > max_dist {
                continue;
            }
            let prefix = common_prefix_len(&needle, e.code);
            insert_top3(&mut top, dist, prefix, e.code);
        }
    } else {
        // Collected once for the whole scan (see `osa_dist_le_1_prepared`).
        let needle_chars: SmallVec<[char; 8]> = needle.chars().collect();
        for e in crate::diagnostics::error_code::CODE_TABLE
            .iter()
            // Length prefilter: each edit changes length by at most one, so
            // |Δlen| is a lower bound on the distance — an entry whose code
            // length differs by more than the radius can never match, and its
            // DP is skipped.  The needle uses a char count (not byte length) so
            // the bound stays exact for non-ASCII typos; every table code is
            // validated to `^[EW]\d{3}$`, so `e.code.len()` is already its char
            // count (constant 4) and skips the per-code char walk.
            .filter(|e| needle_len.abs_diff(e.code.len()) <= max_dist)
        {
            // `max_dist == 1` covers every needle up to 5 chars — the common
            // typo shape — so the ≤ 1 oracle answers it without the DP;
            // wider radii fall back to the full DP, which remains the
            // reference the differential tests pin.
            let dist = if max_dist == 1 {
                match osa_dist_le_1_prepared(&needle_chars, e.code) {
                    Some(d) => d,
                    None => continue,
                }
            } else {
                osa_distance(&needle, e.code)
            };
            if dist > max_dist {
                continue;
            }
            let prefix = common_prefix_len(&needle, e.code);
            insert_top3(&mut top, dist, prefix, e.code);
        }
    }

    top
}

/// Direct-address neighbourhood enumeration for `[EW]\d{3,4}`-shaped needles,
/// replacing the 452-entry table walk of [`suggest_top3_scan`].
///
/// Every registry code at OSA distance ≤ 1 from a shaped needle is reachable
/// by exactly one of:
///
/// * identity (distance 0);
/// * one substitution — the prefix (`E↔W`, which forces an exact digit
///   remainder) or any single digit lane (10 digits each): 1 + 3·10 slots;
/// * one transposition of an adjacent digit pair: 2 slots (three digit lanes have
///   exactly two adjacent pairs — `(1,2)` and `(2,3)`, which is what the `p in 0..2`
///   loop enumerates);
/// * for a 5-digit needle, one insertion *into the code* — the length delta
///   already spends the whole radius, so the code's digits must be the
///   needle's digits minus one (the 4 deletion candidates).
///
/// That is ≤ 41 candidate slots per query (deduped), each resolved `O(1)`
/// through [`lookup`]'s `code_slot` + `CODE_INDEX` read, versus a full
/// 452-entry table walk whose per-entry test is itself several compares.
/// [`insert_top3`]'s comparator is a strict total order on distinct
/// `(dist, prefix, code)` entries, so enumeration order cannot change the
/// top-3 — pinned differentially against [`suggest_top3_scan`].
fn suggest_top3_direct(needle: &str) -> ArrayVec<(usize, usize, &'static str), 3> {
    // Only `[EW]\d{3}` / `[EW]\d{4}` needles have an enumerable
    // direct-address neighbourhood.  Anything else (typos like "E03",
    // longer strings, noise) has no enumeration shape — fall back to the
    // table scan so the entry point is total (the differential test feeds
    // exactly such inputs).  Production callers route shaped needles here
    // and unshaped ones straight to the scan, so this branch is cold.
    let nb = needle.as_bytes();
    let shaped = is_shaped_needle(nb) || is_shaped_three(nb);
    if !shaped {
        // Character count, matching `suggest_code`'s own radius derivation.
        // Using the *byte* length here made an unshaped multi-byte needle
        // (4 chars, 8 bytes) get twice the radius the scan reference uses, so
        // the differential equivalence held only for ASCII inputs.
        let n = needle.chars().count();
        let max_dist = std::cmp::max(1, n / 3);
        return suggest_top3_scan(needle, max_dist, n);
    }
    /// Resolve one candidate slot (if a known code) into the top-3.
    fn consider(
        top: &mut ArrayVec<(usize, usize, &'static str), 3>,
        needle: &str,
        cand: &[u8; 4],
        dist: usize,
    ) {
        // SAFETY: `cand` is assembled only from a `E`/`W` prefix and ASCII
        // digits, so it is always valid UTF-8.  The previous `simdutf8`
        // validation ran once per enumerated candidate (up to 41 per query) on
        // the path whose whole point is being op-minimal; the debug assert keeps
        // the argument checked.
        debug_assert!(cand.iter().all(u8::is_ascii));
        let code = unsafe { std::str::from_utf8_unchecked(cand) };
        if let Some(e) = crate::diagnostics::error_code::lookup(code) {
            // Dedup by code: the 5-char deletion branch can enumerate the
            // same 4-char code at two `skip` positions when the needle's
            // digits repeat, and `insert_top3` does not dedup.  The same
            // code from the same needle always carries the same claimed
            // distance, so skipping a duplicate never changes the ranking.
            if top.iter().any(|t| t.2 == e.code) {
                return;
            }
            insert_top3(top, dist, common_prefix_len(needle, e.code), e.code);
        }
    }

    let nb = needle.as_bytes();
    let prefix = nb[0];
    let digits = &nb[1..];
    let mut top: ArrayVec<(usize, usize, &'static str), 3> = ArrayVec::new();

    if nb.len() == 3 {
        // `E03`: one insertion of a digit at each of the three interior positions is the
        // complete distance-≤1 neighbourhood — a prefix substitution plus an insertion costs 2,
        // and a transposition preserves length.  `consider` dedups the codes that two adjacent
        // equal digits produce twice.
        for pos in 1..=3 {
            for d in b'0'..=b'9' {
                let mut cand = [0u8; 4];
                let mut src = 0usize;
                for (i, slot) in cand.iter_mut().enumerate() {
                    if i == pos {
                        *slot = d;
                    } else {
                        *slot = nb[src];
                        src += 1;
                    }
                }
                consider(&mut top, needle, &cand, 1);
            }
        }
        return top;
    }

    if digits.len() == 3 {
        // Identity (distance 0) — the table lookup simply confirms presence.
        let mut cand = [prefix, digits[0], digits[1], digits[2]];
        consider(&mut top, needle, &cand, 0);
        // Prefix substitution (distance 1, whole budget).
        cand[0] = if prefix == b'E' { b'W' } else { b'E' };
        consider(&mut top, needle, &cand, 1);
        // Digit substitutions, one lane at a time (distance 1 each).  The
        // candidate is rebuilt from the needle every iteration so lanes set
        // by previous substitutions never leak into the next one.
        for p in 0..3 {
            for d in 0..10u32 {
                let dv = b'0' + d as u8;
                if dv == digits[p] {
                    continue; // identity, already considered
                }
                cand = [prefix, digits[0], digits[1], digits[2]];
                cand[p + 1] = dv;
                consider(&mut top, needle, &cand, 1);
            }
        }
        // Adjacent-digit transpositions (OSA distance 1 each).  Transposing
        // two *equal* digits reproduces the needle verbatim — a distance-0
        // duplicate, not a distance-1 neighbour — so skip that candidate;
        // `insert_top3` would otherwise record it at the claimed distance 1.
        for p in 0..2 {
            cand = [prefix, digits[0], digits[1], digits[2]];
            cand.swap(p + 1, p + 2);
            if cand == [prefix, digits[0], digits[1], digits[2]] {
                continue;
            }
            consider(&mut top, needle, &cand, 1);
        }
    } else {
        debug_assert_eq!(digits.len(), 4, "shaped needle is [EW]\\d{{3,4}}");
        // 5-char needle: only a single insertion into a 4-char code stays
        // within the radius — the code's digits are the needle's minus one.
        for skip in 0..4 {
            let mut cand = [prefix, 0u8, 0, 0];
            let mut k = 1;
            for (i, &d) in digits.iter().enumerate() {
                if i != skip {
                    cand[k] = d;
                    k += 1;
                }
            }
            consider(&mut top, needle, &cand, 1);
        }
    }
    top
}

/// List all available error codes with their titles, formatted for terminal output.
pub fn list_error_codes(use_color: bool) -> String {
    use std::fmt::Write;
    let (bold, cyan, dim, reset) = if use_color {
        ("\x1b[1m", "\x1b[36m", "\x1b[2m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    let mut out = String::new();
    swriteln!(
        out,
        "{bold}{}{reset}\n",
        crate::diagnostics::i18n::fluent::available_error_codes()
    );
    for (cat, entries) in crate::diagnostics::error_code::code_entries_by_category() {
        swriteln!(out, " {cyan}── {} ──{reset}", cat.label(),);
        for entry in entries {
            swriteln!(out, "  {bold}{}{reset}  {}", entry.code, entry.title,);
        }
    }
    swriteln!(
        out,
        "\n{dim}{}{reset}",
        crate::diagnostics::i18n::fluent::run_explain_detail()
    );
    out
}

/// Convenience function to emit diagnostics to stderr.
/// Chooses plain or colored rendering based on the `use_color` flag.
///
/// Diagnostics are humanized at the emitter's render boundary, so their
/// i18n language resolves against the current `Lang` at emit time.
/// Terminal caps are process-stable, so the three `emit_*` helpers share one
/// snapshot instead of re-probing env vars and the terminal per call.
fn detected_opts() -> DiagOpts {
    /// Frozen **on purpose**: one process has one terminal snapshot, and re-probing per call would
    /// let a terminal resize change `max_width`/`color_depth` midway through a diagnostic dump, so
    /// two surfaces could describe one configuration differently — the exact disagreement
    /// `explain_error_code_with_depth`'s `&DiagOpts` forwarding exists to close.  A caller that
    /// configures width *after* the first `emit_*`/`--explain` call is therefore ignored here by
    /// design; such a caller must pass its own `DiagOpts` (the `*_with_opts` entry points),
    /// not mutate the environment and hope.
    static DETECTED: std::sync::OnceLock<DiagOpts> = std::sync::OnceLock::new();
    DETECTED.get_or_init(DiagOpts::detect).clone()
}

/// Convenience wrapper that deliberately **ignores** write errors: a closed
/// stderr/EPIPE during a diagnostic dump is not actionable, so this path only
/// best-effort reports.  Callers that need the failure must use
/// [`emit_diagnostics_iter`], the entry point that propagates it as
/// `io::Result`; the split is a recorded policy decision, not an oversight.
/// The stderr emitter shared by the three convenience entry points.
///
/// Each of them used to repeat `detected_opts → use_color override → HumanRenderer::with_opts →
/// Emitter::new(stderr_buffered())`, with a "Single source" comment that covered only the *colour*
/// value.  The setup itself was the copy: a policy change (sink swap, hyperlink support) had to
/// land three times.
fn stderr_emitter(use_color: bool) -> Emitter<HumanRenderer, impl MakeSink> {
    let mut opts = detected_opts();
    opts.use_color = use_color;
    // The renderer's colour override is read from the very `opts` it receives, instead of being a
    // fourth copy of the same value kept in sync by hand.
    let renderer = HumanRenderer::with_opts(opts.use_color, Some(&opts));
    Emitter::new(renderer, sink::stderr_buffered(), opts)
}

pub fn emit_diagnostics(diags: &mut [Diagnostic<'_>], use_color: bool) {
    let mut emitter = stderr_emitter(use_color);

    // `emit_all` renders `&Diagnostic` and requires **pre-humanized** input (the documented batch
    // contract), which is why its siblings (`emit_all_to`, `emit_all_streaming_to`,
    // `emit_collector`) all humanize first.  This `&mut` entry point — the signature that historically
    // meant "I humanize for you" — routed straight to the non-humanizing path: in debug builds Phase 1
    // trips `debug_assert!(diag.is_humanized())`, and in release `display_message`'s fallback saves the
    // text while `labels()` has **no** fallback, so every kind-built diagnostic rendered without
    // source underlines.  One body, shared with the regression pin.
    swallow_it::swallow!(emitter.emit_all_mut_humanized(diags));
}

/// Convenience function to emit a DiagCtxt without cloning its diagnostics.
///
/// Takes `&mut` because the emitter humanizes each diagnostic at its
/// render boundary (see [`Diagnostic`]'s lazy-humanization contract).
///
/// Deliberately **ignores** write errors (e.g. a closed stderr/EPIPE), matching
/// [`emit_diagnostics`]: this is the batch convenience path, not a reporting
/// API.  [`emit_diagnostics_iter`] is the entry point that propagates them as
/// `io::Result`; the split is a recorded policy decision, not an oversight.
pub fn emit_collector(collector: &mut DiagCtxt<'_>, use_color: bool) {
    let mut emitter = stderr_emitter(use_color);
    // One implementation of the audit → filter → verdicts → humanize → prefiltered-emit →
    // mark-all-reported protocol: `DiagCtxt::emit`.  The copy this function used to carry passed
    // `unreported_base()` (= `reported_len`) straight into `humanize_pending_for_verdicts`, whose
    // assert requires `base <= emit_seen_len`.  `mark_all_reported` advances `reported_len`
    // without touching `emit_seen_len` (the moved diagnostics were never filtered/humanized), so
    // `push`/`emit`/`push`/`mark_all_reported`/`emit_collector` panicked in **every** profile —
    // and the "relax the assert" alternative would have silently skipped humanization instead.
    let was_empty = collector.unreported_len() == 0;
    let result = collector.emit(&mut emitter);
    // Policy (see `DiagCtxt::emit`'s doc): `emit` is frame-free when nothing is unreported, so a
    // machine consumer sees no document.  This batch convenience path has always emitted a
    // document even for an empty set; keep that contract explicit rather than incidental.
    if was_empty && result.is_ok() {
        swallow_it::swallow!(emitter.emit_all_prefiltered(&[], &[]));
    }
    // The tallies can no longer drift through the emitter; this stays as the
    // repair path for an external checkpoint consumer that mutated and did not
    // recount.
    collector.recount_derived_state();
    #[cfg(debug_assertions)]
    // Not dead code: `summary()` recomputes the derived tallies, and in debug builds its internal
    // assertions are the last checkpoint that the emit protocol left them consistent.  Do not
    // delete this as an unused value — the call IS the effect.
    swallow_it::swallow!(collector.summary());
    swallow_it::swallow!(result);
}

/// Emit an iterator of diagnostics through a fresh sink.
///
/// Streams `&Diagnostic` straight into [`Emitter::emit_all_iter`], which does the (single)
/// collection; no intermediate copy is made here.  The diagnostics must already be humanized
/// (the emitter takes `&Diagnostic`); callers that own a `DiagCtxt` get that from
/// [`DiagCtxt::humanize_pending`].
///
/// No `DoubleEndedIterator` bound: the collection happens inside
/// [`Emitter::emit_all_iter`], so a forward-only iterator is sufficient.
pub fn emit_diagnostics_iter<'r, 'src, I>(diags: I, use_color: bool) -> io::Result<()>
where
    'src: 'r,
    I: IntoIterator<Item = &'r Diagnostic<'src>>,
{
    let mut emitter = stderr_emitter(use_color);
    emitter.emit_all_iter(diags)
}

/// `char_col = b − cumulative_extra` for non-ASCII chars starting before `b`.
/// `sparse` is a sorted `[(start_byte, cumulative_extra)]` table; one
/// `partition_point` + one array read gives the answer in `O(log K)`.
/// `None` means the line is ASCII, so char col equals byte col (`b`).
/// Kept as the reference implementation for differential testing; the
/// production path uses the hinted variant below.
/// Build one line's sparse `(start_byte, cumulative_extra)` table.
///
/// Reachable in production through `char_col`'s fallback (a line at or past the
/// prefix gate's frontier, or a source whose tables were never built), so the
/// `#[cfg_attr(not(test), allow(dead_code))]` that used to sit here was stale — it
/// suppressed exactly the dead-code signal that would report the fallback going
/// unused.
///
/// Only the high-byte-gate fallback uses this now: the prebuilt tables come from
/// `scan_line_starts_and_ascii`.  It is the same walk the per-line cache-miss path
/// used — `next_non_ascii_byte` jumps the ASCII runs, then each non-ASCII *char*
/// contributes its `len_utf8 - 1` to the running extra, so
/// `char_col = b − extra(last char starting before b)` holds for char boundaries.
fn build_line_sparse(line: &str) -> SmallVec<[(u32, u32); 8]> {
    let mut sparse: SmallVec<[(u32, u32); 8]> = SmallVec::new();
    let mut extra = 0u32;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    loop {
        let off = ascii::next_non_ascii_byte(&bytes[i..]);
        if off == usize::MAX {
            break;
        }
        let start = i + off;
        debug_assert!(line.is_char_boundary(start));
        let ch = line[start..].chars().next().unwrap();
        extra += (ch.len_utf8() - 1) as u32;
        sparse.push((start as u32, extra));
        i = start + ch.len_utf8();
    }
    sparse
}

fn char_col_from_sparse(sparse: Option<&[(u32, u32)]>, b: usize) -> usize {
    match sparse {
        Some(s) => {
            let k = s.partition_point(|&(p, _)| (p as usize) < b);
            let extra = if k > 0 { s[k - 1].1 as usize } else { 0 };
            b - extra
        }
        None => b,
    }
}

/// Convert a byte-offset span into a 0-based (line, col) pair.
/// Single source of truth — previously duplicated verbatim in
/// `glyph::byte_to_linecol` and `label::byte_to_linecol`.
pub(crate) fn byte_to_linecol(source: &str, byte_offset: usize) -> label::SourcePos {
    let clamped = source.floor_char_boundary(byte_offset);
    let prefix = &source[..clamped];
    let line = memchr::memchr_iter(b'\n', prefix.as_bytes()).count();
    let start_of_line = memchr::memrchr(b'\n', prefix.as_bytes())
        .map(|i| i + 1)
        .unwrap_or(0);
    label::SourcePos {
        line,
        col: clamped - start_of_line,
    }
}

/// Whether `name` looks like a real on-disk file path rather than a
/// synthetic placeholder such as `<synthetic>` or an empty string.
pub(crate) fn is_real_file_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('<')
}

/// Assert that a recorded source file and the first primary span agree.
///
/// Renderers map span offsets through the source they were handed; if the
/// recorded file and the span's file disagree, coordinates computed from the
/// wrong buffer are printed under the span's name.  `short.rs` has always
/// release-asserted this; the check lives here so `json.rs` and `human.rs`
/// cannot silently skip it.  Legacy producers record nothing
/// (`source_file == None`) and pass — an unrecorded pairing cannot be proven,
/// which is why the recorded-file API is the structural fix and this is its
/// enforcement layer.
pub(crate) fn check_source_pairing(diag: &Diagnostic<'_>) {
    if let (Some(file), Some(span)) = (diag.source_file(), diag.spans().first()) {
        assert!(
            file == span.file,
            "primary span names {:?} but the attached source belongs to {:?} — \
             coordinates would be mapped through the wrong buffer",
            span.file,
            file,
        );
    }
}

/// [`sanitize_for_terminal`] variant for one-line renderers that flatten
/// breaks themselves: identical SWAR gates and replacement, but `\n`, `\r`
/// and `\t` survive as layout bytes — the caller consumes them as break runs
/// (the plain variant would turn them into U+FFFD first and defeat the
/// flattening).  The short renderer's `push_flattened` collapses all three
/// to a single space, so a tab never reaches the one-line output verbatim.
pub(crate) fn sanitize_for_terminal_flatten(s: &str) -> Cow<'_, str> {
    sanitize_for_terminal_flatten_with_break(s).0
}

pub(crate) fn sanitize_for_terminal_flatten_with_break(s: &str) -> (Cow<'_, str>, Option<usize>) {
    let bytes = s.as_bytes();
    let scan = scan_terminal_control_flags_flatten(bytes);
    let (has_high, dirty, has_c1, break_at) =
        (scan.has_high, scan.dirty, scan.has_c1, scan.first_break);
    if !has_high && !dirty {
        return (Cow::Borrowed(s), break_at);
    }
    // Non-ASCII with no C0/C1/DEL *and* no bidi override/isolate: borrow.
    // Bidi formatting characters (U+202A–U+202E, U+2066–U+2069) are neither
    // controls nor visible, so the byte-level scan cannot see them — they are
    // probed separately (see [`sanitize_for_terminal`] for the spoofing
    // rationale) and must reach the owned path for removal.  Hoisted above both
    // guards, like the plain variant: the owned branch used to re-run the same
    // O(n) probe on the bidi-present path.
    //
    // `has_bidi_lead` (from the control scan) gates the probe: every bidi override is an
    // `0xE2`-lead sequence **except U+061C, which is `D8 9C`** — so the flag covers both leads and
    // a string without either byte cannot contain one, skipping the `memchr` pass entirely (the
    // Cyrillic `0xD0`/`0xD1` and CJK `0xE4..=0xE9` cases, i.e. the dominant i18n inputs).
    let bidi = scan.has_bidi_lead && has_bidi_override_bytes(bytes);
    if has_high && !dirty && !has_c1 && !bidi {
        return (Cow::Borrowed(s), break_at);
    }
    // Layout-only ASCII (`\n`/`\r`/`\t` are the only controls) is already
    // covered by the first branch: the scanner excludes those bytes from
    // `dirty`, so `!has_high && !dirty` is exactly the layout-only case.
    // Bidi overrides/isolates are *removed* (not U+FFFD'd), matching
    // [`sanitize_filename`] and the source-row renderer: they carry no
    // content, only rendering direction, so replacement would just inject
    // noise while `\n`/`\r`/`\t` survive for the flattening caller.
    let owned: String = if bidi {
        s.chars()
            .filter(|c| !is_bidi_override(*c))
            .map(|c| {
                if c.is_control() && c != '\n' && c != '\r' && c != '\t' {
                    '\u{FFFD}'
                } else {
                    c
                }
            })
            .collect()
    } else {
        s.chars()
            .map(|c| {
                if c.is_control() && c != '\n' && c != '\r' && c != '\t' {
                    '\u{FFFD}'
                } else {
                    c
                }
            })
            .collect()
    };
    // `first_break` was measured in the original bytes; bidi removal and
    // U+FFFD growth shift it.  The consumer wants the first break in the
    // *sanitized* string, so recompute (memchr3 is one SIMD pass, rare path).
    let break_at = memchr::memchr3(b'\n', b'\r', b'\t', owned.as_bytes());
    (Cow::Owned(owned), break_at)
}

/// Replace control characters with U+FFFD so external text cannot inject
/// terminal escapes when echoed to the terminal.
///
/// Single source of truth — previously duplicated in `glyph`
/// (`filename_display`) and `error_code`.  Applied at every boundary that
/// writes untrusted text into ANSI output (OSC 8 hyperlink text, SGR colour
/// runs), where a raw `\x1b` or `\x07` would terminate the sequence early and
/// let the remaining bytes act as terminal commands.
///
/// Two fast paths keep the common cases allocation-free:
///
/// 1. **Printable ASCII** — one SWAR scan (see `ascii::is_printable_ascii`);
///    no control character is possible, so the input is borrowed.
/// 2. **Non-ASCII with no controls** — the dominant i18n case (CJK,
///    Cyrillic, accented Latin, …).  A `chars().any(is_control)` scan
///    short-circuits on the first control; if none is present, the input
///    is borrowed.  Only strings that actually contain a control character
///    pay the allocate-and-copy path.  `is_control` covers C0
///    (`0x00..=0x1F`), C1 (`0x80..=0x9F`) and DEL (`0x7F`).
///
/// Bidi overrides/isolates (U+202A–U+202E, U+2066–U+2069) are neither
/// controls nor visible, so they escape both fast paths' scans; a gated
/// `memchr(0xE2)` precheck catches them and they are **removed** in the
/// owned path (same convention as [`sanitize_filename`]) so a path like
/// `evil.cod\u{202E}exe` cannot spoof its extension in terminal output.
pub(crate) fn sanitize_for_terminal(s: &str) -> Cow<'_, str> {
    // One fused SWAR pass answers both gates.  The old sequence
    // (`is_printable_ascii` then `has_control_byte_level`) loaded the same
    // clean bytes twice — the printable-ASCII lane already rejects every
    // byte < 0x20, so the control probe re-scanned what the first pass had
    // just cleared.
    let bytes = s.as_bytes();
    let scan = scan_terminal_control_flags(bytes);
    let (has_high, dirty, has_c1) = (scan.has_high, scan.dirty, scan.has_c1);
    if !has_high && !dirty {
        // Every byte in 0x20..=0x7E: printable ASCII, control-free.
        return Cow::Borrowed(s);
    }
    // The dominant i18n case (pure Cyrillic / CJK / accented Latin, no
    // controls): non-ASCII, but nothing to replace — borrow.  C1 is only
    // possible where high bytes exist, so the `memchr(0xC2)` probe is gated.
    // Bidi overrides/isolates (U+202A–U+202E, U+2066–U+2069) are invisible
    // and not controls, so they escape the SWAR scan — but they reorder
    // surrounding display text (`evil.cod\u{202E}exe` spoofs its extension),
    // so they are probed behind `scan.has_bidi_lead` and force the owned path.  Owned:
    // they are *removed*, matching [`sanitize_filename`] — direction-only
    // characters have no content, and U+FFFD would just inject noise.
    //
    // `has_bidi_lead`, not `has_high`: every bidi override/isolate is an `E2 80 …` / `E2 81 …`
    // sequence, except U+061C (`D8 9C`), and both leads are always UTF-8 lead bytes, so the flag has
    // no false negatives — gating on `has_high` made every CJK/Cyrillic/accented string (the
    // dominant i18n inputs this comment names) pay a full `memchr` pass the scan had already proved
    // unnecessary.
    let bidi = scan.has_bidi_lead && has_bidi_override_bytes(bytes);
    if has_high && !dirty && !has_c1 && !bidi {
        return Cow::Borrowed(s);
    }
    if bidi {
        Cow::Owned(
            s.chars()
                .filter(|c| !is_bidi_override(*c))
                .map(|c| if c.is_control() { '\u{FFFD}' } else { c })
                .collect(),
        )
    } else if !has_high {
        // The scan proved the input is ASCII (`has_high` is exact: any byte ≥ 0x80 sets it), so
        // a byte loop replaces controls exactly like the char loop below without running the
        // UTF-8 decoder — the classic ESC/BEL injection case is pure ASCII.  C1 is impossible
        // without high bytes, so no sequence handling is needed here.
        Cow::Owned(sanitize_ascii_controls(s))
    } else {
        Cow::Owned(
            s.chars()
                .map(|c| if c.is_control() { '\u{FFFD}' } else { c })
                .collect(),
        )
    }
}

/// Replace C0/DEL with U+FFFD in a slice the control scan proved ASCII (`!has_high`).
///
/// Byte-for-byte equivalent to the `chars()` filter it replaces, without decoding.  Capacity is
/// reserved from the dirty-byte count (each replacement grows 1 byte to 3), so the owned path
/// allocates once.
fn sanitize_ascii_controls(s: &str) -> String {
    let bytes = s.as_bytes();
    let dirty = bytes.iter().filter(|&&b| b < 0x20 || b == 0x7F).count();
    let mut out = String::with_capacity(s.len() + 2 * dirty);
    for &b in bytes {
        if b < 0x20 || b == 0x7F {
            out.push('\u{FFFD}');
        } else {
            // ASCII-only by the caller's proof, so one byte is one `char`.
            out.push(b as char);
        }
    }
    out
}

/// Result of one fused SWAR pass over a byte slice (see the three
/// `scan_terminal_control_flags*` scanners).
///
/// Named fields rather than a positional tuple: the scanners return four to five
/// booleans that callers destructure, and a bare `(bool, bool, bool, bool)` made
/// a swapped pair (`dirty`/`has_c1`) type-check.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ControlScan {
    /// Any byte ≥ 0x80.
    pub has_high: bool,
    /// Any byte the sanitizer must replace (C0 outside the caller's layout set,
    /// or DEL).
    pub dirty: bool,
    /// A C1 sequence (`0xC2 0x80..=0x9F`).
    pub has_c1: bool,
    /// Any `0xE2` **or `0xD8`** byte.  Every bidi override/isolate is a three-byte `E2 …` sequence,
    /// **except U+061C ARABIC LETTER MARK, which is `D8 9C`** — and in valid UTF-8 both bytes are
    /// always lead bytes, so this flag has no false negatives.  It lets the sanitizers gate the
    /// exact [`has_bidi_override_bytes`] probe on a flag the control scan already computed instead of
    /// re-walking the whole string with `memchr`.  Gating on `0xE2` alone shipped U+061C verbatim
    /// into ANSI output (the mark has no `E2` byte), so both leads must be covered here.
    pub has_bidi_lead: bool,
    /// Byte offset of the first `\t`/`\n`/`\r` (flatten scanner only).
    pub first_break: Option<usize>,
}

/// `haszero` mask for `x & HI == 0` per lane — the borrow-free equality idiom.
#[inline]
fn eq_byte_lanes(x: u64, byte: u8, hi: u64, ones: u64) -> u64 {
    let q = x ^ (u64::from(byte) * 0x0101_0101_0101_0101);
    // The canonical `haszero` idiom is **existential, not lane-exact**: bit 7 can be set on a
    // lane whose own byte is not 0 because a lower lane's subtraction borrows into it.  A
    // consumer that needs positional answers must re-check the flagged lanes (see
    // `c1_in_chunk`), never treat this mask as per-lane truth.  An earlier form negated
    // the *difference* (`!q.wrapping_sub(ones)`) instead of the operand; since
    // `~(q−1) == −q`, that flags lanes where `q ∈ [1, 0x7F]` — i.e. nearly
    // every continuation byte — which silently degenerated `has_bidi_lead`
    // into `has_high` and disabled its documented fast-path skip.
    q.wrapping_sub(ones) & !q & hi
}

/// One SWAR pass classifying a byte slice for the terminal sanitizers.
///
/// Returns `(has_high, dirty, has_c1)`:
///
/// * `has_high` — any byte ≥ 0x80 (non-ASCII UTF-8 byte, lead or
///   continuation);
/// * `dirty` — any byte that a sanitizer must replace: byte < 0x20 (C0) or
///   `0x7F` (DEL);
/// * `has_c1` — a `0xC2 0x80..=0x9F` C1 control sequence.
///
/// Three masks per 8-byte chunk (`hasless(0x20)`, `has_zero(0x7F)`, the
/// high-bit OR) instead of the two full scans the previous two-gate
/// structure ran over clean input.  C1 (`0xC2 0x80..=0x9F`) is *not* folded
/// in — it needs a positional two-byte check, and it is only possible when
/// `has_high` is set, so the scanner probes it separately via [`c1_in_chunk`].
///
/// **The `dirty`/`has_*` masks this returns are existentially exact, not
/// lane-exact**: a borrow-propagated lane may be flagged even though its own byte
/// is not a control character, so the mask must be used for *"is there any"* only.
/// Positional extraction needs the `| HI`-borrow-proofed lane masks (the ones the
/// newline/tab scanners build), and reaching for this mask instead is exactly the
/// bug class `line_scan_does_not_invent_newlines_after_vt` documents.
///
/// Re-derives the `| HI` borrow-stopping SWAR idiom that
/// [`ascii::classify_swar_wide`](crate::diagnostics::ascii) proves canonically.
///
/// The byte sets genuinely differ (control flags vs. class, plus the C1/`first_break` outputs), so
/// folding this into `ascii.rs` would be forced — but the lane-proof doctrine applies across the
/// file boundary too: if a mask here changes, re-check it against that canonical proof instead of
/// re-deriving borrow semantics from scratch (two copies of one borrow-chain proof drift
/// silently).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlScanMode {
    Flat,
    Multiline,
    Flatten,
}

/// One fused SWAR pass classifying a byte slice for all three terminal sanitizers.
///
/// The modes differ only in which layout bytes (`\t`/`\n`/`\r`) are excluded from `dirty` and
/// whether the flatten scanner records `first_break`; keeping one kernel means one copy of the
/// borrow-proofed lane arguments and one place for the bidi/C1/DEL/scalar-tail logic.
fn scan_terminal_control_flags_kernel(s: &[u8], mode: ControlScanMode) -> ControlScan {
    const HI: u64 = 0x8080_8080_8080_8080;
    const SP: u64 = 0x2020_2020_2020_2020;
    const ONES: u64 = 0x0101_0101_0101_0101;
    const TAB: u64 = 0x0909_0909_0909_0909;
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const CR: u64 = 0x0D0D_0D0D_0D0D_0D0D;

    let mut out = ControlScan::default();
    let mut i = 0;
    while i + 8 <= s.len() {
        let x = u64::from_le_bytes(s[i..i + 8].try_into().unwrap());
        let high = x & HI != 0;
        out.has_high |= high;
        // `0xE2` and a C1 sequence both need a high-bit lane, so both probes ride the same gate:
        // an all-ASCII chunk keeps its exact answer (`false`) and pays nothing.
        if high {
            out.has_bidi_lead |=
                eq_byte_lanes(x, 0xE2, HI, ONES) != 0 || eq_byte_lanes(x, 0xD8, HI, ONES) != 0;
            out.has_c1 |= c1_in_chunk(s, i, x);
        }
        // DEL: existsentially exact — any flag implies a real 0x7F lane.
        out.dirty |= eq_byte_lanes(x, 0x7F, HI, ONES) != 0;
        match mode {
            ControlScanMode::Flat => {
                // C0: any byte < 0x20 (existentially exact).
                out.dirty |= x.wrapping_sub(SP) & !x & HI != 0;
            }
            ControlScanMode::Multiline => {
                // Exact per-lane `< 0x20` mask (the `| HI` before the subtraction prevents an
                // inter-lane borrow), with `\t`/`\n` masked back out.  High-byte lanes are
                // excluded explicitly (`& !(x & HI)`), because the raw form also flags bytes in
                // `0x80..=0x9F`.
                //
                // **Load-bearing conjunction:** the `tab`/`nl` masks are *not* lane-exact on their
                // own — `0x89`, `0x8A`, `0x8D` (UTF-8 continuation bytes of `ĉ`, `Ċ`, `č`) differ
                // from TAB/NL only in the high bit, so the raw masks flag them.  They are consumed
                // only inside `lt20 & !tab & !nl`, and `lt20` is already `& !(x & HI)`.  Do not
                // move a `breaks` read out of the `lt20` conjunction here; the pin is
                // `multiline_tab_masks_are_safe_only_inside_the_lt20_conjunction`.
                let lt20 = !((x | HI).wrapping_sub(SP)) & HI & !(x & HI);
                if lt20 != 0 {
                    let tab = !(((x ^ TAB) | HI).wrapping_sub(ONES)) & HI;
                    let nl = !(((x ^ NL) | HI).wrapping_sub(ONES)) & HI;
                    if lt20 & !tab & !nl != 0 {
                        out.dirty = true;
                    }
                }
            }
            ControlScanMode::Flatten => {
                let lt20 = !((x | HI).wrapping_sub(SP)) & HI & !(x & HI);
                if lt20 != 0 {
                    // Unlike the multiline scanner, `breaks` is read outside `lt20`, so it *must*
                    // carry the explicit `& !xh` to keep high-bit aliases out.
                    let xh = x & HI;
                    let tab = !(((x ^ TAB) | HI).wrapping_sub(ONES)) & HI & !xh;
                    let nl = !(((x ^ NL) | HI).wrapping_sub(ONES)) & HI & !xh;
                    let cr = !(((x ^ CR) | HI).wrapping_sub(ONES)) & HI & !xh;
                    let breaks = tab | nl | cr;
                    if out.first_break.is_none() && breaks != 0 {
                        out.first_break = Some(i + breaks.trailing_zeros() as usize / 8);
                    }
                    if lt20 & !tab & !nl & !cr != 0 {
                        out.dirty = true;
                    }
                }
            }
        }
        i += 8;
    }
    for j in i..s.len() {
        let b = s[j];
        out.has_high |= b >= 0x80;
        match mode {
            ControlScanMode::Flat => out.dirty |= b < 0x20 || b == 0x7F,
            ControlScanMode::Multiline => {
                out.dirty |= (b < 0x20 && b != b'\t' && b != b'\n') || b == 0x7F
            }
            ControlScanMode::Flatten => {
                if out.first_break.is_none() && matches!(b, b'\t' | b'\n' | b'\r') {
                    out.first_break = Some(j);
                }
                out.dirty |=
                    (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r') || b == 0x7F;
            }
        }
        out.has_bidi_lead |= b == 0xE2 || b == 0xD8;
        out.has_c1 |= b == 0xC2 && s.get(j + 1).is_some_and(|b| (0x80..=0x9F).contains(b));
    }
    out
}

fn scan_terminal_control_flags(s: &[u8]) -> ControlScan {
    scan_terminal_control_flags_kernel(s, ControlScanMode::Flat)
}

/// Whether one 8-byte chunk contains a C1 sequence start (`0xC2` followed by
/// `0x80..=0x9F`).  The follow byte may live in the next chunk, so `s` and
/// `base` are used for the positional check rather than the chunk alone.
#[inline]
fn c1_in_chunk(s: &[u8], base: usize, x: u64) -> bool {
    const HI: u64 = 0x8080_8080_8080_8080;
    const ONES: u64 = 0x0101_0101_0101_0101;
    const C2: u64 = 0xC2C2_C2C2_C2C2_C2C2;
    let q = x ^ C2;
    let mut mask = q.wrapping_sub(ONES) & !q & HI;
    while mask != 0 {
        let lane = (mask.trailing_zeros() / 8) as usize;
        let k = base + lane;
        if s.get(k) == Some(&0xC2) && s.get(k + 1).is_some_and(|b| (0x80..=0x9F).contains(b)) {
            return true;
        }
        mask &= mask - 1;
    }
    false
}

/// Whether `s` contains a C1 control sequence (`0xC2` followed by
/// `0x80..=0x9F`) — the UTF-8 encoding of Unicode category `Cc` above DEL.
/// Only worth calling when the slice is known to contain high bytes.
///
/// Kept as the test-side differential oracle for the SWAR `has_c1` path; the
/// production scanners probe C1 via [`c1_in_chunk`] inside their fused pass.
#[cfg_attr(not(test), allow(dead_code))]
fn has_c1_sequence(s: &[u8]) -> bool {
    let mut j = 0;
    while let Some(off) = memchr::memchr(0xC2, &s[j..]) {
        let k = j + off;
        if k + 1 < s.len() && (0x80..=0x9F).contains(&s[k + 1]) {
            return true;
        }
        j = k + 1;
    }
    false
}

/// One fused SWAR pass classifying a byte slice for
/// [`sanitize_for_terminal_multiline`]: returns `(has_high, dirty, has_c1)`
/// where `has_high` is any byte ≥ 0x80, `dirty` is any byte the multiline
/// sanitizer must replace — a C0 byte other than `\t`/`\n`, or DEL — and
/// `has_c1` is a `0xC2 0x80..=0x9F` sequence.
///
/// The `\t`/`\n` exclusion is done **per lane**: the `| HI` before each
/// subtraction keeps every lane ≥ 0x80, so the borrow cannot cross a lane and
/// the `< 0x20` mask is exact per lane — the tab/newline masks are subtracted
/// from it directly, with no flagged-lane resolution and no byte re-checks.  A
/// chunk full of `\t`/`\n` therefore costs the same as a clean one.
/// (`trailing_zeros`/8 still appears, but for the *C1* probe, not for this.)
/// C1 is probed separately via [`c1_in_chunk`], only when `has_high`,
/// because a C1 control needs a leading `0xC2`.
/// Same `| HI` lane-proof doctrine as [`scan_terminal_control_flags`] (canonical proof:
/// `ascii::classify_swar_wide`) — the byte set differs, the borrow argument does not.
pub(crate) fn scan_terminal_control_flags_multiline(s: &[u8]) -> ControlScan {
    scan_terminal_control_flags_kernel(s, ControlScanMode::Multiline)
}

/// [`scan_terminal_control_flags_multiline`] variant for
/// [`sanitize_for_terminal_flatten`]: `\t`, `\n` *and* `\r` are excluded from
/// the dirty set, because those are exactly the layout bytes the flatten path
/// keeps or consumes (`push_flattened`).  Returns `(has_high, dirty,
/// has_c1, first_break)`, where `first_break` is the byte offset of the first
/// `\t`/`\n`/`\r`.
/// Same `| HI` lane-proof doctrine as [`scan_terminal_control_flags`] (canonical proof:
/// `ascii::classify_swar_wide`) — the byte set differs, the borrow argument does not.
fn scan_terminal_control_flags_flatten(s: &[u8]) -> ControlScan {
    scan_terminal_control_flags_kernel(s, ControlScanMode::Flatten)
}

/// Unicode bidirectional formatting characters: the U+200E–U+200F direction
/// marks (not overrides, but equally invisible and reordering-adjacent), the
/// U+202A–U+202E overrides, and the U+2066–U+2069 isolates.  Invisible, but they
/// reorder the surrounding display text — a path like `evil.cod\u{202E}exe` can
/// render with a spoofed extension.
pub(crate) fn is_bidi_override(c: char) -> bool {
    // U+061C ARABIC LETTER MARK is the same threat class as LRM/RLM: an invisible directional
    // mark that survives into a "greppable, unspoofable" row.  It was omitted while its siblings
    // were dropped, which is the asymmetry this list must not have.
    c == '\u{061C}'
        || ('\u{200E}'..='\u{200F}').contains(&c)
        || ('\u{202A}'..='\u{202E}').contains(&c)
        || ('\u{2066}'..='\u{2069}').contains(&c)
}

/// Byte-level precheck for [`is_bidi_override`]: the directional marks/isolates are three-byte
/// sequences led by `0xE2` (`E2 80 8E..8F` LRM/RLM, `E2 80 AA..AE` overrides, `E2 81 A6..A9`
/// isolates), and U+061C is the two-byte `D8 9C`.  Returns `false` for any string containing no
/// such lead byte, letting callers skip the char-by-char scan entirely.
pub(crate) fn has_bidi_override_bytes(s: &[u8]) -> bool {
    let mut i = 0;
    while let Some(off) = memchr::memchr2(0xE2, 0xD8, &s[i..]) {
        let j = i + off;
        if j + 1 < s.len() {
            let lead = s[j];
            let b1 = s[j + 1];
            let hit = match lead {
                0xE2 => {
                    j + 2 < s.len()
                        && ((b1 == 0x80 && (0x8E..=0x8F).contains(&s[j + 2]))
                            || (b1 == 0x80 && (0xAA..=0xAE).contains(&s[j + 2]))
                            || (b1 == 0x81 && (0xA6..=0xA9).contains(&s[j + 2])))
                }
                // `D8 9C` is U+061C and nothing else (the D8 lead covers U+0600..U+063F).
                _ => b1 == 0x9C,
            };
            if hit {
                return true;
            }
        }
        i = j + 1;
    }
    false
}

/// Sanitize a filename for terminal display: [`sanitize_for_terminal`],
/// plus bidirectional formatting characters removed outright.  Unlike
/// control characters they carry no content — only rendering direction —
/// so replacement with U+FFFD would just inject noise into the path;
/// removal kills the spoofing.
pub(crate) fn sanitize_filename(s: &str) -> Cow<'_, str> {
    // `sanitize_for_terminal` already *removes* bidirectional
    // overrides/isolates whenever `has_bidi_override_bytes` is true (its
    // `bidi` branch), and control characters were replaced on the same pass.
    // The old second `has_bidi_override_bytes` filter here was therefore
    // unreachable and cost a full `memchr(0xE2)` scan per filename render.
    // The composed contract is pinned by
    // `sanitize_filename_removes_bidi_overrides` in the tests.
    sanitize_for_terminal(s)
}

/// Multi-line variant of [`sanitize_for_terminal`] for text whose `\n`/`\t`
/// are layout intent (user messages, help, notes) rather than raw terminal
/// bytes: keeps them verbatim and replaces every other control character —
/// CR and the C1 range included — with U+FFFD.  Same fast paths as
/// [`sanitize_for_terminal`]: pure printable ASCII (plus `\n`/`\t`) is
/// borrowed, and so is any non-ASCII string whose only control characters
/// are `\n`/`\t` — the common i18n case, which the naive `collect` would
/// otherwise allocate and copy on every render.
pub(crate) fn sanitize_for_terminal_multiline(s: &str) -> Cow<'_, str> {
    // One fused SWAR pass answers both gates (see
    // [`scan_terminal_control_flags_multiline`]): the printable-ASCII probe
    // already rejects every byte < 0x20, so the control probe re-scanned the
    // same clean bytes a second time.
    let bytes = s.as_bytes();
    let scan = scan_terminal_control_flags_multiline(bytes);
    let (has_high, dirty, has_c1) = (scan.has_high, scan.dirty, scan.has_c1);
    if !has_high && !dirty {
        // Printable ASCII plus `\t`/`\n` layout controls: borrow verbatim.
        return Cow::Borrowed(s);
    }
    // Byte-level gate: `\t`/`\n` preserved, every other C0/DEL/C1 rejected.
    // Pure i18n text without controls exits here after a bounded byte scan,
    // skipping the per-char `is_control` iteration entirely.  C1 is only
    // possible where high bytes exist, so the probe is gated.  As in
    // [`sanitize_for_terminal`], invisible bidi overrides/isolates escape the
    // control scan and force the owned path, where they are removed (same
    // convention as [`sanitize_filename`]).  Gated on `scan.has_bidi_lead`, not
    // `has_high`: see the argument on [`sanitize_for_terminal`] — every bidi
    // sequence starts with an `0xE2` lead byte, except U+061C (`0xD8 0x9C`), so the
    // flag covers both leads and is exact.
    let bidi = scan.has_bidi_lead && has_bidi_override_bytes(bytes);
    if has_high && !dirty && !has_c1 && !bidi {
        return Cow::Borrowed(s);
    }
    let needs_replace = |c: char| c.is_control() && c != '\n' && c != '\t';
    if bidi {
        Cow::Owned(
            s.chars()
                .filter(|c| !is_bidi_override(*c))
                .map(|c| if needs_replace(c) { '\u{FFFD}' } else { c })
                .collect(),
        )
    } else {
        Cow::Owned(
            s.chars()
                .map(|c| if needs_replace(c) { '\u{FFFD}' } else { c })
                .collect(),
        )
    }
}

/// Precomputed line-start table for O(log n) byte-offset → line lookup.
///
/// The four table fields a [`LineIndex`] shares with the batch cache.
///
/// Fields are private and construction goes through [`SharedSourceTables::of`] (from a
/// freshly built index — the only place that knows all four agree).  Cache entries store a
/// `SharedSourceTables` **opaque handle** and clone/replace it as a unit, so the cache layer
/// cannot spell mixed tables at all: the old `from_cache(starts, ascii, char_prefixes,
/// generation)` re-assembly is gone.  `from_shared` keeps its release-mode consistency checks
/// as defence in depth against a bypassed tier, not as the primary guarantee.
#[derive(Clone)]
pub(crate) struct SharedSourceTables {
    starts: Arc<[u32]>,
    ascii: bool,
    char_prefixes: LinePrefixTables,
    generation: u64,
    /// Byte length of the source these tables describe, and its content fingerprint.  Together they
    /// are what makes `from_shared` able to *prove* the tables belong to the caller's source instead
    /// of arguing that a mismatched producer is unlikely — see `from_shared`'s note on the window
    /// these two close.
    len: usize,
    fingerprint: crate::diagnostics::render::Fingerprint,
}

impl SharedSourceTables {
    /// From a freshly built index: the only path that knows the four fields agree.
    pub(crate) fn of(index: &LineIndex<'_>) -> Self {
        let source = index.source();
        Self::of_with_fp(index, crate::diagnostics::render::source_fingerprint(source))
    }

    /// From a freshly built index whose content fingerprint is already known.
    ///
    /// The caller must pass the fingerprint **of this index's source** — the
    /// one it computed for the same `&str` it built the index from.  Every
    /// caller that already holds a fingerprint (the render cache's cold path
    /// computes one per source and reuses it across the tiers) uses this
    /// entry, so the source is hashed once per render instead of once per
    /// table construction.
    ///
    /// The invariant "one content, one fingerprint" is what makes the tables
    /// verifiable: `from_shared` compares the table's fingerprint against the
    /// source's, and a table built with *another* source's fingerprint would
    /// make that check compare a value against itself.
    pub(crate) fn of_with_fp(
        index: &LineIndex<'_>,
        fingerprint: crate::diagnostics::render::Fingerprint,
    ) -> Self {
        Self {
            starts: Arc::clone(index.starts_arc()),
            ascii: index.ascii(),
            char_prefixes: index.char_prefixes_arc().clone(),
            generation: index.generation(),
            len: index.source().len(),
            fingerprint,
        }
    }

    #[inline]
    pub(crate) fn starts(&self) -> &Arc<[u32]> {
        &self.starts
    }

    #[inline]
    pub(crate) fn ascii(&self) -> bool {
        self.ascii
    }

    #[inline]
    pub(crate) fn char_prefixes(&self) -> &LinePrefixTables {
        &self.char_prefixes
    }

    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Content fingerprint; `0` is the "built without source text" sentinel the tiers refuse.
    #[inline]
    pub(crate) fn fingerprint(&self) -> crate::diagnostics::render::Fingerprint {
        self.fingerprint
    }

    /// Test-only: assemble from a deliberately budget-capped scan, so the high-byte gate path
    /// (and the on-demand fallback against it) can be exercised without a 16 MiB fixture.
    /// Production has no loose-arg constructor — every cache entry carries an opaque value.
    #[cfg(test)]
    pub(crate) fn from_scan_for_test(
        starts: Arc<[u32]>,
        ascii: bool,
        char_prefixes: LinePrefixTables,
        generation: u64,
        len: usize,
        fingerprint: crate::diagnostics::render::Fingerprint,
    ) -> Self {
        Self {
            starts,
            ascii,
            char_prefixes,
            generation,
            len,
            fingerprint,
        }
    }
}

/// The render path converts hundreds of spans per diagnostic; rescanning
/// the file from the start on every conversion (as `byte_to_linecol`
/// does) makes rendering O(spans × file_size). Build once per render and
/// share it across all conversions instead. `col` is a byte column within
/// the line, exactly like `byte_to_linecol`; display-cell conversion
/// happens later in the glyph renderer.
#[derive(Debug)]
pub(crate) struct LineIndex<'a> {
    /// Byte offset of the first byte of every line; always starts with 0.
    /// A trailing `'\n'` yields a final phantom entry equal to `total`.
    ///
    /// `Arc`-shared so a cached index can be handed to a later render by an
    /// O(1) clone instead of rebuilding or copying the table (see
    /// [`RenderCtx::line_index`](crate::diagnostics::render::RenderCtx::line_index)).
    starts: Arc<[u32]>,
    source: &'a str,
    /// Whether `source` is pure ASCII.  When true, byte columns equal
    /// character columns, so [`LineIndex::linecol_display`] skips the
    /// O(byte_col) char-count walk — the only remaining per-span linear
    /// cost in the JSON/HTML/short renderers on the ASCII sources that
    /// dominate real compiler output.  `is_ascii()` is a SIMD stdlib scan
    /// run once per source per batch (in [`LineIndex::new`]); the cached
    /// path carries the flag through [`LineIndex::from_shared`] so a cache
    /// hit never rescans.
    ascii: bool,
    /// Scan-built sparse non-ASCII tables, shared with the batch cache — see
    /// [`LinePrefixTables`] for the representation (`entries`/`spans`/`trusted`) and
    /// [`char_col`](Self::char_col) for how a query consumes it.
    ///
    /// This field is **immutable** after `LineIndex::new` and is shared by `Arc` through
    /// [`SharedSourceTables`], which is what lets a parallel batch reuse one scan across
    /// workers without a lock.  The trusted frontier lives on [`LinePrefixTables`]; the
    /// per-line rebuild path for lines past the high-byte gate is the purpose-built
    /// `untrusted_memo` below, not this field.
    ///
    /// Drift note: this doc used to describe a `RwLock`-guarded map of
    /// `Option<(CharPrefixTable, AtomicUsize)>` hints with a succinct rank/select
    /// argument.  None of that shipped — no lock, no hint, no per-line map — and the
    /// correct description already lives on the type.  Keeping one home is the point.
    char_prefixes: LinePrefixTables,
    /// Direct-mapped memo for lines **past** the high-byte gate, where no scan-built table
    /// exists and the sparse table is rebuilt on demand.
    ///
    /// The gate exists so a pathological source (16 MiB of high bytes) cannot make the
    /// line table cost `O(file)` memory; without a memo the fallback instead made *time*
    /// `O(line)` per query, so a 50 MB single-line CJK bundle degraded to the
    /// `O(spans × file)` behaviour `LineIndex` exists to prevent.  Spans cluster on one
    /// line in real renders, so a few slots capture nearly all reuse, and keeping the memo
    /// here (not in `LinePrefixTables`, which is scan-owned and immutable) preserves the
    /// immutability the parallel render path relies on.  `Mutex`, not `RefCell`: an index
    /// is `Arc`-shared across workers.
    ///
    /// One `Mutex` **per slot**, mirroring `display_cols`: the scope-threaded render path
    /// shares one index across workers, and a single lock over the array serialized even
    /// disjoint-line hits — and held the lock across the O(line) rebuild below.
    ///
    /// Retention is capped at [`MAX_MEMO_ENTRIES`]: the gate bounds the *scan's* tables, and
    /// an uncapped memo would reopen the same OOM hole through the fallback (one 50 MB CJK
    /// line is ~130 MB).  A table above the cap is built per query and not stored, which is
    /// the pre-memo time cliff the gate doc documents as the intended degradation.
    ///
    /// A bare `OnceLock`, not `Arc<OnceLock<…>>`: `LineIndex` is not `Clone` (nothing in-tree
    /// clones it), and the `Arc` shell allocated on **every** construction — including the
    /// LRU-hit path, which runs once per diagnostic per source — for a table the dominant
    /// clean-ASCII path never touches.  `OnceLock::new()` is const and allocation-free until
    /// first use; the memo is a pure cache, so per-index ownership loses nothing.
    untrusted_memo: std::sync::OnceLock<
        [std::sync::Mutex<(usize, SmallVec<[(u32, u32); 8]>)>; LINE_MEMO_SLOTS],
    >,
    /// Display-column checkpoint tables, direct-mapped by `(line, tab_width)`.
    ///
    /// The last O(prefix) per-span cost in the renderers: `byte_offset_to_display` walked
    /// the line's graphemes from byte 0 for every header/label/note query.  Eight slots
    /// cover a diagnostic's header plus several label/note rows on distinct lines — four
    /// cycled on any diagnostic that touched five lines and paid an O(line) rebuild per
    /// query on a long-line source (the shape `render::line_columns_slot` fixed for its own
    /// memo).  A slot is rebuilt only when the key changes, and a pure-ASCII tab-free line
    /// builds no checkpoints at all.
    ///
    /// One `Mutex` **per slot**, not one mutex over the array: the scope-threaded render
    /// path shares one `LineIndex` across workers, and a single mutex serialized even
    /// disjoint-slot hits.  Eight cells also mean the whole array no longer needs a single
    /// lock word on a cache line every worker touches.
    ///
    /// **Recorded — not consolidated with `render::RenderCtx::line_columns`:** the two memos
    /// key differently by necessity.  The ctx cache has no `LineIndex` and keys on
    /// `(line ptr, len, line no)`; folding it into the index would require passing the index to
    /// every column query (an API churn across renderers) and would move the key domain from
    /// `line_idx` (index-local, always valid) to raw pointers (valid only under the batch
    /// liveness invariant).  The index-local key is the stronger contract, so the duplicate
    /// memo stays until a profiling pass justifies the call-site audit.
    display_cols: std::sync::OnceLock<
        [std::sync::Mutex<Option<(usize, usize, crate::diagnostics::glyph::DisplayColumns)>>;
            LINE_MEMO_SLOTS],
    >,
    /// Process-wide monotonic id, assigned in [`LineIndex::new`] and carried
    /// through [`from_shared`](Self::from_shared).  Paired with the
    /// `char_col`'s tables are prebuilt by the scan and keyed by line index, so
    /// this id's remaining consumers are the renderer's cross-batch caches
    /// (`SharedSources`), which use it to tell a reused index from a fresh one.
    generation: u64,
}

// ── Auto-trait contract pin ────────────────────────────────────────────
// The parallel scope-threaded render path hands ONE `LineIndex` to many
// workers: `starts`/`char_prefixes` are `Arc`-shared and the per-line memos
// are `std::sync::{Mutex, OnceLock}` — deliberately NOT thread-confined
// `Rc`/`RefCell`.  Sharing a single index across threads is sound only
// while `LineIndex` stays `Send + Sync`; the moment a memo regresses to a
// `RefCell` or a table regresses to an `Rc`, the type silently loses `Sync`
// and the cross-worker `Arc<LineIndex>` hand-off turns from a shared data
// structure into a data race with no compile-time signal.  Pin it here, at
// the contract site, so that regression fails the build (mirrors the guard
// `!Send` pins in `hir/query/ticket.rs` and the lock-surface pins in
// `sync.rs`).
static_assertions::assert_impl_all!(LineIndex<'static>: Send, Sync);

/// Source of [`LineIndex`]'s generation ids.  One relaxed `fetch_add` per
/// index construction — `LineIndex::new` runs once per source per batch, so
/// this is never on the span-conversion hot path.
static LINE_INDEX_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots in [`LineIndex`]'s per-line checkpoint memos.
///
/// Eight, not four: a diagnostic whose header and several labels sit on distinct lines cycles a
/// four-slot table and pays an O(line) grapheme rebuild per query on a long-line source — the same
/// degenerate shape [`render::line_columns_slot`](crate::diagnostics::render) documents and fixed
/// for the ctx-level memo.  A slot is validated by its full key, so a wider table can only turn a
/// miss into a hit, never a wrong answer.
const LINE_MEMO_SLOTS: usize = 8;

/// Entries a single past-gate line table may retain in `untrusted_memo`.
///
/// The scan-side cap ([`MAX_PREFIX_HIGH_BYTES`]) is 16 Mi *entries* across the whole file;
/// retaining one memoized line of that size would already be ~128 MB, and eight slots could
/// hold eight of them.  Cap each retained table at 1 Mi entries (~8 MB) so the memo's total
/// bound stays in the same family as the scan budget; a larger line is rebuilt per query
/// without being stored, degrading to the pre-memo time cliff rather than to OOM.
const MAX_MEMO_ENTRIES: usize = 1 << 20;

/// Fresh, all-empty `untrusted_memo` table — built on the first past-gate query.
fn new_untrusted_memo() -> [std::sync::Mutex<(usize, SmallVec<[(u32, u32); 8]>)>; LINE_MEMO_SLOTS] {
    std::array::from_fn(|_| std::sync::Mutex::new((usize::MAX, SmallVec::new())))
}

/// Fresh, all-empty `display_cols` table — built on the first tab/non-ASCII column query.
fn new_display_cols()
-> [std::sync::Mutex<Option<(usize, usize, crate::diagnostics::glyph::DisplayColumns)>>;
    LINE_MEMO_SLOTS] {
    std::array::from_fn(|_| std::sync::Mutex::new(None))
}

/// Word-at-a-time content hash: 8-byte chunks, one multiply+shift each.
///
/// Used as the cross-batch identity of a source's text (the emitter's
/// `file_index_cache` key).  It must be a *content* hash — the cheap
/// `source_fingerprint` (8 windows for `len <= 64`, covering every byte, then 8..64 windows — one
/// per 8 KiB — up to ~512 sampled bytes; `render.rs`'s sampling note is authoritative) is only an
/// ABA tripwire for long sources, where a same-length edit at an unsampled offset can preserve it.
/// No cryptographic strength is needed: the
/// cache is also keyed by `FileId`.
///
/// [`scan_line_starts_and_ascii`] accumulates this exact function while it is
/// already walking the bytes, so a cache miss costs one pass instead of two.
pub(crate) fn content_hash_of(bytes: &[u8]) -> u64 {
    // Four independent lanes, consumed round-robin.  The old shape was one dependency chain of
    // multiply+shift per word, so a cache-resident multi-MB source was latency-bound rather than
    // throughput-bound; four chains let the CPU overlap them, and one final avalanche folds the
    // lanes back into the single 64-bit identity every caller builds on.
    let mut lanes = content_hash_init(bytes.len());
    let mut chunks = bytes.chunks_exact(8);
    for (i, c) in (&mut chunks).enumerate() {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        content_hash_word(&mut lanes, i, w);
    }
    let tail = chunks.remainder();
    if !tail.is_empty() {
        let mut w = 0u64;
        for (i, &b) in tail.iter().enumerate() {
            w |= u64::from(b) << (i * 8);
        }
        content_hash_word(&mut lanes, bytes.len() / 8, w);
    }
    content_hash_finish(lanes)
}

/// Multiplier shared by the content hash and the stable-id mixer.
const CONTENT_HASH_K: u64 = 0x9E37_79B9_7F4A_7C15;

/// Initial lane state for [`content_hash_of`].  The first lane folds in the length so two
/// different-length bodies with the same words cannot collide on a zero tail.
#[inline]
fn content_hash_init(len: usize) -> [u64; 4] {
    const K: u64 = CONTENT_HASH_K;
    [
        K ^ (len as u64).wrapping_mul(K),
        K ^ 0x2545_F491_4F6C_DD1D,
        K ^ K.rotate_left(17),
        K ^ 0xC2B2_AE3D_27D4_EB4F,
    ]
}

/// Mix one 8-byte word into its lane (`word_index & 3`).  Kept as one function so the fused scan
/// and [`content_hash_of`] cannot drift.
#[inline]
fn content_hash_word(lanes: &mut [u64; 4], word_index: usize, w: u64) {
    let h = &mut lanes[word_index & 3];
    *h = (*h ^ w).wrapping_mul(CONTENT_HASH_K);
    *h ^= *h >> 29;
}

/// Fold the four lanes into one digest with a final avalanche.
#[inline]
fn content_hash_finish(lanes: [u64; 4]) -> u64 {
    const K: u64 = CONTENT_HASH_K;
    let mut h =
        lanes[0] ^ lanes[1].rotate_left(13) ^ lanes[2].rotate_left(29) ^ lanes[3].rotate_left(47);
    h ^= h >> 33;
    h = h.wrapping_mul(K);
    h ^= h >> 29;
    h
}

/// Fused newline-start collection, ASCII predicate and [`content_hash_of`] in
/// one `u64`-chunk pass, replacing the two `memchr_iter` scans plus `is_ascii`
/// the old `LineIndex::new` ran.  Each 8-byte lane is tested for any high bit
/// (non-ASCII) and any `0x0A` (newline) via the standard `has_zero` SWAR
/// primitive (`(x ^ NL).wrapping_sub(ONES) & !(x ^ NL) & HI`).  The `Vec`
/// starts at `with_capacity(16)` and grows amortised — the previous
/// exact-capacity count pass is dropped because the combined scan already
/// sees every newline, so the win is one fewer full pass over the source
/// (the `is_ascii` SIMD scan), not a capacity saving.  For a ≥ 1 MB source
/// this is measurable; for small files the difference is noise.
///
/// The line scan already walks every 8-byte word, so folding the hash in costs
/// a multiply+shift per word and saves the separate `O(len)` hashing pass the
/// emitter used to pay on a cache miss.  The fused accumulation is bit-identical
/// to [`content_hash_of`] (same chunking, same tail assembly, same avalanche),
/// pinned by `fused_scan_hash_matches_the_standalone_function`.
///
/// Newline starts are `u32`: a diagnostic source over 4 GiB is not a real
/// input, and the halved table halves `line_of`'s binary-search cache
/// footprint (the table is read on every span conversion).  An `assert!`
/// guards the cast in release too (see the body); sources are ≤ 4 GiB in
/// every supported configuration.
/// One sparse char table per line, `None` for a pure-ASCII line.
///
/// `Arc<[Option<Arc<[(u32, u32)]>>]>`: 8 bytes per line, and only a non-ASCII line
/// allocates a table.  Shared by reference across parallel render workers.
///
/// `trusted` is the frontier the slots are authoritative for.  The high-byte gate
/// can fire **mid-source**, and the tables already built are inside the budget by
/// construction, so they are kept; only lines at or past the frontier fall back to
/// `char_col`'s on-demand build — except a line past the frontier that the scan proved
/// ASCII, which carries the `(u32::MAX, 0)` sentinel and stays O(1) lock-free.  A line
/// the gate actually cut short carries `(u32::MAX, 1)` "unknown".  Without the frontier,
/// a gated source had to discard every table (a `None` slot must mean "proven ASCII", so
/// it cannot also mean "unknown") and every later render of that file silently reverted to
/// per-query builds for *all* lines, the pre-fusion cost.
#[derive(Clone, Debug)]
/// Cloning this is **O(1)**: both tables are `Arc`-shared, which is what makes the per-backfill
/// `char_prefixes.clone()` in `render.rs` cheap rather than an O(source_len) deep copy.
pub(crate) enum LinePrefixTables {
    /// The whole source is ASCII: byte columns equal character columns for every line, so
    /// there is nothing to retain or look up.  This is the dominant case and the state the
    /// old per-line `(u32::MAX, 0)` sentinel slots encoded redundantly at 8 B/line; the
    /// dummy-less variant makes "all ASCII" a single discriminant.
    AllAscii,
    /// Per-line slots for a source with at least one non-ASCII byte.
    PerLine {
        /// Concatenated per-line sparse tables (`(start_byte, cumulative_extra)`).
        ///
        /// One allocation for the whole source.  Each non-ASCII line used to own an
        /// `Arc<[(u32, u32)]>`, so a CJK-dense source just under the high-byte gate paid
        /// a tiny allocation *per non-ASCII line* on every index build — hundreds of
        /// thousands for a large file.  Two levels instead: this buffer plus the per-line
        /// index below, i.e. two allocations total.
        entries: Arc<[(u32, u32)]>,
        /// Per line: `(offset into `entries`, len)`, or a sentinel pair:
        /// `(u32::MAX, 0)` for a line the scan proved ASCII (char col == byte col), and
        /// `(u32::MAX, 1)` for a line the high-byte gate cut short ("unknown", rebuilt on demand).
        ///
        /// Packed rather than `Option<(u32, u32)>`: the `Option` niche did not apply to a
        /// two-`u32` tuple, so each slot cost 12 bytes (padding) against 8 here.  A real
        /// offset can never be `u32::MAX` — `entries` is bounded by `MAX_PREFIX_HIGH_BYTES`
        /// (16 Mi) — so the sentinel is unreachable as data; `close_line` debug-asserts the
        /// collision cannot happen.
        spans: Arc<[(u32, u32)]>,
        trusted: usize,
    },
}

impl Default for LinePrefixTables {
    fn default() -> Self {
        // The missing-table sentinel used by test fixtures: no per-line table exists.
        LinePrefixTables::PerLine {
            entries: Arc::from([]),
            spans: Arc::from([]),
            trusted: 0,
        }
    }
}

/// The three states a packed `(off, len)` slot encodes.
///
/// The packing itself stays: 8 bytes per line instead of 12 keeps the table affordable at
/// `entries < 2^16` scale.  What it must not also do is leave the *decoding* implicit — `get` and
/// `is_trusted` both read the sentinel, and a third reader would have to re-derive which `len`
/// values are legal.  One `match` with named arms is the definition; the collision guard lives in
/// it, so a new consumer cannot forget it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineSlot {
    /// A real sparse table at `entries[off..off + len]`.
    Table { off: u32, len: u32 },
    /// The scan proved the line ASCII: char column equals byte column, no table needed.
    Ascii,
    /// The high-byte gate cut this line short; the table is rebuilt on demand (`char_col`).
    Unknown,
}

impl LinePrefixTables {
    /// Decode one packed slot.  `(u32::MAX, 0)` is ASCII, `(u32::MAX, 1)` is "gate-cut"; any other
    /// `u32::MAX` offset is a packing bug, and `close_line` asserts it cannot be produced (a real
    /// offset is bounded by `MAX_PREFIX_HIGH_BYTES`).
    #[inline]
    fn decode_slot(slot: (u32, u32)) -> LineSlot {
        match slot {
            (u32::MAX, 0) => LineSlot::Ascii,
            (u32::MAX, len) => {
                debug_assert!(
                    len <= 1,
                    "unknown/ASCII sentinel must not carry a table length"
                );
                LineSlot::Unknown
            }
            (off, len) => LineSlot::Table { off, len },
        }
    }

    /// The authoritative sparse table for `line`, or `None` when the line is
    /// (proven) ASCII or has no slot at all.
    #[inline]
    pub(crate) fn get(&self, line: usize) -> Option<&[(u32, u32)]> {
        let LinePrefixTables::PerLine {
            entries, spans, ..
        } = self
        else {
            return None;
        };
        match Self::decode_slot(*spans.get(line)?) {
            LineSlot::Table { off, len } => {
                Some(&entries[off as usize..off as usize + len as usize])
            }
            // Both sentinels mean "no table"; only `Ascii` is authoritative without a rebuild,
            // which is `is_trusted`'s question, not this one's.
            LineSlot::Ascii | LineSlot::Unknown => None,
        }
    }

    /// Is this line's slot authoritative (a real table, or a proven-ASCII line)?
    ///
    /// Past the frontier only the ASCII slot is authoritative: a line the gate cut short carries
    /// `(MAX, 1)` and must take the on-demand rebuild.
    #[inline]
    pub(crate) fn is_trusted(&self, line: usize) -> bool {
        let LinePrefixTables::PerLine { spans, trusted, .. } = self else {
            return true;
        };
        if line < *trusted {
            return true;
        }
        matches!(
            spans.get(line).copied().map(Self::decode_slot),
            Some(LineSlot::Ascii)
        )
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            LinePrefixTables::AllAscii => 0,
            LinePrefixTables::PerLine { spans, .. } => spans.len(),
        }
    }

    /// True when there is no per-line slot table to length-check: all-ASCII sources carry no
    /// slots at all, and the default fixture value has an empty slot table.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            LinePrefixTables::AllAscii => true,
            LinePrefixTables::PerLine { spans, .. } => spans.is_empty(),
        }
    }
}

/// High-byte budget for the prebuilt tables.
///
/// Past this the scan stops building them (`prefixes_truncated`) and `char_col`
/// falls back to building one line's table on demand — so a pathological
/// all-CJK source keeps O(1) memory per query instead of 8 bytes per entry.
/// 16 Mi *characters* ⇒ at most 16 Mi entries ⇒ ~128 MB of `(u32, u32)`; real
/// sources are orders of magnitude below it.  The budget counts lead bytes only
/// (one entry per character), not UTF-8 continuation bytes.  The *fallback* is separately bounded: `untrusted_memo`
/// retains at most [`MAX_MEMO_ENTRIES`] per line, so the memo cannot reopen this
/// hole with one oversized table.
const MAX_PREFIX_HIGH_BYTES: usize = 16 * 1024 * 1024;

/// Bytes of continuation following the lead byte at `p` (0..=3).
///
/// UTF-8 validity makes this a pure function of the LEAD byte — a `&str` cannot be truncated
/// mid-character — so it is one indexed load: `C2..=DF` → 1, `E0..=EF` → 2, `F0..=F4` → 3, and
/// every other byte (ASCII, continuation `80..=BF`, invalid leads) → 0.  The previous form counted
/// the continuation bytes actually present, which gave the same answer on valid input while paying
/// a bounds-checked branch per byte; this runs at every non-ASCII lead in both scan kernels, i.e.
/// on the hottest CJK-dense path.  (`build_line_sparse` does NOT call it — that path uses
/// `chars().next()`/`len_utf8`.)  Pinned directly by `continuation_len_matches_the_lead_byte_table`
/// and indirectly by the AVX2↔SWAR differential.
const UTF8_CONT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut b = 0xC2;
    while b <= 0xDF {
        table[b] = 1;
        b += 1;
    }
    let mut b = 0xE0;
    while b <= 0xEF {
        table[b] = 2;
        b += 1;
    }
    let mut b = 0xF0;
    while b <= 0xF4 {
        table[b] = 3;
        b += 1;
    }
    table
};

#[inline]
fn continuation_len(bytes: &[u8], p: usize) -> u32 {
    u32::from(UTF8_CONT[bytes[p] as usize])
}

fn scan_line_starts_and_ascii(source: &str) -> (Vec<u32>, bool, u64, LinePrefixTables) {
    scan_line_starts_and_ascii_capped(source, MAX_PREFIX_HIGH_BYTES)
}

/// [`scan_line_starts_and_ascii`] with an explicit high-byte budget, so the gated
/// path is testable without a 16 Mi-char fixture.
/// Test-only switch that forces the 8-byte SWAR loop, so the differential test can
/// compare the two implementations over one corpus.  Not a tuning knob.
#[cfg(test)]
static FORCE_SWAR_SCAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn force_swar_scan() -> bool {
    #[cfg(test)]
    {
        return FORCE_SWAR_SCAN.load(std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Exact newline and high-byte masks for one 32-byte chunk.
///
/// # Safety
///
/// `ptr` must be valid for 32 readable bytes, and the caller must have verified
/// `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_chunk_avx2(ptr: *const u8) -> (u32, u32) {
    use std::arch::x86_64::{
        _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };
    // SAFETY: the caller's contract covers both the load and the compare.
    let v = unsafe { _mm256_loadu_si256(ptr.cast()) };
    let nl = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\n' as i8));
    // `movemask` takes each lane's sign bit: the compare result for the newline mask,
    // and for `v` itself exactly `byte & 0x80` (which is what the SWAR `x & HI` tests).
    (
        _mm256_movemask_epi8(nl) as u32,
        _mm256_movemask_epi8(v) as u32,
    )
}

/// The high-byte gate's terminal step.
///
/// Fires in three places (the AVX2 marks loop, the SWAR marks loop, and the scalar tail) because the
/// loops are separately unrolled; one definition because they must not drift.  Zeroing `extra`
/// beside `cur` is what makes "the gate fired ⇒ nothing more is pushed until line close" a *local*
/// fact rather than an argument spanning the rest of the function: today every later high byte
/// re-enters this branch and `close_line!` resets `extra`, but the doc contemplates a per-line
/// budget as the memory escape hatch — resuming table building would then carry a stale cumulative
/// offset into fresh entries, i.e. wrong character columns with no crash.
macro_rules! gate_fired {
    ($trusted:ident, $line_gated:ident, $spans:ident, $cur:ident, $extra:ident) => {{
        if $trusted == usize::MAX {
            $trusted = $spans.len();
        }
        // Idempotent by construction: past the gate every remaining lead byte re-enters
        // this branch, and re-clearing already-empty state would be wasted work on the
        // pathological path.  The line-close reset still re-arms the transition.
        if !$line_gated {
            $line_gated = true;
            $cur.clear();
            $extra = 0;
        }
    }};
}

fn scan_line_starts_and_ascii_capped(
    source: &str,
    max_high_bytes: usize,
) -> (Vec<u32>, bool, u64, LinePrefixTables) {
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const ONES: u64 = 0x0101_0101_0101_0101;

    let bytes = source.as_bytes();
    // Enforced in release too.  The line table is `Vec<u32>`: a source past
    // 4 GiB used to truncate every offset in release builds, making *every*
    // downstream line/column wrong with no signal at all.  A loud panic is
    // strictly better than silent corruption.  With this assertion the
    // `as u32` casts below are provably in range (`off < len <= u32::MAX`).
    assert!(
        bytes.len() <= u32::MAX as usize,
        "scan_line_starts_and_ascii: source exceeds the 4 GiB u32-offset limit ({} bytes)",
        bytes.len()
    );
    // Pre-size for large sources so the 16→2× growth chain doesn't pay ~16
    // reallocations (and megabytes of copies) on a 50 MB / 1M-line file.  A
    // heuristic average line length (~32 bytes) avoids the extra full `memchr`
    // counting pass; `Vec` growth absorbs the residual.  The 1 MB gate keeps
    // typical small sources from over-reserving.
    const LARGE_SOURCE_THRESHOLD: usize = 1 << 20;
    let capacity = if bytes.len() >= LARGE_SOURCE_THRESHOLD {
        (bytes.len() / 32 + 16).min(1 << 20)
    } else {
        16
    };
    let mut starts = Vec::with_capacity(capacity);
    starts.push(0);
    // Per-line sparse char tables, built here because this scan already touches
    // every byte and computes the high-bit mask per chunk: the old shape rebuilt
    // each line's table lazily inside a `RwLock` write on the render hot path.
    //
    // The table is **materialized lazily**: a pure-ASCII source never needs it
    // (every line's char column is its byte column), and building it eagerly
    // meant one 8-byte store per line plus an up-to-8 MB transient allocation
    // for the dominant case — all of it discarded at the end.  The materializing
    // event is the **first byte ≥ 0x80**, which is exactly the event that clears
    // the `ascii` flag; the ASCII lines closed before it are backfilled with
    // their `(MAX, 0)` sentinel, so the table is byte-identical to the eager
    // shape.  `gate_fired!` reads `spans.len()`, so materialization must
    // precede it — hence it happens at the top of the high-byte arm.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    // Lines closed while the source was still provably ASCII: their slots are
    // backfilled at materialization, so nothing is stored per line until then.
    let mut ascii_pending: usize = 0;
    let mut materialized = false;
    // Grown, not pre-sized: the pathological single-line case then allocates only for
    // the entries it has (the pre-size above is what `shrink_to_fit` reclaims for
    // `starts`/`spans`).
    let mut entries: Vec<(u32, u32)> = Vec::new();
    // Current line's pending table + running `len_utf8 - 1` sum.
    let mut cur: SmallVec<[(u32, u32); 8]> = SmallVec::new();
    let mut extra: u32 = 0;
    let mut line_start: u32 = 0;
    let mut high_bytes: usize = 0;
    // Slot count reached when the gate fired; `usize::MAX` while it has not.
    let mut trusted: usize = usize::MAX;
    // Whether the gate fired *on the line currently being closed*.  Past the gate a line that
    // saw no high byte is still provably ASCII, so it must encode `(MAX, 0)` and keep the
    // lock-free fast path; only a line the gate actually cut short encodes `(MAX, 1)` "unknown".
    let mut line_gated = false;

    /// Materialize the per-line slot table at the first high byte, backfilling the
    /// ASCII lines closed so far with their sentinel.
    macro_rules! materialize_slots {
        () => {{
            if !materialized {
                spans.reserve(capacity);
                spans.resize(ascii_pending, (u32::MAX, 0));
                materialized = true;
            }
        }};
    }

    /// Close the current line: record its table (`None` for a pure-ASCII line, "unknown" for a
    /// line the high-byte gate cut short).
    macro_rules! close_line {
        () => {{
            // Always push, even past the gate: skipping a push would break the
            // one-slot-per-line invariant and force the wholesale reset that used to
            // throw away the tables built *before* the gate.
            match (line_gated, cur.len()) {
                (true, _) => spans.push((u32::MAX, 1)),
                (false, 0) => {
                    if materialized {
                        spans.push((u32::MAX, 0));
                    } else {
                        // Provably ASCII so far: the slot is backfilled when the
                        // table is materialized, so no store happens per line.
                        ascii_pending += 1;
                    }
                }
                (false, len) => {
                    // A line with entries has seen a lead byte, and a lead byte
                    // materialized the table — so this arm is only reachable after.
                    debug_assert!(materialized, "a line with entries implies a materialized table");
                    let off = entries.len() as u32;
                    debug_assert_ne!(
                        off,
                        u32::MAX,
                        "entry offset collides with the ASCII sentinel"
                    );
                    entries.extend_from_slice(&cur);
                    spans.push((off, len as u32));
                }
            }
            cur.clear();
            extra = 0;
            line_gated = false;
        }};
    }

    let mut ascii = true;
    // Fused content hash (see `content_hash_of`): identical chunking, so the
    // two implementations cannot drift.
    //
    // `memchr_iter` was considered here and declined: this loop is *fused* —
    // one pass yields line starts, the ASCII flag and the content hash.  A
    // vectorised memchr would skip the bytes the hash must consume, so it would
    // buy a faster newline scan at the price of a second full pass.  The fused
    // single pass is the right shape until profiling says otherwise.
    // Fused content hash (see `content_hash_of`): the SAME four-lane word mixer, so the two
    // implementations cannot drift.  Word index is the byte offset / 8 in every loop, which is
    // exactly the sequence `content_hash_of` walks.
    let mut hash_lanes = content_hash_init(bytes.len());
    let mut i = 0;
    // 32-byte AVX2 fast path.  The kernel below returns the newline mask and the
    // high-byte mask *exactly* (a byte equality compare and the sign bits), which is
    // simpler than the SWAR form's `0x8A`-aliasing argument — that trap exists only
    // because SWAR subtracts across lanes.  The hash is still consumed as four 8-byte
    // words through the identical mixer, so `content_hash_of`'s fused equality is
    // preserved by construction rather than by a second implementation agreeing.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && !force_swar_scan() {
        while i + 32 <= bytes.len() {
            // Kernel first: its high-byte mask is the *exact* per-chunk ASCII answer (the sign bits of
            // the same bytes), so the four `(x & HI) == 0` tests below were four redundant
            // comparisons for one fact.
            // SAFETY: `i + 32 <= bytes.len()` bounds the 32-byte read, and the `avx2`
            // feature was detected immediately above.
            let (nl_mask, hi_mask) = unsafe { scan_chunk_avx2(bytes.as_ptr().add(i)) };
            for k in 0..4 {
                let at = i + k * 8;
                // SAFETY: the loop condition proves `i + 32 <= bytes.len()`, so `at + 8 <= i + 32`
                // for every `k` in 0..4; the bounds check (and the `try_into().unwrap()`) was a pure
                // artefact of slice indexing on a window the guard already covers.
                let x = u64::from_le_bytes(unsafe {
                    std::ptr::read_unaligned(bytes.as_ptr().add(at).cast::<[u8; 8]>())
                });
                content_hash_word(&mut hash_lanes, at / 8, x);
            }
            ascii &= hi_mask == 0;
            // One reserve per chunk instead of the amortized-growth check per newline: a line-dense
            // source otherwise pays that check once per line.
            starts.reserve(nl_mask.count_ones() as usize);
            let mut marks = (nl_mask | hi_mask) as u64;
            while marks != 0 {
                let lane = marks.trailing_zeros() as usize;
                let pos = i + lane;
                marks &= marks - 1;
                if (nl_mask >> lane) & 1 != 0 {
                    starts.push((pos + 1) as u32);
                    close_line!();
                    line_start = (pos + 1) as u32;
                } else {
                    // Any byte ≥ 0x80 (lead *or* continuation) clears the ASCII fast
                    // path, so the per-line table is materialized here — before the
                    // budget check, because `gate_fired!` reads `spans.len()`.
                    materialize_slots!();
                    if bytes[pos] & 0xC0 != 0x80 {
                        // The budget is in *entries* (one per character), so count lead
                        // bytes only: charging continuation bytes made the effective budget
                        // 2–4× tighter than documented and forced the on-demand fallback
                        // earlier on CJK-dense sources.
                        high_bytes += 1;
                        if high_bytes > max_high_bytes {
                            gate_fired!(trusted, line_gated, spans, cur, extra);
                        } else {
                            let k = continuation_len(bytes, pos);
                            extra += k;
                            cur.push((pos as u32 - line_start, extra));
                        }
                    }
                }
            }
            i += 32;
        }
    }
    while i + 8 <= bytes.len() {
        let x = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        content_hash_word(&mut hash_lanes, i / 8, x);
        ascii &= (x & HI) == 0;
        let q = x ^ NL;
        // Exact newline mask.  `(q | HI)` is 0x80 at a newline and also at
        // `x == 0x8A` (q == 0x80), a valid UTF-8 continuation byte (`Ċ`, `Ŋ`,
        // `ꀀ`…).  `!q` has bit 7 set only for q < 0x80, so it keeps only the
        // true newline lane while preserving the no-borrow property (`| HI`
        // makes every lane ≥ 0x80 before the subtraction).
        let mask = !((q | HI).wrapping_sub(ONES)) & !q & HI;
        let hi = x & HI;
        // One ascending pass over the flagged lanes: a newline closes the line, a
        // high byte contributes its char's extra bytes.  A lane can never be both
        // (0x0A is not ≥ 0x80), and ascending order is what makes the per-line
        // attribution identical to the `starts` pushes.
        // Newline lanes are 0x80 bits, so `(mask >> 7).count_ones()` is the exact count.
        starts.reserve((mask >> 7).count_ones() as usize);
        let mut marks = mask | hi;
        while marks != 0 {
            let lane = marks.trailing_zeros() as usize / 8;
            let pos = i + lane;
            marks &= marks - 1;
            if bytes[pos] == b'\n' {
                starts.push((pos + 1) as u32);
                close_line!();
                line_start = (pos + 1) as u32;
            } else {
                // Any byte ≥ 0x80 (lead *or* continuation) clears the ASCII fast
                // path, so the per-line table is materialized here — before the
                // budget check, because `gate_fired!` reads `spans.len()`.
                materialize_slots!();
                if bytes[pos] & 0xC0 != 0x80 {
                    // A *lead* byte: charge the entry budget and open one
                    // `(start, cumulative_extra)` entry.  Continuation bytes add no entry and
                    // (per `MAX_PREFIX_HIGH_BYTES`) no budget.
                    high_bytes += 1;
                    if high_bytes > max_high_bytes {
                        gate_fired!(trusted, line_gated, spans, cur, extra);
                    } else {
                        let k = continuation_len(bytes, pos);
                        extra += k;
                        cur.push((pos as u32 - line_start, extra));
                    }
                }
            }
        }
        i += 8;
    }
    let mut tail_word = 0u64;
    let mut tail_len = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        ascii &= b < 0x80;
        tail_word |= u64::from(b) << (tail_len * 8);
        tail_len += 1;
        if b == b'\n' {
            starts.push((i + 1) as u32);
            close_line!();
            line_start = (i + 1) as u32;
        } else if b >= 0x80 {
            // Any byte ≥ 0x80 clears the ASCII fast path: materialize the per-line
            // table before the budget check, because `gate_fired!` reads
            // `spans.len()`.
            materialize_slots!();
            if b & 0xC0 != 0x80 {
                // Lead byte only: the budget is in entries (one per character).
                high_bytes += 1;
                if high_bytes > max_high_bytes {
                    gate_fired!(trusted, line_gated, spans, cur, extra);
                } else {
                    let k = continuation_len(bytes, i);
                    extra += k;
                    cur.push((i as u32 - line_start, extra));
                }
            }
        }
        i += 1;
    }
    if tail_len != 0 {
        // After the tail loop `i == bytes.len()` (it advances once per byte).  The tail *begins*
        // at `(len / 8) * 8`, whose word index is `len / 8` — and `i / 8 == len / 8` for
        // `i == len`, which is exactly the remainder index `content_hash_of` uses.  Do not
        // "simplify" this to the tail's start: the two are equal only because the tail loop
        // consumed the whole remainder.
        debug_assert_eq!(i, bytes.len());
        debug_assert_eq!(i / 8, bytes.len() / 8);
        content_hash_word(&mut hash_lanes, i / 8, tail_word);
    }
    let hash = content_hash_finish(hash_lanes);
    // The heuristic above sizes for ~32 bytes per line; a source that is one
    // 50 MB line (minified bundles are real diagnostic inputs) therefore held a
    // 1 M-entry / 4 MB allocation for a one-entry table.  The transient is really
    // 12 MB: `prefixes` is pre-sized with the same capacity and a packed slot is 8 bytes,
    // so that case holds 4 MB of `starts` plus 8 MB of slots until the `shrink_to_fit`
    // below reclaims both.  For typical sources capacity is already within a growth step of
    // `len`, so this is a no-op check there and one small realloc (plus the reclaim) in
    // exactly the pathological case.
    starts.shrink_to_fit();
    // The final line: `starts` begins with line 0 and gains one entry per newline,
    // so this leaves `prefixes.len() == starts.len()` — with or without the gate.
    close_line!();
    if !materialized {
        // Pure ASCII: no byte ≥ 0x80 was seen, so no per-line table was built at
        // all — and none is needed, because every line's char column is its byte
        // column.  `AllAscii` is the complete answer.
        debug_assert!(
            ascii,
            "a source with a high byte must have materialized the per-line table"
        );
        return (starts, ascii, hash, LinePrefixTables::AllAscii);
    }
    debug_assert_eq!(spans.len(), starts.len(), "one prefix slot per line");
    if trusted == usize::MAX {
        trusted = spans.len();
    }
    debug_assert!(trusted <= spans.len());
    spans.shrink_to_fit();
    entries.shrink_to_fit();
    (
        starts,
        ascii,
        hash,
        LinePrefixTables::PerLine {
            entries: entries.to::<Arc<[(u32, u32)]>>(),
            spans: spans.to::<Arc<[(u32, u32)]>>(),
            trusted,
        },
    )
}

/// Uppercase hex digits for percent-encoding (`%XX`) in URLs.
///
/// One definition for the whole diagnostic layer: `term` (local `file://`
/// links), `error_code` (`--explain` URLs) and the renderer primitives all
/// encode path segments.  A shared const is the only way two encoders cannot
/// drift, and living here — rather than inside a renderer module — keeps
/// non-renderer subsystems from importing a table *through* a renderer.
pub(crate) const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

impl<'a> LineIndex<'a> {
    pub(crate) fn new(source: &'a str) -> Self {
        Self::new_hashed(source).0
    }

    /// [`Self::new`] plus the fused content hash: the emitter keys its
    /// cross-batch table cache by that hash, so returning it from the scan it
    /// already performs turns a cache miss from two full passes (hash, then
    /// index) into one.
    pub(crate) fn new_hashed(source: &'a str) -> (Self, u64) {
        let (starts, ascii, content_hash, char_prefixes) = scan_line_starts_and_ascii(source);
        let idx = Self {
            starts: Arc::from(starts),
            source,
            ascii,
            char_prefixes,
            untrusted_memo: std::sync::OnceLock::new(),
            display_cols: std::sync::OnceLock::new(),
            generation: LINE_INDEX_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        };
        (idx, content_hash)
    }

    /// Build an index for `source` from a table already computed for that same
    /// source (shared by [`RenderCtx::line_index`](crate::diagnostics::render::RenderCtx::line_index)).
    /// The caller guarantees `starts` describes `source`'s newlines,
    /// `ascii` equals `source.is_ascii()`, and `char_prefixes` was created for
    /// the same source — passing a stale flag makes
    /// [`linecol_display`](Self::linecol_display) produce wrong columns on
    /// non-ASCII sources, so cache insertions always source the flag and the
    /// prefix map from [`ascii`](Self::ascii) and
    /// [`char_prefixes_arc`](Self::char_prefixes_arc) of a freshly-built index.
    pub(crate) fn from_shared(source: &'a str, tables: SharedSourceTables) -> Self {
        let fingerprint = crate::diagnostics::render::source_fingerprint(source);
        Self::from_shared_with_fp(source, tables, fingerprint)
    }

    /// [`from_shared`] for the batch-scoped LRU tier: the entry was content-verified when it was
    /// inserted (tier-0 backfill, shared tier, or the stable tier), and `RenderCtx`'s LRU dies with
    /// the batch, so re-hashing the source on **every** hit bought nothing — it was one fingerprint
    /// per diagnostic per source on the hottest lookup.  The O(1) structural checks in
    /// [`from_shared_with_fp`] still run (a `len` mismatch or a bad `starts[0]` still degrades to a
    /// fresh scan), and `lru_tables` keeps the debug-only ABA tripwire that recomputes the
    /// fingerprint.
    ///
    /// One entry class is trusted by *liveness* rather than by content verification: `line_index`'s
    /// plain-serial **rebuild backfill** stores the tables it just built straight into this tier,
    /// and in a release build with no verifying tier it carries the `0` fingerprint sentinel instead
    /// of a hash.  That is sound for the same reason the structural checks above are — the entry
    /// never leaves the batch-scoped `RenderCtx` that built it from this exact source, so there is
    /// nothing to re-verify.  The producer-facing entry points (`preload_line_index`,
    /// `from_entries`) *do* refuse the sentinel, loudly: they cross a producer boundary, where
    /// "the fingerprint was never computed" would let a stale table in.  Both policies are correct;
    /// do not "unify" them by weakening either check.
    pub(crate) fn from_shared_trusted(source: &'a str, tables: SharedSourceTables) -> Self {
        // Passing the cached value makes `from_shared_with_fp`'s equality check tautological, which
        // is exactly the trust this entry has earned; nothing else in that function depends on it.
        let fingerprint = tables.fingerprint;
        Self::from_shared_with_fp(source, tables, fingerprint)
    }

    /// [`from_shared`] with the source's fingerprint already computed by the caller.
    ///
    /// The cache tiers verify `(ptr, len, fingerprint)` before calling this, so recomputing the
    /// fingerprint here made `line_index` hash the source up to three times per call (tier-0,
    /// `from_shared`, and the cold path).  The caller-supplied value is the same 128-bit trust
    /// level: it is what the cache entry was matched against.
    pub(crate) fn from_shared_with_fp(
        source: &'a str,
        tables: SharedSourceTables,
        fingerprint: crate::diagnostics::render::Fingerprint,
    ) -> Self {
        let SharedSourceTables {
            starts,
            ascii,
            char_prefixes,
            generation,
            len,
            fingerprint: cached_fingerprint,
        } = tables;
        // **Release-checked, and a fallback rather than an assert.**  These were
        // `debug_assert!`s, so in release a stale or wrong-source cache entry rendered
        // silently wrong columns: `ascii` selects the byte==column shortcut, and the prefix
        // tables drive every char column.  The invariants that are O(1) — `starts[0] == 0`
        // and the table-length match below — are now enforced in every build, and a
        // violation degrades to a fresh scan instead of wrong output.
        //
        // **No `ascii` recheck runs here.**  The former shape ran an unconditional `is_ascii()` for
        // small sources and a debug assert above `ASCII_RECHECK_MAX`; the `len`/`fingerprint` pair
        // below replaced it — a fingerprint mismatch already proves the entry is different text, and
        // it is cheaper than the scan it subsumes.  The residual *release* window is therefore
        // explicit: an adversarial same-length source sharing the sampled fingerprint (8..64
        // windows, see `source_fingerprint`) reached through a caller that bypasses the hash-keyed
        // tiers could still serve a stale `ascii == true` and render every char column wrong.
        // Debug builds close it with the assert below; closing it structurally means making the
        // four fields impossible to mismatch (an opaque `SharedSourceTables` held by the cache entry
        // type in `emitter` and `render` — done: those entries now carry the whole struct).
        //
        // **Trust argument, in the right order.**  For safe code a `&str` cannot be mutated in
        // place, so `(ptr, len)` equality plus the cache keying every entry by its
        // insertion-time content hash is what establishes content identity; the fingerprint
        // check below is a tripwire for the paths where that keying is bypassed, not the
        // primary defense (`source_fingerprint` samples 8..64 windows — one per 8 KiB, up to
        // ~512 bytes — and *all* bytes once `len <= 64`; a long source still has unsampled gaps,
        // which its own doc records).  `ascii` cannot simply be derived from
        // `char_prefixes.is_empty()`: that predicate is the *missing-table* sentinel (and is
        // also true for `LinePrefixTables::AllAscii`, which retains no slots at all).
        // The residual window is now adversarial text reached through bypassed tiers, not a
        // mixed-tables entry the cache layer can spell.
        //
        // `len` + `fingerprint` close the window this function itself had: a table built for
        // one source and served for another with a stale `ascii == true` rendered every char
        // column wrong in **release** above the old 4 KiB recheck bound (`ascii` selects the
        // byte==column shortcut).  A mismatch *proves* the entry belongs to different text, so
        // a fresh scan is the correct answer.  This replaces the former `ASCII_RECHECK_MAX`
        // split (unconditional for small sources, debug-only above it) with one unconditional
        // check that is cheaper than the `is_ascii()` scan it subsumes.
        if len != source.len()
            || cached_fingerprint != fingerprint
            || starts.first().copied() != Some(0)
            || (!char_prefixes.is_empty() && char_prefixes.len() != starts.len())
        {
            return Self::new(source);
        }
        // The one field the release checks cannot cover without an O(source) scan: `ascii` selects
        // the byte==column shortcut, so a wrong value makes *every* char column wrong with no crash.
        // The fingerprints above make a stale entry unlikely but not impossible (sampled windows,
        // and hash-keyed tiers are bypassable); this makes the realistic mistake — swapping whole
        // tables between two sources — loud in debug/fuzz/shuttle at zero release cost.
        debug_assert_eq!(
            ascii,
            source.is_ascii(),
            "cached ascii flag disagrees with the source: every char column would render wrong"
        );
        // Structural identity check: the tables are sized by line count (one slot
        // per line) unless the high-byte gate left them empty, so a table vector
        // with a different length was built for a different source.  That catches
        // the swap-whole-tables mistake — the realistic one — for free.
        debug_assert!(
            char_prefixes.is_empty() || char_prefixes.len() == starts.len(),
            "from_shared: char_prefixes has {} slots for {} lines — the tables belong \
             to a different source",
            char_prefixes.len(),
            starts.len()
        );
        Self {
            starts,
            source,
            ascii,
            char_prefixes,
            untrusted_memo: std::sync::OnceLock::new(),
            display_cols: std::sync::OnceLock::new(),
            generation,
        }
    }

    /// Display column of `byte_offset` within `line_idx`, with the per-line checkpoint
    /// table memoized.
    ///
    /// **Recorded:** [`RenderCtx::line_columns`](crate::diagnostics::render) memoizes the same
    /// `DisplayColumns` keyed by the line *slice pointer* per batch, while this one is keyed by
    /// line index per index — two caches for one computation.  Consolidating onto a single
    /// `(source-ptr, line, tab_width)` key removes one memo per index and the drift risk; it needs
    /// a call-site audit across the renderers, so it is scheduled rather than folded in here.
    ///
    /// Same answer as [`crate::diagnostics::glyph::byte_offset_to_display`], which is the
    /// differential oracle (`display_columns_matches_the_scalar_walk_at_every_boundary`).
    /// Keyed by `tab_width` because tab expansion depends on it; the memo is per-`LineIndex`
    /// (a fresh index for another source gets a fresh memo — `Clone` shares, and clones
    /// share the source).
    pub(crate) fn display_col(
        &self,
        line_idx: usize,
        byte_offset: usize,
        tab_width: usize,
    ) -> usize {
        let line = self.line(line_idx);
        // The key is `(line_idx, tab_width)`; the full key is compared below, so a wider,
        // better-mixed table can only turn a miss into a hit.  `^ tab_width` gives every
        // small width distinct low bits (the old `leading_zeros` collapsed 2/3, 5/6/7, …),
        // and `^` keeps consecutive lines distinct (`LINE_MEMO_SLOTS` is a power of two, so
        // xor with a constant is a bijection on the low bits).
        let slot = (line_idx ^ tab_width) & (LINE_MEMO_SLOTS - 1);
        // One lock per slot: workers rendering distinct lines never contend here, and the
        // full-key check keeps the answer independent of the slot choice.
        let mut cell = self.display_cols.get_or_init(new_display_cols)[slot]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !cell
            .as_ref()
            .is_some_and(|(l, t, _)| *l == line_idx && *t == tab_width)
        {
            *cell = Some((
                line_idx,
                tab_width,
                crate::diagnostics::glyph::DisplayColumns::new(line, tab_width),
            ));
        }
        cell.as_ref()
            .expect("display_cols slot filled above")
            .2
            .col(line, byte_offset, tab_width)
    }

    /// The index's generation id (assigned in `new`, carried through
    /// `from_shared`).  The renderer's caches use it to distinguish a reused
    /// `LineIndex` from a rebuilt one.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// The shared line-start table, for caching by an O(1) `Arc` clone.
    ///
    /// **Recorded:** `Arc::from(Vec<u32>)` copies once per build (the `ArcInner` header must
    /// precede the data).  A lazily materialized `OnceLock<Arc<[u32]>>` would drop that copy if
    /// `LineIndex::new` ever shows in a large-source profile; builds are once per source per
    /// batch, so it is not taken speculatively.
    pub(crate) fn starts_arc(&self) -> &Arc<[u32]> {
        &self.starts
    }

    /// The shared char-prefix cache, for caching by an O(1) `Arc` clone so a
    /// batch of diagnostics over one non-ASCII source reuses the per-line
    /// prefixes instead of rebuilding them per render.  The cache is
    /// `Send + Sync` (the hint is an `AtomicUsize`, the map behind a
    /// `RwLock`), so the parallel render path shares one map across workers.
    pub(crate) fn char_prefixes_arc(&self) -> &LinePrefixTables {
        &self.char_prefixes
    }

    /// Whether the indexed source is pure ASCII (byte cols == char cols).
    pub(crate) fn ascii(&self) -> bool {
        self.ascii
    }

    /// 0-based line containing `offset` (clamped to the source length).
    pub(crate) fn line_of(&self, offset: usize) -> usize {
        match self
            .starts
            .binary_search(&(offset.min(self.source.len()) as u32))
        {
            Ok(line) => line,
            Err(0) => 0,
            Err(next) => next - 1,
        }
    }

    /// `(line, char_col)` for `byte_offset`: the line index and the
    /// character (not byte) column within that line, for display purposes.
    ///
    /// Same mapping as [`byte_to_linecol`], via binary search.
    ///
    /// **Recorded:** a monotone cursor (`line_of_from` already exists) would make an ascending
    /// span sequence O(1) per conversion instead of O(log lines); renderers emit spans in mostly
    /// ascending order per section.  Gated on `perf_linecol_display_repeated_queries`.
    ///
    /// **Considered and rejected (§3.3):** a page→line-range index (one entry per 64 KiB of
    /// source) for amortized O(1) lookups costs O(lines/64) memory and duplicates the gallop's
    /// job; the gallop already exploits the renderers' ascending locality, so it is rejected
    /// until a profile shows `to_linecol` as a hotspot on 1M+ line sources.
    pub(crate) fn to_linecol(&self, byte_offset: usize) -> label::SourcePos {
        let clamped = self.source.floor_char_boundary(byte_offset);
        let line = self.line_of(clamped);
        label::SourcePos {
            line,
            col: clamped - self.starts[line] as usize,
        }
    }

    /// Byte length of the source this index was built from.
    ///
    /// Exists so a renderer holding a caller-supplied index can prove the index describes the
    /// source it is about to render (`chain.rs`'s debug integrity check): a stale index produces
    /// silently wrong `file:line:col`, which is the one output the chain renderer treats as
    /// sacrosanct.
    pub(crate) fn source_len(&self) -> usize {
        self.source.len()
    }

    pub(crate) fn linecol_display(&self, byte_offset: usize) -> (usize, usize) {
        let pos = self.to_linecol(byte_offset);
        // ASCII fast path: byte columns equal character columns, so skip the
        // O(byte_col) `chars().count()` walk.  This is the only per-span
        // linear cost left in the JSON/HTML/short renderers, and real
        // compiler output is overwhelmingly ASCII.
        if self.ascii {
            return (pos.line, pos.col);
        }
        // O(1) table access: `lines().nth(pos.line)` would rescan the whole
        // file on every span conversion (JSON, HTML, short, call chains).
        // `line()` strips the same `\n` / `\r\n` terminator that
        // `str::lines` does, so the column arithmetic is unchanged.  The
        // char-count walk is amortised across every span on this line (and
        // every render sharing this index) by the per-line prefix cache in
        // [`char_col`](Self::char_col).
        (pos.line, self.char_col(pos.line, pos.col))
    }

    /// Character column of `byte_col` within line `line_idx`.
    ///
    /// The **hot path is a pure lookup**: `LineIndex::new` scans the whole source once and builds
    /// the sparse `(start_byte, cumulative_extra)` tables (one entry per non-ASCII char, where
    /// `cumulative_extra` is the running sum of `len_utf8 − 1`), so a query is `O(1)` for ASCII
    /// lines and `O(log K)` (K = non-ASCII char count) via `partition_point` — no lock, no
    /// per-line build.  Only lines **past the high-byte gate** (where the scan deliberately built
    /// nothing, so a pathological all-high-byte source cannot cost `O(file)` memory) fall back to
    /// the `untrusted_memo` rebuild, which is the old lazy per-line behaviour kept for exactly
    /// that shape.
    ///
    /// `byte_col` must be a char boundary within the line (callers arrive via
    /// `floor_char_boundary`); a mid-character offset would silently count the containing char's
    /// full width, so the invariant is debug-asserted below.
    fn char_col(&self, line_idx: usize, byte_col: usize) -> usize {
        // Today every caller derives `line_idx` from `line_of`/`to_linecol`, so
        // this is an internal invariant — but a stale index (a caller holding
        // one across an index rebuild) would panic inside `line()` with no
        // context.
        debug_assert!(
            line_idx < self.starts.len(),
            "char_col: line_idx {line_idx} out of range ({} lines)",
            self.starts.len()
        );
        let line = self.line(line_idx);
        let b = byte_col.min(line.len());
        // Every caller arrives through `floor_char_boundary`, but nothing
        // enforced it: a mid-character `b` silently counts the containing
        // char's full width.  Make the invariant loud under fuzzing/debug.
        debug_assert!(
            line.is_char_boundary(b),
            "char_col: byte_col {byte_col} is not a char boundary on line {line_idx}"
        );
        // Proven-ASCII source: the answer is the clamped byte column, before consulting
        // the prefix tables (an all-ASCII source now carries `AllAscii` with no slots, and
        // any fixture with empty per-line tables would otherwise fall into the rebuild
        // memo for a correct-but-wasted walk).
        if self.ascii {
            return b;
        }
        // Pure lookup: the tables are built by the source scan, so there is no
        // lock, no per-line build and no memo on this path.  An empty vector is
        // the high-byte gate's sentinel (a real source always has ≥1 line), and
        // then this line's table is built on demand — the pre-fusion behaviour,
        // kept for pathological sources only.
        // Frontier first: below it every slot is authoritative (a real table, or a
        // line the scan proved ASCII); at or past it nothing is known and the line is
        // built on demand.
        if self.char_prefixes.is_trusted(line_idx) {
            return match self.char_prefixes.get(line_idx) {
                Some(table) => char_col_from_sparse(Some(table), b),
                None => b,
            };
        }
        // Past the gate: rebuild on demand, but reuse the last line's table.  Without the
        // memo every span on the line paid a full `build_line_sparse` walk, which is the
        // `O(spans × file)` cliff the gate was supposed to avoid trading into.
        {
            // Eight direct-mapped slots, not one (and not four): interleaved lines (label + source row
            // + note on different lines) thrashed a single slot into a rebuild per query, and a
            // diagnostic touching five distinct lines still cycled four.  The full `line_idx` is
            // validated below, so a wider table can only turn a miss into a hit.  One lock per slot,
            // so disjoint lines never contend; the guard covers only this line's cell.
            let slot = line_idx & (LINE_MEMO_SLOTS - 1);
            let mut cell = self.untrusted_memo.get_or_init(new_untrusted_memo)[slot]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cell.0 == line_idx {
                let table = &cell.1;
                return char_col_from_sparse(
                    if table.is_empty() {
                        None
                    } else {
                        Some(table.as_slice())
                    },
                    b,
                );
            }
            let sparse = build_line_sparse(line);
            let answer = char_col_from_sparse(
                if sparse.is_empty() {
                    None
                } else {
                    Some(sparse.as_slice())
                },
                b,
            );
            // Cap retention: a single past-gate line larger than the per-table budget is
            // rebuilt on every query instead of pinning one O(line) table per slot for the
            // index's lifetime.  Slow beats OOM for a pathological source.
            if sparse.len() <= MAX_MEMO_ENTRIES {
                *cell = (line_idx, sparse);
            }
            answer
        }
    }

    /// `(start_line, end_line)` for a span: the lines of the first and last
    /// byte the span covers. `Span::end` is exclusive, so an end sitting
    /// exactly on a line start belongs to the *previous* line — attributing
    /// it to the following line made renderers suppress a label's message on
    /// the line that drew its underline and then treat it as already shown,
    /// so it was never emitted anywhere. A zero-width span covers no byte
    /// and keeps the position's own line.
    pub(crate) fn span_lines(&self, span: Span) -> (usize, usize) {
        let start = span.start_as_usize();
        // Clamp **before** the `- 1`: an over-long end (a malformed span past EOF) would
        // otherwise be floored to `len`, land on the phantom empty line after a trailing
        // newline, and make a span covering only the last real line report one line past it.
        // In-range and EOF-exact ends are unchanged (`end == len` already lands correctly).
        let end = span.end_as_usize().min(self.source.len());
        let start_line = self.line_of(self.source.floor_char_boundary(start));
        // Normalize a malformed end (< start, constructible via `Span::new`): `end - 1` would put the
        // end line *before* the start line and renderers iterating `first..=last` would silently
        // draw nothing.  For well-formed and zero-width spans this is identical to the old form.
        let end_offset = end.saturating_sub(1).max(start);
        // The end is almost always on `start_line` or the next one, so this
        // second lookup gallops from the first answer instead of running an
        // independent `O(log L)` search (`line_of_from` re-anchors when the
        // stream is descending, so it is exact for any input).
        let end_line = self.line_of_from(self.source.floor_char_boundary(end_offset), start_line);
        (start_line, end_line)
    }

    /// [`Self::line_of`] with a starting hint: a line known to be at or before
    /// the answer (an ascending render stream).
    ///
    /// Gallops forward over a short window first — consecutive spans of one
    /// diagnostic are on the same or adjacent lines, so this is usually zero or
    /// one comparisons — and falls back to `partition_point` for a hint that
    /// overshot (a descending stream) or a jump past the window.
    fn line_of_from(&self, offset: usize, hint: usize) -> usize {
        let off = offset.min(self.source.len()) as u32;
        let n = self.starts.len();
        if n == 0 {
            return 0;
        }
        let mut k = hint.min(n - 1);
        // `starts` is strictly ascending, so the answer is exactly
        // `partition_point(.., <= off) - 1`; only the route differs.
        const GALLOP: usize = 8;
        let mut walked = 0;
        while walked < GALLOP && k + 1 < n && self.starts[k + 1] <= off {
            k += 1;
            walked += 1;
        }
        if self.starts[k] > off || (k + 1 < n && self.starts[k + 1] <= off) {
            k = self.starts.partition_point(|&s| s <= off).saturating_sub(1);
        }
        k
    }

    pub(crate) fn starts(&self) -> &[u32] {
        &self.starts[..]
    }

    pub(crate) fn line_count(&self) -> usize {
        self.starts.len()
    }

    pub(crate) fn source(&self) -> &'a str {
        self.source
    }

    /// `str::lines()`-style line count: a trailing `\n` does not create an
    /// extra "ghost" line, and an empty source counts zero lines.
    pub(crate) fn text_line_count(&self) -> usize {
        if self.source.is_empty() {
            return 0;
        }
        let last = self.starts.last().copied().unwrap_or(0) as usize;
        if last == self.source.len() && self.source.ends_with('\n') {
            self.starts.len() - 1
        } else {
            self.starts.len()
        }
    }

    /// Return the content of line `line_idx` (0-based), with the trailing `\n` / `\r\n` removed.
    pub(crate) fn line(&self, line_idx: usize) -> &'a str {
        let start = self.starts[line_idx] as usize;
        let end = self
            .starts
            .get(line_idx + 1)
            .map_or(self.source.len(), |&e| e as usize);
        let raw = &self.source[start..end];
        match raw.as_bytes().last() {
            Some(b'\n') => {
                let raw = &raw[..raw.len() - 1];
                raw.strip_suffix('\r').unwrap_or(raw)
            }
            _ => raw,
        }
    }
}

// The module itself is not gated: the SWAR scanner, `LineIndex`, `MultiSpan` and
// `DiagFilter` suites are pure and single-threaded, so they must also run under
// the concurrency checker.  Only the emitter-driven tests inside it carry their
// own `#[cfg(not(feature = "shuttle"))]`, which is what the compiler verifies.
/// The `Diagnostic` size guard as a **build-time** fact.
///
/// `diagnostic_size_bounded` prints the field breakdown and asserts the bound at runtime, but a
/// runtime test never runs in `cargo install`/dist builds — a field addition that blows the
/// 416-byte bound must fail every build, not only CI.  (`392 bytes against a 416-byte guard` is the
/// headroom the struct doc states.)
const _: () = assert!(std::mem::size_of::<Diagnostic<'static>>() <= 416);

#[cfg(test)]
mod tests {
    use super::*;
    /// A re-kind followed by a language round-trip must re-derive, not restore.
    ///
    /// `humanize`'s switch-back path checks only `can_swap_views()` and the cached language, so a
    /// `SupersededView` stored before `with_kind` would serve the *old* kind's message while
    /// `kind()` is the new one.
    #[test]
    fn with_kind_drops_the_superseded_view() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};

        let _lang = acquire_test_lang_lock();
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let kind =
            |expected: &'static str| crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: expected.into(),
                found: "string".into(),
                span,
                found_span: None,
                reason: None,
                context: None,
            };
        let mut d = Diagnostic::error_kind(kind("k1type"));
        {
            let _en = LangGuard::new(Lang::En);
            d.humanize();
        }
        {
            let _zh = LangGuard::new(Lang::Zh);
            d.humanize(); // stores the k1/En view
        }
        let mut d = d.with_kind(kind("k2type"));
        {
            let _ru = LangGuard::new(Lang::Ru);
            d.humanize();
        }
        {
            let _en = LangGuard::new(Lang::En);
            d.humanize();
        }
        assert!(
            d.message().contains("k2type"),
            "the switch-back served the old kind's view: {:?}",
            d.message()
        );
    }

    /// The two-slot `superseded` memo keeps the two most recently stored languages, so a third
    /// language evicts the older slot.  Pin the En→Zh→Ru→En→Zh cycle: the warm alternation must be
    /// byte-identical to the fresh derive, and re-deriving a language whose view was evicted must
    /// produce the same text (the memo is an optimization, never a second source of truth).
    ///
    /// Three languages cycle through the two-slot memo without losing a view.
    ///
    /// **This test does not exercise the eviction branch**, and its old narrative said otherwise:
    /// at `N_LANGS == 3` the two slots always hold exactly the two non-live languages, so the
    /// incoming (outgoing-live) language is never missing and `rotate_right(1)` is dead code here.
    /// Every step after the first two is a `take_superseded` hit (a restore), not a re-derive.
    /// The direct test below covers the rotation path for the day a fourth language ships.
    #[test]
    fn three_language_rotation_is_lossless() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};

        let _lang = acquire_test_lang_lock();
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let kind = || crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
            expected: "k1type".into(),
            found: "string".into(),
            span,
            found_span: None,
            reason: None,
            context: None,
        };
        let snapshot = |d: &Diagnostic<'_>| {
            (
                d.message().to_owned(),
                d.labels().len(),
                d.help().map(str::to_owned),
            )
        };
        let mut d = Diagnostic::error_kind(kind());
        let mut at = |d: &mut Diagnostic<'_>, lang: Lang| {
            let _g = LangGuard::new(lang);
            d.humanize();
            snapshot(d)
        };
        let en1 = at(&mut d, Lang::En);
        let zh1 = at(&mut d, Lang::Zh);
        // Third language: slots hold En and Zh, so this stores Zh and evicts nothing reachable
        // afterwards (En is re-derived below, not restored).
        let ru1 = at(&mut d, Lang::Ru);
        // Restored from whichever view survived the third switch (or re-derived if it did not).
        let en2 = at(&mut d, Lang::En);
        let zh2 = at(&mut d, Lang::Zh);
        assert_eq!(en2, en1, "an En view must match the fresh derive");
        assert_eq!(ru1.0.is_empty(), false, "the third language must render");
        assert_eq!(zh2, zh1, "warm alternation must be byte-identical");
        // With no third language, the two slots serve both directions as restores.
        let en3 = at(&mut d, Lang::En);
        let zh3 = at(&mut d, Lang::Zh);
        assert_eq!((en3, zh3), (en1, zh1));
        assert!(
            d.has_superseded(),
            "a warm restore must leave the opposite language stored, or the next switch re-derives"
        );
    }

    /// The `store_superseded` **rotation** branch, exercised directly.
    ///
    /// `humanize` cannot reach it at `N_LANGS == 3`: the slots hold exactly the non-live languages,
    /// so the incoming one always matches a slot and the replace-in-place arm wins.  The rotation
    /// (`rotate_right(1)` then write slot 0) is forward-compat code for a fourth language; without
    /// this test its zero coverage would only become visible on the day it ships.
    #[test]
    fn store_superseded_evicts_the_oldest_view_directly() {
        let view = |lang: u8| super::SupersededView {
            lang,
            kind_epoch: 0,
            message: std::borrow::Cow::Borrowed("m"),
            labels: Default::default(),
            help: None,
            suggestions: Default::default(),
            kind_derived_labels: LabelBoundary::Exact(0),
        };
        let mut d = Diagnostic::error("x");
        d.store_superseded(view(1));
        d.store_superseded(view(2));
        d.store_superseded(view(3)); // full: rotates, evicting the oldest (lang 1)
        assert!(
            d.take_superseded(1).is_none(),
            "the oldest view must be evicted by the rotation"
        );
        assert!(d.take_superseded(2).is_some());
        assert!(d.take_superseded(3).is_some());
        d.clear_superseded();

        // Re-storing a language already present replaces in place instead of rotating.
        d.store_superseded(view(1));
        d.store_superseded(view(2));
        d.store_superseded(view(1));
        assert!(d.take_superseded(1).is_some());
        assert!(d.take_superseded(2).is_some());
    }

    /// `augment` copies the spans and the source they belong to, so it must copy the file name
    /// too: the header renders `<file>:LINE:COL` from the name, `--only-files` filters on it and
    /// `stable_id` hashes it.  The mislabel was silent — the renderers' pairing check compares
    /// source-with-file, and the constructor default `<input>` satisfied it for any file.
    #[test]
    fn augment_adopts_the_other_diagnostics_real_file_name() {
        let span = Span::new(FileId::DUMMY, 0, 1);
        let mut other = Diagnostic::error("boom").with_span(span);
        other.set_file_name("real.ps");

        let mut target = Diagnostic::error("context");
        assert_eq!(target.file_name(), "<input>", "constructor default");
        target.augment(&other);
        assert_eq!(
            target.file_name(),
            "real.ps",
            "the name must travel with the spans it names"
        );

        // A real name is never replaced by an augmentation, and a synthetic one is never adopted.
        let mut named = Diagnostic::error("context");
        named.set_file_name("mine.ps");
        named.augment(&other);
        assert_eq!(named.file_name(), "mine.ps");

        let mut synthetic = Diagnostic::error("synthetic");
        synthetic.set_file_name("<generated>");
        let mut from_default = Diagnostic::error("context");
        from_default.augment(&synthetic);
        assert_eq!(
            from_default.file_name(),
            "<input>",
            "a synthetic name is not a file name"
        );
    }

    /// Identical offsets and message, two different files, names reached only through
    /// `foreign_sources`: the ids must differ.  They used to collide because the span arm hashed
    /// nothing and the later field hashed the primary name, which is the constructor default
    /// `<input>` for both — the exact cross-file merge this accessor exists to prevent.
    #[test]
    fn stable_id_separates_files_reached_through_foreign_sources() {
        let fa = FileId::from_raw(1);
        let fb = FileId::from_raw(2);
        let mk = |file: FileId, name: &'static str| {
            Diagnostic::error("same message")
                .with_span(Span::new(file, 10, 20))
                .with_foreign_source(file, name, "def f() {}")
        };
        let a = mk(fa, "a.ps");
        let b = mk(fb, "b.ps");
        assert_eq!(a.file_name(), "<input>");
        assert_eq!(a.file_name_for(fa), Some("a.ps"));
        assert_ne!(
            a.stable_id(),
            b.stable_id(),
            "the same finding in two files must not share a dedup id"
        );
    }

    /// The length-prefix discipline in `compute_stable_id` is what stops NUL-containing fields
    /// from shifting the field boundaries (`message = "a\0b", file = "c"` vs `message = "a"`,
    /// `file = "b\0c"` used to collide).  A "simplification" back to NUL separation would pass
    /// every other test and silently re-merge distinct findings in downstream dedup sets.
    #[test]
    fn stable_id_length_prefix_separates_nul_containing_fields() {
        let a = Diagnostic::error("a\u{0}b").with_file_name("c");
        let b = Diagnostic::error("a").with_file_name("b\u{0}c");
        assert_ne!(
            a.stable_id(),
            b.stable_id(),
            "field boundaries must not shift through a NUL"
        );
        assert_ne!(
            Diagnostic::error("a\u{0}").stable_id(),
            Diagnostic::error("a").stable_id(),
            "the tail's own length tag must separate a trailing NUL"
        );
    }

    /// `plain_message` must be a bare concatenation of the styled parts: the JSON estimator books a
    /// styled-only child's message as the additive sum of part escapes, which is exact only while
    /// no separator bytes are inserted between parts.
    #[test]
    fn plain_message_concatenates_styled_parts_without_separators() {
        let parts = vec![
            StringPart {
                content: "alpha".into(),
                style: StringPartStyle::Normal,
            },
            StringPart {
                content: "beta".into(),
                style: StringPartStyle::Normal,
            },
        ];
        let child = Subdiag {
            level: DiagnosticLevel::Note,
            message: None,
            styled_message: Some(StyledString::new(parts)),
            span: None,
            labels: CovariantVec::new(),
        };
        assert_eq!(child.plain_message(), "alphabeta");
    }

    /// `mark_all_reported` advances `reported_len` without moving `emit_seen_len`; the protocol both
    /// `emit` and `emit_collector` share must clamp the verdict base, or the frontier assert panics
    /// in release (and the "relax the assert" alternative would silently skip humanization).
    #[test]
    fn emit_survives_mark_all_reported_advancing_the_reported_frontier() {
        use crate::diagnostics::collector::DiagCtxt;
        use crate::diagnostics::emitter::Emitter;
        use crate::diagnostics::renderers::human::HumanRenderer;
        use crate::diagnostics::sink::StringSink;

        let mut c = DiagCtxt::new();
        let mut emitter = Emitter::new(
            HumanRenderer::plain(),
            || StringSink::new(),
            crate::diagnostics::DiagOpts::default(),
        );
        c.push(Diagnostic::warning("w1"));
        c.emit(&mut emitter).unwrap();
        c.push(Diagnostic::warning("w2"));
        c.mark_all_reported();
        c.emit(&mut emitter).unwrap();
    }

    /// A panic mid-`humanize` must leave a *renderable* diagnostic, not half-derived state.
    ///
    /// `humanize_contained` is the containment half of the policy (it wraps the batch paths
    /// and `DiagCtxt::humanize_pending*`); this pins the repair half, against exactly the
    /// state `humanize` creates before it can fail: message `mem::take`n, labels drained, the
    /// derived-label count stale.
    #[test]
    fn poison_for_render_overwrites_every_half_derived_field() {
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let mut d =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span,
                found_span: None,
                reason: None,
                context: None,
            });
        d.set_file_name("src/poison.ps");
        // The half-derived shape a panic can leave behind.
        d.message = std::borrow::Cow::Borrowed("");
        d.labels.clear();
        d.poison_for_render();

        assert!(d.is_humanized(), "the latch must hold so nothing retries");
        assert!(
            d.message().contains("humanization panicked"),
            "the failure must be visible, not empty: {:?}",
            d.message()
        );
        assert!(d.help().is_none());
        assert!(d.suggestions().is_empty());
        assert!(d.labels().is_empty());
        // The superseded slot is one of the fields `humanize` can have touched; a view stored
        // before the panic would restore pre-panic text on a language switch-back.
        assert!(!d.has_superseded(), "poison must drop the stored view");
        // Still a usable diagnostic: the id is recomputed over the placeholder rather than
        // left describing the text that vanished.
        assert_ne!(d.stable_id(), 0);

        // User-set help/suggestions carry provenance flags and are exactly the "structural fields
        // left alone" the contract names: `humanize` never overwrites them (its derive arms are
        // flag-guarded and `can_swap_views` is false for them), so poisoning must not discard the
        // caller's data either.
        let mut kept =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_help("user help")
            .with_suggestion("user suggestion");
        kept.poison_for_render();
        assert_eq!(
            kept.help(),
            Some("user help"),
            "the panic path must not clear user-set help"
        );
        assert_eq!(
            kept.suggestions().len(),
            1,
            "the panic path must not clear user-set suggestions"
        );
    }

    /// The poison path must keep the user label tail while dropping the stale derived block,
    /// mirroring the help/suggestions preservation policy.
    #[test]
    fn poison_for_render_preserves_user_labels() {
        use crate::diagnostics::i18n::acquire_test_lang_lock;
        let _lang = acquire_test_lang_lock();
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let mut d =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_label(span, "user label");
        d.humanize();
        assert!(
            d.labels().iter().any(|l| matches!(
                &l.message,
                crate::diagnostics::label::LabelText::Text(t) if t == "user label"
            )),
            "fixture must carry the user label after humanize"
        );
        let before = d.labels().len();
        assert!(before > 1, "fixture must have a derived block plus the user label");
        d.poison_for_render();
        assert!(
            d.labels().iter().any(|l| matches!(
                &l.message,
                crate::diagnostics::label::LabelText::Text(t) if t == "user label"
            )),
            "the panic path must preserve the user label tail"
        );
        assert_eq!(d.labels().len(), 1, "the derived prefix must be dropped");
    }

    /// One width ceiling for every consumer: explain and the terminal renderer cannot disagree.
    #[test]
    fn layout_width_ceiling_is_shared_with_the_renderer() {
        assert_eq!(
            DiagOpts::MAX_LAYOUT_WIDTH,
            crate::diagnostics::glyph::GlyphRenderer::MAX_WIDTH
        );
        let mut opts = DiagOpts {
            max_width: DiagOpts::MAX_LAYOUT_WIDTH + 100,
            ..DiagOpts::default()
        };
        opts.clamp_layout();
        assert_eq!(opts.max_width, DiagOpts::MAX_LAYOUT_WIDTH);
    }

    /// Two threads reading a **dirty** `MultiSpan` both produce the same sorted, deduped view:
    /// one wins `sorted_cache.set`, the loser falls back to its own owned copy.  This pins the
    /// fallback claim `primary_ref` documents (it was previously "correct by construction,
    /// unpinned").
    #[test]
    fn primary_ref_race_fallback_returns_the_same_sorted_view() {
        let mut spans = MultiSpan::new(Span::new(crate::ast::FileId::DUMMY, 40, 41));
        // Out of order and duplicated, so the view is dirty and needs sort + dedup.
        spans.push(Span::new(crate::ast::FileId::DUMMY, 40, 41));
        spans.push(Span::new(crate::ast::FileId::DUMMY, 10, 12));
        spans.push(Span::new(crate::ast::FileId::DUMMY, 40, 41));
        spans.push(Span::new(crate::ast::FileId::DUMMY, 1, 3));
        let spans = &spans;
        let expected = vec![
            Span::new(crate::ast::FileId::DUMMY, 1, 3),
            Span::new(crate::ast::FileId::DUMMY, 10, 12),
            Span::new(crate::ast::FileId::DUMMY, 40, 41),
        ];
        std::thread::scope(|s| {
            let a = s.spawn(|| spans.primary_ref().into_owned());
            let b = s.spawn(|| spans.primary_ref().into_owned());
            let a = a.join().unwrap();
            let b = b.join().unwrap();
            assert_eq!(a, expected);
            assert_eq!(b, expected, "the lost-set fallback must not disagree");
        });
    }

    /// `insert_top3` at the boundary: an entry that ties all three incumbents is dropped, not
    /// re-sorted in by evicting one.  Pinned so a "simplification" cannot turn first-encountered
    /// wins into eviction.
    #[test]
    fn insert_top3_drops_a_full_tie() {
        let mut top: ArrayVec<(usize, usize, &str), 3> = ArrayVec::new();
        insert_top3(&mut top, 1, 5, "A");
        insert_top3(&mut top, 1, 5, "B");
        insert_top3(&mut top, 1, 5, "C");
        insert_top3(&mut top, 1, 5, "D");
        assert_eq!(top.len(), 3);
        assert_eq!(
            top.iter().map(|t| t.2).collect::<Vec<_>>(),
            ["A", "B", "C"],
            "a boundary tie must be dropped, not evicted in"
        );
        // Strictly better still takes a slot.
        insert_top3(&mut top, 0, 5, "E");
        assert_eq!(top[0].2, "E");
    }

    /// The `max_dist == 1` oracle's length-difference case with the shorter string a strict
    /// prefix of the longer: the forward scan exhausts (`i == s.len()`) and the tail slice is
    /// empty (a trailing append), which the four-case enumeration must accept.
    #[test]
    fn osa_one_edit_handles_a_trailing_append() {
        assert_eq!(osa_dist_le_1("abc", "abcd"), Some(1));
        assert_eq!(osa_dist_le_1("abcd", "abc"), Some(1));
        assert_eq!(osa_dist_le_1_prepared(&['a', 'b', 'c'], "abcd"), Some(1));
        // Two edits are still rejected.
        assert_eq!(osa_dist_le_1("abc", "abcdX"), None);
    }

    /// `retry_humanize` is the escape hatch for a *transient* locale failure: it clears the
    /// poison latch and re-derives in the same language, where `humanize` alone is a deliberate
    /// no-op.  A deterministic panic simply re-poisons.
    #[test]
    fn retry_humanize_clears_the_same_language_poison_latch() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _lock = acquire_test_lang_lock();
        let _en = LangGuard::new(Lang::En);
        let mut d =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1),
                found_span: None,
                reason: None,
                context: None,
            });
        d.humanize();
        d.poison_for_render();
        // Same-language `humanize` is latched (the documented recovery boundary).
        d.humanize();
        assert!(d.message().contains("humanization panicked"));
        d.retry_humanize();
        assert!(!d.message().contains("humanization panicked"));
        assert!(
            d.message().contains("int"),
            "retry must re-derive: {:?}",
            d.message()
        );
    }

    /// A poisoned view must never enter the language-switch memo: the placeholder is not a
    /// `(kind, lang)` derive, so a switch-back would resurrect it in the language it was poisoned
    /// under while every other language renders the kind-derived text.
    #[test]
    fn poisoned_placeholder_is_not_restored_on_language_round_trip() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _lock = acquire_test_lang_lock();
        let mut d =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1),
                found_span: None,
                reason: None,
                context: None,
            });
        {
            let _en = LangGuard::new(Lang::En);
            d.poison_for_render();
        }
        assert!(d.message().contains("humanization panicked"));
        {
            let _zh = LangGuard::new(Lang::Zh);
            d.humanize();
            assert!(
                !d.message().contains("humanization panicked"),
                "Zh re-derive failed: {:?}",
                d.message()
            );
        }
        {
            let _en = LangGuard::new(Lang::En);
            d.humanize();
            assert!(
                !d.message().contains("humanization panicked"),
                "the switch-back restored the poisoned placeholder: {:?}",
                d.message()
            );
        }
    }

    /// A poisoned diagnostic that was read via `stable_id()` must not keep the placeholder
    /// identity after a language-switch recovery.  It does not: `compute_stable_id`
    /// feeds `kind.feed_identity()` (slug + argument values, language- and text-invariant), so
    /// the placeholder message never reaches an id.  This pins the real contract — a poisoned
    /// diagnostic and a healthy peer of the same kind already share an id, before and after
    /// recovery — so a future change that started hashing the rendered text here would fail
    /// loudly rather than silently splitting dedup sets.
    #[test]
    fn poison_recovery_invalidates_a_placeholder_stable_id() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _lock = acquire_test_lang_lock();
        let make = || {
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1),
                found_span: None,
                reason: None,
                context: None,
            })
        };
        let mut poisoned = make();
        {
            let _en = LangGuard::new(Lang::En);
            poisoned.poison_for_render();
        }
        let placeholder_id = poisoned.stable_id();
        {
            let _zh = LangGuard::new(Lang::Zh);
            poisoned.humanize();
            assert!(
                !poisoned.message().contains("humanization panicked"),
                "recovery failed: {:?}",
                poisoned.message()
            );
            let mut peer = make();
            peer.humanize();
            assert_eq!(
                poisoned.stable_id(),
                peer.stable_id(),
                "a recovered diagnostic must share its peer's identity"
            );
            assert_eq!(
                poisoned.stable_id(),
                placeholder_id,
                "the id is kind-derived, so the poisoned text must never have reached it"
            );
        }
    }

    /// The poisoned diagnostic must not wear a *previous* kind's source locations.
    ///
    /// `poison_for_render` used to leave `spans` untouched on the "they are the identity" argument,
    /// which holds only for `spans_user_set`.  A kind swap after a successful humanize made the
    /// placeholder message render over the old kind's spans — outside the function's own totality
    /// claim ("every field `humanize` can have touched is overwritten").
    #[test]
    fn poison_rederives_kind_derived_spans() {
        let first = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let second = crate::ast::Span::new(crate::ast::FileId::DUMMY, 40, 42);
        let mut diag =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: first,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "u8".into(),
                found: "bool".into(),
                span: second,
                found_span: None,
                reason: None,
                context: None,
            });
        assert!(
            !diag.spans_user_set,
            "the fixture must keep derivation active"
        );
        diag.poison_for_render();
        let spans = diag.spans().primary_ref();
        assert!(
            spans
                .iter()
                .any(|s| s.start == second.start && s.end == second.end),
            "the current kind's span must be derived: {spans:?}"
        );
        assert!(
            !spans
                .iter()
                .any(|s| s.start == first.start && s.end == first.end),
            "the previous kind's span must be gone: {spans:?}"
        );
    }

    use crate::ast::Span;

    /// The fused scan must be *bit-identical* to the standalone mixer, and must
    /// still produce the same line table as `LineIndex::new`.  If the two ever
    /// drift, every emitter cache lookup would miss forever (and the cache
    /// would silently stop working rather than fail loudly).
    #[test]
    fn fused_scan_hash_matches_the_standalone_function() {
        let mut cases: Vec<String> = vec![
            String::new(),
            "a".into(),
            "abc".into(),
            "a\nb".into(),
            "x".repeat(7),
            "x".repeat(8),
            "x".repeat(9),
            "line\n".repeat(37),
            format!("{}\n{}", "y".repeat(1023), "誤り"),
            "\u{0080}\u{202E}".into(),
            "\n".repeat(64),
        ];
        cases.push(format!("{}\t{}", "z".repeat(64), "w".repeat(64)));
        // Kernel joints: 32 bytes is exactly one AVX2 chunk with an empty SWAR/tail remainder, 33 is
        // AVX2 + a 1-byte tail, 40 is AVX2 + one SWAR word + an empty tail, 31 stays on the SWAR path.
        // The hash is fed four 8-byte words per AVX2 chunk (now read without slice bounds checks), so
        // the word indexing at those joints is what these lengths pin.
        for len in [31usize, 32, 33, 40, 64, 65] {
            let mut s = "q".repeat(len);
            // A newline and a high byte near each joint so the fanned-out masks and the hash agree.
            if len >= 2 {
                s.replace_range(len - 2..len - 1, "\n");
            }
            if len >= 5 {
                s.replace_range(len - 5..len - 4, "誤");
            }
            cases.push(s);
        }
        for s in &cases {
            let (starts, ascii, hash, _tables) = super::scan_line_starts_and_ascii(s);
            assert_eq!(hash, super::content_hash_of(s.as_bytes()), "{s:?}");
            let idx = super::LineIndex::new(s);
            assert_eq!(idx.starts_arc().as_ref(), starts.as_slice(), "{s:?}");
            assert_eq!(idx.ascii(), ascii, "{s:?}");
            let (idx2, h2) = super::LineIndex::new_hashed(s);
            assert_eq!(h2, hash, "{s:?}");
            assert_eq!(idx2.starts_arc().as_ref(), starts.as_slice(), "{s:?}");
        }
        // A middle-only edit must move the hash (the whole point of hashing the
        // content instead of the first/last 8 bytes).
        let a = format!("{}{}{}", "a".repeat(64), 'b', "a".repeat(64));
        let b = format!("{}{}{}", "a".repeat(64), 'c', "a".repeat(64));
        assert_ne!(
            super::content_hash_of(a.as_bytes()),
            super::content_hash_of(b.as_bytes())
        );
    }

    #[test]
    fn test_basic_error() {
        let diag = Diagnostic::error("something went wrong")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 5, 12))
            .with_suggestion("try using `as` to cast");
        assert!(diag.is_error());
        assert_eq!(diag.code.as_ref().unwrap().code(), "E030");
    }

    /// A kind-built diagnostic that was never humanized must not render an empty
    /// message in release (where the `debug_assert` is gone).
    ///
    /// `Display` falls back to the kind's own message; `unhumanized_fallback` is
    /// the testable half of that guarantee, so this pins it in *both* profiles
    /// instead of only under a release run the suite does not do.
    #[test]
    fn display_falls_back_to_the_kind_message_when_not_humanized() {
        // `humanize()` renders the kind message through the active language, so this test reads
        // `Lang` — it must serialize against the tests that *switch* it, exactly like every other
        // humanizing test.  Without the lock it failed intermittently under parallel runs whenever
        // a language-switching test won the race, which is a test-isolation bug, not a product one.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let mut d =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1),
                found_span: None,
                reason: None,
                context: None,
            });
        d.set_file_name("src/x.ps");
        let fallback = d
            .unhumanized_fallback()
            .expect("a kind-built, un-humanized diagnostic needs a fallback");
        assert!(!fallback.is_empty());
        assert!(
            fallback.contains("type mismatch"),
            "the fallback must be the rendered kind message: {fallback:?}"
        );

        // Once humanized there is nothing to fall back to (the hot path pays one
        // `Option` and no allocation).
        d.humanize();
        assert!(d.unhumanized_fallback().is_none());

        // A manually built diagnostic is never in the violating state.
        assert!(Diagnostic::error("plain").unhumanized_fallback().is_none());
    }

    /// A comptime diagnostic's id is a function of its *finding*: the base message plus the frame
    /// list, never the locale-owned bullet or the localized frame text.  `feed_comptime_identity`
    /// hashes the stable reason discriminant and the frame spans, so a language switch cannot change
    /// the id while a different frame still does.
    #[test]
    fn comptime_traceback_stable_id_is_locale_independent() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        use crate::diagnostics::kind::{
            ComptimeErrorKind, ComptimeReason, DiagnosticKind, Traceback,
        };
        let _lock = acquire_test_lang_lock();
        let make = |frames: Vec<(ComptimeReason, Option<Span>)>| {
            Diagnostic::error_kind(DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::Overflow,
                span: Span::new(FileId::DUMMY, 0, 1),
                traceback: Traceback::from(frames),
            })
        };
        let mut d = make(vec![
            (
                ComptimeReason::ComptimeBlock,
                Some(Span::new(FileId::DUMMY, 3, 4)),
            ),
            (ComptimeReason::Assertion, None),
        ]);
        // One guard per phase: a bare `Lang::set` between assertions leaked the language on
        // failure, exactly the bug the sibling folding test documents and fixes.
        let en = {
            let _en = LangGuard::new(Lang::En);
            d.humanize();
            d.stable_id()
        };
        {
            let _zh = LangGuard::new(Lang::Zh);
            d.humanize();
            assert_eq!(
                d.stable_id(),
                en,
                "a language switch must not change a comptime finding's id"
            );
        }
        {
            let _en = LangGuard::new(Lang::En);
            d.humanize();
            assert_eq!(d.stable_id(), en);
        }
        // A different frame list is a different finding.
        let mut other = make(vec![(ComptimeReason::ComptimeBlock, None)]);
        other.humanize();
        assert_ne!(other.stable_id(), en, "frame identity must reach the id");
        // ... but an empty traceback is the base message alone, and differs from a framed one.
        let mut bare = make(vec![]);
        bare.humanize();
        assert_ne!(bare.stable_id(), en);
    }

    /// `stable_id` must not depend on the rendering language.
    ///
    /// `humanize` advertises mid-session `Lang::set` (the LSP re-translation
    /// contract) and invalidates the cached id, so hashing the rendered message
    /// gave the *same kind* two ids — one per language — which is precisely the
    /// silent double-report a cross-run dedup key exists to prevent.  The identity
    /// hashed for a kind-built diagnostic is now the slug plus its argument values.
    /// `stable_id` is a public accessor with **no humanize precondition** (it uses
    /// `message_unchecked` for exactly that reason), so a kind-built diagnostic may be read before
    /// the first `humanize()`.  The accessor's documented lifecycle is that the id is stable only
    /// *at or after* the render boundary: the first derive fills in the constructor-`None` primary
    /// span, which is a hashed input.  Pin the documented behavior, not a stronger one —
    /// a pre-humanize read must neither panic nor vary between calls, and after humanization the
    /// id must be stable across repeated reads and language switches.
    #[test]
    fn stable_id_is_safe_to_read_before_humanize() {
        use crate::ast::{FileId, Span};
        use crate::diagnostics::kind::DiagnosticKind;

        let span = Span::new(FileId::DUMMY, 0, 1);
        let mut d = Diagnostic::error_kind(DiagnosticKind::TypeMismatch {
            expected: "u32".into(),
            found: "string".into(),
            span,
            found_span: None,
            reason: None,
            context: None,
        });
        assert!(!d.is_humanized(), "fixture must start un-humanized");
        let provisional = d.stable_id();
        assert_eq!(
            provisional,
            d.stable_id(),
            "a pre-humanize read must be deterministic (cached), not recomputed differently"
        );
        d.humanize();
        assert!(d.is_humanized());
        let settled = d.stable_id();
        assert_eq!(
            settled,
            d.stable_id(),
            "the post-humanize id must be cached and stable"
        );
        assert_eq!(
            d.stable_id(),
            settled,
            "a language switch after the first derive must not change the dedup key"
        );
    }

    #[test]
    /// Attaching a new source **overwrites** and clears the stale pairing.
    ///
    /// The field doc argues that a wrong source is structurally undetectable (a wrong snippet looks
    /// exactly like a right one) and that first-attach-wins is enforced at the single producer-side
    /// attach point (`DiagCtxt::attach_source`).  That is where it belongs: a guard on these setters
    /// silently ignored a builder override (`warn_diag().with_source(..)` sets a fixture source and
    /// the caller overrides it), and the real hazard was not the overwrite but the *pairing* left
    /// behind — `source_file` still named the old buffer, so the renderers' span/file assert
    /// validated a mismatch it could not see.
    fn replacing_a_source_overwrites_and_clears_the_pairing() {
        let first = "line one\n";
        let second = "other text\n";
        let file = crate::ast::FileId::DUMMY;
        let mut d = Diagnostic::error("e").with_source_for(file, first);
        assert_eq!(d.source(), Some(first));
        assert_eq!(d.source_file(), Some(file));
        // Plain setter: new text, pairing dropped (it described the old buffer).
        d.set_source(second);
        assert_eq!(d.source(), Some(second), "the setter must overwrite");
        assert_eq!(
            d.source_file(),
            None,
            "the pairing described the old buffer and must be dropped"
        );
        // Paired setter: both fields, so the assert can validate the new pair.
        d.set_source_for(file, first);
        assert_eq!(d.source(), Some(first));
        assert_eq!(d.source_file(), Some(file));
        // The builder form has the same semantics.
        let b = Diagnostic::error("e")
            .with_source(first)
            .with_source(second);
        assert_eq!(b.source(), Some(second), "the last builder attach wins");
        assert_eq!(b.source_file(), None);
    }

    #[test]
    fn stable_id_is_language_independent_for_kind_built_diagnostics() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _guard = acquire_test_lang_lock();
        // Restore the ambient language on the way out — including an assertion failure, which would
        // otherwise leave a later test running under `Ru` (the bare `Lang::set(En)` at the end of
        // this body only covered the success path).
        let _lang = LangGuard::new(Lang::En);

        let make = || {
            let mut d =
                Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                    expected: "int".into(),
                    found: "string".into(),
                    span: crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1),
                    found_span: None,
                    reason: None,
                    context: None,
                });
            d.set_file_name("src/x.ps");
            d
        };

        Lang::set(Lang::En);
        let mut en = make();
        en.humanize();
        let en_id = en.stable_id();
        let en_msg = en.message().to_string();

        Lang::set(Lang::Ru);
        let mut ru = make();
        ru.humanize();
        let ru_id = ru.stable_id();
        let ru_msg = ru.message().to_string();

        Lang::set(Lang::En);
        assert_ne!(
            en_msg, ru_msg,
            "the test needs the two renderings to differ"
        );
        assert_eq!(
            en_id, ru_id,
            "the same kind must keep one stable_id across languages"
        );

        // Manually built diagnostics have no slug, so they still hash their text —
        // two different texts must stay two ids.
        let a = Diagnostic::error("first");
        let b = Diagnostic::error("second");
        assert_ne!(a.stable_id(), b.stable_id());
    }

    /// `joined()` flattens nesting *depth* to 1; it does nothing to bound
    /// *width*.  A comptime diagnostic with a traceback is a **flat** `Joined` of
    /// `8 + 5 * frames` parts, so the four-slot per-part stack walked off its end:
    /// hard `stack[4]` index panic in release, its own debug assert in debug — on a
    /// `pub` accessor whose whole contract is external tool dedup.
    #[test]
    fn stable_id_handles_a_wide_flat_joined_message() {
        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 4);
        let traceback = vec![
            (
                crate::diagnostics::kind::ComptimeReason::ComptimeBlock,
                None,
            ),
            (
                crate::diagnostics::kind::ComptimeReason::ComptimeFnCall,
                Some(span),
            ),
        ];
        // 4 layout parts + 5 per frame = 14 parts, i.e. well past the old four.
        let make = || {
            let mut d =
                Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::Comptime {
                    kind: crate::diagnostics::kind::ComptimeErrorKind::DivisionByZero,
                    span,
                    traceback: traceback.clone().into(),
                });
            d.set_file_name("src/wide.ps");
            d
        };

        let diag = make();
        let id = diag.stable_id();
        assert_ne!(
            id, 0,
            "a real diagnostic must not hash to the empty sentinel"
        );
        // The id must be readable twice and equal across clones: a cache-only pass
        // would hide the panic on the second read, not fix it.
        assert_eq!(id, diag.stable_id());
        assert_eq!(id, make().stable_id());

        // Width must be *free*, and nesting depth must still be walked (a hand-built
        // nested `Joined` is constructible through the public enum).
        let wide: Vec<DiagMessage<'_>> = (0..8)
            .map(|i| DiagMessage::Static(std::borrow::Cow::Owned(format!("p{i}"))))
            .collect();
        let nested = DiagMessage::Joined(JoinedParts::from(
            vec![
                DiagMessage::Static(std::borrow::Cow::Borrowed("a")),
                DiagMessage::Joined(JoinedParts::from(wide.into_boxed_slice())),
            ]
            .into_boxed_slice(),
        ));
        let mut rendered = String::new();
        nested.render_into(&mut rendered);
        assert!(rendered.contains("p7"), "nested parts must still be walked");
    }

    /// Identity must follow the *canonical* spelling.  A verbatim
    /// `unknown("e030")` equals `new("e030")` under `PartialEq`, so it must
    /// also hash to the same `stable_id` and be matched by `--allow e030`.
    #[test]
    fn stable_id_and_filter_use_canonical_code() {
        let known = Diagnostic::error("same").with_code(ErrCode::new("e030"));
        let verbatim = Diagnostic::error("same").with_code(ErrCode::unknown("e030"));
        assert_eq!(
            known.code(),
            verbatim.code(),
            "unknown() must echo verbatim"
        );
        assert_eq!(
            known.stable_id(),
            verbatim.stable_id(),
            "stable_id must hash the canonical code, not the verbatim spelling"
        );

        let opts = DiagOpts {
            allow_codes: vec![CompactString::const_new("e030")],
            ..DiagOpts::default()
        };
        assert!(!known.matches_filter(&opts));
        assert!(
            !verbatim.matches_filter(&opts),
            "--allow e030 must suppress unknown(\"e030\")"
        );
    }

    #[test]
    fn test_with_labels() {
        let diag = Diagnostic::error("no field `z` on type Point")
            .with_code_str(ErrCode::E010)
            .with_span(Span::new(FileId::DUMMY, 50, 53))
            .with_label(Span::new(FileId::DUMMY, 0, 30), "type defined here");
        assert_eq!(diag.labels.len(), 1);
        assert_eq!(diag.labels[0].message.resolve(), "type defined here");
    }

    #[test]
    fn test_error_code_explain() {
        let explain = explain_error_code("E030", true);
        assert!(explain.contains("type mismatch"));
        assert!(explain.contains("E030"));
    }

    #[test]
    fn test_explain_unknown_code() {
        // The assertions below are Fluent *chrome* ("unknown error code", "help"), which resolves
        // against the process-global `Lang` that language-switching tests mutate.  Without this
        // lock the test fails intermittently under parallel runs — the same isolation bug already
        // fixed in `display_falls_back_to_the_kind_message_when_not_humanized`.
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _lock = acquire_test_lang_lock();
        let _en = LangGuard::new(Lang::En);
        let explain = explain_error_code("E03", true);
        assert!(explain.contains("unknown error code"));
        assert!(explain.contains("E03"));
        assert!(explain.contains("E030")); // did you mean suggestion
        assert!(explain.contains("help"));

        // Far from every known code — falls back to generic help.  The needle is derived
        // at runtime, not hardcoded: `"Z999"` silently depended on the registry containing
        // no `E999`/`W999`, so registering one would have flipped this case onto the
        // did-you-mean branch with no code change here.
        let far = ["Z999", "Z9999", "Q888", "J000", "XJJJ"]
            .into_iter()
            .find(|candidate| !explain_error_code(candidate, true).contains("did you mean"))
            .expect("some probe code must be far from every registered code");
        let explain = explain_error_code(far, true);
        assert!(explain.contains("unknown error code"));
        assert!(explain.contains(far));
        assert!(explain.contains("valid error codes include"));
    }

    /// The unknown code is echoed into the printed explanation, so control
    /// characters from untrusted CLI input must not reach the terminal.
    #[test]
    fn explain_unknown_code_is_sanitized() {
        let out = explain_error_code("E0\x1b]8;;evil\x07", true);
        assert!(!out.contains('\x07'), "BEL leaked: {out:?}");
        assert!(
            out.contains('\u{FFFD}'),
            "control char not replaced: {out:?}"
        );
    }

    /// The `--explain` surface localizes its chrome ("See also:") over registry-English titles and
    /// bodies.  That split is deliberate (localizing ~450 bodies is a codegen effort), but nothing
    /// pinned it, so a future edit could localize only one half and ship a mixed-language body.
    /// This pins both halves and their coexistence.
    #[test]
    fn explain_chrome_is_localized_but_the_body_is_registry_english() {
        let _lang_lock = crate::diagnostics::i18n::acquire_test_lang_lock();
        let code = crate::diagnostics::error_code::ErrCode::try_new("E030").unwrap();
        // The body is word-wrapped by `push_explain_body`, so raw substrings break across lines;
        // a long word from the registry text is the stable, wrap-insensitive witness.
        let body_word = code
            .explain()
            .split_whitespace()
            .filter(|w| w.len() >= 6)
            .max_by_key(|w| w.len())
            .expect("the fixture body must contain a word worth matching")
            .to_owned();
        let title = code.title().to_owned();
        let render = |lang| {
            let _guard = crate::diagnostics::i18n::LangGuard::new(lang);
            explain_error_code_with_depth("E030", false, term::ColorDepth::Sixteen, 100, 4)
        };
        let en = render(crate::diagnostics::i18n::Lang::En);
        let zh = render(crate::diagnostics::i18n::Lang::Zh);
        assert!(
            en.contains(&title)
                && zh.contains(&title)
                && en.contains(&body_word)
                && zh.contains(&body_word),
            "the explain title/body are registry English data in every locale: en={en:?} zh={zh:?}"
        );
        let see_also = {
            let _guard =
                crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::Zh);
            crate::diagnostics::i18n::fluent::see_also()
        };
        assert!(
            zh.contains(see_also.as_ref()),
            "the chrome is Fluent-resolved under Zh: {zh:?}"
        );
        assert_ne!(
            en, zh,
            "the surface must differ by locale — that difference is the localized chrome"
        );
    }

    /// Multi-line sanitizer: `\n`/`\t` are layout intent and must survive;
    /// every other control character (ESC, BEL, CR, NEL) becomes U+FFFD.
    #[test]
    fn multiline_sanitizer_keeps_layout_controls_neuters_the_rest() {
        let out = sanitize_for_terminal_multiline("ok\n\tindent\x1b]8;;x\x07mid\r\u{85}");
        assert!(out.contains('\n'), "newline lost: {out:?}");
        assert!(out.contains('\t'), "tab lost: {out:?}");
        assert!(!out.contains('\x1b'), "ESC leaked: {out:?}");
        assert!(!out.contains('\x07'), "BEL leaked: {out:?}");
        assert!(!out.contains('\r'), "CR leaked: {out:?}");
        assert!(!out.contains('\u{85}'), "NEL leaked: {out:?}");
        assert!(
            out.contains('\u{FFFD}'),
            "control char not replaced: {out:?}"
        );
        assert!(matches!(
            sanitize_for_terminal_multiline("plain\n\ttext"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    /// A genuine C0 control byte sitting in the lane *after* a `\t`/`\n` must
    /// not be swallowed by the SWAR tab/newline exclusion's borrow
    /// propagation: `has_zero`'s mask is not position-exact, so a backspace
    /// adjacent to a tab used to be masked away and the sanitizer returned
    /// the raw control byte borrowed.
    #[test]
    fn multiline_sanitizer_catches_control_adjacent_to_layout_control() {
        for s in [
            "\t\x08abcdef", // backspace right after tab
            "\n\x08abcdef", // backspace right after newline
            "ab\t\x08cd",   // mid-string, chunk-interior
            "\x08\tabcdef", // backspace right *before* tab (borrow source)
            "ab\x7F\tcd",   // DEL adjacent to tab
            "ab\t\x7Fcd",   // tab adjacent to DEL
        ] {
            let out = sanitize_for_terminal_multiline(s);
            assert!(
                matches!(out, std::borrow::Cow::Owned(_)),
                "raw control byte leaked as Borrowed for {s:?}"
            );
            assert!(out.contains('\u{FFFD}'), "control not replaced: {out:?}");
            assert!(!out.contains('\x08') && !out.contains('\x7F'), "{out:?}");
        }
        // Layout controls themselves survive, alone or adjacent to each other.
        for s in ["\t\n", "a\t\nb", "\t\ta\n\n"] {
            assert!(
                matches!(
                    sanitize_for_terminal_multiline(s),
                    std::borrow::Cow::Borrowed(_)
                ),
                "layout controls forced owned for {s:?}"
            );
        }
    }

    /// The non-ASCII no-op fast path must borrow (not allocate) for
    /// localized text with no control characters — the dominant i18n case.
    /// Pure-CJK / Cyrillic / accented text contains no controls, so the
    /// sanitizer must return `Cow::Borrowed`, and the owned path must still
    /// replace only the control characters.
    #[test]
    fn sanitizer_borrows_non_ascii_without_controls() {
        // Borrowed (no allocation) for the i18n hot case.
        for s in [
            "функция main не найдена",
            "crate 中没有找到 main 函数",
            "Datei nicht gefunden",
            "café crème",
            "안녕하세요",
        ] {
            assert!(
                matches!(sanitize_for_terminal(s), std::borrow::Cow::Borrowed(_)),
                "sanitize_for_terminal allocated for {s:?}"
            );
            assert!(
                matches!(
                    sanitize_for_terminal_multiline(s),
                    std::borrow::Cow::Borrowed(_)
                ),
                "sanitize_for_terminal_multiline allocated for {s:?}"
            );
        }
        // A control character in a non-ASCII string still triggers replacement.
        let out = sanitize_for_terminal("中\x1b文");
        assert!(matches!(out, std::borrow::Cow::Owned(_)));
        assert!(out.contains('\u{FFFD}'), "{out:?}");
        assert!(!out.contains('\x1b'), "{out:?}");
        // `\n`/`\t` survive multiline without forcing the owned path to
        // replace them, and other controls become U+FFFD.
        let out = sanitize_for_terminal_multiline("中\n文\tx\x07");
        assert!(matches!(out, std::borrow::Cow::Owned(_)));
        assert!(out.contains('\n') && out.contains('\t'), "{out:?}");
        assert!(!out.contains('\x07'), "{out:?}");
    }

    #[test]
    fn test_suggest_code_osa_distance() {
        // `suggest_code` returns the suggestion line including its localized chrome, so it resolves
        // against the ambient `Lang`; take the suite lock like every other chrome-asserting test.
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};
        let _lock = acquire_test_lang_lock();
        let _en = LangGuard::new(Lang::En);
        // Single substituted digit — same-length typo the old heuristic missed.
        let s = suggest_code("E031", true);
        assert!(s.contains("E030"), "expected E030 suggestion, got: {s}");

        // Missing trailing digit.
        let s = suggest_code("E03", true);
        assert!(s.contains("E030"), "expected E030 suggestion, got: {s}");

        // Lowercase typo still matches the canonical code.
        let s = suggest_code("e030", true);
        assert!(s.contains("E030"), "expected E030 suggestion, got: {s}");

        // Transposed digits: `E300`↔`E030` is OSA-distance 1, so the
        // radius-1 scan must now suggest `E030` (plain Levenshtein scored 2
        // and silently dropped it).  `E300` is not a known code, so this
        // exercises the real unknown-code suggestion path.
        let s = suggest_code("E300", true);
        assert!(s.contains("E030"), "expected E030 suggestion, got: {s}");

        // Complete garbage — no suggestions, fall back to generic help.
        let s = suggest_code("????", true);
        assert!(s.contains("valid error codes include"), "got: {s}");
    }

    #[test]
    fn test_osa_distance() {
        assert_eq!(osa_distance("", ""), 0);
        assert_eq!(osa_distance("abc", "abc"), 0);
        assert_eq!(osa_distance("abc", "abd"), 1);
        assert_eq!(osa_distance("abc", "ab"), 1);
        assert_eq!(osa_distance("abc", "abcd"), 1);
        assert_eq!(osa_distance("abc", ""), 3);
        assert_eq!(osa_distance("", "abc"), 3);
        assert_eq!(osa_distance("kitten", "sitting"), 3);
        assert_eq!(osa_distance("E03", "E030"), 1);
        assert_eq!(osa_distance("E03", "E001"), 2);
        // Adjacent transpositions cost 1 under OSA, 2 under plain Levenshtein.
        // These are the keyboard-typo cases the radius-1 scan used to drop.
        assert_eq!(osa_distance("lne", "len"), 1);
        assert_eq!(osa_distance("E003", "E030"), 1);
    }

    #[test]
    fn test_call_chain() {
        let mut chain = CallChain::new();
        chain.push(chain::ChainEntry::new(
            chain::ChainEntryKind::Call,
            Some(Span::new(FileId::DUMMY, 80, 90)),
            "main",
        ));
        let diag = Diagnostic::error("type mismatch")
            .with_code_str(ErrCode::E030)
            .with_call_chain(chain);
        assert!(diag.call_chain.is_some());
        assert!(diag.to_string().contains("referenced by"));
    }

    #[test]
    fn test_from_string_code() {
        let diag = Diagnostic::error("test").with_code_str(ErrCode::E030);
        assert_eq!(diag.code.unwrap().code(), "E030");
    }

    #[test]
    fn test_diagnostic_collector() {
        let mut collector = DiagCtxt::new();
        collector.push(Diagnostic::error("first error").with_code_str(ErrCode::E030));
        collector.push(Diagnostic::warning("first warning"));
        assert_eq!(collector.len(), 2);
        assert_eq!(collector.summary(), (1, 1));
        assert!(collector.has_errors());
    }

    /// `emit_collector` must advance the same reported/unreported partition as
    /// `DiagCtxt::emit`.
    ///
    /// It used to emit `collector.iter()` — every diagnostic — and never call
    /// `mark_all_reported`, so a caller that mixed the two surfaces (or simply ran
    /// two collections over one context) re-rendered the first batch.  The
    /// observable half of that bug is the frontier, and that is what this pins:
    /// after a successful emit the unreported tail is empty, so a second call has
    /// nothing to re-render.  (Writes to stderr; the assertion is on the partition,
    /// not on captured bytes.)
    #[test]
    fn emit_collector_marks_the_batch_reported() {
        let mut ctxt = DiagCtxt::new();
        ctxt.push(Diagnostic::error("first"));
        ctxt.push(Diagnostic::warning("second"));
        assert_eq!(ctxt.unreported_len(), 2, "nothing is reported yet");

        emit_collector(&mut ctxt, false);
        assert_eq!(
            ctxt.unreported_len(),
            0,
            "a successful emit must advance the reported frontier"
        );

        // Second call is a no-op — the retry-safe property `DiagCtxt::emit` has.
        emit_collector(&mut ctxt, false);
        assert_eq!(ctxt.unreported_len(), 0);
    }

    #[test]
    fn test_multiple_suggestions() {
        let diag = Diagnostic::error("test")
            .with_suggestion("first option")
            .with_suggestion("second option");
        assert_eq!(diag.suggestions.len(), 2);
        let text = diag.to_string();
        assert!(text.contains("first option"));
        assert!(text.contains("second option"));
    }

    #[test]
    fn test_help_text() {
        let diag = Diagnostic::error("test").with_help("try adding a type annotation");
        assert_eq!(diag.help.as_deref(), Some("try adding a type annotation"));
        let text = diag.to_string();
        assert!(text.contains("try adding a type annotation"));
    }

    /// A highlighted note stores only the styled form; the plain text is
    /// derived on demand, so a note that is never rendered never allocates it.
    #[test]
    fn highlighted_note_derives_plain_message_on_demand() {
        let styled = StyledString::new(vec![
            StringPart {
                content: "expected ".into(),
                style: StringPartStyle::Normal,
            },
            StringPart {
                content: "Int<32>".into(),
                style: StringPartStyle::Highlighted,
            },
        ]);
        let diag = Diagnostic::error("mismatch").with_highlighted_note(styled);
        let child = &diag.children()[0];
        assert!(child.message.is_none(), "plain text materialized eagerly");
        assert_eq!(child.plain_message(), "expected Int<32>");
    }

    #[test]
    fn test_error_category() {
        assert_eq!(ErrCode::new(ErrCode::E030).category(), ErrorCategory::Type);
        assert_eq!(ErrCode::new(ErrCode::E001).category(), ErrorCategory::Parse);
        assert_eq!(
            ErrCode::new(ErrCode::E020).category(),
            ErrorCategory::Contract
        );
        assert_eq!(ErrCode::new(ErrCode::E041).category(), ErrorCategory::Trait);
    }

    #[test]
    fn test_fatal_counts_as_error() {
        assert!(Diagnostic::fatal("boom").is_error());
        assert!(Diagnostic::error("boom").is_error());
        assert!(!Diagnostic::warning("boom").is_error());

        let mut ctxt = DiagCtxt::new();
        ctxt.push(Diagnostic::fatal("boom"));
        assert!(ctxt.has_errors());
        assert_eq!(ctxt.error_count(), 1);
        assert!(ctxt.check().is_err());
    }

    #[test]
    fn test_adorn_with_suppressed_warning_does_not_panic() {
        use crate::diagnostics::EmissionGuaranteed;
        let mut ctxt = DiagCtxt::new();
        ctxt.set_can_emit_warnings(false);
        let result: Result<(), EmissionGuaranteed> = adorn_with_span(
            &mut ctxt,
            Span::new(FileId::DUMMY, 0, 5),
            Some("hello"),
            |ctxt| {
                // `push` returns a *suppressed* guarantee here and records
                // nothing, so the old debug_assert would have fired.
                Err(ctxt.push(Diagnostic::warning("suppressed")).into())
            },
        );
        assert!(result.is_err());
        assert!(ctxt.is_empty());
    }

    #[test]
    fn adorn_with_span_survives_humanize() {
        // The `adorn_with_span` + `*_kind` interaction: the adornment
        // attaches the closure's call-site span to a kind-built
        // diagnostic, and the emitter's later `humanize()` must keep it
        // instead of replacing it with kind-derived primary spans.
        use crate::diagnostics::EmissionGuaranteed;
        let mut ctxt = DiagCtxt::new();
        let adorn_span = Span::new(FileId::DUMMY, 10, 15);
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let result: Result<(), EmissionGuaranteed> =
            adorn_with_span(&mut ctxt, adorn_span, Some("src"), |ctxt| {
                Err(ctxt
                    .push(Diagnostic::error("placeholder").with_kind(
                        DiagnosticKind::TypeMismatch {
                            expected: Cow::Borrowed("Int<32>"),
                            found: Cow::Borrowed("Str"),
                            span: kind_span,
                            found_span: None,
                            reason: None,
                            context: None,
                        },
                    ))
                    .into())
            });
        assert!(result.is_err());
        // `humanize_pending` is the collector's boundary step now that the batch
        // emitters take `&Diagnostic` (no `iter_all_mut` mutation channel).
        ctxt.humanize_pending();
        for diag in ctxt.iter() {
            assert_eq!(diag.spans.primary().as_slice(), &[adorn_span][..]);
            // Kind derivation itself is unaffected.
            assert_eq!(diag.labels.len(), 1);
            assert_eq!(diag.labels[0].span, kind_span);
        }
    }

    /// The **generated** [`KNOWN_CODE_RANGES`] must be byte-identical to the runtime
    /// formatter over the same table.
    ///
    /// This is the pin that makes the build-time/runtime duplication safe: the
    /// formatter is the tested oracle (`code_ranges_*` below), the generator is the
    /// shipped value, and drift between them fails here rather than silently
    /// changing the "valid codes are …" hint.
    #[test]
    fn known_code_ranges_match_the_runtime_formatter() {
        let codes: Vec<&str> = crate::diagnostics::error_code::CODE_TABLE
            .iter()
            .map(|e| e.code)
            .collect();
        assert_eq!(known_code_ranges(), format_code_ranges(&codes));
        assert!(!known_code_ranges().is_empty());
        // Sanity: the generated value really is the registry summary, not a stub.
        assert!(known_code_ranges().contains('E') && known_code_ranges().contains('W'));
    }

    #[test]
    fn test_known_code_ranges_cover_table() {
        let ranges = known_code_ranges();
        assert!(ranges.contains("E001"), "got: {ranges}");
        assert!(ranges.contains("W113"), "got: {ranges}");
        assert!(ranges.contains("E601"), "got: {ranges}");
    }

    #[test]
    fn code_ranges_do_not_overflow_at_u32_max() {
        let ranges = format_code_ranges(&["E4294967295", "E004294967295"]);
        assert!(ranges.contains("E4294967295"), "{ranges}");
    }

    #[test]
    fn code_ranges_sort_numerically_within_prefix() {
        // A 4-digit code would sort BEFORE E999 lexicographically; the
        // numeric-aware key keeps numeric order (E1000 after E999), and
        // E999–E1000 merge because they are numerically contiguous.
        let ranges = format_code_ranges(&["E999", "E1000", "E001", "E002", "W113", "W9"]);
        assert_eq!(ranges, "E001–E002, E999–E1000, W9, W113");
    }

    #[test]
    fn err_code_resolves_case_insensitively() {
        // A lowercase code resolves to its canonical table entry, matching
        // `suggest_code`'s case-insensitive comparison — not unknown-code
        // metadata.
        assert_eq!(ErrCode::new("e030").code(), "E030");
        assert_eq!(ErrCode::new("e030").category(), ErrorCategory::Type);
        assert_eq!(ErrCode::try_new("e030").unwrap().code(), "E030");
        // Truly unknown strings stay verbatim (case is never invented).
        assert_eq!(ErrCode::new("e9999").code(), "e9999");
        let err = ErrCode::try_new("zzz").unwrap_err();
        assert_eq!(err.0.as_ref(), "zzz");
    }

    #[test]
    fn test_e067_is_registered() {
        // Regression: `?with_code_str(ErrCode::E067)` in the PANN pattern-annotation
        // path would `debug_assert!`-panic if the code were absent.
        assert!(ErrCode::try_new("E067").is_ok());
    }

    #[test]
    fn test_with_code_str_unknown_does_not_panic() {
        // `with_code_str` is public and may receive untrusted input; it must
        // not hit `ErrCode::new`'s debug assertion.
        let diag = Diagnostic::error("boom").with_code_str("ZZZ999");
        let code = diag.code().expect("code set");
        assert_eq!(code.code(), "ZZZ999");
        assert_eq!(code.title(), "unknown error");
    }

    #[test]
    fn tr_does_not_double_substitute() {
        // A substituted value that itself contains a placeholder must be
        // emitted verbatim, not re-expanded by a later replacement pass.
        let s = crate::tr!("type-mismatch", expected = "{found}", found = "Int<32>");
        assert_eq!(s, "type mismatch: expected `{found}`, found `Int<32>`");
    }

    #[test]
    fn tr_handles_unknown_and_unterminated_placeholders() {
        assert_eq!(
            crate::tr!("no placeholders here", x = "ignored"),
            "no placeholders here"
        );
    }

    #[test]
    fn humanize_after_rekind_refreshes_derived_notes() {
        // A diagnostic can be re-kind'ed (with_kind(k1).humanize() then
        // with_kind(k2).humanize()); k1's derived help must not survive on a
        // diagnostic that is no longer k1.
        let mut diag = Diagnostic::error("placeholder").with_kind(DiagnosticKind::TypeMismatch {
            expected: Cow::Borrowed("Int<32>"),
            found: Cow::Borrowed("Str"),
            span: Span::new(FileId::DUMMY, 0, 3),
            found_span: None,
            reason: None,
            context: None,
        });
        diag.humanize();
        assert_eq!(
            diag.help.as_deref(),
            Some("try using `as` to cast, or change the expression type")
        );
        let mut diag = diag.with_kind(DiagnosticKind::NoSuchField {
            field_name: Cow::Borrowed("z"),
            type_name: Cow::Borrowed("Point"),
            span: Span::new(FileId::DUMMY, 0, 3),
        });
        diag.humanize();
        assert_eq!(diag.help, None);
        assert!(
            diag.message.contains("no field `z` found on type `Point`"),
            "message: {}",
            diag.message
        );
    }

    #[test]
    fn humanize_preserves_user_set_spans() {
        // `with_kind` first, then a builder span: the span is deliberate
        // user context and must survive `humanize()` instead of being
        // replaced by spans derived from the kind's labels.
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let user_span = Span::new(FileId::DUMMY, 40, 45);
        let mut diag = Diagnostic::error("placeholder")
            .with_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span: kind_span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_span(user_span);
        diag.humanize();
        // User span kept; the kind-derived span was NOT merged in.
        assert_eq!(diag.spans.primary().as_slice(), &[user_span][..]);
        // The rest of the kind derivation is unchanged.
        assert_eq!(diag.labels.len(), 1);
        assert_eq!(diag.labels[0].span, kind_span);
        assert_eq!(
            diag.help.as_deref(),
            Some("try using `as` to cast, or change the expression type")
        );
    }

    /// `humanize` replaces a constructor-supplied message with the kind-derived
    /// wording.  Pinned because it is a *decision* (see `humanize`'s doc): unlike
    /// spans/help/suggestions there is no `message_user_set` flag, so the kind is
    /// the single owner of the message text.  A regression here would silently
    /// keep a placeholder in user-visible output.
    #[test]
    fn humanize_replaces_a_constructor_message() {
        let mut diag =
            Diagnostic::error("placeholder text").with_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span: Span::new(FileId::DUMMY, 0, 3),
                found_span: None,
                reason: None,
                context: None,
            });
        diag.humanize();
        assert!(
            diag.message().contains("type mismatch"),
            "kind must own the message: {:?}",
            diag.message()
        );
        assert!(
            !diag.message().contains("placeholder"),
            "constructor text must not survive humanize: {:?}",
            diag.message()
        );
    }

    #[test]
    fn humanize_preserves_user_set_multiple_spans() {
        // `with_span` + `with_additional_span` on a kind-built diagnostic:
        // every user-set primary survives re-derivation.
        let user1 = Span::new(FileId::DUMMY, 40, 45);
        let user2 = Span::new(FileId::DUMMY, 100, 103);
        let mut diag = Diagnostic::error_kind(DiagnosticKind::NoSuchField {
            field_name: Cow::Borrowed("z"),
            type_name: Cow::Borrowed("Point"),
            span: Span::new(FileId::DUMMY, 0, 3),
        })
        .with_span(user1)
        .with_additional_span(user2);
        diag.humanize();
        assert_eq!(diag.spans.primary().as_slice(), &[user1, user2][..]);
    }

    #[test]
    fn humanize_derives_spans_when_not_user_set() {
        // No builder span: humanize must still derive primary spans from
        // the kind's labels (the original behaviour, unchanged).
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let mut diag = Diagnostic::error("placeholder").with_kind(DiagnosticKind::TypeMismatch {
            expected: Cow::Borrowed("Int<32>"),
            found: Cow::Borrowed("Str"),
            span: kind_span,
            found_span: None,
            reason: None,
            context: None,
        });
        diag.humanize();
        assert_eq!(diag.spans.primary().as_slice(), &[kind_span][..]);
    }

    /// `allow_codes` is a *suppress* list (rustc `-A` semantics): a code in
    /// the set is dropped, everything else passes.  Pins the direction of the
    /// filter so the branch can never be "fixed" into the opposite silently.
    #[test]
    fn allow_codes_suppresses_matching_diagnostics() {
        let mut opts = DiagOpts::default();
        opts.allow_codes = vec![CompactString::const_new("E030")];
        let suppressed = Diagnostic::error("x").with_code_str("E030");
        let kept = Diagnostic::error("y").with_code_str("E031");
        let no_code = Diagnostic::error("z");
        assert!(!suppressed.matches_filter(&opts), "E030 must be suppressed");
        assert!(kept.matches_filter(&opts), "E031 must pass");
        assert!(no_code.matches_filter(&opts), "code-less diagnostics pass");
        // Empty list: no-op.
        let unfiltered = DiagOpts::default();
        assert!(suppressed.matches_filter(&unfiltered));
    }

    /// The slot bitmap must cover the registry's real domain: `E601` (slot 601) and `W114` (slot
    /// 1114, the highest in `CODE_TABLE`) are both registry codes, and the former 512-bit map
    /// panicked at `SlotSet::insert` for them.
    #[test]
    fn filter_accepts_slots_beyond_the_old_512_bit_map() {
        let mut opts = DiagOpts::default();
        opts.allow_codes = vec![CompactString::const_new("E601")];
        let diag = Diagnostic::error("x").with_code_str("E601");
        assert!(
            !diag.matches_filter(&opts),
            "E601 must be suppressed, not panic"
        );

        let mut opts = DiagOpts::default();
        opts.allow_codes = vec![CompactString::const_new("W114")];
        let diag = Diagnostic::error("x").with_code_str("W114");
        assert!(
            !diag.matches_filter(&opts),
            "W114 must be suppressed, not panic"
        );
    }

    /// The slot-keyed filter must answer exactly like the string-set version it
    /// replaced: the reference below is the old `canon` + `code_matches` logic,
    /// evaluated over plain `Vec<String>` sets.
    #[test]
    fn slot_keyed_filter_matches_the_string_set_reference() {
        fn canon(pats: &[&str]) -> Vec<String> {
            pats.iter()
                .map(|p| {
                    crate::diagnostics::error_code::lookup_uppercased(p)
                        .map(|e| e.code.to_string())
                        .unwrap_or_else(|| p.to_ascii_uppercase())
                })
                .collect()
        }
        fn str_match(set: &[String], c: &crate::diagnostics::error_code::ErrCode) -> bool {
            let canonical = c.canonical();
            if set.iter().any(|s| s == canonical) {
                return true;
            }
            if canonical.bytes().all(|b| !b.is_ascii_lowercase()) {
                return false;
            }
            set.iter().any(|s| *s == canonical.to_ascii_uppercase())
        }

        // Built at runtime: `literal_codes_are_all_in_code_table` scans this
        // source for code literals and correctly rejects an unregistered one, so
        // the test cannot spell it out.
        let unregistered = ["E", "999"].concat();
        let diags = [
            Diagnostic::error("a").with_code_str("E030"),
            Diagnostic::error("b").with_code_str("e030"),
            Diagnostic::error("c").with_code_str(&unregistered),
            Diagnostic::error("d").with_code_str("w001"),
            Diagnostic::error("e"),
        ];
        let cases: [&[&str]; 5] = [
            &[],
            &["e030"],
            &["E999"],
            &["e030", "E999"],
            &["w001", "E0300"],
        ];
        for allow in cases {
            for only in cases {
                let mut opts = DiagOpts::default();
                opts.allow_codes = allow.iter().map(|s| CompactString::from(*s)).collect();
                opts.only_codes = only.iter().map(|s| CompactString::from(*s)).collect();
                let filter = DiagFilter::from_opts(&opts);
                let (allow_c, only_c) = (canon(allow), canon(only));
                for d in &diags {
                    let reference = match d.code() {
                        Some(c) if str_match(&allow_c, c) => false,
                        Some(c) => only_c.is_empty() || str_match(&only_c, c),
                        None => only_c.is_empty(),
                    };
                    assert_eq!(
                        filter.matches(d),
                        reference,
                        "allow {allow:?} only {only:?} diag {:?}",
                        d.message()
                    );
                }
            }
        }
    }

    /// An empty `--only-files` pattern is dropped, not admitted: `memmem`'s
    /// empty needle matches at position 0 of *every* file name, so admitting it
    /// would leak every diagnostic through the filter while `is_empty` reported
    /// the filter active (ANDing a match-everything term against the others).
    #[test]
    fn empty_only_files_pattern_is_dropped() {
        let mut opts = DiagOpts::default();
        opts.only_files = vec![CompactString::const_new("")];
        let filter = DiagFilter::from_opts(&opts);
        assert!(filter.is_empty, "an empty pattern must not arm the filter");
        assert!(filter.matches(&Diagnostic::error("x").with_file_name("src/lib.ps")));

        opts.only_files = vec![CompactString::const_new("lib")];
        let filter = DiagFilter::from_opts(&opts);
        assert!(!filter.is_empty);
        assert!(filter.matches(&Diagnostic::error("x").with_file_name("src/lib.ps")));
        assert!(!filter.matches(&Diagnostic::error("x").with_file_name("src/main.ps")));
    }

    /// The two `only_files` matcher arms must agree exactly: the crossover is a performance
    /// decision, never a semantic one (substring, no glob/word boundaries).
    #[test]
    fn files_matcher_arms_agree_across_the_crossover() {
        let pattern_sets: [&[&str]; 5] = [
            &["lib"],
            &["a", "bc", "src/lib", "main"],
            &["p1", "p2", "p3", "p4", "p5", "p6", "p7"], // 7: below the crossover
            &["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"], // 8: at the crossover
            &[
                "x", "yy", "zzz", "src", "lib", "main", "tests", "mod", "snap", "doc", "benches",
            ], // above
        ];
        let haystacks: &[&str] = &[
            "",
            "lib",
            "src/lib.ps",
            "src/main.ps",
            "p8",
            "docs/zzz.md",
            "no-match",
            "benches/x.rs",
        ];
        for patterns in pattern_sets {
            let finders = super::FilesMatcher::finders(patterns);
            let automaton = super::FilesMatcher::automaton(patterns);
            assert!(!finders.is_empty() && !automaton.is_empty());
            for hay in haystacks {
                assert_eq!(
                    finders.is_match(hay.as_bytes()),
                    automaton.is_match(hay.as_bytes()),
                    "patterns {patterns:?} haystack {hay:?}"
                );
            }
        }
        // The empty set is inert in both arms (the automaton arm cannot even be built empty).
        let empty = super::FilesMatcher::finders(&[]);
        assert!(empty.is_empty());
        assert!(!empty.is_match(b"anything"));
    }

    /// A junk code's category falls back to the `Generic` registry entry, so
    /// `only_categories=[Generic]` *does* select it.  That is a decision (a
    /// filter on "generic" should not silently skip the codes the compiler could
    /// not classify), not an accident — pin it, since the `only_categories` doc
    /// only discusses code-less diagnostics.
    #[test]
    fn generic_category_filter_selects_unresolvable_codes() {
        use crate::diagnostics::error_code::ErrorCategory;
        let mut opts = DiagOpts::default();
        opts.only_categories = vec![ErrorCategory::Generic];
        let filter = DiagFilter::from_opts(&opts);
        let junk = Diagnostic::error("x").with_code_str("zz");
        assert_eq!(
            junk.code().map(ErrCode::category),
            Some(ErrorCategory::Generic),
            "an unresolvable code falls back to the Generic registry entry"
        );
        assert!(filter.matches(&junk));

        // A code in a different category is still rejected, so this is a filter
        // and not a match-everything fallback.
        let parse = Diagnostic::error("y").with_code_str("e030");
        assert_ne!(
            parse.code().map(ErrCode::category),
            Some(ErrorCategory::Generic)
        );
        assert!(!filter.matches(&parse));
    }

    /// The help/suggestion half had no pin — only spans did — so the guards that
    /// preserve user-supplied help could have been "simplified" away silently.
    #[test]
    fn humanize_preserves_user_set_help_and_suggestions() {
        let span = Span::new(FileId::DUMMY, 0, 3);
        let mut diag = Diagnostic::error("placeholder")
            .with_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_help("user help")
            .with_span_suggestion(
                span,
                "user replacement",
                "user suggestion",
                Applicability::MachineApplicable,
            );
        diag.humanize();
        assert_eq!(
            diag.help(),
            Some("user help"),
            "user help must survive humanize"
        );
        assert_eq!(diag.suggestions().len(), 1, "user suggestion must survive");
        assert_eq!(
            diag.suggestions()[0].replacement().map(|r| r.as_ref()),
            Some("user replacement")
        );
    }

    /// `stable_id` must hash the **sorted-first** span.  `MultiSpan` sorts
    /// lazily, so a diagnostic built with reverse-ordered primary spans must hash
    /// identically to the same diagnostic built in ascending order — otherwise the
    /// dedup key depends on builder order.
    #[test]
    fn stable_id_hashes_the_sorted_first_span() {
        let lo = Span::new(FileId::DUMMY, 0, 3);
        let hi = Span::new(FileId::DUMMY, 20, 25);
        let ascending = Diagnostic::error("boom")
            .with_span(lo)
            .with_additional_span(hi);
        let descending = Diagnostic::error("boom")
            .with_span(hi)
            .with_additional_span(lo);
        assert_eq!(ascending.stable_id(), descending.stable_id());
    }

    /// The `only_categories` doc's headline claim — a code-less diagnostic is
    /// excluded, because a category is a property of the code — had no test.
    #[test]
    fn only_categories_excludes_code_less_diagnostics() {
        let mut opts = DiagOpts::default();
        opts.only_categories = vec![ErrorCategory::Type];
        let filter = DiagFilter::from_opts(&opts);
        assert!(
            !filter.matches(&Diagnostic::error("no code")),
            "a code-less diagnostic must not pass a category filter"
        );
        assert!(filter.matches(&Diagnostic::error("typed").with_code_str(ErrCode::E030)));
    }

    /// Codes in a filter resolve case-insensitively, like every other code API:
    /// `--allow e030` suppresses a `Known` `E030` *and* an `ErrCode::unknown`
    /// spelling, because the filter compares canonical forms.
    #[test]
    fn filter_codes_resolve_case_insensitively() {
        let mut opts = DiagOpts::default();
        opts.allow_codes = vec![CompactString::const_new("e030")];
        let suppressed = Diagnostic::error("x").with_code_str("E030");
        assert!(
            !suppressed.matches_filter(&opts),
            "lowercase allow pattern must suppress E030"
        );

        let mut only = DiagOpts::default();
        only.only_codes = vec![CompactString::const_new("e031")];
        assert!(
            Diagnostic::error("x")
                .with_code_str("E031")
                .matches_filter(&only),
            "lowercase only-code must match E031"
        );
        assert!(
            !Diagnostic::error("x")
                .with_code_str("E030")
                .matches_filter(&only),
            "only-code still excludes other codes"
        );
    }

    /// Regression: the SWAR newline mask is a *candidate* set, not exact — a
    /// `\n` followed by `0x0B` (VT) makes the borrow out of the zero lane set
    /// the next lane's high bit, and the old code pushed a fake line start.
    /// Line numbers after that point were off by one.
    #[test]
    fn line_scan_does_not_invent_newlines_after_vt() {
        // Lay the poison pattern across every 8-byte lane alignment.
        let mut src = String::new();
        for pad in 0..8 {
            src.push_str(&"x".repeat(pad));
            src.push_str("a\n\u{0B}b\n");
        }
        let idx = LineIndex::new(&src);
        // A `0x0B` is valid UTF-8 but never a line break: the only newlines
        // in `src` are the two per repetition.
        let mut expected = vec![0u32];
        let mut off = 0usize;
        for pad in 0..8 {
            // "xxx…a\n" — the `\n` after `a` sits at `off + pad + 1`, so the
            // poisoned line (`\x0Bb`) starts at `off + pad + 2`.
            expected.push((off + pad + 2) as u32);
            // "\x0Bb\n" — the `\n` after `b` sits at `off + pad + 4`, so the
            // next repetition's line starts at `off + pad + 5`.  The `0x0B`
            // itself must NOT have produced a start.
            off += pad + 5;
            expected.push(off as u32);
        }
        // Exactly 2 starts per repetition + the initial 0: a `0x0B` never
        // contributes a line start.
        assert_eq!(expected.len(), 1 + 2 * 8);
        assert_eq!(idx.starts(), expected.as_slice(), "src = {src:?}");
        // And the mapping round-trips for every line.
        for i in 0..idx.line_count() {
            let pos = idx.to_linecol(idx.starts()[i] as usize);
            assert_eq!((pos.line, pos.col), (i, 0));
        }
    }

    /// The lead-byte table must agree with actual UTF-8 encoding for every width, and must map every
    /// non-lead (ASCII, continuation, invalid lead) to 0 — the precondition the kernels rely on when
    /// they only call it at a lead byte of a valid `&str`.
    #[test]
    fn continuation_len_matches_the_lead_byte_table() {
        for ch in ['\u{7F}', '\u{80}', 'é', '中', '😀', '\u{10FFFF}'] {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            assert_eq!(
                continuation_len(s.as_bytes(), 0),
                (s.len() - 1) as u32,
                "lead byte of {ch:?} ({} bytes)",
                s.len()
            );
        }
        for b in 0u8..=0xFF {
            let is_lead = (0xC2..=0xF4).contains(&b);
            if !is_lead {
                assert_eq!(UTF8_CONT[b as usize], 0, "byte {b:#04x} must map to 0");
            }
        }
    }

    /// The AVX2 chunk loop must produce exactly the SWAR loop's line table, ASCII flag
    /// and fused content hash.
    ///
    /// The AVX2 masks are "exact by construction" (a byte-equality compare and the sign
    /// bits), but the *loop shape* differs — 32-byte chunks with a 32-bit lane mask
    /// instead of 8-byte chunks with a 64-bit one — so the lane iteration, the chunk
    /// boundary and the tail handoff all need a differential rather than an argument.
    /// `FORCE_SWAR_SCAN` exists only for this comparison.
    ///
    /// The corpus deliberately mixes the two known traps: `0x8A` (a UTF-8 continuation
    /// byte that SWAR's subtraction sees as a newline candidate), lead/continuation runs,
    /// newlines at every offset modulo 32, and lengths on every side of the 8/32-byte
    /// boundaries so the tail paths are exercised too.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_line_scan_matches_the_swar_scan() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return; // the fast path does not exist here
        }
        let mut corpus: Vec<String> = Vec::new();
        corpus.push(String::new());
        for n in 0..=40usize {
            corpus.push("a".repeat(n));
            corpus.push("\n".repeat(n));
            corpus.push("a\n".repeat(n));
            // `Ċ` is 0xC4 0x8A: the continuation byte is the SWAR trap.
            corpus.push("Ċ".repeat(n));
            corpus.push("Ċ\n中".repeat(n));
            corpus.push("中".repeat(n));
        }
        // Newlines swept across every modulo-32 offset inside a longer line.
        for shift in 0..32usize {
            corpus.push(format!(
                "{}x\n{}",
                "a".repeat(shift),
                "中".repeat(shift % 7)
            ));
        }
        for src in &corpus {
            FORCE_SWAR_SCAN.store(true, std::sync::atomic::Ordering::Relaxed);
            let (starts_swar, ascii_swar, hash_swar, tables_swar) =
                scan_line_starts_and_ascii_capped(src, usize::MAX);
            FORCE_SWAR_SCAN.store(false, std::sync::atomic::Ordering::Relaxed);
            let (starts_avx, ascii_avx, hash_avx, tables_avx) =
                scan_line_starts_and_ascii_capped(src, usize::MAX);
            assert_eq!(starts_swar, starts_avx, "line starts differ for {src:?}");
            assert_eq!(ascii_swar, ascii_avx, "ascii flag differs for {src:?}");
            assert_eq!(hash_swar, hash_avx, "content hash differs for {src:?}");
            assert_eq!(
                tables_swar.len(),
                tables_avx.len(),
                "table slot count differs for {src:?}"
            );
            for line in 0..tables_swar.len() {
                assert_eq!(
                    tables_swar.get(line).map(<[(u32, u32)]>::to_vec),
                    tables_avx.get(line).map(<[(u32, u32)]>::to_vec),
                    "char table differs on line {line} of {src:?}"
                );
            }
        }
        // The **gate** path.  With `usize::MAX` the prefix scan never truncates, so the
        // AVX2 marks loop's gate bookkeeping (`cur.clear()`, per-line offset attribution
        // after the frontier) was only ever compared on whichever kernel the host takes —
        // i.e. never, in both directions.  A small cap over the CJK members is exactly
        // where a `line_start`-relative offset mistake would corrupt every column past the
        // frontier: wrong columns, no crash.
        for cap in [3usize, 5, 7] {
            for src in corpus.iter().filter(|s| !s.is_ascii()) {
                FORCE_SWAR_SCAN.store(true, std::sync::atomic::Ordering::Relaxed);
                let (starts_swar, ascii_swar, hash_swar, tables_swar) =
                    scan_line_starts_and_ascii_capped(src, cap);
                FORCE_SWAR_SCAN.store(false, std::sync::atomic::Ordering::Relaxed);
                let (starts_avx, ascii_avx, hash_avx, tables_avx) =
                    scan_line_starts_and_ascii_capped(src, cap);
                assert_eq!(
                    starts_swar, starts_avx,
                    "gated line starts differ (cap {cap}) for {src:?}"
                );
                assert_eq!(
                    ascii_swar, ascii_avx,
                    "gated ascii flag differs (cap {cap}) for {src:?}"
                );
                assert_eq!(
                    hash_swar, hash_avx,
                    "gated content hash differs (cap {cap}) for {src:?}"
                );
                assert_eq!(tables_swar.len(), tables_avx.len());
                for line in 0..tables_swar.len() {
                    assert_eq!(
                        tables_swar.get(line).map(<[(u32, u32)]>::to_vec),
                        tables_avx.get(line).map(<[(u32, u32)]>::to_vec),
                        "gated char table differs on line {line} of {src:?} (cap {cap})"
                    );
                }
            }
        }
        FORCE_SWAR_SCAN.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn line_scan_ignores_utf8_continuation_0x8a() {
        // `Ċ` is C4 8A and `ꀀ` is F0 8A 80 80: `q = x ^ 0x0A` is 0x80 for the
        // continuation byte, which the old `(q | HI)` mask mistook for `\n`.
        // Lay the pattern across every 8-byte alignment and compare the whole
        // table with a scalar newline scan.
        let mut src = String::new();
        for pad in 0..8 {
            src.push_str(&"x".repeat(pad));
            src.push('Ċ');
            src.push('\n');
            src.push('ꀀ');
            src.push_str("z\n");
        }
        let idx = LineIndex::new(&src);
        let expected: Vec<u32> = std::iter::once(0)
            .chain(
                src.bytes()
                    .enumerate()
                    .filter(|(_, byte)| *byte == b'\n')
                    .map(|(i, _)| (i + 1) as u32),
            )
            .collect();
        assert_eq!(idx.starts(), expected.as_slice(), "src = {src:?}");
        for i in 0..idx.line_count() {
            let pos = idx.to_linecol(idx.starts()[i] as usize);
            assert_eq!((pos.line, pos.col), (i, 0));
        }
    }

    /// Boundary matrix for `LineIndex`: empty input, single byte, with and
    /// without trailing newlines, multi-byte leading char, and CRLF. All
    /// conversions (including EOF and past-EOF offsets) must stay panic-free
    /// and self-consistent: every line start maps back to (line, 0), and
    /// `to_linecol` never produces an out-of-range line.
    #[test]
    fn line_index_boundaries_stay_consistent() {
        let sources = ["", "a", "a\n", "a\n\n", "中文\n", "\t\n", "abc\r\ndef\r\n"];
        for src in sources {
            let idx = LineIndex::new(src);
            let eof = idx.to_linecol(src.len());
            assert!(
                eof.line < idx.line_count(),
                "eof line {} out of range for {src:?}",
                eof.line
            );
            let past = idx.to_linecol(usize::MAX);
            assert!(past.line < idx.line_count());
            let eof_span = Span::new(FileId::DUMMY, src.len() as u32, src.len() as u32);
            let (first, last) = idx.span_lines(eof_span);
            assert!(first <= last && last < idx.line_count(), "span {src:?}");
            let over = Span::new(FileId::DUMMY, 0, (src.len() as u32).saturating_add(8));
            let (first, last) = idx.span_lines(over);
            assert!(first <= last && last < idx.line_count(), "over {src:?}");
            for i in 0..idx.line_count() {
                let pos = idx.to_linecol(idx.starts()[i] as usize);
                assert_eq!((pos.line, pos.col), (i, 0), "start of line {i} in {src:?}");
            }
        }
        // Known values: trailing newline does not create a phantom text line.
        let idx = LineIndex::new("a\n");
        assert_eq!(idx.text_line_count(), 1);
        assert_eq!(idx.line(0), "a");
        let idx = LineIndex::new("a\n\n");
        assert_eq!(idx.text_line_count(), 2);
        assert_eq!(idx.line(1), "");
        let idx = LineIndex::new("中文\n");
        assert_eq!(idx.line(0), "中文");
        let pos = idx.to_linecol("中文".len());
        assert_eq!((pos.line, pos.col), (0, "中文".len()));
    }

    /// The high-byte gate must degrade **partially**: tables built before the gate
    /// are kept, and only the frontier onward takes `char_col`'s on-demand build.
    ///
    /// `0xC2` as the last byte of one 8-byte chunk with its continuation byte at the next chunk's
    /// start: the SWAR mask finds the `0xC2` lane, but the *follow* byte lives outside that chunk,
    /// so the positional re-check (`s.get(k + 1)`) is the only thing that can see it.  A
    /// chunk-local byte-AND would produce a false negative, and a missed C1 sequence takes the
    /// borrow path — a raw terminal control reaches the output.
    #[test]
    fn c1_in_chunk_sees_the_follow_byte_across_the_boundary() {
        for lead in 0..16usize {
            let mut bytes = vec![b'a'; lead];
            // U+0082 is the C1 sequence `C2 82`.
            bytes.push(0xC2);
            bytes.push(0x82);
            bytes.extend(std::iter::repeat_n(b'a', 8));
            let word = u64::from_le_bytes(bytes[lead..lead + 8].try_into().expect("8 bytes"));
            assert!(
                super::c1_in_chunk(&bytes, lead, word),
                "a C1 sequence spanning the chunk boundary must be detected (lead {lead})"
            );
        }
        // Negative side: a `0xC2` whose follower is not a continuation byte is not a C1 sequence.
        let bytes = b"aaaaaaa\xc2Zaaaaaaaa";
        let word = u64::from_le_bytes(bytes[7..15].try_into().expect("8 bytes"));
        assert!(!super::c1_in_chunk(bytes, 7, word));
    }

    /// The previous shape reset `prefixes` to empty on truncation — which (a) threw
    /// away tables already inside the budget and (b) made a `None` slot ambiguous
    /// between "proven ASCII" and "unknown", so every later render of that file
    /// silently reverted to a per-query build for *all* lines.
    #[test]
    fn prefix_gate_truncates_partially_and_columns_stay_exact() {
        // The budget counts *characters* (lead bytes): line 0 contributes 2 ("中文"),
        // so a budget of 4 runs out on the third character of line 2 ("中文四").
        let src = "中文\nascii\n中文四\nascii\n";
        let (starts, ascii, _hash, tables) = super::scan_line_starts_and_ascii_capped(src, 4);
        assert!(!ascii);
        assert_eq!(
            tables.len(),
            starts.len(),
            "one slot per line even past the gate"
        );
        assert!(tables.is_trusted(0) && tables.is_trusted(1));
        assert!(
            !tables.is_trusted(2),
            "the line the gate cut short is unknown and must take the rebuild path"
        );
        assert!(
            tables.is_trusted(3),
            "an ASCII line *after* the gate is still provably ASCII — the gate's budget \
             bounds table memory, not the per-line ASCII proof"
        );
        assert!(
            tables.get(0).is_some(),
            "line 0's table was built inside the budget and must survive the gate"
        );
        assert!(tables.get(1).is_none(), "line 1 is proven ASCII");
        assert!(
            tables.get(3).is_none(),
            "line 3 is proven ASCII past the gate (a `(MAX, 0)` sentinel)"
        );
        // Columns stay exact on both sides of the frontier — the trusted table and
        // the on-demand fallback are the same rule.
        let idx = super::LineIndex::from_shared(
            src,
            SharedSourceTables::from_scan_for_test(
                starts.into(),
                ascii,
                tables,
                0,
                src.len(),
                crate::diagnostics::render::source_fingerprint(src),
            ),
        );
        let lines = idx.starts.len();
        for line_idx in 0..lines {
            let line = idx.line(line_idx);
            let boundaries: Vec<usize> = line
                .char_indices()
                .map(|(b, _)| b)
                .chain([line.len()])
                .collect();
            for (want_col, &b) in boundaries.iter().enumerate() {
                assert_eq!(
                    idx.char_col(line_idx, b),
                    want_col,
                    "line {line_idx} byte {b} of {src:?}"
                );
            }
        }
    }

    /// The scan-built tables must equal the on-demand builder, line by line.
    ///
    /// This is the correctness pin for fusing the prefix build into
    /// `scan_line_starts_and_ascii`: the fast path (prebuilt, no lock) and the
    /// fallback (`build_line_sparse`, used when the high-byte gate fires) are two
    /// implementations of one rule, so they must agree byte for byte — and both
    /// must agree with the character count, which is the property renderers use.
    #[test]
    fn prebuilt_char_prefix_tables_match_the_on_demand_builder() {
        let corpus = [
            "pure ascii\nsecond line\n",
            "中文注释\nascii line\n混合 CJK and ascii\n",
            "é\n\u{1F600}\u{1F600}\n",
            "\n\n\n",
            "no trailing newline 中文",
            "a\tb\t中\n",
        ];
        for src in corpus {
            let idx = LineIndex::new(src);
            if src.is_ascii() {
                assert!(
                    matches!(
                        idx.char_prefixes_arc(),
                        super::LinePrefixTables::AllAscii
                    ),
                    "an all-ASCII source must retain no per-line slots: {src:?}"
                );
            } else {
                assert_eq!(
                    idx.char_prefixes_arc().len(),
                    idx.starts.len(),
                    "one slot per line for {src:?}"
                );
            }
            for line_idx in 0..idx.starts.len() {
                let line = idx.line(line_idx);
                let want = build_line_sparse(line);
                match idx.char_prefixes_arc().get(line_idx) {
                    Some(t) => assert_eq!(
                        t,
                        want.as_slice(),
                        "line {line_idx} of {src:?} disagrees with the builder"
                    ),
                    None => assert!(
                        want.is_empty(),
                        "line {line_idx} of {src:?} was cached as ASCII but has non-ASCII bytes"
                    ),
                }
                // Every char boundary maps to its character index, both through
                // the table and through the on-demand walk.
                let chars: Vec<usize> = line
                    .char_indices()
                    .map(|(b, _)| b)
                    .chain([line.len()])
                    .collect();
                for (want_col, &b) in chars.iter().enumerate() {
                    assert_eq!(
                        idx.char_col(line_idx, b),
                        want_col,
                        "{src:?} line {line_idx} b={b}"
                    );
                }
            }
        }
    }

    /// `linecol_display` returns *character* columns on non-ASCII sources,
    /// backed by the lazily-built per-line char-count prefix cache.  This
    /// pins the cache's correctness (dense prefix build + lookup), the
    /// ASCII-line-in-a-non-ASCII-source fast path, reuse across repeated
    /// queries on the same line, and sharing across indexes built from the
    /// same cached source via [`LineIndex::from_shared`].
    /// The widened per-index memos must give eight consecutive lines eight distinct slots: a
    /// diagnostic touching five distinct lines used to cycle a four-slot table and pay an
    /// O(line) rebuild per query (the `render::line_columns_slot` shape, fixed there already).
    #[test]
    fn line_memo_slots_separate_eight_consecutive_lines() {
        for tab_width in [2usize, 4, 8, 16] {
            let bits = tab_width.leading_zeros() as usize;
            let mut seen = 0u8;
            for line in 0..LINE_MEMO_SLOTS {
                let slot = (line ^ bits) & (LINE_MEMO_SLOTS - 1);
                assert_eq!(seen & (1 << slot), 0, "slot {slot} reused at line {line}");
                seen |= 1 << slot;
            }
            assert_eq!(seen.count_ones() as usize, LINE_MEMO_SLOTS);
            // The single-coordinate memo is `line & (SLOTS-1)`: still a bijection on eight lines.
            let mut bare = 0u8;
            for line in 0..LINE_MEMO_SLOTS {
                bare |= 1 << (line & (LINE_MEMO_SLOTS - 1));
            }
            assert_eq!(bare.count_ones() as usize, LINE_MEMO_SLOTS);
        }
    }

    #[test]
    fn linecol_display_char_columns_via_prefix_cache() {
        // Line 0: two 3-byte chars "中" "文"; line 1: ASCII "ab"; line 2:
        // a 4-byte char "𝄞" (U+1D11E) then ASCII.
        let src = "中文\nab\n𝄞x\n";
        let idx = LineIndex::new(src);
        assert!(!idx.ascii());
        // Byte layout: 中=0..3, 文=3..6, \n=6, a=7, b=8, \n=9, 𝄞=10..14
        // (4 bytes), x=14, \n=15.  Char boundaries only — `linecol_display`
        // floors non-boundary offsets, so test the boundaries directly.
        assert_eq!(idx.linecol_display(0), (0, 0));
        assert_eq!(idx.linecol_display(3), (0, 1));
        assert_eq!(idx.linecol_display(6), (0, 2));
        // Line 1 is ASCII inside a non-ASCII source: char col == byte col,
        // exercised through the per-line `is_ascii` fast path in `char_col`.
        assert_eq!(idx.linecol_display(7), (1, 0));
        assert_eq!(idx.linecol_display(8), (1, 1));
        assert_eq!(idx.linecol_display(9), (1, 2));
        // Line 2: "𝄞" is 4 bytes, "x" follows at byte 14.
        assert_eq!(idx.linecol_display(10), (2, 0));
        assert_eq!(idx.linecol_display(14), (2, 1));
        assert_eq!(idx.linecol_display(15), (2, 2));

        // Repeated queries on the same line hit the cached prefix (the build
        // runs once); the answers must be stable across calls.
        assert_eq!(idx.linecol_display(3), (0, 1));
        assert_eq!(idx.linecol_display(14), (2, 1));

        // A second index sharing the cache (the RenderCtx hit path) reuses
        // the prefixes the first index built: build on `idx`, then verify
        // `shared` agrees without rebuilding.  Correctness is observable via
        // the answers; sharing via `from_shared` is what makes a batch of M
        // diagnostics over one long non-ASCII line pay one build, not M.
        idx.linecol_display(3);
        // Built from the index itself: the whole point of the bundle is that these four
        // fields cannot be assembled by hand (see `SharedSourceTables`).
        let shared = LineIndex::from_shared(src, SharedSourceTables::of(&idx));
        assert_eq!(shared.linecol_display(3), (0, 1));
        assert_eq!(shared.linecol_display(14), (2, 1));
    }

    /// A non-empty span's end is exclusive: an end sitting exactly on a line
    /// start belongs to the previous line (the line holding the last covered
    /// byte), so renderers never attribute a label to a line they cannot
    /// draw it on. Zero-width spans have no covered byte and keep the
    /// position's own line.
    /// `line_of_from` must be exact for *any* hint (ascending, descending, past
    /// the answer), because `span_lines` feeds it the start line and a producer
    /// may emit spans in any order.
    #[test]
    fn hinted_line_lookup_matches_binary_search_for_every_hint() {
        let src = "aaa\nbb\n\ncccc\nd\n";
        let idx = LineIndex::new(src);
        let lines = idx.line_count();
        for off in 0..=src.len() {
            let want = idx.line_of(off);
            for hint in 0..=lines {
                assert_eq!(
                    idx.line_of_from(off, hint),
                    want,
                    "offset {off} hint {hint}"
                );
            }
            // A hint past the end must not escape the table either.
            assert_eq!(idx.line_of_from(off, usize::MAX), want, "offset {off}");
        }
    }

    #[test]
    fn span_lines_end_on_line_start_belongs_to_previous_line() {
        let idx = LineIndex::new("aaa\nbbb\n");
        // End exactly on the start of line 1: the last covered byte ('a'
        // at 2) is on line 0.
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 0, 4)), (0, 0));
        // Zero-width at the same boundary keeps the following line.
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 4, 4)), (1, 1));
        // Span covering a whole line plus its newline.
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 0, 8)), (0, 1));
        // End inside a later line: attribution unchanged.
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 1, 5)), (0, 1));
    }

    /// An over-long (malformed) end must clamp to the last real line, not the phantom empty line
    /// after a trailing newline.  `"a\n"` has exactly one real line; `end = 9` used to floor to
    /// `len = 2` and report line 1, which `text_line_count` deliberately excludes.
    #[test]
    fn span_lines_clamps_an_over_long_end_to_the_last_real_line() {
        let idx = LineIndex::new("a\n");
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 0, 9)), (0, 0));
        // EOF-exact and in-range ends are unchanged.
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 0, 2)), (0, 0));
        assert_eq!(idx.span_lines(Span::new(FileId::DUMMY, 0, 1)), (0, 0));

        let multi = LineIndex::new("a\nb\n");
        assert_eq!(multi.span_lines(Span::new(FileId::DUMMY, 0, 99)), (0, 1));
        assert_eq!(multi.span_lines(Span::new(FileId::DUMMY, 0, 4)), (0, 1));
    }

    // ── Renderer timing harness (benchmark-first, no speed asserts) ──
    // Run: `cargo test perf_ -- --nocapture`. Plain `#[test]`s (not
    // criterion) because the crate is binary-only, so an external
    // `benches/` target cannot import the renderer. The `[perf]` lines
    // are the before/after comparison for the renderer optimizations.

    fn perf_report(name: &str, samples_ms: &mut [f64], out_len: usize) {
        samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = samples_ms[samples_ms.len() / 2];
        let mean = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
        println!(
            "[perf] {name}: median {median:.2} ms, mean {mean:.2} ms over {} iters (output {out_len} bytes)",
            samples_ms.len()
        );
    }

    /// (a) Very long single-line file: stresses O(n) offset rescans per
    /// conversion plus the per-label grapheme re-walk in
    /// `byte_range_to_display`.
    #[test]
    #[ignore = "perf harness: cargo test perf_ -- --ignored --nocapture"]
    fn perf_long_single_line() {
        let renderer = GlyphRenderer::new(false);
        let source = "x".repeat(500_000);
        let mut diag = Diagnostic::error("long line boom")
            .with_span(Span::new(FileId::DUMMY, 499_000, 499_010))
            .with_source(&source)
            .with_file_name("<input>");
        for i in 0..20 {
            let s = 480_000 + i * 500;
            diag = diag
                .with_secondary_label(Span::new(FileId::DUMMY, s, s + 10), format!("label {i}"));
        }
        for _ in 0..2 {
            let _ = std::hint::black_box(renderer.render_diagnostic(&diag));
        }
        let mut samples = Vec::with_capacity(5);
        let mut len = 0;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let out = renderer.render_diagnostic(&diag);
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            len = std::hint::black_box(out).len();
        }
        perf_report("long_single_line(500KB,20 labels)", &mut samples, len);
    }

    /// (b) Many labels + primary spans on a multi-line file: stresses
    /// per-span section recomputation, the per-row label scan, and the
    /// message-string multiline matching.
    #[test]
    #[ignore = "perf harness: cargo test perf_ -- --ignored --nocapture"]
    fn perf_many_labels_spans() {
        let renderer = GlyphRenderer::new(false);
        let mut source = String::new();
        let mut line_off: Vec<u32> = Vec::with_capacity(5_000);
        for i in 0..5_000 {
            line_off.push(u32::try_from(source.len()).unwrap_or(u32::MAX));
            source.push_str(&format!("let v{i} = {i} + {i};\n"));
        }
        let mut diag = Diagnostic::error("many labels")
            .with_span(Span::new(FileId::DUMMY, line_off[100], line_off[100] + 5))
            .with_source(&source)
            .with_file_name("<input>");
        for k in 1..8 {
            let l = k * 600;
            diag =
                diag.with_additional_span(Span::new(FileId::DUMMY, line_off[l], line_off[l] + 5));
        }
        for i in 0..200 {
            let l = (i * 25) % 5_000;
            diag = diag.with_secondary_label(
                Span::new(FileId::DUMMY, line_off[l], line_off[l] + 4),
                format!("note {i}"),
            );
        }
        for _ in 0..1 {
            let _ = std::hint::black_box(renderer.render_diagnostic(&diag));
        }
        let mut samples = Vec::with_capacity(5);
        let mut len = 0;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let out = renderer.render_diagnostic(&diag);
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            len = std::hint::black_box(out).len();
        }
        perf_report(
            "many_labels(5k lines,8 spans,200 labels)",
            &mut samples,
            len,
        );
    }

    /// Multi-diagnostic batch over one large file: without a shared index,
    /// every diagnostic rescans the whole file (`render_diagnostic`); with
    /// the per-batch [`RenderCtx`] cache the scan happens once.  A/B in one
    /// run, no asserts (benchmark-first harness).
    #[test]
    #[ignore = "perf harness: cargo test perf_ -- --ignored --nocapture"]
    fn perf_many_diags_one_source() {
        let source = "let x = 1;\n".repeat(20_000); // ~220 KB
        let diags: Vec<Diagnostic<'_>> = (0..200)
            .map(|i| {
                let off = u32::try_from((i * 997) % (source.len() - 2)).unwrap_or(u32::MAX);
                Diagnostic::error("boom")
                    .with_span(Span::new(FileId::DUMMY, off, off.saturating_add(1)))
                    .with_source(&source)
                    .with_file_name("<input>")
            })
            .collect();
        let renderer = GlyphRenderer::new(false);

        // Uncached: a fresh index per diagnostic (the old behaviour).
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for d in &diags {
                let _ = std::hint::black_box(renderer.render_diagnostic(d));
            }
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        perf_report("many_diags_uncached(220KB,200 diags)", &mut samples, 0);

        // Cached: one index per batch, shared by every diagnostic.
        let opts = DiagOpts::default();
        let cx = RenderCtx::new(&opts, None);
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for d in &diags {
                let idx = cx.line_index(d.source().expect("source attached"));
                let _ = std::hint::black_box(renderer.render_diagnostic_with_index(d, Some(&idx)));
            }
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        perf_report("many_diags_cached(220KB,200 diags)", &mut samples, 0);
    }

    /// Isolation: is the section header's O(prefix) column walk worth a
    /// per-`RenderCtx` [`LineColumns`] cache?
    ///
    /// Each rendered diagnostic asks `byte_offset_to_display` for a walk over the
    /// line prefix (header, plus once per note locator).  On a long line that is
    /// the same O(prefix) pass repeated per diagnostic, i.e. exactly what a
    /// `(line, tab_width)`-keyed table amortises to one walk per line.  This
    /// measures the walk alone, so its share of a render is visible without being
    /// buried in the 200 KB line copy that every long-line render also pays.
    #[test]
    #[ignore = "perf probe (~70s in debug): run with --ignored --nocapture"]
    fn perf_header_column_walk_on_long_line() {
        let line = "x".repeat(200_000);
        let offs: Vec<usize> = (0..200).map(|i| 150_000 + i * 3).collect();
        for _ in 0..2 {
            for &o in &offs {
                let _ = std::hint::black_box(super::glyph::byte_offset_to_display(&line, o, 4));
            }
        }
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t = std::time::Instant::now();
            for &o in &offs {
                let _ = std::hint::black_box(super::glyph::byte_offset_to_display(&line, o, 4));
            }
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        perf_report(
            "byte_offset_to_display x200 (200KB line, offset 150KB)",
            &mut samples,
            0,
        );
    }

    /// Micro-isolation of indexed conversions near the end of
    /// a 220KB file. Index build is O(n) once; each lookup is O(log n).
    #[test]
    #[ignore = "perf harness: cargo test perf_ -- --ignored --nocapture"]
    fn perf_byte_to_linecol() {
        let source = "let x = 1;\n".repeat(20_000);
        let offs: Vec<usize> = (0..200).map(|i| source.len() - 1 - i * 100).collect();
        let idx = LineIndex::new(&source);
        for _ in 0..2 {
            for &o in &offs {
                std::hint::black_box(idx.to_linecol(o));
            }
        }
        let iters = 200;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            for &o in &offs {
                std::hint::black_box(idx.to_linecol(o));
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!("[perf] LineIndex.to_linecol x200 on 220KB: {ms:.2} ms/iter");
    }

    /// Micro-isolation of the wrap fast paths: (1) short ASCII messages hit
    /// the `len <= max_width` guard without a grapheme walk; (2) long
    /// printable-ASCII prose exercises `ascii_break_opportunities`'s `memchr`
    /// space scan.  Run: `cargo test perf_wrap_optimal -- --nocapture`.
    #[test]
    #[ignore = "perf harness: cargo test perf_ -- --ignored --nocapture"]
    fn perf_wrap_optimal() {
        // (1) Short ASCII: the len guard makes this ~O(1) per call.
        let short_msgs: Vec<String> = (0..200)
            .map(|i| format!("error code E{i:03} in module mod_{i}"))
            .collect();
        for _ in 0..2 {
            for m in &short_msgs {
                std::hint::black_box(wrap::wrap_optimal(m, 100, 4));
            }
        }
        let iters = 1000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            for m in &short_msgs {
                std::hint::black_box(wrap::wrap_optimal(m, 100, 4));
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!("[perf] wrap_optimal short ASCII x200: {ms:.4} ms/iter");

        // (2) Long prose: ~80 words repeated, wraps to several lines,
        // exercises the ascii_break_opportunities memchr space scan.
        let long_prose = "the quick brown fox jumps over the lazy dog and then \
            runs through the forest looking for a place to sleep but finds only \
            rocks and trees and a small stream that flows down the mountain side \
            into a valley where the wind blows cold and the leaves rustle loudly \
            while a distant owl hoots twice before falling silent again forever"
            .repeat(4);
        for _ in 0..2 {
            std::hint::black_box(wrap::wrap_optimal(&long_prose, 60, 4));
        }
        let iters = 2000;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            std::hint::black_box(wrap::wrap_optimal(&long_prose, 60, 4));
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "[perf] wrap_optimal long prose ({} bytes): {ms:.4} ms/iter",
            long_prose.len()
        );
    }

    #[test]
    fn multispan_push_dedup_and_sort() {
        let f1 = FileId::from_raw(1);
        let f2 = FileId::from_raw(2);
        let s_a = Span::new(f1, 10, 20);
        let s_b = Span::new(f1, 30, 40);
        let s_c = Span::new(f2, 0, 5);
        let s_d = Span::new(f1, 0, 4);

        let mut ms = MultiSpan::new(s_b);
        ms.push(s_a);
        ms.push(s_c);
        ms.push(s_d);
        ms.push(s_a);
        ms.push(s_b);
        ms.push(s_c);

        assert_eq!(ms.primary().as_slice(), &[s_d, s_a, s_b, s_c]);
    }

    /// `MultiSpan::push` keeps the sorted+dedup invariant for interleaved
    /// traffic: descending pushes (binary-insert path), a duplicate landing
    /// in the middle, and an insertion between two existing entries.
    #[test]
    fn multispan_push_reverse_middle_and_dup() {
        let f1 = FileId::from_raw(1);
        let s_a = Span::new(f1, 10, 20);
        let s_mid = Span::new(f1, 20, 25);
        let s_b = Span::new(f1, 30, 40);
        let s_c = Span::new(f1, 50, 60);

        let mut ms = MultiSpan::new(s_c);
        // `push` appends and marks the vector dirty; the deferred sort+dedup on
        // the next read is what produces the observable order.  (The old
        // comments here described a binary-insert implementation.)
        ms.push(s_b); // out of order → appended, sort deferred
        ms.push(s_a);
        ms.push(s_b); // duplicate → merged by the deferred dedup
        ms.push(s_mid);
        ms.push(s_c); // duplicate of the tail-most element (pos 0 after sort)

        assert_eq!(ms.primary().as_slice(), &[s_a, s_mid, s_b, s_c]);
    }

    /// Structural guard for the attribute-miswiring family.
    ///
    /// A test function whose `#[test]` slid onto its neighbour still *compiles*: it
    /// simply never runs and the suite stays green.  Three such sites existed in this
    /// subsystem (`augment_spans_survive_a_later_humanize`, `push_u32_matches_push_uint`,
    /// `related_errors_with_a_label_round_trip`), which is a comment-proof failure
    /// mode — so it gets a mechanical guard instead of another comment:
    ///
    /// * every `fn` at test-module indentation must carry exactly one `#[test]`, or
    /// * be referenced elsewhere in the same file (a helper: `render(...)`, `span(..)`)
    ///   — an *orphaned* test body is referenced nowhere, which is exactly what makes
    ///   it invisible.
    ///
    /// Two `#[test]` lines on one function is the same accident's other half and is
    /// rejected too.
    ///
    /// The scan is a **textual heuristic**, not a parser: braces or `mod` lines inside raw
    /// strings/string literals can corrupt its depth tracking.  It errs conservative (scans less),
    /// so a false positive costs a puzzled reader, never a silently missed test.
    #[test]
    fn every_test_module_fn_is_collected() {
        /// Ranges of every module that *directly* contains a `#[test]`.
        ///
        /// This used to match the literal `"mod tests {"`, so `mod humanizer_differential_tests`
        /// (`kind.rs`), `mod coalescing_probe_tests` (`sink.rs`) and `mod perf_probes`
        /// (`render.rs`) escaped the guard entirely — and `kind.rs`'s differential suite is
        /// exactly where the cross-path drift this guard protects against lives.  A module counts
        /// only when the `#[test]` is at **its own** brace depth 1, so a production module that
        /// merely nests a test module is not pulled in (which would expose its private helpers to
        /// the orphan scan).
        fn test_module_ranges(text: &str) -> Vec<std::ops::Range<usize>> {
            let bytes = text.as_bytes();
            let mut out = Vec::new();
            let mut line_start = 0usize;
            while line_start < text.len() {
                let line_end = text[line_start..]
                    .find('\n')
                    .map_or(text.len(), |r| line_start + r);
                let raw = &text[line_start..line_end];
                let trimmed = raw.trim_start();
                if let Some(rest) = trimmed.strip_prefix("mod ")
                    && let Some(name) = rest.split(['{', ';']).next().map(str::trim)
                    && !name.is_empty()
                    && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    && let Some(rel) = raw.find('{')
                {
                    let open = line_start + rel;
                    let mut depth = 0usize;
                    let mut has_test = false;
                    let mut end = text.len();
                    let mut i = open;
                    while i < bytes.len() {
                        match bytes[i] {
                            b'{' => depth += 1,
                            b'}' => {
                                depth -= 1;
                                if depth == 0 {
                                    end = i;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        // Depth 1 is the module's own body; a nested `mod` takes its `#[test]`s
                        // to depth ≥ 2.
                        if depth == 1 && bytes[i..].starts_with(b"#[test]") {
                            has_test = true;
                        }
                        i += 1;
                    }
                    if has_test {
                        let at = line_start + (raw.len() - trimmed.len());
                        out.push(at..end);
                        line_start = end.max(at + 1);
                        continue;
                    }
                }
                line_start = line_end + 1;
            }
            out
        }

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/diagnostics");
        let mut files = vec![root.join("mod.rs")];
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in entries.flatten() {
                let path = e.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|x| x == "rs") && path != files[0] {
                    files.push(path);
                }
            }
        }
        files.sort();

        let mut offenders: Vec<String> = Vec::new();
        for path in &files {
            let Ok(text) = std::fs::read_to_string(path) else {
                continue;
            };
            let name = path
                .strip_prefix(&root)
                .unwrap_or(path)
                .display()
                .to_string();
            let ranges = test_module_ranges(&text);
            if ranges.is_empty() {
                continue;
            }
            // Uses are counted over the *test* code only.  Counting over the whole file
            // inflated both sides with production identifiers of the same name — a helper
            // called `render`, `span` or `wrap` was reported as "used" because production
            // code elsewhere in the file contains `render(`/`fn span(`, which is exactly
            // the false negative that matters for the most likely helper names.
            let test_code: String = ranges.iter().map(|r| &text[r.clone()]).collect();
            let lines: Vec<&str> = text.lines().collect();
            let mut offset = 0usize;
            for (lineno, line) in lines.iter().enumerate() {
                let line_start = offset;
                offset += line.len() + 1;
                if !ranges.iter().any(|r| r.contains(&line_start)) {
                    continue;
                }
                let Some(rest) = line.strip_prefix("    fn ") else {
                    continue;
                };
                let Some(fname) = rest.split(['(', '<']).next() else {
                    continue;
                };
                if fname.is_empty() {
                    continue;
                }
                // Attribute stack: walk back over attributes and doc comments.
                let mut attrs: Vec<&str> = Vec::new();
                let mut k = lineno;
                while k > 0 {
                    k -= 1;
                    let prev = lines[k].trim();
                    if prev.starts_with("///") || prev.starts_with("//") || prev.starts_with("#[") {
                        attrs.push(prev);
                    } else {
                        break;
                    }
                }
                let tests = attrs.iter().filter(|a| a.starts_with("#[test]")).count();
                if tests > 1 {
                    offenders.push(format!(
                        "{name}:{}: `{fname}` carries {tests} `#[test]` attributes",
                        lineno + 1
                    ));
                    continue;
                }
                if tests == 0 {
                    // A helper must be *used*; an orphaned test body is not.
                    // Count *uses*: occurrences of `name(` that are not the
                    // definition itself.  A generic helper defines as
                    // `fn name<'a>(` — which `name(` does not match — so the
                    // subtraction is what keeps legit helpers out of the report.
                    // A bare `matches("{fname}(")` counted `span_lines(` as a call to
                    // `span`, so a helper whose name is a *prefix* of a sibling could hide
                    // a true orphan — the exact failure this guard exists to catch.
                    let needle = format!("{fname}(");
                    let calls = test_code
                        .match_indices(&needle)
                        .filter(|(at, _)| {
                            *at == 0 || {
                                let prev = test_code.as_bytes()[at - 1];
                                !prev.is_ascii_alphanumeric() && prev != b'_'
                            }
                        })
                        .count();
                    // A function passed as a **value** (`.map(label_key)`,
                    // `.map(label_key, other)`) has no `(` after the name, so the call count
                    // alone reported it as an orphan once this guard started covering modules
                    // that use that idiom.  Count whole-word references in value position;
                    // calls are still counted above, and the definition is subtracted below.
                    let bytes = test_code.as_bytes();
                    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
                    let bare_refs = test_code
                        .match_indices(fname)
                        .filter(|(at, _)| {
                            let after = at + fname.len();
                            let prev_ok = *at == 0 || !ident(bytes[at - 1]);
                            let next = bytes.get(after).copied();
                            let next_ok = next.is_none_or(|b| !ident(b));
                            prev_ok && next_ok && matches!(next, Some(b')') | Some(b','))
                        })
                        .count();
                    let defined = test_code.matches(&format!("fn {fname}(")).count();
                    if calls + bare_refs <= defined {
                        offenders.push(format!(
                            "{name}:{}: `{fname}` has no `#[test]` and is never called — an \
                             orphaned test body (its attribute slid onto a neighbour)",
                            lineno + 1
                        ));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "test-attribute wiring is broken:\n{}",
            offenders.join("\n")
        );
    }

    /// Interleaved `push`/`primary_ref` must stay exact and must not re-sort more
    /// than once per dirty stretch (this pins the analysis recorded on
    /// `MultiSpan::push`: the cache is only consulted while `dirty`, so one sort
    /// serves every read until the next real push).
    #[test]
    fn multispan_push_read_interleaving_keeps_the_view_exact() {
        let f = FileId::DUMMY;
        let mut ms = MultiSpan::new(Span::new(f, 5, 6));
        // A descending push makes the inline vector unsorted.
        ms.push(Span::new(f, 1, 2));
        assert_eq!(
            ms.primary_ref().as_ref(),
            &[Span::new(f, 1, 2), Span::new(f, 5, 6)],
            "the dirty read must sort"
        );
        // Repeated reads are cache hits and identical.
        for _ in 0..4 {
            assert_eq!(
                ms.primary_ref().as_ref(),
                &[Span::new(f, 1, 2), Span::new(f, 5, 6)]
            );
        }
        // A duplicate tail push changes nothing, including the sorted view.
        ms.push(Span::new(f, 5, 6));
        assert_eq!(
            ms.primary_ref().as_ref(),
            &[Span::new(f, 1, 2), Span::new(f, 5, 6)],
            "an idempotent push must not dirty the view"
        );
        // A new ascending element joins the view in order.
        ms.push(Span::new(f, 9, 10));
        assert_eq!(
            ms.primary_ref().as_ref(),
            &[Span::new(f, 1, 2), Span::new(f, 5, 6), Span::new(f, 9, 10)]
        );
        // And a descending one is re-sorted, not appended.
        ms.push(Span::new(f, 3, 4));
        assert_eq!(
            ms.primary_ref().as_ref(),
            &[
                Span::new(f, 1, 2),
                Span::new(f, 3, 4),
                Span::new(f, 5, 6),
                Span::new(f, 9, 10)
            ]
        );
    }

    /// `augment` copies the other diagnostic's spans and sets `spans_user_set`, so a
    /// *later* `humanize()` must not replace them with kind-derived spans — even when
    /// `other`'s spans were themselves kind-derived.  Deliberate adorn semantics, and
    /// exactly the shape of the past `spans_user_set` regressions, so pin it.
    ///
    /// The `#[test]` here had slid onto the neighbouring function during an edit, so
    /// this pin never ran (`every_test_module_fn_is_collected` below now catches that
    /// family structurally).
    #[test]
    fn augment_spans_survive_a_later_humanize() {
        let span = |s: u32, e: u32| Span::new(FileId::DUMMY, s, e);
        let mut other =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "int".into(),
                found: "string".into(),
                span: span(7, 9),
                found_span: None,
                reason: None,
                context: None,
            });
        other.humanize();
        assert_eq!(other.spans().first(), Some(span(7, 9)));

        // Target has no spans at all, so `augment` takes the anchor.
        let mut target = Diagnostic::error("composed");
        target.augment(&other);
        assert_eq!(target.spans().first(), Some(span(7, 9)));

        // A later humanize on the target must not overwrite the augmented span
        // (the target has no kind, so it would have nothing to derive from — the
        // meaningful case is a *kind-built* target).
        let mut kind_target =
            Diagnostic::error_kind(crate::diagnostics::kind::DiagnosticKind::TypeMismatch {
                expected: "bool".into(),
                found: "int".into(),
                span: span(100, 104),
                found_span: None,
                reason: None,
                context: None,
            });
        kind_target.augment(&other);
        assert_eq!(
            kind_target.spans().first(),
            Some(span(7, 9)),
            "augment must win over the kind's own span"
        );
        kind_target.humanize();
        assert_eq!(
            kind_target.spans().first(),
            Some(span(7, 9)),
            "humanize must not re-derive over user/augmented spans"
        );
    }

    /// The dedup key deliberately **excludes the label kind**: two labels on the same
    /// span with the same text are one annotation even when one is primary and one
    /// secondary.  That rule's only consumer is `augment`'s label merge, and both
    /// augment tests above compare labels of the *same* kind — so a "fix" that added
    /// `kind` to `Label::dedup_key` would pass the entire suite.  Pinned here.
    #[test]
    fn augment_dedups_across_label_kinds() {
        let span = Span::new(FileId::DUMMY, 1, 3);
        let mut target = Diagnostic::error("target").with_label(span, "same text");
        let other = Diagnostic::error("other").with_secondary_label(span, "same text");
        target.augment(&other);
        assert_eq!(
            target.labels().len(),
            1,
            "a primary and a secondary label on the same span with the same text must \
             collapse: {:?}",
            target
                .labels()
                .iter()
                .map(|l| &l.message)
                .collect::<Vec<_>>()
        );
    }

    /// `Diagnostic::augment` merges labels without duplicating a `(span, message)`
    /// pair — on both the small allocation-free scan and the keyed-set path used when
    /// the target already carries many labels — and a label duplicated *inside*
    /// `other` is added only once.
    #[test]
    fn augment_dedups_labels_on_both_paths() {
        for n in [2usize, 20] {
            // n = 2 exercises the scan; n = 20 the keyed-set branch.
            let mut target = Diagnostic::error("target");
            let mut other = Diagnostic::error("other");
            for i in 0..n {
                let s = Span::new(FileId::DUMMY, (i * 4) as u32, (i * 4 + 2) as u32);
                target = target.with_secondary_label(s, format!("m{i}"));
                other = other.with_secondary_label(s, format!("m{i}"));
            }
            let dup = Span::new(FileId::DUMMY, 1000, 1002);
            other = other.with_secondary_label(dup, "dup");
            other = other.with_secondary_label(dup, "dup"); // duplicate within `other`
            let fresh = Span::new(FileId::DUMMY, 2000, 2002);
            other = other.with_secondary_label(fresh, "fresh");

            let before = target.labels.len();
            target.augment(&other);
            assert_eq!(
                target.labels.len(),
                before + 2,
                "n={n}: only `dup` (once) and `fresh` should be added"
            );
        }
    }

    /// `augment` with a small `self` and a large `other` must take the
    /// keyed-set path.  A threshold that only guards `self.labels.len()`
    /// would route this to the scan path, chaining the growing `to_add`
    /// on every iteration — O(|other|²) string comparisons.  This locks
    /// the both-sides threshold: the merge must stay linear and dedup
    /// correctly regardless of which side is large.
    #[test]
    fn augment_small_self_large_other_takes_keyed_path() {
        let mut target = Diagnostic::error("target");
        let s0 = Span::new(FileId::DUMMY, 0, 2);
        target = target.with_secondary_label(s0, "self0");

        let mut other = Diagnostic::error("other");
        let n = 500;
        for i in 0..n {
            let s = Span::new(FileId::DUMMY, (i * 4 + 100) as u32, (i * 4 + 102) as u32);
            other = other.with_secondary_label(s, format!("m{i}"));
        }

        target.augment(&other);
        // `self0` plus all `n` distinct labels from `other`.
        assert_eq!(target.labels.len(), 1 + n);
    }

    /// The `--explain` body format: two spaces **or** one tab means code.
    /// A tab-indented example used to fall through to the prose path (wrapped
    /// and highlighted as text), and nothing caught it because every registered
    /// body happens to use spaces.
    #[test]
    fn explain_code_line_detection_accepts_both_indentations() {
        assert!(explain_line_is_code("  let x = 1;"));
        assert!(explain_line_is_code("\tlet x = 1;"));
        assert!(explain_line_is_code("\t  nested();"));
        // Prose, blank, and whitespace-only lines are not code.
        assert!(!explain_line_is_code("plain prose"));
        assert!(!explain_line_is_code(""));
        assert!(!explain_line_is_code("  "));
        assert!(!explain_line_is_code("\t"));
        // A single leading space is prose (the format requires two).
        assert!(!explain_line_is_code(" one space"));
    }

    /// Every code block is preceded by exactly one blank line, and never by
    /// two.
    ///
    /// `prev_blank` was set by the source's blank line and never cleared, so
    /// only the *first* block after any blank ever got a separator: with a body
    /// shaped `prose / "" / code / prose / code` the second code block was
    /// glued to the preceding prose line.  No registered body has that shape,
    /// which is why the bug survived — hence the synthetic body here, exercised
    /// through the extracted boundary rather than through a registry entry.
    #[test]
    fn every_code_block_is_preceded_by_exactly_one_blank_line() {
        let body = "prose one\n\n  code one\nprose two\n  code two\n";
        let mut out = String::new();
        push_explain_body(&mut out, body, false, term::ColorDepth::Sixteen, 80, 4);
        assert_eq!(
            out, "prose one\n\n    code one\n\nprose two\n\n    code two\n",
            "code blocks must each get exactly one separating blank line"
        );

        // The original double-blank case: a source blank immediately before the
        // block must not be doubled by the opening blank.
        let mut out = String::new();
        push_explain_body(
            &mut out,
            "prose\n\n  code\n",
            false,
            term::ColorDepth::Sixteen,
            80,
            4,
        );
        assert_eq!(out, "prose\n\n    code\n");

        // Back-to-back blocks separated by a source blank keep exactly one blank.
        let mut out = String::new();
        push_explain_body(
            &mut out,
            "  a\n\n  b\n",
            false,
            term::ColorDepth::Sixteen,
            80,
            4,
        );
        assert_eq!(out, "    a\n\n    b\n");
    }

    /// A zero `--width` / `--tab-width` from the CLI must not degenerate the
    /// explain body (one word per line) or divide by zero in the column math.
    #[test]
    fn explain_body_clamps_a_zero_width() {
        let mut out = String::new();
        push_explain_body(
            &mut out,
            "alpha beta gamma\n",
            false,
            term::ColorDepth::Sixteen,
            0,
            0,
        );
        // A zero width clamps to the **model floor** (`clamp_layout`'s `GlyphRenderer::MIN_WIDTH`),
        // not to 1: width 1 is precisely the one-word-per-line degenerate shape the model clamp
        // exists to prevent, so clamping to it produced exactly what the bound forbids.  The
        // contract pinned here stays totality — no panic, nothing dropped — plus the model floor.
        let mut one = String::new();
        push_explain_body(
            &mut one,
            "alpha beta gamma\n",
            false,
            term::ColorDepth::Sixteen,
            1,
            1,
        );
        assert_eq!(
            out, one,
            "width 0 and width 1 both clamp to the model floor"
        );
        let joined: String = out.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            joined, "alphabetagamma",
            "clamping must not drop characters: {out:?}"
        );
        assert!(
            out.lines().count() < 3,
            "the model floor must not degenerate to one word per line: {out:?}"
        );
        let mut zero_tab = String::new();
        push_explain_body(
            &mut zero_tab,
            "alpha beta gamma\n",
            false,
            term::ColorDepth::Sixteen,
            0,
            0,
        );
        assert_eq!(zero_tab, one, "tab width 0 clamps to tab width 1");
    }

    #[test]
    fn diagnostic_size_bounded() {
        let sz = std::mem::size_of::<Diagnostic<'static>>();
        let multi = std::mem::size_of::<MultiSpan>();
        let kind = std::mem::size_of::<DiagnosticKind<'static>>();
        println!(
            "[size] Diagnostic={sz}  MultiSpan={multi}  DiagnosticKind={kind}  \
             Box<DiagnosticKind>={}  Subdiag={}  RelatedError={}",
            std::mem::size_of::<Option<std::sync::Arc<DiagnosticKind<'static>>>>(),
            std::mem::size_of::<Subdiag<'static>>(),
            std::mem::size_of::<RelatedError<'static>>()
        );
        assert!(sz <= 416, "Diagnostic grew to {sz} bytes");
        // 416 = the historical 384-byte bound + 16 B for `MultiSpan`'s
        // sorted-view cache (`OnceLock<Box<[Span]>>`, added so a dirty
        // `MultiSpan` sorts once per dirty epoch instead of on every
        // `primary()` read) + 8 B of padding for the `kind_derived_labels`
        // bookkeeping boundary (now a two-variant enum, 4 bytes of payload + tag)
        // that makes `humanize` preserve user labels.
    }

    #[test]
    fn stable_id_cache_reflects_hashed_field_mutations() {
        let base = Diagnostic::error("boom")
            .with_code_str(ErrCode::E030)
            .with_span(Span::new(FileId::DUMMY, 0, 5));
        let base_id = base.stable_id();
        assert_eq!(base.stable_id(), base_id);

        let new_code = base.clone().with_code_str(ErrCode::E031);
        assert_ne!(new_code.stable_id(), base_id);

        let new_span = base.clone().with_span(Span::new(FileId::DUMMY, 20, 25));
        assert_ne!(new_span.stable_id(), base_id);

        let mut empty = Diagnostic::error("boom");
        let empty_id = empty.stable_id();
        empty.augment(&base);
        assert_ne!(empty.stable_id(), empty_id);

        let mut d = base.clone();
        d.set_level(DiagnosticLevel::Warning);
        d.set_source("ignored");
        // `stable_id` hashes the file NAME, so a rename must invalidate
        // the cache and yield a new id (the old code returned the stale id,
        // reintroducing cross-file collisions).
        let before_rename = d.stable_id();
        d.set_file_name("ignored.ps");
        assert_ne!(d.stable_id(), before_rename);
        assert_ne!(d.stable_id(), base_id);

        // `with_kind` changes the eventual (humanized) message, so a cached
        // id computed before it must be invalidated, not returned stale.
        let kind_a = DiagnosticKind::NameNotFound {
            name: std::borrow::Cow::Borrowed("a"),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec![],
        };
        let kind_b = DiagnosticKind::NameNotFound {
            name: std::borrow::Cow::Borrowed("b"),
            span: Span::new(FileId::DUMMY, 0, 1),
            suggestions: smallvec![],
        };
        let mut d = base.clone().with_kind(kind_a);
        d.humanize();
        let id_a = d.stable_id();
        // `with_kind` invalidates the cache; the id only changes once the new
        // kind is materialized, which is what `humanize` does.
        d = d.with_kind(kind_b);
        d.humanize();
        assert_ne!(d.stable_id(), id_a);
    }

    /// The direct-address neighbourhood enumeration must produce the same
    /// top-3 as the full table scan for: every valid registry code (distance
    /// 0), single-edit typos of them, the corner codes E000/E999/W000/W999,
    /// cross-prefix typos, 5-digit insertions, and unrelated noise.
    #[test]
    fn suggest_code_direct_matches_scan() {
        let table_codes: Vec<&str> = crate::diagnostics::error_code::CODE_TABLE
            .iter()
            .map(|e| e.code)
            .collect();
        let mut inputs: Vec<String> = table_codes.iter().map(|c| c.to_string()).collect();
        // Lowercase spellings, corners, cross-prefix, insertions, noise.
        for c in table_codes.iter().step_by(17) {
            inputs.push(c.to_ascii_lowercase());
        }
        for c in ["E000", "E999", "W000", "W999", "E0000", "W1234", "E12345"] {
            inputs.push(c.to_string());
        }
        // Digit-corrupted typos of a sample of codes (all four lanes, plus
        // transpositions) and non-shaped noise.
        for c in table_codes.iter().step_by(5) {
            let b = c.as_bytes();
            for lane in 1..4 {
                for d in b'0'..=b'9' {
                    if d != b[lane] {
                        let mut t = b.to_vec();
                        t[lane] = d;
                        inputs.push(String::from_utf8(t).unwrap());
                    }
                }
            }
            let mut t = b.to_vec();
            t.swap(1, 2);
            inputs.push(String::from_utf8(t).unwrap());
        }
        inputs.push("????".into());
        inputs.push("E".into());
        inputs.push("ERR0123".into());
        // 3-char shaped needles (the missing-digit typo): every one-deletion form of a sample
        // of codes, so the new insertion enumeration is differentially pinned against the scan.
        for c in table_codes.iter().step_by(7) {
            for skip in 1..4 {
                let t: String = c
                    .char_indices()
                    .filter(|(i, _)| *i != skip)
                    .map(|(_, ch)| ch)
                    .collect();
                inputs.push(t);
            }
        }
        for c in ["E03", "W99", "E00", "W12"] {
            inputs.push(c.to_string());
        }
        for input in &inputs {
            // The scan reference needs the same uppercased needle.
            let mut needle = input.as_str().to_owned();
            needle.make_ascii_uppercase();
            let needle_len = needle.chars().count();
            let max_dist = std::cmp::max(1, needle_len / 3);
            let direct = suggest_top3_direct(&needle);
            let scan = suggest_top3_scan(&needle, max_dist, needle_len);
            assert_eq!(
                direct.as_slice(),
                scan.as_slice(),
                "input {input:?} (needle {needle:?})"
            );
        }
    }

    /// Plain (`use_color == false`) explain output for an unknown/typo'd code
    /// must contain no ANSI escapes — `suggest_code` used to hard-code its
    /// `\x1b[1;34m` help label into both color modes.
    #[test]
    fn plain_explain_of_unknown_code_has_no_ansi() {
        assert!(!suggest_code("E031", false).contains('\x1b'));
        assert!(suggest_code("E031", true).contains('\x1b'));
        for code in ["zzz", "E03", "????"] {
            let out = explain_error_code(code, false);
            assert!(!out.contains('\x1b'), "plain explain of {code}: {out:?}");
        }
    }

    /// The multiline scanner's tab/newline masks are raw (`x ^ TAB` style), so they alias the
    /// UTF-8 continuation bytes `0x89`/`0x8A`/`0x8D` (second bytes of `ĉ`, `Ċ`, `č`).  That is
    /// safe only because they are consumed inside `lt20 & !tab & !nl` and `lt20` excludes high
    /// lanes; the flatten scanner reads `breaks` outside that conjunction, so it carries the
    /// explicit `& !xh`.  This pin is what fails if a refactor moves a `breaks` read out of
    /// `lt20` in the multiline scanner.
    #[test]
    fn multiline_tab_masks_are_safe_only_inside_the_lt20_conjunction() {
        for c in ['\u{0109}', '\u{010A}', '\u{010D}'] {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let scan = super::scan_terminal_control_flags_multiline(s.as_bytes());
            assert!(scan.has_high, "U+{:04X}: high byte must be seen", c as u32);
            assert!(
                !scan.dirty,
                "U+{:04X}: a continuation byte aliasing TAB/NL/CR was reported dirty",
                c as u32
            );
            let flat = super::scan_terminal_control_flags_flatten(s.as_bytes());
            assert_eq!(
                flat.first_break, None,
                "U+{:04X}: a continuation byte was reported as a break",
                c as u32
            );
        }
        // The real layout bytes still work (the conjunction did not disable detection).
        let scan = super::scan_terminal_control_flags_multiline(b"a\tb\nc");
        assert!(!scan.dirty, "tab/newline are layout bytes, not dirt");
        let scan = super::scan_terminal_control_flags_multiline(b"a\rb");
        assert!(scan.dirty, "CR is dirt for the multiline scanner");
        let flat = super::scan_terminal_control_flags_flatten(b"a\tb");
        assert_eq!(flat.first_break, Some(1));
    }

    /// The ASCII dirty path (proved `!has_high`) must agree with the char-based replacement it
    /// replaced: exhaustive single-byte sweep plus control-dense strings.
    #[test]
    fn ascii_dirty_sanitize_matches_the_char_oracle() {
        let oracle = |s: &str| -> String {
            s.chars()
                .map(|c| if c.is_control() { '\u{FFFD}' } else { c })
                .collect()
        };
        for b in 0u8..0x80 {
            let s = char::from(b).to_string();
            assert_eq!(&*sanitize_for_terminal(&s), oracle(&s), "byte {b:#04x}");
        }
        for s in ["a\x07b", "\x01\x02", "del\x7f", "\x00end", "plain", ""] {
            assert_eq!(&*sanitize_for_terminal(s), oracle(s), "{s:?}");
        }
    }

    /// `sanitize_filename` composes `sanitize_for_terminal`, which already
    /// removes bidi overrides/isolates.  Pin that composed contract: the
    /// (removed) second filter in `sanitize_filename` was unreachable, so
    /// this test is the guard if `sanitize_for_terminal` ever weakens.
    #[test]
    fn sanitize_filename_removes_bidi_overrides() {
        let spoof = "evil.code\u{202E}exe";
        assert_eq!(&*sanitize_filename(spoof), "evil.codeexe");
        // Controls are replaced by the same composed pass.
        assert_eq!(&*sanitize_filename("a\x07b"), "a\u{FFFD}b");
        // Clean ASCII stays borrowed (no extra scan cost).
        assert!(matches!(sanitize_filename("src/main.rs"), Cow::Borrowed(_)));
    }

    /// Bidi overrides/isolates must not survive any terminal sanitizer: they
    /// are invisible, so the control scans cannot see them (`evil.code\u{202E}exe`
    /// used to leak through with a spoofed extension).
    #[test]
    fn sanitizers_strip_bidi_overrides_and_isolates() {
        let spoof = "evil.code\u{202E}exe";
        for out in [
            sanitize_for_terminal(spoof).to_string(),
            sanitize_for_terminal_multiline(spoof).to_string(),
            sanitize_for_terminal_flatten(spoof).to_string(),
        ] {
            assert_eq!(out, "evil.codeexe", "spoof survived: {out:?}");
            assert!(!out.contains('\u{202E}'));
        }
        // Isolates (U+2066–U+2069) are removed too.
        let isolates = "a\u{2066}b\u{2067}c\u{2068}d\u{2069}e";
        let out = sanitize_for_terminal(isolates);
        assert_eq!(&*out, "abcde");
        // i18n text without bidi/controls still borrows.  Neither string contains
        // a `0xE2` byte, so both now skip the bidi `memchr` entirely — the gate the
        // comment on each sanitizer claims.
        let clean = "тип: тип（中文）";
        assert!(matches!(sanitize_for_terminal(clean), Cow::Borrowed(_)));
        assert!(matches!(
            sanitize_for_terminal_multiline(clean),
            Cow::Borrowed(_)
        ));
        // U+061C ARABIC LETTER MARK is `D8 9C`, not an `E2`-lead sequence: the gate must cover the
        // `0xD8` lead too, or the mark ships verbatim into ANSI output (it has no `0xE2` byte, so
        // the old `has_e2` gate never ran the probe).  Position 0, a SWAR chunk boundary (7 ASCII
        // bytes put `D8` at 7 and `9C` at 8), and a control neighbour all exercise the byte scan.
        for (label, spoof) in [
            ("start", "\u{061C}evil.exe"),
            ("chunk-boundary", "abcdefg\u{061C}gh"),
            ("near-control", "a\x07\u{061C}b"),
        ] {
            for out in [
                sanitize_for_terminal(spoof).to_string(),
                sanitize_for_terminal_multiline(spoof).to_string(),
                sanitize_for_terminal_flatten(spoof).to_string(),
                sanitize_filename(spoof).to_string(),
            ] {
                assert!(
                    !out.contains('\u{061C}')
                        && !out.as_bytes().windows(2).any(|w| w == [0xD8, 0x9C]),
                    "{label}: U+061C survived sanitization: {out:?}"
                );
            }
        }
        assert_eq!(&*sanitize_for_terminal("a\u{061C}b"), "ab");
        assert_eq!(&*sanitize_filename("a\u{061C}b"), "ab");
        // `0xE2` present (em dash, U+2014) but no bidi override: the probe runs, finds nothing, and
        // the string still borrows.  This distinguishes the widened gate from `has_high`, which
        // would make the CJK string above pay the `memchr`.
        let em_dash = "a\u{2014}b";
        assert!(matches!(sanitize_for_terminal(em_dash), Cow::Borrowed(_)));
        assert!(matches!(
            sanitize_for_terminal_multiline(em_dash),
            Cow::Borrowed(_)
        ));
        assert!(matches!(
            sanitize_for_terminal_flatten(em_dash),
            Cow::Borrowed(_)
        ));
        // Layout controls survive their respective sanitizers alongside
        // bidi removal.
        let mixed = "a\u{202E}b\nc\td";
        assert_eq!(&*sanitize_for_terminal_multiline(mixed), "ab\nc\td");
        let mixed_cr = "a\u{202E}b\nc\rd";
        assert_eq!(&*sanitize_for_terminal_flatten(mixed_cr), "ab\nc\rd");
    }

    /// The flatten scanner excludes `\t`/`\n`/`\r` from the dirty set, so a
    /// multi-line message with no other controls stays `Cow::Borrowed` — and
    /// the SWAR flags must agree with the scalar predicate over random
    /// tab/newline/CR-heavy slices.
    #[test]
    fn flatten_scan_borrows_layout_only_controls() {
        for s in ["a\nb\rc\td", "\n\r\t", "line one\nline two\r\n\tthree"] {
            assert!(matches!(sanitize_for_terminal_flatten(s), Cow::Borrowed(_)));
        }
        // Still replaced: DEL, VT, ESC, C1.
        for s in ["a\x7Fb", "a\x0Bb", "a\x1Bb", "a\u{0085}b"] {
            assert!(matches!(sanitize_for_terminal_flatten(s), Cow::Owned(_)));
        }
        // Regression: C1 in the SIMD/SWAR body (not just the scalar tail).
        // The u64 kernel previously XORed with 0x02 instead of 0xC2, so a
        // long string whose only control was C1 borrowed unsanitized.
        for pad in 0..32 {
            let s = format!("{}a\u{0085}bcdefghijklmnopqrstuvwxyz", "x".repeat(pad));
            assert!(has_c1_sequence(s.as_bytes()), "pad {pad}");
            assert!(
                scan_terminal_control_flags(s.as_bytes()).has_c1,
                "pad {pad}"
            );
            assert!(matches!(sanitize_for_terminal(&s), Cow::Owned(_)));
        }
        // Non-ASCII without C1 must not falsely report C1.
        let clean = format!("{}é", "x".repeat(64));
        assert!(!scan_terminal_control_flags(clean.as_bytes()).has_c1);
        assert!(matches!(sanitize_for_terminal(&clean), Cow::Borrowed(_)));
        let reference = |s: &[u8]| {
            s.iter()
                .any(|&b| (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r') || b == 0x7F)
        };
        // Poison bytes that previously aliased tab/nl/cr in the SWAR mask:
        // U+0089/U+008A/U+008D are 2-byte UTF-8 and must not report a break.
        for s in ["CAFÉ", "ĉ", "‽"] {
            assert_eq!(
                scan_terminal_control_flags_flatten(s.as_bytes()).first_break,
                None,
                "{s:?}"
            );
            assert!(matches!(
                sanitize_for_terminal_flatten_with_break(s),
                (Cow::Borrowed(_), None)
            ));
        }
        // Owned path: break offset is in the sanitized string, after U+FFFD
        // growth. "a\x07b\tc" → "a�b\tc", tab at byte 5.
        let (owned, break_at) = sanitize_for_terminal_flatten_with_break("a\x07b\tc");
        assert!(matches!(owned, Cow::Owned(_)));
        assert_eq!(break_at, owned.find('\t'));
        let mut seed: u64 = 0xDEAD_BEEF_CAFE_0001;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(7);
            seed
        };
        for _ in 0..10_000 {
            let len = (next() % 48) as usize;
            let bytes: Vec<u8> = (0..len)
                .map(|_| {
                    let r = next() & 0xFF;
                    if r < 180 {
                        [b'\t', b'\n', b'\r'][(next() % 3) as usize]
                    } else {
                        r as u8
                    }
                })
                .collect();
            let scan = scan_terminal_control_flags_flatten(&bytes);
            let ControlScan {
                dirty,
                first_break: break_at,
                ..
            } = scan;
            assert_eq!(dirty, reference(&bytes), "{bytes:?}");
            let want_break = bytes
                .iter()
                .position(|&b| matches!(b, b'\t' | b'\n' | b'\r'));
            assert_eq!(break_at, want_break, "{bytes:?}");
        }
    }

    /// `has_bidi_lead` must be *exactly* "contains `0xE2` or `0xD8`", not a
    /// coarse superset: a false positive smuggles a full `memchr2(0xE2, 0xD8)`
    /// probe onto every CJK/Cyrillic/accented string, and a false negative skips
    /// a real bidi override.  The old inverted `haszero` in `eq_byte_lanes`
    /// flagged almost every continuation byte — the flag degenerated into
    /// `has_high` while every consumer test still passed, because the consumers
    /// gate an *exact* probe.
    #[test]
    fn has_bidi_lead_is_exactly_the_e2_or_d8_byte_set() {
        let exact = |bytes: &[u8]| bytes.iter().any(|&b| b == 0xE2 || b == 0xD8);
        let check = |s: &str, tag: &str| {
            let bytes = s.as_bytes();
            let want = exact(bytes);
            assert_eq!(
                scan_terminal_control_flags(bytes).has_bidi_lead,
                want,
                "flat {tag}: {s:?}"
            );
            assert_eq!(
                scan_terminal_control_flags_multiline(bytes).has_bidi_lead,
                want,
                "multiline {tag}: {s:?}"
            );
            assert_eq!(
                scan_terminal_control_flags_flatten(bytes).has_bidi_lead,
                want,
                "flatten {tag}: {s:?}"
            );
        };
        for f in [
            "",
            "plain ascii",
            "CAFÉ",
            "ĉ",
            "日本語",
            "Кириллица",
            "‽",
            "→",
            "a\u{202E}b",
            "a\u{2066}b",
            "\u{061C}",
            "\u{FEFF}",
            "𝕏",
        ] {
            check(f, "fixture");
        }
        // Kernel-body coverage: both the word loop and the scalar tail.
        for pad in [0usize, 1, 7, 8, 31] {
            for f in ["日本語", "Кириллица", "plain", "\u{202E}"] {
                let s = format!("{}{f}", "x".repeat(pad));
                check(&s, "padded");
            }
        }
    }

    /// Alternating pushes and reads: the sorted-view cache must never serve a
    /// stale view, and every `primary()` result stays sorted + deduped.
    #[test]
    fn multispan_push_primary_interleave_stays_sorted() {
        let mut rng: u64 = 0xC0FF_EE00_0000_0001;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(11);
            rng
        };
        let mut ms = MultiSpan::default();
        let mut expect: Vec<Span> = Vec::new();
        for _ in 0..2_000 {
            let start = (next() % 64) as u32;
            let span = Span::new(FileId::DUMMY, start, start + 1 + (next() % 8) as u32);
            if next() & 1 == 0 {
                ms.push(span);
                if !expect.contains(&span) {
                    expect.push(span);
                }
            } else if !expect.is_empty() {
                expect.sort_unstable();
                expect.dedup();
                // `primary()` is contractually sorted + deduped; deduping here
                // would mask a regression in that invariant.
                let got = ms.primary();
                assert_eq!(got.as_slice(), expect.as_slice());
                // `first()` must agree with the sorted view it exposed, and
                // reading it here exercises the dirty-read cache path.
                assert_eq!(ms.first(), expect.first().copied());
                match ms.primary_ref() {
                    Cow::Borrowed(s) => assert_eq!(s, expect.as_slice()),
                    Cow::Owned(s) => assert_eq!(s, expect.as_slice()),
                }
            }
            if next() % 97 == 0 {
                ms.clear();
                expect.clear();
            }
        }
    }

    /// A kind-built diagnostic enriched with `with_label` keeps BOTH the
    /// kind-derived labels and the user label across humanize, and
    /// re-humanizing after a language change does not duplicate either.
    #[test]
    fn humanize_preserves_user_labels_alongside_kind_derived() {
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let user_span = Span::new(FileId::DUMMY, 40, 45);
        let mut diag = Diagnostic::error("placeholder")
            .with_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span: kind_span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_label(user_span, "user context");
        diag.humanize();
        assert_eq!(diag.labels.len(), 2, "kind + user label");
        assert_eq!(diag.labels[0].span, kind_span);
        assert_eq!(diag.labels[1].span, user_span);
        // Re-humanize (latch cleared, same language): no duplication, order
        // stable — the derived block is rebuilt, the user label kept.
        diag.derivation = Derivation::Raw;
        diag.humanize();
        assert_eq!(diag.labels.len(), 2);
        assert_eq!(diag.labels[0].span, kind_span);
        assert_eq!(diag.labels[1].span, user_span);
    }

    /// `labels_mut` is a public mutator, so a label inserted BEFORE the kind-derived block used to
    /// be misclassified on the next re-humanize: the count-based boundary dropped it as "derived"
    /// and re-appended the old derived tail as "user" — silent data loss plus a duplicated label.
    /// Pins the `(span, kind)` reconciliation that replaced the count.
    #[test]
    fn prepended_user_label_survives_rehumanize() {
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let user_span = Span::new(FileId::DUMMY, 40, 45);
        let mut diag = Diagnostic::error("placeholder").with_kind(DiagnosticKind::TypeMismatch {
            expected: Cow::Borrowed("Int<32>"),
            found: Cow::Borrowed("Str"),
            span: kind_span,
            found_span: None,
            reason: None,
            context: None,
        });
        diag.humanize();
        let derived_len = diag.labels.len();
        assert_eq!(
            derived_len, 1,
            "TypeMismatch with no found_span derives one label"
        );
        diag.labels_mut()
            .insert(0, Label::new(user_span, "prepended"));
        diag.derivation = Derivation::Raw;
        diag.humanize();
        assert_eq!(
            diag.labels.len(),
            derived_len + 1,
            "the prepended user label must neither vanish nor duplicate a derived one"
        );
        assert_eq!(diag.labels[0].span, kind_span, "derived block first");
        assert_eq!(
            diag.labels.last().unwrap().span,
            user_span,
            "user label survives the re-derive"
        );
        assert_eq!(diag.kind_derived_labels, LabelBoundary::Exact(derived_len as u32));
    }

    /// The same defect with the insertion INSIDE the derived block (not a prepend, not an
    /// append): positional reasoning splits the derived block and duplicates a real label.
    #[test]
    fn mid_inserted_user_label_survives_rehumanize() {
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let found_span = Span::new(FileId::DUMMY, 10, 13);
        let user_span = Span::new(FileId::DUMMY, 40, 45);
        let mut diag = Diagnostic::error("placeholder").with_kind(DiagnosticKind::TypeMismatch {
            expected: Cow::Borrowed("Int<32>"),
            found: Cow::Borrowed("Str"),
            span: kind_span,
            found_span: Some(found_span),
            reason: None,
            context: None,
        });
        diag.humanize();
        let derived_len = diag.labels.len();
        assert_eq!(derived_len, 2, "primary + secondary derived labels");
        diag.labels_mut().insert(1, Label::new(user_span, "mid"));
        diag.derivation = Derivation::Raw;
        diag.humanize();
        assert_eq!(diag.labels.len(), derived_len + 1);
        assert_eq!(diag.labels[0].span, kind_span);
        assert_eq!(diag.labels[derived_len - 1].span, found_span);
        assert_eq!(diag.labels.last().unwrap().span, user_span);
        assert_eq!(diag.kind_derived_labels, LabelBoundary::Exact(derived_len as u32));
    }

    /// The post-`labels_mut` reconciliation must be **language-invariant**.
    ///
    /// `dedup_key` embeds the *localized* message, so reconciling on it made a language switch
    /// between `labels_mut()` and the next `humanize` keep the old-language derived labels as "user
    /// data" and then append the new language's derived block — the same diagnostic carrying two
    /// languages' labels, silently.  Reconcile on `(span, kind)` instead (identical across
    /// languages); this pins the count across an En → Ru switch after `labels_mut` surgery.
    #[test]
    fn labels_mut_reconciliation_survives_a_language_switch() {
        // Every test that mutates the process-global language holds this lock: an emitter test
        // running in parallel could be mid-batch with `EmitInFlight` armed, and `Lang::set` asserts
        // no emit is in flight.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let mut diag = Diagnostic::error("placeholder").with_kind(DiagnosticKind::TypeMismatch {
            expected: Cow::Borrowed("Int<32>"),
            found: Cow::Borrowed("Str"),
            span: kind_span,
            found_span: Some(Span::new(FileId::DUMMY, 10, 13)),
            reason: None,
            context: None,
        });
        diag.humanize();
        let derived_len = diag.labels.len();
        // Poison the positional boundary exactly as a caller's `labels_mut()` surgery does.
        let _ = diag.labels_mut();
        drop(en);
        let _ru = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::Ru);
        diag.derivation = Derivation::Raw;
        diag.humanize();
        assert_eq!(
            diag.labels.len(),
            derived_len,
            "a language switch after `labels_mut` must re-derive, not append a second-language block"
        );
        assert_eq!(diag.kind_derived_labels, LabelBoundary::Exact(derived_len as u32));
    }

    /// The `humanize` latch is keyed to [`Lang`]: a language change must
    /// re-derive `message`/`labels` from the retained kind, and a kind-less
    /// diagnostic must keep the message a caller set manually no matter how
    /// often the language changes.  Pins the `Derivation` language-mismatch branch
    /// that no other test exercises.
    ///
    /// [`Lang`]: crate::diagnostics::i18n::Lang
    /// The derived view is keyed by `(lang, *_user_set)` — `humanized` plus `humanized_lang` — so the
    /// cost the "cached `Sync` humanized view" finding names (a *second* emitter over one `DiagCtxt`
    /// re-humanizing every diagnostic) is already zero, and only a language **switch** re-derives.
    ///
    /// Pointer identity is the assertion that matters: a re-derive replaces `message` with a freshly
    /// rendered `String`, so an unchanged data pointer proves the Fluent path did not run.  This is the
    /// pin the design record's precondition asked for; the entry now records the outcome.
    /// Chunk stealing must visit **every** diagnostic exactly once: a stolen chunk must never overlap
    /// the chunk another worker is running, and none may be dropped when a worker runs out of work.
    ///
    /// The static partition this replaced could not get either wrong; the claim protocol can, and a
    /// duplicate visit would silently re-humanize (or a miss would leave a diagnostic raw and render an
    /// empty message).  The indices are recorded from several threads — the mutex is the test's, not
    /// the production path's.
    #[test]
    fn chunk_stealing_visits_every_diagnostic_exactly_once() {
        const N: usize = 512;
        let mut diags: Vec<Diagnostic<'_>> =
            (0..N).map(|i| Diagnostic::error(format!("d{i}"))).collect();
        let visited = std::sync::Mutex::new(Vec::with_capacity(N));
        let dropped = crate::diagnostics::humanize_slice_parallel(&mut diags, |_, i| {
            visited.lock().unwrap_or_else(|e| e.into_inner()).push(i);
            true
        });
        assert!(
            !dropped,
            "every diagnostic was kept, so nothing was left un-humanized"
        );
        let mut visited = visited.into_inner().unwrap_or_else(|e| e.into_inner());
        visited.sort_unstable();
        assert_eq!(
            visited,
            (0..N).collect::<Vec<_>>(),
            "every index exactly once: no overlap, no gap"
        );
    }

    #[test]
    fn humanize_view_is_free_within_one_language_and_rederives_on_a_switch() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _lang_guard = acquire_test_lang_lock();
        Lang::set(Lang::En);
        let mut diag = Diagnostic::error_kind(DiagnosticKind::NoSuchField {
            field_name: Cow::Borrowed("width"),
            type_name: Cow::Borrowed("Rect"),
            span: Span::new(FileId::DUMMY, 0, 3),
        });
        diag.humanize();
        assert!(diag.is_humanized());
        assert_eq!(diag.derivation.lang(), Some(Lang::En as u8));
        let first_ptr = diag.message_unchecked().as_ptr();
        let english = diag.message_unchecked().to_owned();
        assert!(!english.is_empty());

        // Same language: the latch returns before any Fluent work, so the materialized view is the
        // very same allocation.  A second emitter over one `DiagCtxt` (stderr + an LSP publish, or one
        // emitter per format) takes exactly this path once per diagnostic, not once per emitter.
        diag.humanize();
        assert_eq!(
            diag.message_unchecked().as_ptr(),
            first_ptr,
            "a same-language humanize must not re-render the view"
        );
        assert_eq!(diag.message_unchecked(), english.as_str());
        assert_eq!(diag.derivation.lang(), Some(Lang::En as u8));

        // A switch re-derives — the message is language-specific, so this is the one case where the
        // view cannot be reused — and the latch follows the new language.
        Lang::set(Lang::Zh);
        diag.humanize();
        assert_eq!(
            diag.derivation.lang(),
            Some(Lang::Zh as u8),
            "the latch must follow the language"
        );
        assert_ne!(
            diag.message_unchecked(),
            english.as_str(),
            "a language switch must re-derive the kind's message"
        );
    }

    /// The one-generation memo behind the cached-view finding: switching **back** consumes the stored
    /// view instead of re-running Fluent, and any user overlay keeps the memo empty so a stored view
    /// can never drop one.
    ///
    /// `superseded` is the observable: it is `Some` exactly while a view is being held for a switch
    /// back, and the restore path `take`s it.  Content alone cannot distinguish a reuse from a
    /// re-render (the forward path reuses the message buffer), which is why the assertion is on the
    /// memo's state rather than on a pointer.
    #[test]
    fn switch_back_reuses_the_view_and_user_overlays_disable_the_memo() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _lang_guard = acquire_test_lang_lock();
        Lang::set(Lang::En);
        let plain = || {
            Diagnostic::error_kind(DiagnosticKind::NoSuchField {
                field_name: Cow::Borrowed("width"),
                type_name: Cow::Borrowed("Rect"),
                span: Span::new(FileId::DUMMY, 0, 3),
            })
        };

        let mut diag = plain();
        diag.humanize();
        let english = diag.message_unchecked().to_owned();
        assert!(!diag.has_superseded(), "nothing to store before a switch");

        Lang::set(Lang::Zh);
        diag.humanize();
        assert_ne!(diag.message_unchecked(), english.as_str());
        assert!(
            diag.has_superseded(),
            "a pure (kind, lang) view is remembered for the way back"
        );

        Lang::set(Lang::En);
        diag.humanize();
        assert_eq!(
            diag.message_unchecked(),
            english.as_str(),
            "switching back restores the earlier view"
        );
        assert!(
            diag.has_superseded(),
            "the restore stores the view it replaces, so the alternation stays warm both ways"
        );

        // A user label makes the view no longer a pure function of `(kind, lang)`, so nothing is
        // stored — and the label survives every switch.
        let mut labelled = plain().with_label(Span::new(FileId::DUMMY, 7, 9), "user label");
        labelled.humanize();
        let labels_before = labelled.labels().len();
        Lang::set(Lang::Zh);
        labelled.humanize();
        assert!(
            !labelled.has_superseded(),
            "a user overlay disables the memo rather than risking a stale view"
        );
        Lang::set(Lang::En);
        labelled.humanize();
        assert_eq!(
            labelled.labels().len(),
            labels_before,
            "the user label survives every switch"
        );
        assert_eq!(labelled.message_unchecked(), english.as_str());
    }

    #[test]
    fn humanize_rederives_on_language_change_and_keeps_manual_messages() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _lang_guard = acquire_test_lang_lock();
        let original_lang = Lang::current();
        Lang::set(Lang::En);

        let kind_span = Span::new(FileId::DUMMY, 0, 3);
        let user_span = Span::new(FileId::DUMMY, 40, 45);
        let mut diag = Diagnostic::error("placeholder")
            .with_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span: kind_span,
                found_span: None,
                reason: None,
                context: None,
            })
            .with_label(user_span, "user context");
        diag.humanize();
        let english = diag.message().to_string();

        Lang::set(Lang::Zh);
        diag.humanize();
        assert_ne!(
            diag.message(),
            english.as_str(),
            "a language change must re-derive the kind's message"
        );
        assert_eq!(diag.labels().len(), 2, "kind-derived + user label");
        assert_eq!(diag.labels()[1].span, user_span);
        assert_eq!(
            diag.labels()[1].message.resolve(),
            "user context",
            "the user-added label must survive re-humanization"
        );

        // Kind-less: there is nothing to re-resolve, so the manually set
        // message is stable across a language change.
        let mut manual = Diagnostic::error("hand-written message");
        manual.humanize();
        Lang::set(Lang::En);
        manual.humanize();
        assert_eq!(manual.message(), "hand-written message");

        Lang::set(original_lang);
    }

    /// A user `Primary` label must **not** widen the kind-derived span set.
    ///
    /// `humanize` derives `MultiSpan` only from the kind's own labels; the decision is documented on
    /// [`Diagnostic::with_label`] and this pins it.  Without a pin, "why doesn't my span show up in
    /// the section header" has two possible answers and only one of them is implemented.
    #[test]
    fn user_primary_labels_do_not_extend_the_derived_spans() {
        let mut diag =
            Diagnostic::error("boom").with_label(Span::new(FileId::DUMMY, 10, 12), "a user label");
        // The builder never set spans explicitly, so derivation is active.
        assert!(
            !diag.spans_user_set,
            "the fixture must not disable derivation"
        );
        diag.humanize();
        let spans = diag.spans().primary_ref();
        assert!(
            !spans.iter().any(|s| s.start == 10 && s.end == 12),
            "a user label leaked into the derived span set: {:?}",
            spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>()
        );
    }

    /// Regression: a closure that pushes a *suppressed* warning and returns
    /// `Err` must not corrupt an earlier, unrelated diagnostic via
    /// `last_mut()`.
    #[test]
    fn adorn_with_span_does_not_augment_unrelated_prior_diagnostic() {
        use crate::diagnostics::EmissionGuaranteed;
        let mut ctxt = DiagCtxt::new();
        ctxt.set_can_emit_warnings(false);
        // Pre-existing unreported diagnostic — `last_mut()` would return this
        // if the guard were missing.
        ctxt.push(Diagnostic::error("prior").with_span(Span::new(FileId::DUMMY, 100, 105)));
        let result: Result<(), EmissionGuaranteed> = adorn_with_span(
            &mut ctxt,
            Span::new(FileId::DUMMY, 0, 5),
            Some("hello"),
            |ctxt| {
                // Suppressed (records nothing), then fail without pushing.
                Err(ctxt.push(Diagnostic::warning("suppressed")).into())
            },
        );
        assert!(result.is_err());
        let prior = &ctxt.into_inner()[0];
        assert_eq!(
            prior.spans.primary().as_slice(),
            &[Span::new(FileId::DUMMY, 100, 105)][..],
            "the prior diagnostic's span must be untouched"
        );
        assert_eq!(prior.source(), None);
    }

    /// `Joined` rendering hoists one `Lang::current()` load for the whole composition; the
    /// differential is that this stays byte-identical to rendering each part in order.
    #[test]
    fn joined_render_matches_per_part_render() {
        let mut pairs = crate::smallvec::SmallVec::new();
        pairs.push(("first", std::borrow::Cow::Borrowed("A")));
        pairs.push(("next", std::borrow::Cow::Borrowed("B")));
        let msg = DiagMessage::joined(vec![
            DiagMessage::static_str("hdr: "),
            DiagMessage::slug("suggestion-or", pairs),
            DiagMessage::static_str(" tail"),
        ]);

        let mut hoisted = String::new();
        msg.render_into(&mut hoisted);

        let mut per_part = String::new();
        match &msg {
            DiagMessage::Joined(parts) => {
                for p in parts.iter() {
                    p.render_into(&mut per_part);
                }
            }
            _ => unreachable!("joined() returns Joined"),
        }
        assert_eq!(hoisted, per_part);

        let mut owned = String::new();
        msg.render_into_owned(&mut owned);
        assert_eq!(owned, per_part);
    }
}
