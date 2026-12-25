use crate::ast::Span;
use crate::diagnostics::DiagMessage;
use crate::diagnostics::i18n::LiftCow;
use crate::diagnostics::label::{AnnotationKind, Label};
use crate::smallvec::{SmallVec, smallvec};
use covariant_vec::CovariantVec;
use std::borrow::Cow;
use std::fmt::Write as _;

/// Describes the context in which a type was expected.
/// Inspired by Elm's `Expected` type which carries `Context` — knowing
/// *why* a type was expected allows the renderer to produce more precise
/// error messages like "parameter 1 of `foo` expects `Int<32>`" instead
/// of just "expected `Int<32>`".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeCtx {
    /// No specific context (general/unspecified).
    Unspecified,
    /// From a variable or parameter type annotation.
    Annotation,
    /// From a function return type annotation.
    ReturnType,
    /// From a binary operator's operand type.
    BinOp,
    /// From a function call argument position.
    FunctionArg,
    /// From a record field type.
    Field,
    /// From a type alias or generic constraint.
    TypeAlias,
    /// From a contract condition (requires / ensures).
    Contract,
    /// From a variable definition's inferred type.
    Inference,
}

impl TypeCtx {
    /// The single variant → label-slot mapping.
    ///
    /// One table for the slugs array below *and* the const pins after this impl: the mapping is
    /// hand-numbered (slot 0 is the empty `Unspecified` anchor), so a copy-paste would serve one
    /// context's label for another, and the only other guard is the runtime locale golden.
    const fn slot(self) -> usize {
        match self {
            TypeCtx::Unspecified => 0,
            TypeCtx::Annotation => 1,
            TypeCtx::ReturnType => 2,
            TypeCtx::BinOp => 3,
            TypeCtx::FunctionArg => 4,
            TypeCtx::Field => 5,
            TypeCtx::TypeAlias => 6,
            TypeCtx::Contract => 7,
            TypeCtx::Inference => 8,
        }
    }

    /// Localized parenthetical label.  `Unspecified` is empty: callers skip
    /// the suffix entirely rather than emitting `()`.
    ///
    /// Returns `&'static str`, not `Cow`: the cache table is a `'static`
    /// `OnceLock`, so the `Cow::Owned` branch was unreachable — a 32-byte shell
    /// around a static slice on a per-frame path.  `level.rs`'s
    /// `DiagnosticLevel::label` made the same move for the same reason.
    pub fn label(&self) -> &'static str {
        if matches!(self, TypeCtx::Unspecified) {
            return "";
        }
        let variant = self.slot();
        crate::diagnostics::i18n::cached_label_static! {
            n = 9,
            variant = variant,
            // Slot 0 (`Unspecified`) is unreachable — it returns early above —
            // but the empty slug keeps the array anchored to the discriminant.
            slugs = [
                "",
                "type-ctx-annotation",
                "type-ctx-return-type",
                "type-ctx-binop",
                "type-ctx-function-arg",
                "type-ctx-field",
                "type-ctx-type-alias",
                "type-ctx-contract",
                "type-ctx-inference",
            ],
        }
    }
}

static_assertions::const_assert!(TypeCtx::Unspecified.slot() == 0);
static_assertions::const_assert!(TypeCtx::Annotation.slot() == 1);
static_assertions::const_assert!(TypeCtx::ReturnType.slot() == 2);
static_assertions::const_assert!(TypeCtx::BinOp.slot() == 3);
static_assertions::const_assert!(TypeCtx::FunctionArg.slot() == 4);
static_assertions::const_assert!(TypeCtx::Field.slot() == 5);
static_assertions::const_assert!(TypeCtx::TypeAlias.slot() == 6);
static_assertions::const_assert!(TypeCtx::Contract.slot() == 7);
static_assertions::const_assert!(TypeCtx::Inference.slot() == 8);

impl std::fmt::Display for TypeCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Kept for diagnostics/tests that format a TypeCtx directly; the
        // humanizer uses `label()` so the suffix follows `Lang`.
        if matches!(self, TypeCtx::Unspecified) {
            return Ok(());
        }
        f.write_str(self.label())
    }
}

/// A structured diagnostic kind, carrying the exact data relevant to the
/// error or warning being reported.
///
/// Inspired by Vale's `ICompileErrorT` ADT: instead of stuffing everything
/// into a `message: String`, each variant holds typed fields that a
/// [`Humanizer`] can use to produce precise, context-aware error messages
/// and annotations.
///
/// The `'src` lifetime binds all borrowed string data (type names,
/// identifiers, field names, etc.) to the source session so that names
/// originating from the AST/interner can be stored without cloning into
/// a `String`.  Constructed values may still own dynamic text via
/// `Cow::Owned`.
///
/// # Example
///
/// ```ignore
/// Diagnostic::error(DiagnosticKind::TypeMismatch {
///     expected: "Int<32>",
///     found: "&Str",
///     span: some_span,
///     found_span: some_other_span,
/// })
/// .with_code_str(ErrCode::E030);
/// ```
#[derive(Debug, Clone)]
pub enum DiagnosticKind<'src> {
    /// A value of one type was used where another type was expected.
    TypeMismatch {
        expected: Cow<'src, str>,
        found: Cow<'src, str>,
        /// The span of the expression with the wrong type.
        span: Span,
        /// Optional span of the value that produced the found type.
        found_span: Option<Span>,
        /// Optional explanation of WHY the types don't match
        /// (e.g. "Int<16> is not a subtype of Int<23>").
        reason: Option<Cow<'src, str>>,
        /// The context in which the expected type was determined
        /// (e.g. from a type annotation, a function return type, etc.).
        context: Option<TypeCtx>,
    },
    /// A field access referred to a field that doesn't exist on the type.
    NoSuchField {
        field_name: Cow<'src, str>,
        type_name: Cow<'src, str>,
        span: Span,
    },
    /// A function/method call had argument type mismatches.
    ArgumentTypeMismatch {
        callee: Cow<'src, str>,
        param_name: Cow<'src, str>,
        expected: Cow<'src, str>,
        found: Cow<'src, str>,
        span: Span,
        param_span: Option<Span>,
    },
    /// A name could not be resolved in the current scope.
    NameNotFound {
        name: Cow<'src, str>,
        span: Span,
        // `'static`, deliberately — the narrowing looks unnecessary, but it is
        // real and load-bearing: `hir`'s
        // `FnBodyCheck`/`VfsError` store the kind for longer than the caller's
        // `'input` borrow lives, so `Cow<'src, str>` here makes those two producers
        // require `'input: 'static` (verified by attempting the change).  Widening
        // means making both producers own their suggestion strings, which is a
        // separate, larger change — and nothing in
        // `name_not_found_help{,_owned}`/`join_with_or` would benefit.
        suggestions: SmallVec<[Cow<'static, str>; 2]>,
    },
    /// A duplicate definition (variable, function, type).
    DuplicateDefinition {
        name: Cow<'src, str>,
        this_span: Span,
        original_span: Span,
    },
    /// A contract condition (`requires` / `ensures`) was not boolean.
    ContractNonBool {
        clause: Cow<'src, str>,
        found: Cow<'src, str>,
        span: Span,
    },
    /// A trait implementation is missing a required method.
    ImplMissingMethod {
        trait_name: Cow<'src, str>,
        method_name: Cow<'src, str>,
        impl_span: Span,
        trait_span: Span,
    },
    /// A compile-time evaluation error (comptime).
    Comptime {
        kind: ComptimeErrorKind,
        span: Span,
        /// Call stack, most recent first.  `None` marks a frame with no source position (the
        /// abandoned `(0,0)` sentinel — a real zero-length span at offset 0 stays distinguishable
        /// as `Some`), and the representation is **bounded** — see [`Traceback`].
        traceback: Traceback,
    },
}

// `DiagnosticKind`'s own size is a build-time guard, not just a test-time one: it is the
// largest component of a `Diagnostic`, and this file leans on inline capacities (`SmallVec`
// tracebacks, `CovariantVec<_, 1>` labels), so a future variant with a fat inline field would
// silently multiply through every `Diagnostic` in flight.  The measured dominator is the
// `Comptime` arm (`Vec` + span + the `Arc` payload tag); the 120-byte bound is that value
// minus headroom, so a new inline payload now fails `cargo check` instead of a filtered test.
static_assertions::const_assert!(std::mem::size_of::<DiagnosticKind<'static>>() <= 120);

/// A comptime call stack stored as a bounded window: fixed head, fixed tail, exact counts.
///
/// Comptime recursion depth is recursion- or attacker-controlled, so the *stored* traceback was the
/// unbounded surface: the old render cap bounded only what was drawn, after a `Vec` had already
/// retained O(depth) frames (~16–24 B each, i.e. ~200 MB at 10⁷ frames) and after humanize had
/// scanned the whole tail just to decide whether the truncation marker was honest.  Storing the
/// window instead makes retention O(1) and answers the marker question where the answer exists —
/// at push time, against the frames the window actually keeps.
///
/// Semantics preserved from the previous `Vec` form:
/// * `total ≤ WINDOW` renders **byte-identically** (nothing is elided, so the window is the stack).
/// * A frame that is a duplicate of one the window already shows is elided **without** claiming
///   unseen output (`dropped` still counts it, `dropped_new` does not) — the invariant
///   `comptime_marker_reflects_omitted_content_not_truncation_alone` pins, now by construction
///   instead of by a post-cap tail scan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Traceback {
    /// `None` is the empty stack — no allocation, and it is the common case (an error raised outside
    /// any comptime block).
    ///
    /// The window is **boxed** rather than stored inline: `DiagnosticKind` is size-pinned at 120
    /// bytes (a compile-time `const_assert!` at the enum's definition site), and two eight-slot inline frame arrays took it to
    /// 352 — the guard caught exactly that.  One pointer keeps the enum small while retention is
    /// still O(1) in the recursion depth.
    inner: Option<Box<TracebackInner>>,
}

/// The retained window: a fixed head, a fixed tail, and exact counts.
///
/// **Equality is structural, counters included**: two tracebacks showing the identical frames but
/// with different elision histories (`dropped` 5 vs 9) compare *unequal*.  That is the deliberate
/// choice — the counters are part of what the value reports ("… and N more"), not incidental state —
/// and it is stated here so the first future consumer does not inherit the derived semantics by
/// accident.  A consumer that needs "same visible frames" must compare `head`/`tail` itself rather
/// than expect a second `PartialEq`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct TracebackInner {
    /// Most recent first: the frames the header prints first.
    head: smallvec::SmallVec<[(ComptimeReason, Option<Span>); Traceback::HEAD]>,
    /// The frames a deep stack would end with (oldest evicted first).
    tail: smallvec::SmallVec<[(ComptimeReason, Option<Span>); Traceback::TAIL]>,
    /// Frames pushed, including elided ones.
    total: u64,
    /// Frames the window does not keep.
    dropped: u64,
    /// Whether an elided frame carried information the window does not show.  The marker is gated on
    /// this rather than on `dropped`, so a stack whose only omissions are repeats does not claim
    /// unseen output.
    ///
    /// The decision is made **at elision time** and is monotone: if an elided frame's identical
    /// content later re-enters the window, the marker stays armed (that frame was genuinely unseen
    /// when elided).  This is conservative — the marker can claim omitted output that is now
    /// partly visible, never the reverse.
    dropped_new: bool,
}

impl Traceback {
    /// Head depth: the frames a reader needs first.
    pub const HEAD: usize = 8;
    /// Tail depth: the outermost frames, which name the entry point.
    pub const TAIL: usize = 8;
    /// Frames retained in total.
    pub const WINDOW: usize = Self::HEAD + Self::TAIL;

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one frame, eliding from the middle when the window is full.
    pub fn push(&mut self, frame: (ComptimeReason, Option<Span>)) {
        let inner = self.inner.get_or_insert_with(Box::default);
        inner.total += 1;
        if inner.head.len() < Self::HEAD {
            inner.head.push(frame);
            return;
        }
        if inner.tail.len() == Self::TAIL {
            if inner.tail.last() == Some(&frame) {
                // Pure recursion repeats the most recent frame, and that frame is `tail.last()`
                // (`iter()` is `head.chain(tail)`).  One comparison instead of the full window
                // scan the doc used to budget as "~1 comparison" while actually paying all 16.
                inner.dropped += 1;
                return;
            }
            if inner.window_shows(frame) {
                // Eliding a frame the window already shows loses no information, so it must not arm
                // the marker — and keeping it would evict a *distinct* frame, making both the
                // rendering and the marker worse.
                inner.dropped += 1;
                return;
            }
            // A distinct frame has to leave the window — but that is "output was omitted" only if
            // the evicted frame is not still shown elsewhere.  The window deliberately collapses
            // repeats, so the canonical deep-recursion shape (`A × 16` then a distinct frame)
            // evicts an `A` while fifteen other `A`s remain visible; arming the marker there
            // claimed unseen output the reader can still see, which is the exact dishonesty
            // `comptime_marker_reflects_omitted_content_not_truncation_alone` forbids.
            let evicted = inner.tail.remove(0);
            inner.dropped += 1;
            if !inner.head.contains(&evicted) && !inner.tail.contains(&evicted) {
                inner.dropped_new = true;
            }
        }
        inner.tail.push(frame);
    }

    /// Iterate the retained window, most recent first.
    pub fn iter(&self) -> impl Iterator<Item = &(ComptimeReason, Option<Span>)> {
        self.inner
            .as_deref()
            .into_iter()
            .flat_map(TracebackInner::iter)
    }

    /// Frames pushed, elided ones included.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.as_deref().map_or(0, |inner| {
            usize::try_from(inner.total).unwrap_or(usize::MAX)
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Frames the window does not keep.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.inner.as_deref().map_or(0, |inner| inner.dropped)
    }

    /// Whether an elided frame carried content the window does not show.
    ///
    /// Monotone and decided at elision time: it is never cleared (even if the frame's identical
    /// content re-enters the window), so the marker is conservative rather than dishonest in
    /// the dangerous direction.
    #[must_use]
    pub fn dropped_new(&self) -> bool {
        self.inner.as_deref().is_some_and(|inner| inner.dropped_new)
    }
}

impl TracebackInner {
    fn iter(&self) -> impl Iterator<Item = &(ComptimeReason, Option<Span>)> {
        self.head.iter().chain(self.tail.iter())
    }

    /// Whether the window currently shows `frame`.
    ///
    /// **O(WINDOW) per call, but `push` short-circuits the dominant case first.**  The honest
    /// `dropped_new` marker has to answer "is this a *repeat* of a frame already shown?", a scan
    /// over the retained frames rather than a set lookup.  `push` checks `tail.last()` before this
    /// function, so pure recursion (which repeats the most recent frame) costs one comparison; a
    /// cycle of distinct frames costs at most `WINDOW` = 16 compares, and a real step limit bounds
    /// total pushes well below the 10⁷-frame scale where that would matter.  If a pathological
    /// bench ever shows this, an incremental tag set rebuilt on eviction is the fix — not
    /// pre-paid here.  That tag table must keep **per-frame counts**, not a set: the window
    /// legitimately holds duplicates across head/tail, and a Bloom-style fingerprint is unsafe
    /// because a false positive would elide a *distinct* frame without arming `dropped_new`,
    /// silently breaking the marker's "omitted content" honesty invariant.
    fn window_shows(&self, frame: (ComptimeReason, Option<Span>)) -> bool {
        self.iter().any(|f| *f == frame)
    }
}

impl From<Vec<(ComptimeReason, Option<Span>)>> for Traceback {
    fn from(frames: Vec<(ComptimeReason, Option<Span>)>) -> Self {
        frames.into_iter().collect()
    }
}

impl FromIterator<(ComptimeReason, Option<Span>)> for Traceback {
    fn from_iter<I: IntoIterator<Item = (ComptimeReason, Option<Span>)>>(iter: I) -> Self {
        let mut out = Self::new();
        for frame in iter {
            out.push(frame);
        }
        out
    }
}

/// Why a block is being evaluated at compile time — used for error
/// context backtracking (like Zig's `BlockComptimeReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComptimeReason {
    /// User wrote `comptime { ... }` block.
    ComptimeBlock,
    /// Inside a `comptime def` function body.
    ComptimeFnDef,
    /// Calling a comptime function with `!`.
    ComptimeFnCall,
    /// Evaluating `@comptime_test` function.
    ComptimeTest,
    /// Evaluating `assert!()`.
    Assertion,
    /// Evaluating `@typeInfo!()`.
    TypeInfo,
    /// Evaluating `layout_of!()`.
    LayoutOf,
}

impl ComptimeReason {
    /// The single variant → slot mapping, used by both the identity hash and the label table.
    ///
    /// Two hand-copied `match`es over the same seven variants mapped to the same numbers, so an
    /// insertion or reorder had to be applied twice or `stable_id`s and label slots silently
    /// desynced — the drift shape `level.rs`'s `cache_slot` already collapses.  Slot *order* is
    /// part of two contracts at once: `identity_index` must stay stable for `stable_id`, and
    /// `as_str`'s slug array is indexed by it, so both are pinned by
    /// `comptime_reason_slots_match_the_label_table`.
    const fn slot(self) -> usize {
        match self {
            ComptimeReason::ComptimeBlock => 0,
            ComptimeReason::ComptimeFnDef => 1,
            ComptimeReason::ComptimeFnCall => 2,
            ComptimeReason::ComptimeTest => 3,
            ComptimeReason::Assertion => 4,
            ComptimeReason::TypeInfo => 5,
            ComptimeReason::LayoutOf => 6,
        }
    }

    /// Stable discriminant for identity hashing.
    ///
    /// Deliberately NOT localized text: [`Self::as_str`] resolves a Fluent table in the active
    /// language, and hashing that would make `stable_id` change with `Lang::set` for the same
    /// finding.  The number itself is `slot()`, shared with the label table so the two cannot drift.
    pub(crate) fn identity_index(&self) -> u8 {
        self.slot() as u8
    }

    /// The Fluent slug naming this reason — the **lazy** form of [`Self::as_str`].
    ///
    /// `as_str` resolves the slug through the per-language label cache and
    /// returns the *text*; this returns the slug itself, so a label built from
    /// it resolves at the render boundary and re-localizes when the language
    /// changes.  The Comptime frame labels used to carry `as_str`'s frozen
    /// text, which inverted the freeze windows the rest of the system follows
    /// (messages freeze at humanize, labels resolve at render).
    ///
    /// The mapping is the same one `as_str`'s slug table encodes; the pin
    /// `comptime_reason_slots_match_the_label_table` compares the two for
    /// every variant, so a reorder here cannot desync from the table.
    pub const fn slug(self) -> &'static str {
        match self {
            ComptimeReason::ComptimeBlock => "comptime-reason-block",
            ComptimeReason::ComptimeFnDef => "comptime-reason-fndef",
            ComptimeReason::ComptimeFnCall => "comptime-reason-fncall",
            ComptimeReason::ComptimeTest => "comptime-reason-test",
            ComptimeReason::Assertion => "comptime-reason-assert",
            ComptimeReason::TypeInfo => "comptime-reason-typeinfo",
            ComptimeReason::LayoutOf => "comptime-reason-layoutof",
        }
    }

    /// Human-readable description of this comptime context frame, resolved
    /// through Fluent so it follows the active
    /// [`Lang`](super::i18n::Lang).
    pub fn as_str(&self) -> &'static str {
        // Explicit variant → slot mapping, like every other label site
        // (`level.rs`, `error_code.rs`, `chain.rs`): reordering the enum
        // below must be a compile error here, not a silent label swap.
        let variant = self.slot();
        // `cached_label!`'s `Owned` branch was unreachable here too: the table
        // lives in a `'static OnceLock`, so borrow instead of wrapping a slice
        // in a `Cow` once per traceback frame.
        crate::diagnostics::i18n::cached_label_static! {
            n = 7,
            variant = variant,
            slugs = [
                "comptime-reason-block",
                "comptime-reason-fndef",
                "comptime-reason-fncall",
                "comptime-reason-test",
                "comptime-reason-assert",
                "comptime-reason-typeinfo",
                "comptime-reason-layoutof",
            ],
        }
    }
}

// `slot()` is both the label-table index and the `stable_id` discriminant, so its exact values are
// pinned at construction time — a copy-paste would swap one frame's label for another and shift
// every id that mentions a comptime reason.
static_assertions::const_assert!(ComptimeReason::ComptimeBlock.slot() == 0);
static_assertions::const_assert!(ComptimeReason::ComptimeFnDef.slot() == 1);
static_assertions::const_assert!(ComptimeReason::ComptimeFnCall.slot() == 2);
static_assertions::const_assert!(ComptimeReason::ComptimeTest.slot() == 3);
static_assertions::const_assert!(ComptimeReason::Assertion.slot() == 4);
static_assertions::const_assert!(ComptimeReason::TypeInfo.slot() == 5);
static_assertions::const_assert!(ComptimeReason::LayoutOf.slot() == 6);

/// Payload text for comptime diagnostics.
///
/// `Arc<str>` rather than `Cow<'src, str>`: every producer in
/// `hir::comptime` constructs these from an owned `ComptimeError` string, so
/// there is no borrowed source text to preserve.  Threading `'src` here would
/// only add a lifetime parameter that leaks into the query cache
/// (`FnBodyCheck`/`VfsError` diagnostics are `'input`) without eliminating a
/// single allocation, while `Arc` makes the repeated `humanize` clones O(1).
#[derive(Debug, Clone)]
pub enum ComptimeErrorKind {
    /// Step limit exceeded (possible infinite loop).
    StepLimitExceeded,
    /// Division or remainder by zero.
    DivisionByZero,
    /// Integer overflow (trap policy).
    Overflow,
    /// Type mismatch in a comptime operation.
    TypeError(std::sync::Arc<str>),
    /// Assertion failed at compile time.
    AssertionFailed(std::sync::Arc<str>),
    /// Unknown identifier in comptime context.
    UnknownIdentifier(std::sync::Arc<str>),
    /// A runtime-only construct encountered in comptime context.
    NotComptimeAllowed(std::sync::Arc<str>),
    /// The expression cannot be evaluated at compile time.
    Deferred,
    /// A comptime sandbox violation.
    SandboxViolation(std::sync::Arc<str>),
    /// Memory limit exceeded during comptime evaluation.
    MemoryLimitExceeded(std::sync::Arc<str>),
    /// An internal comptime error.
    Internal(std::sync::Arc<str>),
}

/// Map a frame span to the traceback's `Option<Span>`: the abandoned
/// `(0,0)` sentinel becomes `None` (a frame with no source position).
///
/// The conversion is ambiguous by construction: a *real* zero-length span at
/// file offset 0 is exactly `(0,0)` and is also mapped to `None`, silently
/// losing its position.  The sentinel lives in the traceback source
/// representation (`Vec<(reason, Option<Span>)>` upstream stores the real
/// `Option`), so this helper only bridges legacy `(reason, Span)` lists; a
/// caller that needs start-of-file zero-length frames must store
/// `Option<Span>` at construction instead of recovering it here.
/// # Legacy bridge — do not add callers
///
/// This exists only to adapt the two `hir` producers that still store the
/// abandoned `(reason, Span)` traceback form (`hir/checker`, `hir/comptime`) to
/// `Option<Span>`.  New code must store `Option<Span>` at construction; running a
/// real position through this helper *destroys* it (see the ambiguity above).
pub(crate) fn maybe_span(span: Span) -> Option<Span> {
    (span.start != 0 || span.end != 0).then_some(span)
}

/// Converts a [`DiagnosticKind`] into a human-readable message and a set of
/// labels/annotations for source-context rendering.
///
/// This is the Ponent equivalent of Vale's `*ErrorHumanizer` objects — each
/// variant knows how to format itself precisely.
pub trait Humanizer<'src> {
    /// Produce the primary error message — as DATA (`DiagMessage`):
    /// static text is borrowed, parameterized text is a Fluent slug.
    /// The string is materialized only at the rendering boundary
    /// (`Diagnostic::humanize` / renderers), never at construction.
    fn message(&self) -> DiagMessage<'src>;

    /// Stream this kind's labels into `f`, one at a time.
    ///
    /// This is the primitive; [`Self::labels`] is the collecting convenience.  `humanize`
    /// uses the streaming form so a language switch does not allocate an intermediate
    /// container per diagnostic: the sink writes straight into the
    /// diagnostic's reusable `labels`/`spans` storage.
    ///
    /// **Labels are structural and lazy.**  Each emitted `Label` carries a [`LabelText`] —
    /// `Text` for already-materialized text, or a Fluent slug and its arguments for a
    /// kind-derived label.  A kind-derived label does **not** freeze a language during
    /// `humanize`; it resolves through [`Lang::current`](crate::diagnostics::i18n::Lang::current)
    /// when a renderer asks for it (see [`LabelText::resolve`]).  The message, by contrast,
    /// **is** materialized at humanize time in the language frozen by the enclosing
    /// [`LangSnapshot`], so the two fields have deliberately different freeze windows.
    ///
    /// At the emitter boundary the active `Lang` is held stable for the whole emit
    /// (`EmitInFlight`), so message and labels agree in a batch.  A caller that switches `Lang`
    /// between humanize and render therefore sees the message in the old language and labels in
    /// the new one; re-run `humanize` after a switch to refresh the message.
    ///
    /// The former "P2-8" deferred note (per-label `*_into` siblings to avoid eager allocation)
    /// shipped as [`LabelText`]: labels are no longer rendered eagerly, so no such sibling
    /// generation is needed.
    ///
    /// [`LangSnapshot`]: crate::diagnostics::i18n::LangSnapshot
    /// [`LabelText`]: crate::diagnostics::label::LabelText
    /// [`LabelText::resolve`]: crate::diagnostics::label::LabelText::resolve
    fn for_each_label(&self, f: &mut dyn FnMut(Label<'src>));

    /// Collect [`Self::for_each_label`] into the container `Diagnostic` stores.
    ///
    /// Inline capacity 1: a single-label kind — the overwhelming majority — never
    /// touches the heap.  (The inline capacity stays 1: widening it to 2 grows every
    /// `Diagnostic` past its size guard.)
    fn labels(&self) -> CovariantVec<'src, Label<'src>, 1> {
        let mut out = CovariantVec::new();
        self.for_each_label(&mut |label| out.push(label));
        out
    }

    /// Optional help text.
    fn help(&self) -> Option<Cow<'src, str>> {
        None
    }

    /// Structured suggestions — the lazy twin of `humanize_into`'s fourth tuple
    /// slot.
    ///
    /// **No variant overrides this today**: `NameNotFound` and friends put their
    /// advice in `help()` (a `DiagMessage`), so both humanize paths return an
    /// empty vector and `Diagnostic::suggestions` is populated by the caller, not
    /// by a kind.  Kept as the documented extension point (a future variant with
    /// structured data — import paths, similar-identifier spans — overrides here
    /// *and* in `humanize_into`, which `humanizer_and_humanize_into_agree` pins
    /// equal) rather than deleted and re-added: it costs one empty `Vec` (no
    /// allocation) and keeps the two humanize paths symmetric.
    fn suggestions(&self) -> Vec<Cow<'src, str>> {
        vec![]
    }
}

/// Localized message for a comptime failure.
///
/// Shared by the borrowing [`Humanizer::message`] path and the consuming
/// `humanize_into` path so the two cannot drift, and routed through Fluent so
/// the most user-visible error family follows the active language instead of
/// emitting English unconditionally.
/// Slug table for a comptime failure — the identity feed's copy of `comptime_message`'s match.
///
/// Every variant is spelled out (no wildcard) so adding one is a compile error here too, and
/// `comptime_base_identity_matches_the_message_walk` pins the two against each other byte for byte.
fn comptime_slug(kind: &ComptimeErrorKind) -> &'static str {
    match kind {
        ComptimeErrorKind::StepLimitExceeded => "comptime-step-limit",
        ComptimeErrorKind::DivisionByZero => "comptime-division-by-zero",
        ComptimeErrorKind::Overflow => "comptime-overflow",
        ComptimeErrorKind::TypeError(_) => "comptime-type-error",
        ComptimeErrorKind::AssertionFailed(_) => "comptime-assertion-failed",
        ComptimeErrorKind::UnknownIdentifier(_) => "comptime-unknown-identifier",
        ComptimeErrorKind::NotComptimeAllowed(_) => "comptime-not-allowed",
        ComptimeErrorKind::Deferred => "comptime-deferred",
        ComptimeErrorKind::SandboxViolation(_) => "comptime-sandbox-violation",
        ComptimeErrorKind::MemoryLimitExceeded(_) => "comptime-memory-limit",
        ComptimeErrorKind::Internal(_) => "comptime-internal",
    }
}

/// The `e` payload of the variants that carry one, borrowed from the kind's `Arc<str>`.
fn comptime_payload(kind: &ComptimeErrorKind) -> Option<&str> {
    match kind {
        ComptimeErrorKind::TypeError(e)
        | ComptimeErrorKind::AssertionFailed(e)
        | ComptimeErrorKind::UnknownIdentifier(e)
        | ComptimeErrorKind::NotComptimeAllowed(e)
        | ComptimeErrorKind::SandboxViolation(e)
        | ComptimeErrorKind::MemoryLimitExceeded(e)
        | ComptimeErrorKind::Internal(e) => Some(e.as_ref()),
        ComptimeErrorKind::StepLimitExceeded
        | ComptimeErrorKind::DivisionByZero
        | ComptimeErrorKind::Overflow
        | ComptimeErrorKind::Deferred => None,
    }
}

fn comptime_message<'a>(kind: &ComptimeErrorKind) -> DiagMessage<'a> {
    match kind {
        ComptimeErrorKind::StepLimitExceeded => DiagMessage::Slug {
            slug: "comptime-step-limit",
            pairs: smallvec![],
        },
        ComptimeErrorKind::DivisionByZero => DiagMessage::Slug {
            slug: "comptime-division-by-zero",
            pairs: smallvec![],
        },
        ComptimeErrorKind::Overflow => DiagMessage::Slug {
            slug: "comptime-overflow",
            pairs: smallvec![],
        },
        // `Cow::Borrowed(&**e)` would remove this allocation, but it cannot type-check:
        // `Humanizer::message(&self) -> DiagMessage<'src>` returns data tied to `'src`
        // while `&**e` borrows from the `Arc` the kind owns, i.e. from `&self`'s
        // anonymous lifetime.  Making it borrow requires `&'src self` and the
        // `OnceLock`-per-field redesign — a trait-shape change, not a local edit.  What
        // *was* redundant is gone: `pair` caps in place now (`capped_payload` truncates an
        // `Owned` payload without re-collecting), so this is one allocation, not two.
        ComptimeErrorKind::TypeError(e) => DiagMessage::Slug {
            slug: "comptime-type-error",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::AssertionFailed(e) => DiagMessage::Slug {
            slug: "comptime-assertion-failed",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::UnknownIdentifier(e) => DiagMessage::Slug {
            slug: "comptime-unknown-identifier",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::NotComptimeAllowed(e) => DiagMessage::Slug {
            slug: "comptime-not-allowed",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::Deferred => DiagMessage::Slug {
            slug: "comptime-deferred",
            pairs: smallvec![],
        },
        ComptimeErrorKind::SandboxViolation(e) => DiagMessage::Slug {
            slug: "comptime-sandbox-violation",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::MemoryLimitExceeded(e) => DiagMessage::Slug {
            slug: "comptime-memory-limit",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
        ComptimeErrorKind::Internal(e) => DiagMessage::Slug {
            slug: "comptime-internal",
            pairs: smallvec![pair("e", Cow::Owned(e.to_string()))],
        },
    }
}

/// [`name_not_found_help`] for the **consuming** path.
///
/// How many "did you mean" candidates reach the help line.
///
/// Suggestion *count* and suggestion *length* were both unbounded: N suggestions
/// meant N Fluent renders (N−1 buffer trades) and a help line of unbounded width
/// flowing into every renderer.  rustc caps its list for the same reason.  Three is
/// what a reader can act on.
///
/// Deliberately **unmarked**: unlike `MAX_PAYLOAD_CHARS` (a bounded `…` per payload) and
/// `MAX_TRACEBACK_FRAMES` (a trailing bullet line), this list is the tail of a "did you
/// mean X or Y" sentence, where a marker after the conjunction reads as truncated text
/// rather than a truncated list.  The cap is stated in the doc instead of drawn in the
/// output; if a caller ever needs the "more candidates exist" signal, it belongs in the
/// structured suggestion list, not in this sentence.
const MAX_SUGGESTIONS_SHOWN: usize = 3;

/// `humanize_into` owns the `SmallVec` and has no other consumer for it, yet it
/// passed `&suggestions`, so `join_with_or` deep-cloned every `String` — on the
/// emitter path, in the same function whose doc promises "one clone instead of
/// two".  Taking the vec by value lets `join_with_or` move them.
fn name_not_found_help_owned<'src>(
    suggestions: SmallVec<[Cow<'src, str>; 2]>,
) -> Option<Cow<'src, str>> {
    let mut it = suggestions
        .into_iter()
        .take(MAX_SUGGESTIONS_SHOWN)
        .map(capped_payload);
    let first = it.next()?;
    let joined = crate::diagnostics::i18n::join_with_or(first, it);
    Some(crate::diagnostics::i18n::fluent::did_you_mean(joined).lift())
}

fn name_not_found_help<'src>(suggestions: &[Cow<'src, str>]) -> Option<Cow<'src, str>> {
    let shown = &suggestions[..suggestions.len().min(MAX_SUGGESTIONS_SHOWN)];
    let (first, rest) = shown.split_first()?;
    // `capped_payload_ref`, not `capped_payload(s.clone())`: the clone copied the whole payload and
    // the cap then built a second `String`, so an over-cap owned suggestion was copied twice.  This
    // copies only the prefix the cap keeps (the `_owned` twin already avoided the double copy).
    let first = capped_payload_ref(first);
    // The conjunction is language-specific: the old `join("` or `")` baked
    // English "or" into every locale's output.
    let joined = crate::diagnostics::i18n::join_with_or(first, rest.iter().map(capped_payload_ref));
    // One lift at the boundary: `into_owned` moves an owned join (the multi-suggestion case) and
    // clones only a borrowed single suggestion, which the old `'src`-pinned helper already did
    // per suggestion.
    Some(Cow::Owned(
        crate::diagnostics::i18n::fluent::did_you_mean(joined).into_owned(),
    ))
}

/// Hard cap on a type/identifier payload rendered into a message or a label.
///
/// Every other unbounded surface in this module has a budget — traceback frames,
/// chain depth, chain entries — but a macro-generated (or adversarial) type name
/// flowed verbatim into the message pairs, the labels *and* the rendered buffer.
/// 512 chars is far past any real name and still bounds the worst-case renderer
/// work; the marker matches the traceback's `…` convention.
const MAX_PAYLOAD_CHARS: usize = 512;

/// Where [`MAX_PAYLOAD_CHARS`] cuts `text`, or `None` when it already fits.
///
/// One rule for [`capped_payload`] and [`capped_payload_ref`], so the two cannot disagree about the
/// boundary.  `char_count <= byte_count`, so a payload of at most `MAX_PAYLOAD_CHARS` **bytes**
/// cannot exceed the cap: an exact O(1) short-circuit that skips the char walk for every ASCII
/// payload, i.e. the common case.
fn payload_cut(text: &str) -> Option<usize> {
    if text.len() <= MAX_PAYLOAD_CHARS {
        return None;
    }
    // One walk, not two: `char_indices().nth` yields the byte offset of the first char past the cap
    // (a char boundary by construction), so the prefix is a plain slice.
    text.char_indices()
        .nth(MAX_PAYLOAD_CHARS)
        .map(|(cut, _)| cut)
}

/// Apply [`MAX_PAYLOAD_CHARS`], borrowing when the payload already fits.
fn capped_payload<'a>(text: Cow<'a, str>) -> Cow<'a, str> {
    let Some(cut) = payload_cut(text.as_ref()) else {
        return text;
    };
    match text {
        Cow::Owned(mut owned) => {
            // In place: the old shape re-collected even for an owned payload it could truncate.
            owned.truncate(cut);
            owned.push('…');
            Cow::Owned(owned)
        }
        Cow::Borrowed(borrowed) => {
            let mut out = String::with_capacity(cut + '…'.len_utf8());
            out.push_str(&borrowed[..cut]);
            out.push('…');
            Cow::Owned(out)
        }
    }
}

/// [`capped_payload`] for a payload the caller only **borrows**.
///
/// `capped_payload(s.clone())` copied the whole payload and then truncated into a second `String`,
/// so an over-cap owned payload was copied twice.  This copies only the surviving prefix, computed
/// by the same [`payload_cut`] rule.
fn capped_payload_ref<'a, 'src>(text: &'a Cow<'src, str>) -> Cow<'a, str> {
    capped_payload_str(text.as_ref())
}

/// [`capped_payload_ref`] for a plain `&str` borrow.
fn capped_payload_str(text: &str) -> Cow<'_, str> {
    let Some(cut) = payload_cut(text) else {
        // Borrow from the caller's slice: an owned payload that fits no longer pays the full
        // `String` clone the `'src`-pinned signature forced.
        return Cow::Borrowed(text);
    };
    let mut out = String::with_capacity(cut + '…'.len_utf8());
    out.push_str(&text[..cut]);
    out.push('…');
    Cow::Owned(out)
}

/// Cap a message pair's value at [`MAX_PAYLOAD_CHARS`].
///
/// One enforcement point for every variant.  The cap's own doc promised "the message
/// pairs, the labels *and* the rendered buffer", but only `TypeMismatch` was wired:
/// six other families — plus every comptime payload, the most attacker-influenced text
/// in this module — flowed verbatim into Fluent and the render buffer.
#[inline]
fn pair<'src>(key: &'static str, value: Cow<'src, str>) -> (&'static str, Cow<'src, str>) {
    (key, capped_payload(value))
}

/// Build the `TypeMismatch` message.
///
/// `found` is taken **by value**: the consuming `humanize_into` path moves it in
/// unless a `found_span` label also needs it, which is the only case where the
/// old `&found` form's clone was actually required.  The borrowing
/// `Humanizer::message` path clones once, as it must.
/// Whether a `TypeMismatch`'s context contributes a `ctx` pair.
///
/// **One predicate for the message builder *and* the identity feed.**  `None` and
/// `Some(Unspecified)` both mean "no context", and deciding on `TypeCtx::label().is_empty()` was a
/// second expression of the same rule that also read Fluent text.
fn type_mismatch_has_ctx(context: Option<TypeCtx>) -> bool {
    matches!(context, Some(c) if !matches!(c, TypeCtx::Unspecified))
}

/// Slug selection from the two predicates — shared so the message and its identity cannot drift.
fn type_mismatch_slug(has_ctx: bool, has_reason: bool) -> &'static str {
    match (has_ctx, has_reason) {
        (false, false) => "type-mismatch",
        (false, true) => "type-mismatch-reason",
        (true, false) => "type-mismatch-ctx",
        (true, true) => "type-mismatch-ctx-reason",
    }
}

fn type_mismatch_message<'src>(
    expected: &Cow<'src, str>,
    found: Cow<'src, str>,
    // By value: `humanize_into` owns the `Cow` and never uses it again, so
    // passing a reference forced a clone of an owned reason (a `String` copy for
    // runtime-composed subtype explanations).  The borrowing path clones once,
    // which is its minimum.
    reason: Option<Cow<'src, str>>,
    context: Option<TypeCtx>,
) -> DiagMessage<'src> {
    // The suffix is composed by Fluent MESSAGE REFERENCES, not by appending
    // English punctuation here: the em dash and the parenthetical are
    // language-specific, and the old imperative append path also resolved the
    // language at construction time instead of at the render boundary (every
    // other variant returns a `Slug`).
    // One predicate, not two: `TypeCtx::label()` already returns `""` for
    // `Unspecified`, so the explicit `matches!` filter duplicated that rule —
    // exactly the two-sources-of-truth shape this module keeps removing.
    // Decide on the **variant**, not on an empty string: `cached_label_static!`
    // explicitly permits empty labels for padding variants, so a lost translation of
    // e.g. `type-ctx-field` would have silently downgraded the message from
    // `type-mismatch-ctx` to `type-mismatch` and dropped the pair.  The
    // non-emptiness of every real variant is pinned per locale by
    // `type_ctx_labels_are_localized_everywhere`.
    // One predicate and one slug table, shared with `feed_identity`'s structural arm: deciding on
    // `ctx_label.is_empty()` was a second expression of the same rule that also read Fluent text.
    let has_ctx = type_mismatch_has_ctx(context);
    let ctx_label = if has_ctx {
        context.map(|c| c.label())
    } else {
        None
    };
    let reason = reason.filter(|r| !r.is_empty());
    let slug = type_mismatch_slug(has_ctx, reason.is_some());
    // Budgeted: the only unbounded payloads that reach a rendered message.
    let mut pairs = smallvec![
        ("expected", capped_payload(expected.clone())),
        ("found", capped_payload(found)),
    ];
    if let Some(label) = ctx_label {
        // `TypeCtx::label()` returns `&'static str`; the message slug wants a
        // `Cow`, and borrowing is free (no copy, no refcount).
        pairs.push(("ctx", Cow::Borrowed(label)));
    }
    if let Some(r) = reason {
        pairs.push(("reason", capped_payload(r)));
    }
    DiagMessage::Slug { slug, pairs }
}

/// Frames a comptime traceback can contribute — message lines and secondary labels alike.
///
/// This is now the **storage** window ([`Traceback::WINDOW`]), not a render cap applied after the
/// fact: the traceback keeps at most this many frames, so the message and the label surface cannot
/// exceed it whatever the recursion depth.  It used to bound only what was drawn, while the `Vec`
/// behind it retained every frame and the marker decision scanned the tail.
const MAX_TRACEBACK_FRAMES: usize = Traceback::WINDOW;

/// Secondary labels for a comptime traceback: run-deduped by span, capped like
/// the message path, and **marked** when the cap cut something.
///
/// Shared by both humanize arms so the two cannot drift (they had: the consuming
/// arm once lost the dedup entirely).  The truncation marker mirrors the message
/// path's ` …` terminator — without it the renderer showed 16 underlines that just
/// stopped while the message directly above said "…", i.e. the two surfaces
/// disagreed about completeness.
fn comptime_traceback_labels<'src>(
    span: Span,
    traceback: &Traceback,
) -> crate::diagnostics::CovariantVec<'src, Label<'src>, 1> {
    // One base label, at most one secondary label per distinct frame up to the cap, plus the
    // truncation marker.  The *upper bound* is `1 + frames + marker`; the common recursive shape
    // yields only the base label (every frame sits at the primary span), so `wanted` is an upper
    // bound, not a count.  Construct inline and reserve that bound **only before the first
    // secondary push**: the one-label case keeps its zero allocations (the old `with_capacity`
    // allocated ~17 slots for it), while the multi-label case still pays one exact reserve instead
    // of the 1→2→4→8→16 growth chain.
    let frames_cap = traceback.len().min(MAX_TRACEBACK_FRAMES);
    let wanted = 1 + frames_cap + usize::from(traceback.dropped_new());
    let mut labels: crate::diagnostics::CovariantVec<'src, Label<'src>, 1> =
        crate::diagnostics::CovariantVec::new();
    labels.push(Label::new(
        span,
        crate::diagnostics::i18n::fluent::label_comptime_eval_error().lift(),
    ));
    let mut reserved = false;
    // Dedup key is the span alone — one underline cannot show two texts — and it
    // is a **set**, not a run: `[fnDef@(7,9), Assertion@(2,3), fnDef@(7,9)]` is a
    // legitimate recursive traceback shape, and a run-based check emitted two
    // identical underlines at (7,9) for it.  The message path keeps its
    // `(reason, span)` run policy because a *line* can carry two reasons; that
    // asymmetry is deliberate and documented there.
    //
    // Frames located at the primary span are excluded: a secondary underline under
    // the primary annotation is noise, and the message still lists them.
    // Inline capacity = the frame cap (`MAX_TRACEBACK_FRAMES` = 16 slots): the buffer only spills
    // once a traceback carries more distinct frames than the cap allows, i.e. never on input the cap
    // accepts.  Derive the capacity from the constant — the literal `4` this comment used to cite
    // predated the cap and would have made every recursive traceback spill.
    let mut emitted_spans: crate::smallvec::SmallVec<[Span; MAX_TRACEBACK_FRAMES]> =
        crate::smallvec::SmallVec::new();
    let mut emitted = 0usize;
    for (reason, tb_span) in traceback.iter() {
        let Some(tb) = *tb_span else {
            // `None` frames have no position; message-only, and transparent to the
            // set check (they never occupy a span).
            continue;
        };
        if tb == span || emitted_spans.contains(&tb) {
            continue;
        }
        // Dedup before the cap, exactly as the message path does: a duplicate
        // costs no budget and must not produce a marker for output not omitted.
        debug_assert!(
            emitted < MAX_TRACEBACK_FRAMES,
            "the window yields at most `WINDOW == MAX_TRACEBACK_FRAMES` frames, so the cap \
             cannot be exceeded — a `HEAD`/`TAIL` bump must keep `MAX` derived from `WINDOW`"
        );
        emitted_spans.push(tb);
        emitted += 1;
        if !reserved {
            labels.reserve(wanted.saturating_sub(1));
            reserved = true;
        }
        labels.push(Label::secondary(tb, crate::diagnostics::LabelText::slug(reason.slug())));
    }
    // The marker is decided at push time: `dropped_new` is true iff the window elided a frame
    // whose content it does not show.  There is deliberately no separate cap belt: the window
    // yields at most `WINDOW` frames and `MAX_TRACEBACK_FRAMES` is *derived* from `WINDOW`, so a
    // "window larger than the cap" state cannot exist (the old `cut` belt documented a scenario
    // its own derivation excluded).
    // Anchor the marker on the last **frame** span, never on `labels.last()`: when every located
    // frame sits at the primary span (pure recursion at one site) the last label *is* the primary
    // one, and a second label on that span duplicates the underline.  With no non-primary frame
    // there is no marker at all — the message's own `…` carries the elision signal.
    if traceback.dropped_new()
        && let Some(&last) = emitted_spans.last()
    {
        // A **slug**, not the frozen bullet text: the marker is a locale-owned
        // punctuation mark, and freezing it at humanize time inverted the
        // freeze windows (messages freeze at humanize, labels resolve at
        // render).  `comptime-frames-omitted` resolves to the same "· …" text
        // through the zero-argument cache the other label slugs use.
        labels.push(Label::secondary(
            last,
            crate::diagnostics::LabelText::slug("comptime-frames-omitted"),
        ));
    }
    labels
}

/// Build a `Comptime` message, appending the call stack when there is one.
///
/// **Laziness.**  Both shapes are lazy: with an empty traceback this is the plain [`DiagMessage`]
/// slug, and with a non-empty one it is a [`DiagMessage::Joined`] whose parts are resolved at the
/// render boundary — a mid-session `Lang` switch therefore reproduces the whole block in the new
/// language.  An earlier revision rendered the base message eagerly (there was no composed form
/// then) and documented that freeze as an intentional asymmetry; `Joined` removed it, and
/// `comptime_message_stays_lazy_with_and_without_a_traceback` pins the current behaviour.  The
/// remaining eager/lazy split is messages vs. **labels** (see `Humanizer::labels`), which is a
/// different axis.
fn comptime_message_with_traceback<'src>(
    kind: &ComptimeErrorKind,
    traceback: &Traceback,
) -> DiagMessage<'src> {
    let msg = comptime_message(kind);
    if traceback.is_empty() {
        return msg;
    }
    // **Lazy composition.**  This used to render the base message here and append a
    // pre-built header and frame list, which froze every piece in whichever language
    // was active at *construction* — the module's one mixed-language window (the base
    // message could be English while the frames, rendered a moment later, were
    // Russian).  `DiagMessage::Joined` defers all of it to the render boundary, so a
    // mid-session language switch reproduces the whole block in the new language.
    //
    // The layout pieces (`"\n\n"`, the per-frame `"\n"` separator, the two-space
    // indent) stay static because they are layout, not words.  The bullet is a **zero-arg slug**,
    // not a `Static` captured here: fetching `comptime_frame_bullet()` at construction froze the
    // bullet's locale into the `Joined`, which was the one remaining eager component in a form
    // whose whole point is render-time localization (`Joined` defers the base message and the
    // header).  As a slug it resolves through the same zero-arg cache the streaming renderer
    // uses, so the two paths stay byte-identical under a mid-message language switch.
    let bullet = || DiagMessage::Slug {
        slug: "comptime-frame-bullet",
        pairs: smallvec::smallvec![],
    };
    // **Exact capacity.**  The emitted-frame count is not `traceback.len()`: the
    // adjacent-run dedup below can skip frames, and the cap can stop the walk
    // early, so the old `4 + 5 * frames_cap + 4` reserve over-booked by the
    // skipped frames' worth of parts (and the marker term was booked even when
    // no marker was emitted).
    //
    // The window holds at most `Traceback::WINDOW` frames and
    // `MAX_TRACEBACK_FRAMES` equals it, so the *chosen* frames fit a fixed
    // stack array — the exact part count is known before the vector is
    // allocated, and the dedup rule exists in **one** place instead of two
    // copies that could disagree.
    let mut chosen: [Option<(ComptimeReason, Option<Span>)>; Traceback::WINDOW] =
        [None; Traceback::WINDOW];
    let mut count = 0usize;
    let mut prev: Option<(ComptimeReason, Option<Span>)> = None;
    // "Was anything **new** omitted?" — answered by the marker `dropped_new`, which the window sets
    // at push time.  There used to be a `shown: SmallVec<..>` here collecting every printed frame so
    // the marker could scan the tail; the window's `dropped_new` replaced that question, and the
    // buffer became a dead 192-byte stack residue that still pushed once per printed frame.  Deleted
    // rather than left as a misleading vestige.
    let mut truncated = traceback.dropped_new();
    for (reason, span) in traceback.iter() {
        // Dedup **before** the cap: a frame identical to the last emitted one would be
        // skipped anyway, so counting it against the budget both wasted a slot and —
        // when it was the only remaining frame — printed a truncation marker for
        // output that omitted nothing.
        if prev == Some((*reason, *span)) {
            continue;
        }
        if count == MAX_TRACEBACK_FRAMES {
            // Unreachable with `WINDOW == MAX_TRACEBACK_FRAMES` (the window cannot hold more than
            // the cap); the belt stays for a future divergence, and it must mark, because having
            // stopped before the window's end genuinely omits retained frames.
            truncated = true;
            break;
        }
        prev = Some((*reason, *span));
        chosen[count] = Some((*reason, *span));
        count += 1;
    }
    // Derived, not hand-summed.  Four parts before the frames (`msg`, blank line, header, leading
    // newline); the **first** frame contributes four (indent, bullet, gap, slug — it has no
    // separator), each later frame five (`"\n"` + those four), and the truncation marker four.
    const PARTS_BEFORE_FRAMES: usize = 4; // msg, blank line, header, leading newline
    const PARTS_PER_FRAME: usize = 5; // newline, indent, bullet, gap, slug
    const PARTS_FOR_MARKER: usize = 4;
    // `5 * count - 1`: the first frame has no separator, so it contributes one
    // fewer part than the rest.
    let frame_parts = count.saturating_mul(PARTS_PER_FRAME).saturating_sub(1);
    let marker_parts = if truncated { PARTS_FOR_MARKER } else { 0 };
    let mut parts: Vec<DiagMessage<'src>> = Vec::with_capacity(
        PARTS_BEFORE_FRAMES.saturating_add(frame_parts).saturating_add(marker_parts),
    );
    parts.push(msg);
    parts.push(DiagMessage::Static(Cow::Borrowed("\n\n")));
    parts.push(DiagMessage::Slug {
        slug: "comptime-call-stack-header",
        pairs: SmallVec::new(),
    });
    parts.push(DiagMessage::Static(Cow::Borrowed("\n")));
    // Dedup key is `(reason, span)`, not the span alone: comptime recursion produces
    // runs of *identical* frames and collapsing those is the point, while two
    // different reasons at one span (macro expansion can share a span) are distinct
    // context and both belong in the message.  The labels path below collapses by
    // span alone, because one underline cannot show two texts — that asymmetry is
    // deliberate, not drift.
    //
    // `None` frames are emitted as a visible line here, so they legitimately
    // interrupt a run; the labels path skips them *before* the run check, making
    // them transparent there.  Each behaviour matches what its surface shows.
    for (reason, span) in chosen[..count].iter().copied().flatten() {
        // The separator goes before every frame but the first.
        if parts.len() > PARTS_BEFORE_FRAMES {
            parts.push(DiagMessage::Static(Cow::Borrowed("\n")));
        }
        // Indent is layout; the bullet itself is a zero-arg slug resolved at render, so it
        // cannot freeze the construction-time locale the way a `Static` would.
        parts.push(DiagMessage::Static(Cow::Borrowed("  ")));
        parts.push(bullet());
        parts.push(DiagMessage::Static(Cow::Borrowed(" ")));
        parts.push(match span {
            Some(span) => DiagMessage::Slug {
                slug: "comptime-frame-offset",
                pairs: smallvec::smallvec![
                    pair("reason", Cow::Borrowed(reason.as_str())),
                    pair("offset", Cow::Owned(span.start.to_string())),
                ],
            },
            None => DiagMessage::Slug {
                slug: "comptime-frame",
                pairs: smallvec::smallvec![pair("reason", Cow::Borrowed(reason.as_str()))],
            },
        });
    }
    if truncated {
        // Pure punctuation plus the locale's marker, so the truncation needs no
        // translated words and cannot drift from the locales.
        parts.push(DiagMessage::Static(Cow::Borrowed("\n")));
        parts.push(DiagMessage::Static(Cow::Borrowed("  ")));
        parts.push(bullet());
        parts.push(DiagMessage::Static(Cow::Borrowed(" …")));
    }
    DiagMessage::joined(parts)
}

/// Feed a `DiagMessage`'s *identity* — structural tags plus length-prefixed slug/fields.
///
/// The single walker for both `DiagnosticKind::feed_identity`'s default arm and any caller that
/// has a materialized message.  `Static` text is hashed because it *is* the identity of a
/// hand-built message; a kind-built message's layout statics are constants, so this stays stable.
/// The tags (`0`/`1`/`2`) and the length prefixes are the encoding `stable_id` used before this
/// helper existed, so extracting it changes no id.
pub(crate) fn feed_message_identity(msg: &DiagMessage<'_>, feed: &mut impl FnMut(&[u8])) {
    fn field(feed: &mut impl FnMut(&[u8]), s: &str) {
        feed(&(s.len() as u64).to_le_bytes());
        feed(s.as_bytes());
    }
    // A **frame** stack, not a per-part stack: `joined()` bounds depth but not width, and a
    // comptime message is a flat `Joined` of `8 + 5 * frames` parts.  Each frame is
    // `(remaining slice, cursor)`; `SmallVec` keeps the one-frame case allocation-free.
    let mut frames: smallvec::SmallVec<[(&[DiagMessage<'_>], usize); 4]> =
        smallvec::SmallVec::new();
    frames.push((std::slice::from_ref(msg), 0));
    loop {
        let Some(frame) = frames.last_mut() else {
            break;
        };
        let (slice, cursor) = (frame.0, frame.1);
        if cursor == slice.len() {
            frames.pop();
            continue;
        }
        frame.1 = cursor + 1;
        match &slice[cursor] {
            DiagMessage::Static(text) => {
                feed(&[0u8]);
                field(feed, text.as_ref());
            }
            DiagMessage::Slug { slug, pairs } => {
                feed(&[1u8]);
                field(feed, slug);
                for (key, value) in pairs {
                    field(feed, key);
                    field(feed, value.as_ref());
                }
            }
            DiagMessage::Joined(parts) => {
                feed(&[2u8]);
                frames.push((parts.as_slice(), 0));
            }
        }
    }
}

impl<'src> DiagnosticKind<'src> {
    /// Feed this kind's message identity without materializing a `DiagMessage` where the kind can
    /// derive it structurally.
    ///
    /// The `Comptime` arm is the reason this exists: its `message()` builds a whole `Joined`
    /// (`Vec` + boxed slice) per `stable_id` miss and hashes the locale-owned bullet `Static`.
    /// Every other variant's message is a single small `Slug`, so the generic walk is exact and
    /// cheap there.
    pub(crate) fn feed_identity(&self, feed: &mut impl FnMut(&[u8])) {
        fn field(feed: &mut impl FnMut(&[u8]), s: &str) {
            feed(&(s.len() as u64).to_le_bytes());
            feed(s.as_bytes());
        }
        /// `pair()`'s capping without the payload clone: `capped_payload` allocates only when the
        /// value really exceeds `MAX_PAYLOAD_CHARS`, so the common case borrows.
        fn field_capped(feed: &mut impl FnMut(&[u8]), s: &str) {
            let capped = capped_payload(Cow::Borrowed(s));
            feed(&(capped.len() as u64).to_le_bytes());
            feed(capped.as_ref().as_bytes());
        }
        // Feed the exact byte sequence `feed_message_identity(&self.message())` produces for a
        // single `Slug` — `[1]`, slug, then each `(key, value)` in order — without materializing
        // the `Slug` (which clones every `Cow::Owned` payload and allocates the pairs `SmallVec`).
        // `Comptime` was the only structural arm before; it avoids a whole `Joined`.
        //
        // `Comptime` avoids a whole `Joined`; `TypeMismatch` is structural too, because the
        // generic walk would hash the `ctx` pair's Fluent-resolved value (a locale dependency);
        // its slug/pair order come from the same predicates `type_mismatch_message` uses.  The
        // former trailing `TypeMismatch => feed_message_identity(&self.message(), feed)` arm was
        // unreachable (the structural arm above matches every value) and is deleted — deleting the
        // structural arm instead would silently restore the locale-dependent ids.
        match self {
            DiagnosticKind::TypeMismatch {
                expected,
                found,
                reason,
                context,
                // Excluded **by contract**: the id names the finding, not its location.
                // Spelled out instead of `..` so a future field cannot join the diagnostic
                // (or be silently left out of its identity) without a decision here.
                span: _,
                found_span: _,
            } => {
                // Structural, not the generic walk: the generic walk hashes the `ctx` pair's
                // *value*, and that value is `TypeCtx::label()` — Fluent-resolved text.  Hashing it
                // made `stable_id` depend on the ambient language for one finding, which this module
                // forbids (`ComptimeReason::identity_index`: "hashing that would make `stable_id`
                // change with `Lang::set` for the same finding").  The context contributes its
                // `slot()` instead: language-invariant and constant per variant.  The slug and the
                // pair order come from the same predicates the message builder uses, so there is
                // still exactly one source of truth.  Ids for ctx-carrying mismatches change once
                // (this accessor's contract: a cross-*run* key).
                let has_ctx = type_mismatch_has_ctx(*context);
                let reason = reason.as_ref().filter(|r| !r.is_empty());
                feed(&[1u8]);
                field(feed, type_mismatch_slug(has_ctx, reason.is_some()));
                field(feed, "expected");
                field_capped(feed, expected);
                field(feed, "found");
                field_capped(feed, found);
                if let Some(ctx) = context.filter(|c| !matches!(c, TypeCtx::Unspecified)) {
                    field(feed, "ctx");
                    // Length-prefixed like every other field, so the walk stays unambiguous — but the
                    // payload is the 1-byte slot, not a localized string.
                    feed(&1u64.to_le_bytes());
                    feed(&[ctx.slot() as u8]);
                }
                if let Some(r) = reason {
                    field(feed, "reason");
                    field_capped(feed, r);
                }
            }
            DiagnosticKind::Comptime {
                kind,
                traceback,
                // The traceback's frame spans are part of the message identity (fed below);
                // the top-level span is location, not identity.
                span: _,
            } => feed_comptime_identity(kind, traceback, feed),
            DiagnosticKind::NoSuchField {
                field_name,
                type_name,
                span: _,
            } => {
                feed(&[1u8]);
                field(feed, "field-not-found");
                field(feed, "field");
                field_capped(feed, field_name);
                field(feed, "type");
                field_capped(feed, type_name);
            }
            DiagnosticKind::ArgumentTypeMismatch {
                callee,
                param_name,
                expected,
                found,
                span: _,
                param_span: _,
            } => {
                feed(&[1u8]);
                field(feed, "argument-type-mismatch");
                field(feed, "callee");
                field_capped(feed, callee);
                field(feed, "param");
                field_capped(feed, param_name);
                field(feed, "expected");
                field_capped(feed, expected);
                field(feed, "found");
                field_capped(feed, found);
            }
            DiagnosticKind::NameNotFound {
                name,
                span: _,
                // Suggestions are structured text, but they are not part of the finding's
                // identity: two misses for one name with different suggestion sets dedupe to
                // one finding, which is the dedup behaviour this id exists for.
                suggestions: _,
            } => {
                feed(&[1u8]);
                field(feed, "name-not-found");
                field(feed, "name");
                field_capped(feed, name);
            }
            DiagnosticKind::DuplicateDefinition {
                name,
                this_span: _,
                original_span: _,
            } => {
                feed(&[1u8]);
                field(feed, "duplicate-definition");
                field(feed, "name");
                field_capped(feed, name);
            }
            DiagnosticKind::ContractNonBool {
                clause,
                found,
                span: _,
            } => {
                feed(&[1u8]);
                field(feed, "contract-non-bool");
                field(feed, "clause");
                field_capped(feed, clause);
                field(feed, "found");
                field_capped(feed, found);
            }
            DiagnosticKind::ImplMissingMethod {
                trait_name,
                method_name,
                impl_span: _,
                trait_span: _,
            } => {
                feed(&[1u8]);
                field(feed, "impl-missing-method");
                field(feed, "trait");
                field_capped(feed, trait_name);
                field(feed, "method");
                field_capped(feed, method_name);
            }
        }
    }
}

/// Identity of a Comptime diagnostic: base message + frame list, without the `Joined`
/// materialization and without the locale-owned bullet.
///
/// The emitted-frame sequence (dedup by `(reason, span)`, `MAX_TRACEBACK_FRAMES` cap, truncation
/// marker) mirrors `comptime_message_with_traceback`.  A drift between the two changes ids only —
/// never rendering — and `comptime_traceback_stable_id_is_locale_independent` pins the bullet and
/// the base/frame distinction.  Span `start` (what `comptime-frame-offset` renders) is hashed, not
/// the localized frame text; the reason's stable [`ComptimeReason::identity_index`] replaces
/// `as_str()`.
fn feed_comptime_identity(
    kind: &ComptimeErrorKind,
    traceback: &Traceback,
    feed: &mut impl FnMut(&[u8]),
) {
    // The same framing `feed_message_identity` uses (they are local to `feed_identity`, so this
    // function needs its own copies; `comptime_base_identity_matches_the_message_walk` keeps the
    // three in agreement byte for byte).
    fn field(feed: &mut impl FnMut(&[u8]), s: &str) {
        feed(&(s.len() as u64).to_le_bytes());
        feed(s.as_bytes());
    }
    fn field_capped(feed: &mut impl FnMut(&[u8]), s: &str) {
        let capped = capped_payload(Cow::Borrowed(s));
        feed(&(capped.len() as u64).to_le_bytes());
        feed(capped.as_ref().as_bytes());
    }
    feed(&[2u8]); // same Joined tag the generic walk uses
    // Base message fed **structurally**: `[1]`, slug, then the capped `e` pair — exactly what
    // `feed_message_identity(&comptime_message(kind))` emits, without constructing the `Slug` (which
    // allocated a `String` for the payload and a `DiagMessage` per stable-id computation).  The two
    // tables below are checked against `comptime_message`'s output for **every** variant by
    // `comptime_base_identity_matches_the_message_walk`, including an over-cap payload, so this is
    // one mapping guarded mechanically rather than a second source of truth by convention.
    feed(&[1u8]);
    field(feed, comptime_slug(kind));
    if let Some(payload) = comptime_payload(kind) {
        field(feed, "e");
        field_capped(feed, payload);
    }
    if traceback.is_empty() {
        return;
    }
    // Identity-only marker for the frame list (the generic walk would feed the header/layout
    // statics; they are constants, so one tag is enough and keeps the bullet out of the id).
    feed(&[3u8]);
    let mut emitted = 0usize;
    let mut prev: Option<(ComptimeReason, Option<Span>)> = None;
    let mut truncated = traceback.dropped_new();
    for (reason, span) in traceback.iter() {
        if prev == Some((*reason, *span)) {
            continue;
        }
        if emitted == MAX_TRACEBACK_FRAMES {
            truncated = true;
            break;
        }
        prev = Some((*reason, *span));
        emitted += 1;
        feed(&[4u8]);
        feed(&[reason.identity_index()]);
        match span {
            Some(span) => {
                feed(&[1u8]);
                // Only `start`: the frame line renders the offset `start` and nothing reads `end`,
                // so two frames differing solely in `end` render identically and deliberately
                // share an id.  Feed `end` too if a future surface ever shows it.
                feed(&span.start.to_le_bytes());
            }
            None => feed(&[0u8]),
        }
    }
    feed(&[u8::from(truncated)]);
}

impl<'src> DiagnosticKind<'src> {
    /// Render this kind's message straight into `out`, without materializing a `DiagMessage`.
    ///
    /// `Comptime` is the reason this exists — with a traceback `message()` builds a `Joined` of up
    /// to `4 + 5 * frames + 4` parts (a `Vec`, a boxed slice, and a `Cow` shell per part) that
    /// `humanize` immediately consumes, and even with an empty traceback the payload-bearing
    /// `comptime_message` copies the whole payload before the 512-char cap.  Every other variant's
    /// message is one small slug or a static, so the generic walk is already allocation-light there.
    ///
    /// Byte-identical to `self.message().render_into(out)`; pinned by
    /// `render_message_into_matches_the_joined_walk`.
    pub(crate) fn render_message_into(&self, out: &mut String) {
        match self {
            DiagnosticKind::Comptime {
                kind, traceback, ..
            } => render_comptime_into(kind, traceback, out),
            _ => self.message().render_into(out),
        }
    }
}

/// The streaming twin of `comptime_message_with_traceback`'s `Joined` layout.
///
/// One `lang_idx` for the whole composition — the `Joined` walker resolves the language once, and
/// resolving it per part would let a concurrent `Lang::set` mix languages inside one message.
/// Format a `u32` into ASCII digits in `buf`, returning the used slice.
fn stack_u32(mut n: u32, buf: &mut [u8; 10]) -> &str {
    let mut i = buf.len();
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    std::str::from_utf8(&buf[i..]).expect("ASCII digits")
}

fn render_comptime_into(kind: &ComptimeErrorKind, traceback: &Traceback, out: &mut String) {
    use crate::diagnostics::i18n::{Lang, render_slug_ref_with};
    let lang_idx = Lang::current().index();
    // Borrow the payload instead of building a whole `DiagMessage`: this function
    // renders and returns, so the `'src` constraint that forces
    // `comptime_message`'s owned `Cow` (the `Humanizer` shape) does not apply.
    let pairs: crate::smallvec::SmallVec<[(&'static str, Cow<'_, str>); 1]> =
        match comptime_payload(kind) {
            Some(e) => smallvec![("e", capped_payload_str(e))],
            None => smallvec![],
        };
    render_slug_ref_with(lang_idx, comptime_slug(kind), &pairs, out);
    // Empty traceback: the base message is the whole message, so stop before the header/call
    // stack (matches `comptime_message_with_traceback`'s empty arm byte for byte).
    if traceback.is_empty() {
        return;
    }
    out.push_str("\n\n");
    render_slug_ref_with(lang_idx, "comptime-call-stack-header", &[], out);
    out.push('\n');
    // Exactly `comptime_message_with_traceback`'s loop: dedup before the cap (an identical frame
    // would be skipped anyway and must not consume a slot or arm the marker), then the per-frame
    // `"\n"` separator, two-space indent, locale bullet slug, gap and frame slug.
    let mut emitted = 0usize;
    let mut prev: Option<(ComptimeReason, Option<Span>)> = None;
    let mut truncated = traceback.dropped_new();
    for (reason, span) in traceback.iter() {
        if prev == Some((*reason, *span)) {
            continue;
        }
        if emitted == MAX_TRACEBACK_FRAMES {
            truncated = true;
            break;
        }
        prev = Some((*reason, *span));
        if emitted > 0 {
            out.push('\n');
        }
        emitted += 1;
        out.push_str("  ");
        render_slug_ref_with(lang_idx, "comptime-frame-bullet", &[], out);
        out.push(' ');
        match span {
            Some(span) => {
                // Stack-formatted: `to_string()` allocated one tiny `String` per
                // positioned frame (up to 16 per traceback) for digits the render
                // consumes synchronously.
                let mut buf = [0u8; 10];
                let offset = stack_u32(span.start, &mut buf);
                render_slug_ref_with(
                    lang_idx,
                    "comptime-frame-offset",
                    &[
                        ("reason", Cow::Borrowed(reason.as_str())),
                        ("offset", Cow::Borrowed(offset)),
                    ],
                    out,
                )
            }
            None => render_slug_ref_with(
                lang_idx,
                "comptime-frame",
                &[("reason", Cow::Borrowed(reason.as_str()))],
                out,
            ),
        }
    }
    if truncated {
        out.push_str("\n  ");
        render_slug_ref_with(lang_idx, "comptime-frame-bullet", &[], out);
        out.push_str(" …");
    }
}

impl<'src> Humanizer<'src> for DiagnosticKind<'src> {
    fn message(&self) -> DiagMessage<'src> {
        match self {
            DiagnosticKind::TypeMismatch {
                expected,
                found,
                reason,
                context,
                ..
            } => type_mismatch_message(expected, found.clone(), reason.clone(), *context),
            DiagnosticKind::NoSuchField {
                field_name,
                type_name,
                ..
            } => DiagMessage::Slug {
                slug: "field-not-found",
                pairs: smallvec![
                    pair("field", field_name.clone()),
                    pair("type", type_name.clone()),
                ],
            },
            DiagnosticKind::ArgumentTypeMismatch {
                callee,
                param_name,
                expected,
                found,
                ..
            } => DiagMessage::Slug {
                slug: "argument-type-mismatch",
                pairs: smallvec![
                    pair("callee", callee.clone()),
                    pair("param", param_name.clone()),
                    pair("expected", expected.clone()),
                    pair("found", found.clone()),
                ],
            },
            DiagnosticKind::NameNotFound { name, .. } => DiagMessage::Slug {
                slug: "name-not-found",
                pairs: smallvec![pair("name", name.clone())],
            },
            DiagnosticKind::DuplicateDefinition { name, .. } => DiagMessage::Slug {
                slug: "duplicate-definition",
                pairs: smallvec![pair("name", name.clone())],
            },
            DiagnosticKind::ContractNonBool { clause, found, .. } => DiagMessage::Slug {
                slug: "contract-non-bool",
                pairs: smallvec![pair("clause", clause.clone()), pair("found", found.clone())],
            },
            DiagnosticKind::ImplMissingMethod {
                trait_name,
                method_name,
                ..
            } => DiagMessage::Slug {
                slug: "impl-missing-method",
                pairs: smallvec![
                    pair("trait", trait_name.clone()),
                    pair("method", method_name.clone()),
                ],
            },
            DiagnosticKind::Comptime {
                kind, traceback, ..
            } => comptime_message_with_traceback(kind, traceback),
        }
    }

    fn for_each_label(&self, f: &mut dyn FnMut(Label<'src>)) {
        match self {
            DiagnosticKind::TypeMismatch {
                span,
                found_span,
                expected,
                found,
                ..
            } => {
                // Pass the `Cow` straight through: the generated wrapper is
                // lifetime-parametric, so a borrowed type name stays borrowed
                // instead of being formatted into a fresh `String`.
                f(Label::new(
                    *span,
                    crate::diagnostics::LabelText::slug1(
                        "label-expected",
                        capped_payload(expected.clone()),
                    ),
                ));
                if let Some(fs) = found_span {
                    // `found` is already a `Cow`: a borrowed type name
                    // clones as a pointer copy with no `format!` buffer.
                    // (An owned one still copies, exactly as before.)
                    f(Label::secondary(*fs, capped_payload(found.clone())));
                }
            }
            DiagnosticKind::NoSuchField { span, .. } => {
                f(Label::new(
                    *span,
                    crate::diagnostics::LabelText::slug("label-field-not-found"),
                ));
            }
            DiagnosticKind::ArgumentTypeMismatch {
                span,
                param_span,
                expected,
                found,
                ..
            } => {
                f(Label::new(
                    *span,
                    crate::diagnostics::LabelText::slug_n(
                        "label-expected-found",
                        vec![
                            ("expected", capped_payload(expected.clone())),
                            ("found", capped_payload(found.clone())),
                        ],
                    ),
                ));
                if let Some(ps) = param_span {
                    f(Label::secondary(
                        *ps,
                        crate::diagnostics::LabelText::slug1(
                            "label-declared-here",
                            capped_payload(expected.clone()),
                        ),
                    ));
                }
            }
            DiagnosticKind::NameNotFound { span, .. } => {
                f(Label::new(
                    *span,
                    crate::diagnostics::LabelText::slug("label-not-in-scope"),
                ));
            }
            DiagnosticKind::DuplicateDefinition {
                this_span,
                original_span,
                ..
            } => {
                f(Label::new(
                    *this_span,
                    crate::diagnostics::LabelText::slug("label-duplicate-definition"),
                ));
                f(Label::secondary(
                    *original_span,
                    crate::diagnostics::LabelText::slug("label-first-defined-here"),
                ));
            }
            DiagnosticKind::ContractNonBool { span, .. } => {
                f(Label::new(
                    *span,
                    crate::diagnostics::LabelText::slug("label-expected-bool"),
                ));
            }
            DiagnosticKind::ImplMissingMethod {
                impl_span,
                trait_span,
                ..
            } => {
                f(Label::new(
                    *impl_span,
                    crate::diagnostics::LabelText::slug("label-method-missing"),
                ));
                f(Label::secondary(
                    *trait_span,
                    crate::diagnostics::LabelText::slug("label-required-by-trait"),
                ));
            }
            DiagnosticKind::Comptime {
                span, traceback, ..
            } => {
                // One implementation for both arms (dedup, cap, truncation
                // marker); see `comptime_traceback_labels`.
                // Positioned frames become secondary annotations (see the
                // helper's doc for the dedup/cap/marker policy, which the message
                // path mirrors).  This arm still collects the helper's vector; a
                // comptime traceback is the rare shape, so it is not on the
                // allocation-critical path the other arms are.
                for label in comptime_traceback_labels(*span, traceback) {
                    f(label);
                }
            }
        }
    }

    fn help(&self) -> Option<Cow<'src, str>> {
        match self {
            DiagnosticKind::TypeMismatch { .. } => {
                Some(crate::diagnostics::i18n::fluent::help_cast_or_change().lift())
            }
            DiagnosticKind::NameNotFound { suggestions, .. } => {
                name_not_found_help(suggestions.as_slice())
            }
            _ => None,
        }
    }
}

impl<'src> DiagnosticKind<'src> {
    /// Spans of this kind's **primary** annotations, without running the humanizer.
    ///
    /// `humanize`'s panic-repair path only needs the positions, but `labels()` resolves every
    /// label — a Fluent render plus allocation each, i.e. the most panic-prone machinery being
    /// re-entered inside panic containment.  Reading the variant's span fields directly makes that
    /// path O(1) field reads.  Kept in lockstep with the `Humanizer::labels` impl by
    /// `primary_spans_match_the_humanizers_primary_labels`, which walks one case per variant.
    pub(crate) fn primary_spans(&self) -> crate::smallvec::SmallVec<[Span; 1]> {
        let span = match self {
            DiagnosticKind::TypeMismatch { span, .. }
            | DiagnosticKind::NoSuchField { span, .. }
            | DiagnosticKind::ArgumentTypeMismatch { span, .. }
            | DiagnosticKind::NameNotFound { span, .. }
            | DiagnosticKind::ContractNonBool { span, .. }
            | DiagnosticKind::Comptime { span, .. } => *span,
            DiagnosticKind::DuplicateDefinition { this_span, .. } => *this_span,
            DiagnosticKind::ImplMissingMethod { impl_span, .. } => *impl_span,
        };
        let mut spans = crate::smallvec::SmallVec::new();
        spans.push(span);
        spans
    }

    /// Consume the kind, producing `(message, labels, help, suggestions)` in one pass.
    ///
    /// **Oracle-only in production.**  `Diagnostic::humanize` uses the borrowing
    /// `Humanizer` methods, so this consuming twin exists to keep the two paths
    /// differentially pinned (`humanizer_and_humanize_into_agree`).  Declaring that status
    /// beats leaving it accidental — and the paragraph below describes what resurrecting
    /// it would buy, not what production does today (it used to lead with the production
    /// framing, which is how a dead function gets "optimised" by mistake).
    ///
    /// **Decision: keep it as the differential oracle, do not resurrect it.**
    /// Resurrecting it would mean `Diagnostic::humanize` consumes a clone of the kind
    /// (`Arc::make_mut`), which reintroduces the per-emit kind clone the borrowing path
    /// exists to avoid on the *cold* path where it would not pay.  The oracle's value is
    /// that `humanizer_and_humanize_into_agree` compares both shapes field by field, so a
    /// change to either is caught; the cost is one `#[cfg_attr]` and a doc block, not a
    /// maintained production path.
    ///
    /// Why it is kept rather than deleted: shared fields (e.g. `TypeMismatch.expected`,
    /// used by both the message pairs and a label) move into one output and clone into the
    /// other — one clone instead of the two (`message` + `labels` each cloning under
    /// `&self`) that the separate `Humanizer` methods pay.  Paired with
    /// `DiagMessage::render_into_owned`, the Fluent argument map would receive the pairs by
    /// move too, so a `Cow::Owned` pair would skip its `String::clone` entirely.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn humanize_into(
        self,
    ) -> (
        DiagMessage<'src>,
        CovariantVec<'src, Label<'src>, 1>,
        Option<Cow<'src, str>>,
        Vec<Cow<'src, str>>,
    ) {
        use crate::diagnostics::i18n::fluent;
        match self {
            DiagnosticKind::TypeMismatch {
                expected,
                found,
                span,
                found_span,
                reason,
                context,
            } => {
                // `found` is needed twice only when there is a `found_span`
                // label; with no label the old `&found` signature cloned an owned
                // type name that was then dropped unused.
                let found_for_label = found_span.is_some().then(|| found.clone());
                // `reason` is owned here and not used again: move it.
                let message = type_mismatch_message(&expected, found, reason, context);
                let mut labels = CovariantVec::new();
                labels.push(Label::new(
                    span,
                    fluent::label_expected(capped_payload(expected)).lift(),
                ));
                if let (Some(fs), Some(found)) = (found_span, found_for_label) {
                    labels.push(Label::secondary(fs, capped_payload(found)));
                }
                (
                    message,
                    labels,
                    Some(fluent::help_cast_or_change().lift()),
                    vec![],
                )
            }
            DiagnosticKind::NoSuchField {
                field_name,
                type_name,
                span,
            } => {
                let message: DiagMessage = DiagMessage::Slug {
                    slug: "field-not-found",
                    pairs: smallvec![pair("field", field_name), pair("type", type_name)],
                };
                let mut labels = CovariantVec::new();
                labels.push(Label::new(span, fluent::label_field_not_found().lift()));
                (message, labels, None, vec![])
            }
            DiagnosticKind::ArgumentTypeMismatch {
                callee,
                param_name,
                expected,
                found,
                span,
                param_span,
            } => {
                let message = DiagMessage::Slug {
                    slug: "argument-type-mismatch",
                    pairs: smallvec![
                        pair("callee", callee),
                        pair("param", param_name),
                        pair("expected", expected.clone()),
                        pair("found", found.clone()),
                    ],
                };
                let mut labels = CovariantVec::new();
                // Three consumers of `expected` (message, first label, optional
                // second label); only the *last* may move.  Without a param span
                // the first label is the last, so it takes the value instead of a
                // clone — the common shape for a call-site argument.
                match param_span {
                    Some(ps) => {
                        labels.push(Label::new(
                            span,
                            fluent::label_expected_found(
                                capped_payload(expected.clone()),
                                capped_payload(found),
                            )
                            .lift(),
                        ));
                        labels.push(Label::secondary(
                            ps,
                            fluent::label_declared_here(capped_payload(expected)).lift(),
                        ));
                    }
                    None => {
                        labels.push(Label::new(
                            span,
                            fluent::label_expected_found(
                                capped_payload(expected),
                                capped_payload(found),
                            )
                            .lift(),
                        ));
                    }
                }
                (message, labels, None, vec![])
            }
            DiagnosticKind::NameNotFound {
                name,
                span,
                suggestions,
            } => {
                let message: DiagMessage = DiagMessage::Slug {
                    slug: "name-not-found",
                    pairs: smallvec![pair("name", name)],
                };
                let mut labels = CovariantVec::new();
                labels.push(Label::new(span, fluent::label_not_in_scope().lift()));
                let help = name_not_found_help_owned(suggestions);
                (message, labels, help, vec![])
            }
            DiagnosticKind::DuplicateDefinition {
                name,
                this_span,
                original_span,
            } => {
                let message = DiagMessage::Slug {
                    slug: "duplicate-definition",
                    pairs: smallvec![pair("name", name)],
                };
                let mut labels = CovariantVec::new();
                labels.push(Label::new(
                    this_span,
                    fluent::label_duplicate_definition().lift(),
                ));
                labels.push(Label::secondary(
                    original_span,
                    fluent::label_first_defined_here().lift(),
                ));
                (message, labels, None, vec![])
            }
            DiagnosticKind::ContractNonBool {
                clause,
                found,
                span,
            } => {
                let message = DiagMessage::Slug {
                    slug: "contract-non-bool",
                    pairs: smallvec![pair("clause", clause), pair("found", found)],
                };
                let mut labels = CovariantVec::new();
                labels.push(Label::new(span, fluent::label_expected_bool().lift()));
                (message, labels, None, vec![])
            }
            DiagnosticKind::ImplMissingMethod {
                trait_name,
                method_name,
                impl_span,
                trait_span,
            } => {
                let message = DiagMessage::Slug {
                    slug: "impl-missing-method",
                    pairs: smallvec![pair("trait", trait_name), pair("method", method_name)],
                };
                let mut labels = CovariantVec::new();
                labels.push(Label::new(impl_span, fluent::label_method_missing().lift()));
                labels.push(Label::secondary(
                    trait_span,
                    fluent::label_required_by_trait().lift(),
                ));
                (message, labels, None, vec![])
            }
            DiagnosticKind::Comptime {
                kind,
                span,
                traceback,
            } => {
                let message: DiagMessage<'src> = comptime_message_with_traceback(&kind, &traceback);
                // The borrowing arm and this one share `comptime_traceback_labels`
                // — this arm had once lost the dedup entirely (the differential
                // corpus had no consecutive-duplicate case).
                let labels = comptime_traceback_labels(span, &traceback);
                (message, labels, None, vec![])
            }
        }
    }
}

#[cfg(test)]
mod humanizer_differential_tests {
    use super::*;
    use crate::ast::{FileId, Span};

    /// `ComptimeReason::slot` is the single mapping behind both the identity hash and the label
    /// table: it must be a bijection over `0..7`, `identity_index` must equal it, and every slot
    /// must resolve to a distinct non-empty label.  This is what makes "one table, two consumers"
    /// safe — a reorder is caught here instead of silently desyncing `stable_id`s from labels.
    #[test]
    fn comptime_reason_slots_match_the_label_table() {
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let all = [
            ComptimeReason::ComptimeBlock,
            ComptimeReason::ComptimeFnDef,
            ComptimeReason::ComptimeFnCall,
            ComptimeReason::ComptimeTest,
            ComptimeReason::Assertion,
            ComptimeReason::TypeInfo,
            ComptimeReason::LayoutOf,
        ];
        let mut seen = [false; 7];
        let mut labels = std::collections::BTreeSet::new();
        for reason in all {
            let slot = reason.slot();
            assert!(slot < 7, "{reason:?} reported slot {slot}");
            assert!(!seen[slot], "slot {slot} claimed by two variants");
            seen[slot] = true;
            assert_eq!(usize::from(reason.identity_index()), slot, "{reason:?}");
            let label = reason.as_str();
            assert!(!label.is_empty(), "{reason:?} has an empty label");
            assert!(
                labels.insert(label.to_owned()),
                "duplicate label for {reason:?}"
            );
        }
        assert!(seen.iter().all(|&s| s), "slots must cover 0..7: {seen:?}");
    }

    /// The structural `feed_identity` arms must emit the exact bytes the generic
    /// `feed_message_identity(&self.message())` walk does: the clones went away, the ids must not
    /// move.  The over-cap case pins the `pair()` capping step as well — a structural arm that fed
    /// the raw payload would diverge exactly there.
    #[test]
    fn structural_identity_feeding_matches_the_generic_walk() {
        fn feed_bytes(kind: &DiagnosticKind<'_>) -> Vec<u8> {
            let mut out = Vec::new();
            kind.feed_identity(&mut |chunk| out.extend_from_slice(chunk));
            out
        }
        fn generic_bytes(kind: &DiagnosticKind<'_>) -> Vec<u8> {
            let mut out = Vec::new();
            super::feed_message_identity(&kind.message(), &mut |chunk| {
                out.extend_from_slice(chunk)
            });
            out
        }
        let mut cases = corpus();
        cases.push(DiagnosticKind::NoSuchField {
            field_name: Cow::Owned("f".repeat(MAX_PAYLOAD_CHARS * 3)),
            type_name: Cow::Borrowed("T"),
            span: span(0, 1),
        });
        for kind in &cases {
            let structural = feed_bytes(kind);
            if matches!(kind, DiagnosticKind::Comptime { .. }) {
                // The `Comptime` arm is deliberately **not** the generic walk: it hashes a compact
                // frame-list encoding instead of the `Joined`'s localized header/bullet statics
                // (`feed_comptime_identity`'s doc records that asymmetry, and
                // `comptime_traceback_stable_id_is_locale_independent` pins its stability).  Only
                // its non-emptiness belongs in this test.
                assert!(!structural.is_empty(), "empty identity for {kind:?}");
                continue;
            }
            if let DiagnosticKind::TypeMismatch { context, .. } = kind
                && super::type_mismatch_has_ctx(*context)
            {
                // Also deliberately not the generic walk: the generic walk hashes the `ctx` pair's
                // localized label, this arm hashes its `slot()`.  That divergence is the fix, and
                // `type_mismatch_identity_is_locale_independent` is its pin.  Byte equality still
                // has to hold for the *context-free* shapes, which the case above does not cover.
                assert!(!structural.is_empty(), "empty identity for {kind:?}");
                continue;
            }
            assert_eq!(
                structural,
                generic_bytes(kind),
                "structural identity feeding drifted for {kind:?}"
            );
        }
    }

    /// The streaming render must be byte-identical to materializing `kind.message()` and rendering
    /// it: the point is to remove the `Joined`, not to change a byte.
    #[test]
    fn render_message_into_matches_the_joined_walk() {
        use crate::diagnostics::i18n::{Lang, LangGuard, acquire_test_lang_lock};

        let _lock = acquire_test_lang_lock();
        let _en = LangGuard::new(Lang::En);

        let mut cases = corpus();
        // A full window plus evictions arms the truncation marker.
        let mut long = Traceback::new();
        for i in 0..(Traceback::WINDOW + 8) {
            let reason = if i % 3 == 0 {
                ComptimeReason::Assertion
            } else {
                ComptimeReason::ComptimeBlock
            };
            long.push((reason, Some(span(i as usize, i as usize + 1))));
        }
        cases.push(DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Overflow,
            span: span(0, 1),
            traceback: long,
        });
        // Consecutive identical frames: the dedup-before-cap branch.
        let mut dup = Traceback::new();
        for _ in 0..6 {
            dup.push((ComptimeReason::ComptimeBlock, Some(span(2, 3))));
        }
        cases.push(DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::TypeError("boom".into()),
            span: span(0, 1),
            traceback: dup,
        });
        // A span-less frame takes the other slug arm.
        cases.push(DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::AssertionFailed("x".into()),
            span: span(0, 1),
            traceback: Traceback::from(vec![(ComptimeReason::ComptimeBlock, None)]),
        });

        for kind in &cases {
            let mut streamed = String::new();
            kind.render_message_into(&mut streamed);
            let joined = kind.message().to_rendered();
            assert_eq!(streamed, joined, "streamed render diverged for {kind:?}");
            assert!(!streamed.is_empty(), "empty render for {kind:?}");
        }
    }

    /// The structural comptime base feed must equal `feed_message_identity(&comptime_message(kind))`
    /// for **every** variant, including an over-cap payload (where `field_capped` must reproduce
    /// `capped_payload`'s truncation exactly).  An empty traceback makes `feed_comptime_identity`
    /// return right after the base message, so this compares exactly the substituted part.
    #[test]
    fn comptime_base_identity_matches_the_message_walk() {
        fn structural(kind: &ComptimeErrorKind) -> Vec<u8> {
            let mut out = Vec::new();
            super::feed_comptime_identity(kind, &Traceback::default(), &mut |c| {
                out.extend_from_slice(c)
            });
            out
        }
        fn generic(kind: &ComptimeErrorKind) -> Vec<u8> {
            let mut out = Vec::new();
            // The same `Joined` tag `feed_comptime_identity` writes for the base message.
            out.extend_from_slice(&[2u8]);
            super::feed_message_identity(&super::comptime_message(kind), &mut |c| {
                out.extend_from_slice(c)
            });
            out
        }
        let over_cap: std::sync::Arc<str> = std::sync::Arc::from("y".repeat(MAX_PAYLOAD_CHARS * 3));
        let cases = [
            ComptimeErrorKind::StepLimitExceeded,
            ComptimeErrorKind::DivisionByZero,
            ComptimeErrorKind::Overflow,
            ComptimeErrorKind::Deferred,
            ComptimeErrorKind::TypeError(std::sync::Arc::from("Int<32>")),
            ComptimeErrorKind::AssertionFailed(std::sync::Arc::from("assert x > 0")),
            ComptimeErrorKind::UnknownIdentifier(std::sync::Arc::from("foo")),
            ComptimeErrorKind::NotComptimeAllowed(std::sync::Arc::from("syscall")),
            ComptimeErrorKind::SandboxViolation(std::sync::Arc::from("write")),
            ComptimeErrorKind::MemoryLimitExceeded(std::sync::Arc::from("64 MiB")),
            ComptimeErrorKind::Internal(std::sync::Arc::from("boom")),
            // Over-cap: exercises the truncation path, where the two implementations could differ.
            ComptimeErrorKind::TypeError(std::sync::Arc::clone(&over_cap)),
            ComptimeErrorKind::Internal(over_cap),
        ];
        for kind in &cases {
            assert_eq!(
                structural(kind),
                generic(kind),
                "comptime base identity drifted for {kind:?}"
            );
        }
    }

    /// `stable_id` must not depend on the ambient language — including through a `TypeMismatch`'s
    /// `ctx` pair.
    ///
    /// That pair's *value* used to be `TypeCtx::label()`, i.e. Fluent-resolved text, so the same
    /// finding hashed differently under `LANG=ru` and dedup across sessions depended on the user's
    /// locale.  The feed now carries the context's `slot()`.  This is the oracle the invariant never
    /// had: `structural_identity_feeding_matches_the_generic_walk` renders both sides under the same
    /// ambient language, so it cannot see a locale dependency at all.
    #[test]
    fn type_mismatch_identity_is_locale_independent() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let mk = |ctx: Option<TypeCtx>| {
            crate::diagnostics::Diagnostic::error_kind(DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Str"),
                span: span(0, 1),
                found_span: None,
                reason: None,
                context: ctx,
            })
        };
        for ctx in [
            Some(TypeCtx::Annotation),
            Some(TypeCtx::ReturnType),
            Some(TypeCtx::Unspecified),
            None,
        ] {
            crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);
            let en = mk(ctx).stable_id();
            crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::Ru);
            let ru = mk(ctx).stable_id();
            crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);
            assert_eq!(
                en, ru,
                "stable_id changed with the language for ctx {ctx:?}"
            );
        }
        // …and the slot must still *participate*: making the feed locale-invariant must not collapse
        // two different contexts onto one id (the message differ, so the ids must too).
        assert_ne!(
            mk(Some(TypeCtx::Annotation)).stable_id(),
            mk(Some(TypeCtx::ReturnType)).stable_id(),
            "the context slot must participate in the identity"
        );
        assert_ne!(
            mk(Some(TypeCtx::Annotation)).stable_id(),
            mk(Some(TypeCtx::Unspecified)).stable_id(),
            "a specified context must not hash like no context"
        );
    }

    /// `primary_spans` must equal the `Humanizer::labels` primary set for every variant: the
    /// panic-repair path reads it instead of rendering Fluent labels, so a variant added (or a
    /// primary/secondary field swapped) without updating it would silently lose or move the
    /// poisoned render's location.
    #[test]
    fn primary_spans_match_the_humanizers_primary_labels() {
        use crate::diagnostics::label::AnnotationKind;
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        for kind in corpus() {
            let want: Vec<Span> = Humanizer::labels(&kind)
                .iter()
                .filter(|l| matches!(l.kind, AnnotationKind::Primary))
                .map(|l| l.span)
                .collect();
            let got: Vec<Span> = kind.primary_spans().into_iter().collect();
            assert_eq!(got, want, "primary spans drifted for {kind:?}");
        }
    }

    fn span(a: usize, b: usize) -> Span {
        Span::new(FileId::DUMMY, a as u32, b as u32)
    }

    fn corpus() -> Vec<DiagnosticKind<'static>> {
        vec![
            DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("Int<32>"),
                found: Cow::Borrowed("Bool"),
                span: span(0, 3),
                found_span: Some(span(4, 8)),
                reason: Some(Cow::Borrowed("nope")),
                context: Some(TypeCtx::FunctionArg),
            },
            DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("A"),
                found: Cow::Borrowed("B"),
                span: span(0, 1),
                found_span: None,
                reason: None,
                context: None,
            },
            DiagnosticKind::TypeMismatch {
                expected: Cow::Borrowed("A"),
                found: Cow::Borrowed("B"),
                span: span(0, 1),
                found_span: None,
                reason: None,
                context: Some(TypeCtx::Unspecified),
            },
            DiagnosticKind::NoSuchField {
                field_name: Cow::Borrowed("x"),
                type_name: Cow::Borrowed("T"),
                span: span(2, 3),
            },
            DiagnosticKind::ArgumentTypeMismatch {
                callee: Cow::Borrowed("f"),
                param_name: Cow::Borrowed("a"),
                expected: Cow::Borrowed("Int"),
                found: Cow::Borrowed("Bool"),
                span: span(5, 6),
                param_span: Some(span(7, 8)),
            },
            DiagnosticKind::ArgumentTypeMismatch {
                callee: Cow::Borrowed("f"),
                param_name: Cow::Borrowed("a"),
                expected: Cow::Borrowed("Int"),
                found: Cow::Borrowed("Bool"),
                span: span(5, 6),
                param_span: None,
            },
            // Over-cap payloads: `capped_payload` must truncate the *labels* on both humanize
            // paths, not just the message pairs.  Every corpus payload used to be under the cap,
            // so the consuming path could skip the label cap and the differential still agreed.
            DiagnosticKind::ArgumentTypeMismatch {
                callee: Cow::Borrowed("f"),
                param_name: Cow::Borrowed("a"),
                expected: Cow::Owned("expected_".repeat(200)),
                found: Cow::Owned("found_".repeat(200)),
                span: span(5, 6),
                param_span: Some(span(7, 8)),
            },
            DiagnosticKind::ArgumentTypeMismatch {
                callee: Cow::Borrowed("f"),
                param_name: Cow::Borrowed("a"),
                expected: Cow::Owned("expected_".repeat(200)),
                found: Cow::Owned("found_".repeat(200)),
                span: span(5, 6),
                param_span: None,
            },
            DiagnosticKind::NameNotFound {
                name: Cow::Borrowed("n"),
                span: span(0, 1),
                suggestions: smallvec![Cow::Borrowed("m")],
            },
            DiagnosticKind::NameNotFound {
                name: Cow::Borrowed("n"),
                span: span(0, 1),
                suggestions: SmallVec::new(),
            },
            DiagnosticKind::DuplicateDefinition {
                name: Cow::Borrowed("d"),
                this_span: span(0, 1),
                original_span: span(2, 3),
            },
            DiagnosticKind::ContractNonBool {
                clause: Cow::Borrowed("requires"),
                found: Cow::Borrowed("Int"),
                span: span(4, 5),
            },
            DiagnosticKind::ImplMissingMethod {
                trait_name: Cow::Borrowed("Tr"),
                method_name: Cow::Borrowed("m"),
                impl_span: span(0, 1),
                trait_span: span(2, 3),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("boom".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::Assertion, Some(span(0, 1))),
                    (ComptimeReason::ComptimeBlock, None),
                ]
                .into(),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::StepLimitExceeded,
                span: span(0, 1),
                traceback: Traceback::new(),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::TypeError("x".into()),
                span: span(0, 1),
                traceback: Traceback::new(),
            },
            // Traceback shapes: the differential test's only populated traceback
            // used to have no consecutive-duplicate case, which is exactly how
            // the consuming path lost its run-dedup unnoticed.  Each shape below
            // exercises one branch of the run detectors in both paths.
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("dup".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                ]
                .into(),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("dup-primary".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::Assertion, Some(span(0, 1))),
                    (ComptimeReason::Assertion, Some(span(0, 1))),
                    (ComptimeReason::ComptimeFnCall, Some(span(4, 6))),
                ]
                .into(),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("none-interleaved".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                    (ComptimeReason::ComptimeBlock, None),
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                ]
                .into(),
            },
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("non-adjacent".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                    (ComptimeReason::Assertion, Some(span(2, 3))),
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                ]
                .into(),
            },
            // Distinct reasons at one span: the label path collapses them (one
            // underline cannot show two texts) while the message keeps both
            // lines; the asymmetry is pinned rather than accidental.
            DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::AssertionFailed("distinct-reasons".into()),
                span: span(0, 1),
                traceback: vec![
                    (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                    (ComptimeReason::Assertion, Some(span(7, 9))),
                ]
                .into(),
            },
        ]
    }

    fn render(m: DiagMessage<'_>) -> String {
        let mut out = String::new();
        m.render_into_owned(&mut out);
        out
    }

    fn label_key(l: &Label<'_>) -> (usize, usize, String) {
        (
            l.span.start_as_usize(),
            l.span.end_as_usize(),
            l.message.resolve().to_string(),
        )
    }

    /// Golden text, not self-consistency: the differential test above compares
    /// two hand-written paths that share every slug constant, so a misspelled
    /// slug or a missing pair renders verbatim in BOTH and still passes.  These
    /// assertions pin the rendered English (punctuation, order, composed
    /// suffix, frame dedup) against fixed expectations.
    #[test]
    fn golden_english_composition() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        // `LangGuard`, not a bare `Lang::set`: a failed assertion must not leave the
        // process-global latch at `En` for every later lock-holding test on this
        // (reused) worker thread.
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);

        let plain = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: None,
            context: None,
        };
        assert_eq!(
            render(plain.message()),
            "type mismatch: expected `int`, found `string`"
        );

        // The suffix punctuation and order live in Fluent
        // (`type-mismatch-ctx-reason`), so this is the real oracle for the
        // composition the old imperative `write!` append got wrong.
        let ctx_label = TypeCtx::ReturnType.label();
        let composed = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: Some("covariant position".into()),
            context: Some(TypeCtx::ReturnType),
        };
        assert_eq!(
            render(composed.message()),
            format!(
                "type mismatch: expected `int`, found `string` ({ctx_label}) — covariant position"
            )
        );

        // Comptime frames: localized frame text plus run-dedup of identical
        // consecutive spans (comptime recursion produces runs of them).
        let repeated = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::TypeError("boom".into()),
            span: span(0, 1),
            traceback: vec![
                (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
            ]
            .into(),
        };
        let out = render(repeated.message());
        let frame = format!("  · {} (offset 7)", ComptimeReason::ComptimeFnDef.as_str());
        assert_eq!(
            out.matches(&frame).count(),
            1,
            "consecutive identical frames must be deduped: {out}"
        );
        assert!(out.contains("comptime call stack"), "{out}");
        // The annotation set must follow the same run-dedup policy as the
        // message, or the renderer gets overlapping underlines the message
        // text does not explain.  Primary label + one collapsed frame.
        assert_eq!(
            repeated.labels().len(),
            2,
            "consecutive identical frames must collapse in labels too: {:?}",
            repeated
                .labels()
                .iter()
                .map(|l| l.message.resolve().to_string())
                .collect::<Vec<_>>()
        );
    }

    /// The richest message family — `TypeMismatch` with **both** ctx and reason —
    /// pushes four pairs.  `DiagMessage::Slug.pairs` is `SmallVec<[_; 4]>`, so that
    /// construction must stay inline; the constraint lives in another module and
    /// nothing pinned it, which means a change to `DiagMessage`'s capacity would
    /// silently heap-allocate on the most common rich error.
    #[test]
    fn four_pair_type_mismatch_message_stays_inline() {
        let kind = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: Some("why".into()),
            context: Some(TypeCtx::ReturnType),
        };
        match kind.message() {
            DiagMessage::Slug { pairs, .. } => {
                assert_eq!(pairs.len(), 4);
                assert!(
                    !pairs.spilled(),
                    "the four-pair TypeMismatch must fit the inline buffer"
                );
            }
            other => panic!("expected a slug, got {other:?}"),
        }
    }

    /// Two different reasons at one span: the message keeps both lines (a line can
    /// carry two texts), the labels collapse them to one underline (one underline
    /// cannot).  The asymmetry is documented; nothing pinned the labels half.
    #[test]
    fn distinct_reasons_at_one_span_collapse_in_labels_but_not_in_the_message() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let tb = vec![
            (ComptimeReason::ComptimeFnDef, Some(span(5, 6))),
            (ComptimeReason::ComptimeFnCall, Some(span(5, 6))),
        ];
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Deferred,
            span: span(0, 1),
            traceback: tb.into(),
        };
        assert_eq!(
            kind.labels().len(),
            2,
            "primary + one collapsed frame span: {:?}",
            kind.labels()
                .iter()
                .map(|l| l.message.resolve().to_string())
                .collect::<Vec<_>>()
        );
        let out = render(kind.message());
        assert_eq!(
            out.matches("(offset 5)").count(),
            2,
            "the message keeps both reasons: {out}"
        );
    }

    /// Every `TypeCtx` label must be non-empty in **every** locale, because
    /// `type_mismatch_message` now decides on the variant rather than on an empty
    /// string: an empty `type-ctx-field` translation would otherwise render the
    /// `type-mismatch-ctx` slug with an empty `{$ctx}`.
    #[test]
    fn type_ctx_labels_are_localized_everywhere() {
        use crate::diagnostics::i18n::{Lang, acquire_test_lang_lock};
        let _guard = acquire_test_lang_lock();
        let all = [
            TypeCtx::Annotation,
            TypeCtx::ReturnType,
            TypeCtx::BinOp,
            TypeCtx::FunctionArg,
            TypeCtx::Field,
            TypeCtx::TypeAlias,
            TypeCtx::Contract,
            TypeCtx::Inference,
        ];
        for lang in [Lang::En, Lang::Ru, Lang::Zh] {
            // `LangGuard` restores on drop (including on an assertion failure): a bare
            // `Lang::set` leaked a non-En latch into later tests when this one failed.
            let _lang = crate::diagnostics::i18n::LangGuard::new(lang);
            for ctx in all {
                let label = ctx.label();
                assert!(
                    !label.is_empty() && !label.contains("type-ctx-"),
                    "{ctx:?} has no {lang:?} label: {label:?}"
                );
            }
            // The padding variant stays empty everywhere, and never produces a pair.
            assert!(TypeCtx::Unspecified.label().is_empty());
        }
        // No trailing `Lang::set`: each iteration's `LangGuard` already restored the previous
        // latch, so a bare reset here would only leak a non-En value when the loop panics.
    }

    /// The payload budget: a pathological type name must not flow into the message
    /// verbatim (the one unbounded surface the traceback/chain caps did not cover).
    #[test]
    fn type_mismatch_payload_is_capped() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let huge = "T".repeat(10_000);
        let kind = DiagnosticKind::TypeMismatch {
            expected: huge.clone().into(),
            found: "int".into(),
            span: span(0, 1),
            found_span: None,
            reason: Some(huge.clone().into()),
            context: None,
        };
        let out = render(kind.message());
        assert!(
            out.chars().count() < MAX_PAYLOAD_CHARS * 3,
            "the rendered message must stay bounded, got {} chars",
            out.chars().count()
        );
        assert!(out.contains('…'), "truncation must be marked: {out:.80}");
        // A normal-length name is untouched (borrowed, no allocation).
        let small = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: None,
            context: None,
        };
        assert_eq!(
            render(small.message()),
            "type mismatch: expected `int`, found `string`"
        );

        // Every *other* family goes through the same cap.  Before it, six of seven
        // families and the whole label path flowed verbatim; the comptime payloads are
        // the most attacker-influenced text in the module (they embed evaluated user
        // expressions).
        let capped_kinds = [
            (
                "field-not-found",
                DiagnosticKind::NoSuchField {
                    field_name: huge.clone().into(),
                    type_name: huge.clone().into(),
                    span: span(0, 1),
                },
            ),
            (
                "argument-type-mismatch",
                DiagnosticKind::ArgumentTypeMismatch {
                    callee: huge.clone().into(),
                    param_name: huge.clone().into(),
                    expected: huge.clone().into(),
                    found: huge.clone().into(),
                    span: span(0, 1),
                    param_span: None,
                },
            ),
            (
                "name-not-found",
                DiagnosticKind::NameNotFound {
                    name: huge.clone().into(),
                    span: span(0, 1),
                    suggestions: SmallVec::new(),
                },
            ),
            (
                "contract-non-bool",
                DiagnosticKind::ContractNonBool {
                    clause: huge.clone().into(),
                    found: huge.clone().into(),
                    span: span(0, 1),
                },
            ),
        ];
        for (slug, kind) in capped_kinds {
            let out = render(kind.message());
            // The bound is per *payload*, not per message: `argument-type-mismatch`
            // carries four of them (callee/param/expected/found), so the worst legal
            // message is ~4 × the cap plus the localized chrome.  Uncapped these were
            // 4 × 10 000 chars.
            assert!(
                out.chars().count() < MAX_PAYLOAD_CHARS * 4 + 512,
                "{slug}: rendered message must stay bounded, got {} chars",
                out.chars().count()
            );
            assert!(out.contains('…'), "{slug}: truncation must be marked");
            // The label path is capped too (`label_expected`/`found`).  A label may
            // interpolate *two* capped payloads (`label_expected_found`), hence 2×cap;
            // uncapped, this label was 20 021 chars.
            for label in kind.labels() {
                assert!(
                    label.message.resolve().chars().count() <= MAX_PAYLOAD_CHARS * 2 + 64,
                    "{slug}: label payload unbounded ({})",
                    label.message.resolve().chars().count()
                );
            }
        }

        // `NameNotFound`: both dimensions of the suggestion list are bounded — count
        // (at most three Fluent renders) and length (each payload capped).
        let many = (0..64)
            .map(|i| Cow::Owned(format!("candidate{i}{}", "X".repeat(2_000))))
            .collect::<SmallVec<[Cow<'_, str>; 2]>>();
        let help = name_not_found_help(&many).expect("suggestions produce help");
        assert!(
            help.chars().count() < MAX_SUGGESTIONS_SHOWN * (MAX_PAYLOAD_CHARS + 64),
            "help must stay bounded, got {} chars",
            help.chars().count()
        );
        assert_eq!(
            help.matches("candidate").count(),
            MAX_SUGGESTIONS_SHOWN,
            "only {MAX_SUGGESTIONS_SHOWN} suggestions may be rendered: {help:.120}"
        );
        assert!(
            help.matches('…').count() >= 1,
            "each shown suggestion is capped"
        );
        // The owned twin must agree (they render through the same slug).
        assert_eq!(
            name_not_found_help_owned(many.clone()).as_deref(),
            Some(&*help),
            "owned and borrowed help builders must agree"
        );
    }

    /// Frames at the *primary* span are excluded from the labels but kept in the
    /// message — the third dedup rule in `comptime_traceback_labels`, stated on its
    /// doc and pinned here.
    #[test]
    fn frames_at_the_primary_span_are_message_only() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let tb = vec![
            (ComptimeReason::ComptimeFnDef, Some(span(0, 1))),
            (ComptimeReason::ComptimeFnCall, Some(span(4, 5))),
        ];
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Deferred,
            span: span(0, 1),
            traceback: tb.into(),
        };
        assert_eq!(
            kind.labels().len(),
            2,
            "primary + the one non-primary frame: {:?}",
            kind.labels()
                .iter()
                .map(|l| l.span.start_as_usize())
                .collect::<Vec<_>>()
        );
        let out = render(kind.message());
        assert!(
            out.contains("(offset 0)"),
            "the message still lists the primary-span frame: {out}"
        );
    }

    /// Non-adjacent identical spans must collapse too.
    ///
    /// A run-based dedup (`prev == span`) collapsed the *adjacent* case and let
    /// `[fnDef@(7,9), Assertion@(2,3), fnDef@(7,9)]` emit two identical underlines
    /// at (7,9) — a legitimate recursive-traceback shape, and the exact
    /// "accidental behavior" this module keeps hunting.
    #[test]
    fn non_adjacent_same_span_frames_collapse_to_one_label() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let tb = vec![
            (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
            (ComptimeReason::Assertion, Some(span(2, 3))),
            (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
        ];
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Deferred,
            span: span(0, 1),
            traceback: tb.into(),
        };
        let labels = kind.labels();
        assert_eq!(
            labels.len(),
            3,
            "primary + two distinct spans, not three underlines: {:?}",
            labels
                .iter()
                .map(|l| (l.span.start_as_usize(), l.span.end_as_usize()))
                .collect::<Vec<_>>()
        );
        // The message path keeps both fnDef lines (it dedups on `(reason, span)`),
        // so this also pins the documented asymmetry.
        let out = render(kind.message());
        assert_eq!(
            out.matches("(offset 7)").count(),
            2,
            "the message keeps both frames: {out}"
        );
    }

    /// `[A@s, None, A@s]`: the `None` frame is a visible message line, so it
    /// interrupts the run there, while the labels path skips it *before* the run
    /// check and therefore collapses the two `A@s` frames into one underline.
    /// Both behaviours are documented; this pins the consequence.
    #[test]
    fn none_frame_interrupts_message_runs_but_is_transparent_in_labels() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _restore = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let tb = vec![
            (ComptimeReason::ComptimeFnDef, Some(span(5, 6))),
            (ComptimeReason::ComptimeFnDef, None),
            (ComptimeReason::ComptimeFnDef, Some(span(5, 6))),
        ];
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Deferred,
            span: span(0, 1),
            traceback: tb.into(),
        };
        let out = render(kind.message());
        assert_eq!(
            out.matches("comptime def function body").count(),
            3,
            "None-frame interrupts the run: {out}"
        );
        assert_eq!(kind.labels().len(), 2, "primary + one collapsed span");
    }

    /// The whole i18n apparatus is otherwise tested only in English, so a bundle
    /// or locale-plumbing regression is invisible.  One non-En render, asserting it
    /// actually differs and leaks no raw slug.
    #[test]
    fn comptime_message_renders_in_another_locale() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::Overflow,
            span: span(0, 1),
            traceback: vec![(ComptimeReason::ComptimeFnDef, Some(span(2, 3)))].into(),
        };
        crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);
        let en = render(kind.message());
        crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::Ru);
        let ru = render(kind.message());
        crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);
        assert_ne!(en, ru, "Ru must not fall back to the En text: {ru}");
        assert!(
            !ru.contains("comptime-") && !ru.contains("type-mismatch"),
            "raw slug leaked in Ru: {ru}"
        );
    }

    /// `maybe_span`'s ambiguity is documented ("a real zero-length span at offset
    /// 0 becomes `None`"); pin it so a future "fix" to the sentinel rule is a
    /// deliberate, explicit change rather than a silent one — and so the
    /// helper's information loss is visible to whoever reads the test names.
    #[test]
    fn maybe_span_pins_the_documented_sentinels() {
        let f = crate::ast::FileId::DUMMY;
        // The sentinel maps to `None`.
        assert_eq!(maybe_span(crate::ast::Span::new(f, 0, 0)), None);
        // Everything else is preserved…
        assert_eq!(
            maybe_span(crate::ast::Span::new(f, 0, 1)),
            Some(crate::ast::Span::new(f, 0, 1))
        );
        assert_eq!(
            maybe_span(crate::ast::Span::new(f, 5, 5)),
            Some(crate::ast::Span::new(f, 5, 5))
        );
        // …including a *genuine* zero-width span at offset 0, which is exactly the
        // loss the doc admits: indistinguishable from the sentinel.
        assert_eq!(
            maybe_span(crate::ast::Span::new(crate::ast::FileId::from_raw(7), 0, 0)),
            None,
            "documented loss: a real (0,0) frame is swallowed"
        );
    }

    /// Golden coverage for the *content* of every slug family this file renders.
    ///
    /// The differential test (`humanizer_and_humanize_into_agree`) compares two
    /// paths that share every slug constant, so a misspelled or missing slug
    /// renders identical garbage in both and it passes. Goldens are the only real
    /// oracle — and before this test only 3 of 11 comptime slugs and 2 of 4
    /// `TypeMismatch` shapes were ever rendered.
    #[test]
    fn golden_every_comptime_slug_and_the_missing_type_mismatch_shapes() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);

        // --- the two TypeMismatch shapes no golden covered ---
        let reason_only = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: Some("covariant position".into()),
            context: None,
        };
        assert_eq!(
            render(reason_only.message()),
            "type mismatch: expected `int`, found `string` — covariant position"
        );
        let ctx_only = DiagnosticKind::TypeMismatch {
            expected: "int".into(),
            found: "string".into(),
            span: span(0, 1),
            found_span: None,
            reason: None,
            context: Some(TypeCtx::ReturnType),
        };
        let ctx_label = TypeCtx::ReturnType.label();
        assert_eq!(
            render(ctx_only.message()),
            format!("type mismatch: expected `int`, found `string` ({ctx_label})")
        );

        // --- every ComptimeErrorKind variant ---
        let payload = || "x".into();
        let cases: [(ComptimeErrorKind, String); 11] = [
            (
                ComptimeErrorKind::StepLimitExceeded,
                "comptime step limit exceeded (possible infinite loop)".to_string(),
            ),
            (
                ComptimeErrorKind::DivisionByZero,
                "division by zero in comptime expression".to_string(),
            ),
            (
                ComptimeErrorKind::Overflow,
                "integer overflow in comptime expression".to_string(),
            ),
            (
                ComptimeErrorKind::TypeError(payload()),
                "comptime type error: x".to_string(),
            ),
            (
                ComptimeErrorKind::AssertionFailed(payload()),
                "comptime assertion failed: x".to_string(),
            ),
            (
                ComptimeErrorKind::UnknownIdentifier(payload()),
                "unknown identifier in comptime: x".to_string(),
            ),
            (
                ComptimeErrorKind::NotComptimeAllowed(payload()),
                "not allowed in comptime: x".to_string(),
            ),
            (
                ComptimeErrorKind::Deferred,
                "expression cannot be evaluated at compile time".to_string(),
            ),
            (
                ComptimeErrorKind::SandboxViolation(payload()),
                "comptime sandbox violation: x".to_string(),
            ),
            (
                ComptimeErrorKind::MemoryLimitExceeded(payload()),
                "comptime memory limit exceeded: x".to_string(),
            ),
            (
                ComptimeErrorKind::Internal(payload()),
                "internal comptime error: x".to_string(),
            ),
        ];
        for (kind, want) in cases {
            let k = DiagnosticKind::Comptime {
                kind,
                span: span(0, 1),
                traceback: Traceback::new(),
            };
            let out = render(k.message());
            assert_eq!(out, want, "comptime slug regression");
            // A slug that is missing from the bundle renders its own message id,
            // so this catches a *future* variant without a new golden line.
            assert!(
                !out.contains("comptime-") && !out.contains("type-mismatch"),
                "raw slug leaked into the message: {out}"
            );
        }

        // --- NameNotFound with three suggestions: the conjunction path ---
        let suggestions: SmallVec<[Cow<'static, str>; 2]> = smallvec![
            Cow::Borrowed("alpha"),
            Cow::Borrowed("beta"),
            Cow::Borrowed("gamma")
        ];
        let kind = DiagnosticKind::NameNotFound {
            name: "deta".into(),
            span: span(0, 4),
            suggestions,
        };
        assert_eq!(render(kind.message()), "name not found: `deta`");
        let help = kind.help().expect("suggestions must yield a help line");
        // `suggestion-or` is `{ $first } or { $next }`, applied pairwise.
        assert_eq!(&*help, "did you mean alpha or beta or gamma?");
    }

    /// Comptime recursion depth is input-controlled, so the traceback is capped
    /// in **both** surfaces (message lines and secondary labels) and the
    /// truncation is marked.  Without the cap a 1000-deep traceback would emit a
    /// thousand message lines and a thousand overlapping underlines.
    #[test]
    fn traceback_is_capped_in_message_and_labels() {
        // These render/read localized labels, so they race any other test
        // that mutates the process-global `Lang` latch without the lock.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let traceback: Vec<(ComptimeReason, Option<Span>)> = (0..40usize)
            .map(|i| (ComptimeReason::ComptimeFnDef, Some(span(i, i + 1))))
            .collect();
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::TypeError("boom".into()),
            span: span(100, 101),
            traceback: traceback.into(),
        };
        let out = render(kind.message());
        let marker = crate::diagnostics::i18n::fluent::comptime_frame_bullet();
        let frame_lines = out
            .lines()
            .filter(|l| l.trim_start().starts_with(&*marker))
            .count();
        assert_eq!(
            frame_lines,
            MAX_TRACEBACK_FRAMES + 1,
            "capped frames + one truncation marker: {out}"
        );
        assert!(out.contains('…'), "truncation must be marked: {out}");
        // The retained window is **head + tail**, not "the first N frames": a deep stack keeps the
        // innermost frames *and* the outermost ones, which is the whole point of the bounded
        // representation (`Traceback`).  For 40 frames the window is `0..8` and `32..40`, so the
        // outermost frame (offset 39) renders and the middle (offset 20) does not — the discriminator
        // between this design and the old `Vec` + render cap, which showed exactly the first 16.
        let offsets: Vec<u32> = out
            .lines()
            .filter_map(|line| line.split_once("(offset ").map(|(_, rest)| rest))
            .filter_map(|rest| rest.split(')').next())
            .filter_map(|digits| digits.trim().parse::<u32>().ok())
            .collect();
        assert_eq!(
            offsets,
            (0..8).chain(32..40).collect::<Vec<u32>>(),
            "the retained window must be the head plus the tail: {out}"
        );
        // Primary label + capped *secondary* frames: the cap check runs before
        // each push with `len` starting at 1 (the primary), so pushes stop at
        // `MAX + 1` total.  The old `+ 2` and its "MAX + 1 frames plus the
        // primary" comment were both off by one, which left the one guard on
        // renderer underline counts unable to notice a label leaking past the cap.
        // Exact: one primary + `MAX` positioned frames + the truncation marker.
        // `<=` tolerated a regression that silently *lost* labels, which is the
        // same failure class the old `+ 2` off-by-one caused.
        assert_eq!(
            kind.labels().len(),
            MAX_TRACEBACK_FRAMES + 2,
            "labels must be capped too: {}",
            kind.labels().len()
        );
    }

    /// The message path dedupes on `(reason, span)`: two *different* reasons at
    /// one span are distinct context and both render.  (The labels path collapses
    /// by span alone, because one underline cannot carry two texts — that
    /// asymmetry is intentional.)
    #[test]
    fn distinct_reasons_at_one_span_are_not_deduped() {
        // These render/read localized labels, so they race any other test
        // that mutates the process-global `Lang` latch without the lock.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let kind = DiagnosticKind::Comptime {
            kind: ComptimeErrorKind::TypeError("boom".into()),
            span: span(0, 1),
            traceback: vec![
                (ComptimeReason::ComptimeFnDef, Some(span(7, 9))),
                (ComptimeReason::ComptimeBlock, Some(span(7, 9))),
            ]
            .into(),
        };
        let out = render(kind.message());
        assert!(
            out.contains(ComptimeReason::ComptimeFnDef.as_str()),
            "{out}"
        );
        assert!(
            out.contains(ComptimeReason::ComptimeBlock.as_str()),
            "{out}"
        );
    }

    /// The borrowing `Humanizer` impl and the consuming `humanize_into`
    /// duplicate every variant's formatting with no oracle. Pin them equal for
    /// a corpus covering every variant and the main option combinations.
    /// The `Comptime` message is lazy (slug) without a traceback and eager
    /// (rendered text) with one, because the frames are concatenated and
    /// `DiagMessage` has no composed form.  That asymmetry is the only place a
    /// message freezes the active `Lang`, so pin the *shape* — a future
    /// `DiagMessage` variant could legitimately change it, but not silently.
    #[test]
    fn comptime_message_stays_lazy_with_and_without_a_traceback() {
        // These render/read localized labels, so they race any other test
        // that mutates the process-global `Lang` latch without the lock.
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        use super::{ComptimeErrorKind, ComptimeReason};

        let span = crate::ast::Span::new(crate::ast::FileId::DUMMY, 0, 1);
        let kind = || ComptimeErrorKind::TypeError(std::sync::Arc::from("Int vs Unit"));

        let plain = DiagnosticKind::Comptime {
            kind: kind(),
            span,
            traceback: Traceback::new(),
        };
        assert!(
            matches!(plain.message(), DiagMessage::Slug { .. }),
            "no traceback is a single lazy slug"
        );

        // With frames the composition is `Joined`, **not** a pre-rendered string: the
        // base message used to be rendered here, freezing it in whichever language was
        // active at construction while the header and frames resolved later.  Every
        // part must now resolve at the render boundary.
        let with_frames = DiagnosticKind::Comptime {
            kind: kind(),
            span,
            traceback: vec![
                (ComptimeReason::ComptimeBlock, Some(span)),
                (ComptimeReason::ComptimeFnDef, Some(span)),
            ]
            .into(),
        };
        let DiagMessage::Joined(parts) = with_frames.message() else {
            panic!("a traceback must compose lazily, got a pre-rendered message");
        };
        assert!(
            parts
                .iter()
                .all(|p| !matches!(p, DiagMessage::Static(s) if s.contains("mismatch"))),
            "no part may embed the localized base message: {parts:?}"
        );
        assert!(
            parts
                .iter()
                .any(|p| matches!(p, DiagMessage::Slug { slug, .. } if *slug == "comptime-call-stack-header")),
            "the header must be a slug so it localizes at render time"
        );
        assert_eq!(
            parts
                .iter()
                .filter(|p| matches!(p, DiagMessage::Slug { slug, .. } if *slug == "comptime-frame-offset"))
                .count(),
            2,
            "one lazy slug per frame"
        );

        // A language switch after construction must reproduce the whole block in the
        // new language — the property the eager form could not provide.
        let body = {
            let _en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
            with_frames.message().to_rendered()
        };
        let rendered_ru = {
            let _ru = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::Ru);
            with_frames.message().to_rendered()
        };
        assert!(
            body.lines().count() > 2 && rendered_ru.lines().count() == body.lines().count(),
            "the frame block must keep its shape across languages"
        );
        assert_ne!(
            body, rendered_ru,
            "a post-construction language switch must change the rendered block"
        );
    }

    /// The truncation marker must mean "content you have not seen", not "we stopped
    /// early".
    ///
    /// The labels surface set-dedups *before* the cap, so a non-adjacent repeat of an
    /// already-shown frame never reaches its cap check.  The message surface run-dedups
    /// (correctly — `distinct_reasons_at_one_span_are_not_deduped` pins that), so a
    /// non-adjacent repeat used to consume budget and then mark truncation for output
    /// that omitted nothing.  Both directions are pinned here, because "…" that the
    /// annotation set does not corroborate is exactly the two-surfaces-disagree bug the
    /// marker exists to prevent.
    /// The bounded window's own contract — the rendering tests cover the *consequence*, this pins the
    /// inputs they reason about (retention bound, exact counts, and the repeat-vs-distinct marker
    /// rule that used to be decided by a post-cap tail scan).
    /// Fill-phase duplicates are **retained**: the repeat-elision branch only runs once the tail is
    /// full (`tail.len() == TAIL`), so filling the window with one repeated frame keeps all of them
    /// and `dropped` stays 0 — nothing was elided at storage time.  The message path's run-dedup
    /// then collapses them at render, which is the asymmetry `push` documents; this pins it so a
    /// "dedup earlier" change cannot silently start arming `dropped`.
    #[test]
    fn traceback_fill_phase_keeps_duplicate_frames() {
        let mut traceback = Traceback::new();
        for _ in 0..Traceback::WINDOW {
            traceback.push((ComptimeReason::Assertion, Some(span(0, 1))));
        }
        assert_eq!(traceback.len(), Traceback::WINDOW);
        assert_eq!(traceback.dropped(), 0, "nothing is elided while filling");
        assert!(
            !traceback.dropped_new(),
            "the window shows everything it stored"
        );
    }

    #[test]
    fn traceback_window_is_bounded_and_counts_are_exact() {
        let span = |i: u32| crate::ast::Span::new(crate::ast::FileId::DUMMY, i, i + 1);
        let frame = |i: u32| (ComptimeReason::ComptimeBlock, Some(span(i)));

        // At or below the window: everything is retained, nothing is dropped.
        let mut fits = Traceback::new();
        for i in 0..Traceback::WINDOW as u32 {
            fits.push(frame(i));
        }
        assert_eq!(fits.len(), Traceback::WINDOW, "len counts pushed frames");
        assert_eq!(
            fits.iter().count(),
            Traceback::WINDOW,
            "the whole stack is retained"
        );
        assert_eq!(fits.dropped(), 0);
        assert!(!fits.dropped_new());

        // Past the window with distinct frames: retention stays bounded, the count is exact, and the
        // marker is armed because information left the window.
        let mut deep = Traceback::new();
        for i in 0..(Traceback::WINDOW as u32 + 5) {
            deep.push(frame(i));
        }
        assert_eq!(
            deep.len(),
            Traceback::WINDOW + 5,
            "len counts pushed frames"
        );
        assert_eq!(
            deep.iter().count(),
            Traceback::WINDOW,
            "retention is bounded"
        );
        assert_eq!(deep.dropped(), 5);
        assert!(deep.dropped_new());
        let kept: Vec<u32> = deep.iter().map(|f| f.1.unwrap().start).collect();
        assert_eq!(
            kept.first().copied(),
            Some(0),
            "the head keeps the innermost frames: {kept:?}"
        );
        assert_eq!(
            kept.last().copied(),
            Some(Traceback::WINDOW as u32 + 4),
            "the tail keeps the outermost frames: {kept:?}"
        );

        // A repeat of a frame the window already shows is elided **without** arming the marker:
        // nothing unseen was lost, and keeping it would have evicted a distinct frame.
        let mut repeat = Traceback::new();
        for i in 0..Traceback::WINDOW as u32 {
            repeat.push(frame(i));
        }
        repeat.push(frame(0));
        assert_eq!(repeat.dropped(), 1);
        assert!(
            !repeat.dropped_new(),
            "a repeat of a shown frame must not claim unseen output"
        );
        assert_eq!(repeat.iter().count(), Traceback::WINDOW);

        let empty = Traceback::new();
        assert!(empty.is_empty());
        assert_eq!(empty.dropped(), 0);
        assert_eq!(empty.iter().count(), 0);
    }

    #[test]
    fn comptime_marker_reflects_omitted_content_not_truncation_alone() {
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);
        let span = |i: u32| crate::ast::Span::new(crate::ast::FileId::DUMMY, i, i + 1);
        let distinct = |n: u32| -> Vec<(ComptimeReason, Option<crate::ast::Span>)> {
            (0..n)
                .map(|i| (ComptimeReason::ComptimeBlock, Some(span(i))))
                .collect()
        };
        let kind =
            |traceback: Vec<(ComptimeReason, Option<crate::ast::Span>)>| DiagnosticKind::Comptime {
                kind: ComptimeErrorKind::TypeError(std::sync::Arc::from("Int vs Unit")),
                span: span(0),
                traceback: traceback.into(),
            };

        // Cap reached, and the frame past it is a *repeat* of one already shown.
        let mut repeat = distinct(MAX_TRACEBACK_FRAMES as u32);
        repeat.push((ComptimeReason::ComptimeBlock, Some(span(0))));
        let rendered = kind(repeat).message().to_rendered();
        assert!(
            !rendered.contains('…'),
            "marker claims unseen output, but the omitted frame was already shown: {rendered}"
        );

        // Evicting a frame the window still shows must not arm the marker: the deep-recursion
        // shape (`A × WINDOW`, then one distinct frame) evicts an `A` while the rest stay visible.
        // Before the fix this armed `…` on essentially every deep recursive comptime traceback.
        let a = (ComptimeReason::ComptimeBlock, Some(span(0)));
        let mut recursion = vec![a; Traceback::WINDOW];
        recursion.push((ComptimeReason::ComptimeBlock, Some(span(999))));
        let rendered = kind(recursion).message().to_rendered();
        assert!(
            !rendered.contains('…'),
            "the evicted frame is still shown, so nothing unseen was omitted: {rendered}"
        );

        // Cap reached with genuinely new content: the marker must appear.
        let mut fresh = distinct(MAX_TRACEBACK_FRAMES as u32);
        fresh.push((ComptimeReason::ComptimeBlock, Some(span(999))));
        let rendered = kind(fresh).message().to_rendered();
        assert!(
            rendered.contains('…'),
            "a genuinely omitted frame must be marked: {rendered}"
        );
    }

    /// Exhaustive English golden for the two hand-written slot↔slug mappings.
    ///
    /// The slot number and the slug-array position are aligned only by construction, and
    /// the existing checks (non-empty, no slug leak) pass under any permutation.  A
    /// two-line swap — `Assertion`↔`ComptimeTest`, `BinOp`↔`Field` — produces
    /// wrong-but-plausible labels in every locale and nothing would fail.  Pinning the
    /// rendered English text for **every** variant makes such a swap a named failure.
    #[test]
    fn type_ctx_and_comptime_reason_labels_are_exhaustive_goldens() {
        let _lang = crate::diagnostics::i18n::acquire_test_lang_lock();
        let _en = crate::diagnostics::i18n::LangGuard::new(crate::diagnostics::i18n::Lang::En);

        let ctx: &[(super::TypeCtx, &str)] = &[
            (super::TypeCtx::Unspecified, ""),
            (super::TypeCtx::Annotation, "from type annotation"),
            (super::TypeCtx::ReturnType, "from return type"),
            (super::TypeCtx::BinOp, "from operator"),
            (super::TypeCtx::FunctionArg, "from function argument"),
            (super::TypeCtx::Field, "from field type"),
            (super::TypeCtx::TypeAlias, "from type alias"),
            (super::TypeCtx::Contract, "from contract"),
            (super::TypeCtx::Inference, "from type inference"),
        ];
        for (variant, want) in ctx {
            assert_eq!(variant.label(), *want, "TypeCtx::{variant:?}");
        }

        let reasons: &[(super::ComptimeReason, &str)] = &[
            (
                super::ComptimeReason::ComptimeBlock,
                "comptime { ... } block",
            ),
            (
                super::ComptimeReason::ComptimeFnDef,
                "comptime def function body",
            ),
            (
                super::ComptimeReason::ComptimeFnCall,
                "comptime function call",
            ),
            (
                super::ComptimeReason::ComptimeTest,
                "@comptime_test function",
            ),
            (super::ComptimeReason::Assertion, "assert!()"),
            (super::ComptimeReason::TypeInfo, "@typeInfo!()"),
            (super::ComptimeReason::LayoutOf, "layout_of!()"),
        ];
        for (variant, want) in reasons {
            assert_eq!(variant.as_str(), *want, "ComptimeReason::{variant:?}");
        }

        // A swap makes two variants share one string; distinctness is the cheap invariant
        // that catches it even if the golden table above drifts with the ftl file.
        for (i, (_, a)) in ctx.iter().enumerate() {
            for (_, b) in &ctx[i + 1..] {
                assert_ne!(a, b, "two TypeCtx labels collide");
            }
        }
        for (i, (_, a)) in reasons.iter().enumerate() {
            for (_, b) in &reasons[i + 1..] {
                assert_ne!(a, b, "two ComptimeReason labels collide");
            }
        }
    }

    #[test]
    fn humanizer_and_humanize_into_agree() {
        let _lang_guard = crate::diagnostics::i18n::acquire_test_lang_lock();
        crate::diagnostics::i18n::Lang::set(crate::diagnostics::i18n::Lang::En);
        for (i, k) in corpus().into_iter().enumerate() {
            let lazy_msg = render(k.message());
            let lazy_labels: Vec<_> = k.labels().iter().map(label_key).collect();
            let lazy_help = k.help().map(|c| c.into_owned());
            let lazy_sug: Vec<String> = k.suggestions().iter().map(|c| c.to_string()).collect();

            let (m, labels, help, sug) = k.clone().humanize_into();
            assert_eq!(lazy_msg, render(m), "message drift, corpus #{i}");
            let got: Vec<_> = labels.iter().map(label_key).collect();
            assert_eq!(lazy_labels, got, "labels drift, corpus #{i}");
            assert_eq!(
                lazy_help,
                help.map(|c| c.into_owned()),
                "help drift, corpus #{i}"
            );
            let got_sug: Vec<String> = sug.iter().map(|c| c.to_string()).collect();
            assert_eq!(lazy_sug, got_sug, "suggestions drift, corpus #{i}");
        }
    }
}
