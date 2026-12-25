pub mod doc_map;
pub mod visit;
pub use doc_map::{DocEntry, DocMap, TokenIndex, TriviaEntry, TriviaKind};

use num_bigint::{BigInt, Sign};
use std::num::NonZeroU32;

use crate::symbol::Symbol;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

/// Identifies a source file.
///
/// `0` is reserved as the `Option<FileId>` niche and is therefore never a
/// valid id.  Synthetic diagnostics use [`FileId::DUMMY`] instead; the first
/// real file gets [`FileId::FIRST_REAL`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileId(NonZeroU32);

impl FileId {
    /// Reserved for synthetic diagnostics; not a real file.
    pub const DUMMY: FileId = FileId(NonZeroU32::MAX);
    /// The `FileId` value given to the first registered file.
    pub const FIRST_REAL: u32 = 1;

    /// The raw registry value.
    pub const fn as_u32(self) -> u32 {
        self.0.get()
    }

    /// Construct from a raw registry index. Only [`SourceMap`](crate::source_map::SourceMap)
    /// should do this — everyone else gets ids from `SourceMap::insert`.
    pub(crate) const fn from_raw(raw: u32) -> Self {
        // `u32::MAX` *is* `DUMMY`'s representation: accepting it here would make a real file
        // indistinguishable from the synthetic id, so the value is reserved and rejected loudly
        // instead of silently aliasing.
        assert!(
            raw != u32::MAX,
            "FileId::from_raw(u32::MAX): reserved for FileId::DUMMY"
        );
        match NonZeroU32::new(raw) {
            Some(id) => FileId(id),
            None => panic!("FileId::from_raw(0): zero is reserved for Option<FileId>"),
        }
    }
}

/// A byte range inside one source file.
///
/// Invariants:
/// - `start <= end` — both are byte offsets into `file`;
/// - except for [`Span::DUMMY`], `start` and `end` are UTF-8 char boundaries;
/// - each file is at most 4 GiB (`u32::MAX` bytes), so offsets fit in `u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    /// Build a span from raw offsets.
    ///
    /// # Panics
    ///
    /// Debug builds assert the `start <= end` invariant.  Every span in the
    /// compiler comes from a token range or from joining two spans, so a
    /// reversal means a caller computed the ends in the wrong order; the
    /// renderers would then draw an empty or inverted underline, which is
    /// hard to trace back to its origin.  Release builds stay unchecked.
    pub const fn new(file: FileId, start: u32, end: u32) -> Self {
        debug_assert!(start <= end, "Span::new: start must not exceed end");
        Span { file, start, end }
    }

    /// Sentinel span for "no source location known": `FileId::DUMMY`, 0..0.
    /// Used as a fallback in internal error paths that lack a real span;
    /// diagnostic emitters treat it as an unanchored location.
    pub const DUMMY: Span = Span {
        file: FileId::DUMMY,
        start: 0,
        end: 0,
    };

    /// Offsets as `usize` for indexing `&str` (lossless: `u32` → `usize`).
    pub fn start_as_usize(self) -> usize {
        self.start as usize
    }

    /// See [`Span::start_as_usize`].
    pub fn end_as_usize(self) -> usize {
        self.end as usize
    }
}

/// Order by `(file, start, end)`: spans from different files are ordered by
/// file first, so sorting/lookup code groups by file before offset.
impl Ord for Span {
    fn cmp(&self, other: &Self) -> Ordering {
        self.file
            .0
            .cmp(&other.file.0)
            .then(self.start.cmp(&other.start))
            .then(self.end.cmp(&other.end))
    }
}

impl PartialOrd for Span {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Sentinel span for "no source location known" (start == end == 0).
/// Used as a fallback in internal error paths that lack a real span;
/// diagnostic emitters treat it as an unanchored location.
pub const DUMMY_SPAN: Span = Span::DUMMY;

// Type-design regressions should be caught at compile time, not in a
// benchmark: the `FileId` niche is what makes `Option<FileId>` and
// `Option<Span>` cheap.
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<FileId>() == 4);
    assert!(size_of::<Option<FileId>>() == 4);
    assert!(size_of::<Span>() == 12);
    assert!(size_of::<Option<Span>>() == 12);
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IntLit<'input> {
    Small(i128),
    /// Values outside the `i128` range.  The **lexer** only produces positive
    /// values here (it parses digit strings), but comptime arithmetic may
    /// normalize a negative result below `i128::MIN`, so sign is a real field of
    /// this variant, not an invariant: `fits_*`/`negated_fits` are sign-aware.
    /// Arena-allocated so the whole AST stays `Copy`.
    Large(&'input BigInt),
}

impl<'input> IntLit<'input> {
    /// Split an owned `BigInt` into the small/large representation.
    /// Large values are allocated in `bump` so the result is `Copy`.
    pub fn normalize(bump: &'input bumpalo::Bump, v: BigInt) -> Self {
        use num_traits::ToPrimitive;
        match v.to_i128() {
            Some(n) => IntLit::Small(n),
            None => IntLit::Large(bump.alloc(v)),
        }
    }

    pub fn fits_unsigned(&self, bits: u64) -> bool {
        match self {
            IntLit::Small(n) => *n >= 0 && (bits >= 127 || (*n as u128) < (1u128 << bits)),
            IntLit::Large(b) => b.sign() != Sign::Minus && b.bits() <= bits,
        }
    }

    pub fn fits_signed(&self, bits: u64) -> bool {
        match self {
            IntLit::Small(n) => match bits {
                0 => false,
                b if b >= 128 => true,
                b => {
                    let half = 1i128 << (b - 1);
                    *n >= -half && *n < half
                }
            },
            IntLit::Large(b) => {
                // `bits == 0` underflowed `bits - 1` (debug panic, release
                // `usize::MAX` shift → OOM); no value fits a zero-bit integer.
                if bits == 0 {
                    return false;
                }
                debug_assert!(bits <= 128, "fits_signed: {bits} exceeds u128's width");
                let half = BigInt::from(1) << ((bits - 1) as usize); // 2^(N-1)
                **b >= -&half && **b < half
            }
        }
    }

    pub fn to_u64(&self) -> Option<u64> {
        match self {
            IntLit::Small(n) => u64::try_from(*n).ok(),
            IntLit::Large(b) => {
                use num_traits::ToPrimitive;
                b.to_u64()
            }
        }
    }

    pub fn to_i128(&self) -> Option<i128> {
        match self {
            IntLit::Small(n) => Some(*n),
            IntLit::Large(b) => {
                use num_traits::ToPrimitive;
                b.to_i128()
            }
        }
    }

    /// Whether `-self` fits the given integer shape, WITHOUT allocating
    /// the negated value.  Lexer-produced `Large` values are always
    /// positive, so their negation is negative and can only ever fit a
    /// signed type (fails closed on unsigned).  `bits` must be ≥ 1.
    pub fn negated_fits(&self, bits: u64, unsigned: bool) -> bool {
        // Hoisted: `bits == 0` has no values, and only the `Large` arm used to fail closed on it —
        // the `Small` arm answered `Small(0)` (i.e. "0 fits a zero-bit type") for the same input.
        if bits == 0 {
            return false;
        }
        match self {
            IntLit::Small(n) => match n.checked_neg() {
                // `i128::MIN` negation overflows — cannot fit any type.
                None => false,
                Some(m) => {
                    let neg = IntLit::Small(m);
                    if unsigned {
                        neg.fits_unsigned(bits)
                    } else {
                        neg.fits_signed(bits)
                    }
                }
            },
            IntLit::Large(b) => {
                if bits == 0 {
                    return false;
                }
                debug_assert!(bits <= 128, "negated_fits: {bits} exceeds u128's width");
                // Both branches are sign-aware: `-b` fits unsigned N ⇔
                // `-2^N < b <= 0`; signed N ⇔ `-2^(N-1) < b <= 2^(N-1)`.
                // For the lexer's positive values this reduces to the old
                // `b <= limit`; for a negative Large from comptime it is the
                // correct (previously impossible) case.
                if unsigned {
                    let limit = BigInt::from(1) << bits as usize;
                    **b > -&limit && **b <= BigInt::from(0)
                } else {
                    let half = BigInt::from(1) << ((bits - 1) as usize);
                    **b > -&half && **b <= half
                }
            }
        }
    }

    /// `self + other` with i128 overflow detection — `None` on overflow
    /// or when `self` is Large (beyond i128; callers fail closed).
    pub fn checked_add(&self, other: i128) -> Option<i128> {
        match self {
            IntLit::Small(n) => n.checked_add(other),
            IntLit::Large(_) => None,
        }
    }

    /// `self - other` with i128 overflow detection — `None` on overflow
    /// or when `self` is Large (callers fail closed).
    pub fn checked_sub(&self, other: i128) -> Option<i128> {
        match self {
            IntLit::Small(n) => n.checked_sub(other),
            IntLit::Large(_) => None,
        }
    }

    /// Absolute value as `u128` (i128's `unsigned_abs`), saturating to
    /// `u128::MAX` for Large values (any threshold check then passes).
    pub fn unsigned_abs(&self) -> u128 {
        match self {
            IntLit::Small(n) => n.unsigned_abs(),
            IntLit::Large(b) => {
                use num_traits::ToPrimitive;
                (**b).to_u128().unwrap_or(u128::MAX)
            }
        }
    }
}

/// Unary negation of a borrowed literal — used in i128 constant contexts
/// (`-c` for descending counters); Large values fail closed to
/// `i128::MIN` (they cannot fit i128).
impl<'input> std::ops::Neg for &'input IntLit<'input> {
    type Output = i128;
    fn neg(self) -> i128 {
        match self {
            // `Small(i128::MIN)` negation overflows: `-n` panicked in debug and
            // silently wrapped in release, while the Large arm already failed
            // closed.  Both arms now honour the documented contract.
            IntLit::Small(n) => n.checked_neg().unwrap_or(i128::MIN),
            IntLit::Large(_) => i128::MIN,
        }
    }
}

impl<'input> std::fmt::Display for IntLit<'input> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IntLit::Small(n) => write!(f, "{n}"),
            IntLit::Large(b) => write!(f, "{b}"),
        }
    }
}

impl<'input> From<IntLit<'input>> for BigInt {
    fn from(v: IntLit<'input>) -> Self {
        match v {
            IntLit::Small(n) => BigInt::from(n),
            IntLit::Large(b) => b.clone(),
        }
    }
}

impl<'input> PartialOrd<i32> for IntLit<'input> {
    fn partial_cmp(&self, other: &i32) -> Option<Ordering> {
        Some(match self {
            IntLit::Small(n) => n.cmp(&i128::from(*other)),
            IntLit::Large(b) => (**b).cmp(&BigInt::from(*other)),
        })
    }
}

impl<'input> PartialEq<i32> for IntLit<'input> {
    fn eq(&self, other: &i32) -> bool {
        match self {
            IntLit::Small(n) => *n == i128::from(*other),
            IntLit::Large(b) => **b == BigInt::from(*other),
        }
    }
}

impl<'input> PartialEq<i64> for IntLit<'input> {
    fn eq(&self, other: &i64) -> bool {
        match self {
            IntLit::Small(n) => *n == i128::from(*other),
            IntLit::Large(b) => **b == BigInt::from(*other),
        }
    }
}

impl<'input> PartialOrd<i128> for IntLit<'input> {
    fn partial_cmp(&self, other: &i128) -> Option<Ordering> {
        Some(match self {
            IntLit::Small(n) => n.cmp(other),
            IntLit::Large(b) => (**b).cmp(&BigInt::from(*other)),
        })
    }
}

impl<'input> PartialEq<i128> for IntLit<'input> {
    fn eq(&self, other: &i128) -> bool {
        match self {
            IntLit::Small(n) => *n == *other,
            IntLit::Large(b) => **b == BigInt::from(*other),
        }
    }
}

impl<'input> PartialOrd<i64> for IntLit<'input> {
    fn partial_cmp(&self, other: &i64) -> Option<Ordering> {
        Some(match self {
            IntLit::Small(n) => n.cmp(&i128::from(*other)),
            IntLit::Large(b) => (**b).cmp(&BigInt::from(*other)),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Literal<'input> {
    Int(IntLit<'input>),
    Float(f64),
    Char(u32),
    /// Byte character literal `b'x'` — type `Byte` (alias for `UInt<8>`).
    Byte(u8),
    /// Escape-free literals borrow the source text; escaped ones are
    /// arena-allocated (`bump.alloc_str`) so the AST stays `Copy`.
    String(&'input str),
    ByteString(&'input [u8]),
    Bool(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    AddWrap,
    SubWrap,
    MulWrap,
    AddSaturate,
    SubSaturate,
    /// `*?` — saturating multiplication. STILL UNDER RESEARCH: the BII
    /// template domain is linear (multiplication is not in the subset);
    /// lowering fails closed on it. `/?` (saturating division) is not
    /// defined yet — both await a separate RFC.
    MulSaturate,
    AddTrap,
    SubTrap,
    MulTrap,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Neq,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
    Deref,
    Ref,
    RefMut,
    /// Read-only borrow: `&ro r` freezes a `&mut T` into a `&T`
    /// (SYNTAX.md §"Reference Coercion and Read-Only Borrows").
    Ro,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    Round,
    Trunc,
    Ceil,
    Floor,
}

/// Quantifier kind for `forall` / `exists` expressions in contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantifier {
    Forall,
    Exists,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Expr<'input> {
    Literal(Literal<'input>, Span),
    Ident(Symbol, Span),
    TypeAnnotated {
        expr: &'input Expr<'input>,
        ty: &'input Type<'input>,
        span: Span,
    },
    BinaryOp {
        left: &'input Expr<'input>,
        op: BinOp,
        right: &'input Expr<'input>,
        span: Span,
    },
    UnaryOp {
        op: UnaryOp,
        expr: &'input Expr<'input>,
        span: Span,
    },
    Call {
        callee: &'input Expr<'input>,
        args: &'input [Expr<'input>],
        comptime: bool,
        span: Span,
    },
    Index {
        base: &'input Expr<'input>,
        index: &'input Expr<'input>,
        span: Span,
    },
    FieldAccess {
        base: &'input Expr<'input>,
        field: Symbol,
        span: Span,
    },
    AttrAccess {
        base: &'input Expr<'input>,
        attr: Symbol,
        span: Span,
    },
    Cast {
        expr: &'input Expr<'input>,
        ty: &'input Type<'input>,
        safe: bool,
        rounding: Option<Rounding>,
        span: Span,
    },
    Range {
        start: Option<&'input Expr<'input>>,
        end: Option<&'input Expr<'input>>,
        inclusive: bool,
        span: Span,
    },
    StructLit {
        path: &'input [Symbol],
        args: &'input [GenericArg<'input>],
        fields: &'input [(Symbol, Expr<'input>)],
        span: Span,
    },
    EnumLit {
        path: &'input [Symbol],
        variant: Symbol,
        payload: Option<&'input Expr<'input>>,
        span: Span,
    },
    Move(&'input Expr<'input>, Span),
    /// Multi-segment path: `Module::Type::item`. Preserves `::` semantics,
    /// distinct from FieldAccess (`.`). Used for associated fn calls,
    /// enum variant construction, etc.
    Path(&'input [Symbol], Span),
    /// Generic static path: `Channel<Int<32>>::new` / `Type<Args>::method`.
    /// The generic arguments attach to the leading type path segment.
    GenericPath(&'input [Symbol], &'input [GenericArg<'input>], Span),
    Tuple(&'input [Expr<'input>], Span),
    Array(&'input [Expr<'input>], Span),
    Closure {
        params: &'input [Param<'input>],
        // Arena reference, not an inline `Type`: `Option<Type>` is 48 bytes and made `Closure` the
        // widest variant, so every expression node in the program paid for a closure's return type.
        return_type: Option<&'input Type<'input>>,
        captures: &'input [Capture],
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    Try {
        expr: &'input Expr<'input>,
        span: Span,
    },
    UnsafeBlock {
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    Catch {
        expr: &'input Expr<'input>,
        branches: &'input [CatchBranch<'input>],
        span: Span,
    },
    LeaveWith {
        expr: &'input Expr<'input>,
        /// `true` if from `return expr` (value return),
        /// `false` if from `leave with expr` (error propagation).
        is_return: bool,
        span: Span,
    },
    Await {
        expr: &'input Expr<'input>,
        span: Span,
    },
    If {
        cond: &'input Expr<'input>,
        then_branch: &'input [&'input Stmt<'input>],
        else_branch: Option<&'input [&'input Stmt<'input>]>,
        /// True in expression position.  The checker branches on this (a
        /// statement-position `if` has type `()` and `if let` may omit its
        /// else), so it is semantic state every canonical form must keep
        /// rather than re-derive from context.
        is_expression: bool,
        span: Span,
    },
    IfLet {
        // Arena reference: an inline `Pattern` (56 B) was the widest field in `Expr`, and the same
        // applies to the statement form.
        pattern: &'input Pattern<'input>,
        scrutinee: &'input Expr<'input>,
        then_branch: &'input [&'input Stmt<'input>],
        else_branch: Option<&'input [&'input Stmt<'input>]>,
        /// True in expression position.  The checker branches on this (a
        /// statement-position `if` has type `()` and `if let` may omit its
        /// else), so it is semantic state every canonical form must keep
        /// rather than re-derive from context.
        is_expression: bool,
        span: Span,
    },
    Match {
        scrutinee: &'input Expr<'input>,
        arms: &'input [MatchArm<'input>],
        span: Span,
    },
    Block(&'input [&'input Stmt<'input>], Span),
    /// `poly(expr)` — implicit poly box, or `poly : Scheme(expr)` — explicit.
    PolyBox {
        expr: &'input Expr<'input>,
        /// Optional scheme: `forall T1, T2, ... . body`.  Arena-allocated for the same reason as
        /// `Closure::return_type`: an inline scheme widened the enum for every expression.
        scheme: Option<&'input TypeScheme<'input>>,
        span: Span,
    },
    /// `unbox(expr)` — implicit poly unbox, or `unbox : Scheme(expr)` — explicit.
    PolyUnbox {
        expr: &'input Expr<'input>,
        /// Optional expected result scheme type.  Arena-allocated like `PolyBox::scheme` — the two
        /// are matched in one or-pattern, so their field types must agree.
        scheme: Option<&'input TypeScheme<'input>>,
        span: Span,
    },
    /// Quantified expression: `forall i in 0..n: body` or `exists i in range: body`.
    /// Used in contract position (`requires forall i in 0..arr'len: arr[i] > 0`).
    Quantified {
        quantifier: Quantifier,
        binder: Symbol,
        range: &'input Expr<'input>,
        body: &'input Expr<'input>,
        span: Span,
    },
    /// `old(expr)` — captures the value of `expr` at function entry.
    /// Used in `ensures` clauses: `ensures *x == old(*x) + 1`.
    Old(&'input Expr<'input>, Span),
    /// Spawn a task: `task { body }`
    Task {
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    /// Compile-time type reflection: `@typeInfo!(Type)` — returns a
    /// `TypeInfo` value describing the type's structure at comptime.
    /// Inspired by Zig's `@typeInfo`.
    TypeInfo(&'input Type<'input>, Span),
    /// Compile-time layout reflection: `layout_of!(Type)` — returns a
    /// `LayoutDescriptor` describing the type's size, alignment, and
    /// field offsets at comptime.  `layout_of!` is comptime-only and
    /// thus requires `!`.
    LayoutOf(&'input Type<'input>, Span),
    /// Compile-time error: `@compile_error!("msg")` unconditionally halts
    /// compilation with the given message when evaluated (comptime-only).
    /// Parsed as an expression so it can be guarded by `if` / `match`.
    CompileError(&'input str, Span),
    Error(Span),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CatchBranch<'input> {
    pub pattern: Pattern<'input>,
    pub bind: Option<Symbol>,
    pub body: &'input [&'input Stmt<'input>],
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm<'input> {
    pub pattern: Pattern<'input>,
    pub guard: Option<&'input Expr<'input>>,
    pub body: Expr<'input>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Capture {
    pub name: Symbol,
    pub mode: CaptureMode,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureMode {
    ByRef,
    ByMutRef,
    ByCopy,
    ByMove,
}

/// A top-level or block-level item (declaration).
///
/// Items are named definitions that introduce entities into scope:
/// functions, types, traits, impl blocks, imports, extern functions,
/// constraints, edition declarations, layout aliases, and comptime
/// blocks.  An item parsed at top level appears in
/// [`Program::items`](Program); an item parsed inside a block appears
/// as [`Stmt::Item`].
///
/// This mirrors rustc's `StmtKind::Item` design: the AST statically
/// distinguishes "this node is an item" from "this node is a statement",
/// so `parse_item` cannot accidentally produce a statement and
/// `parse_stmt` can wrap an item with a single pointer.
#[derive(Debug, Clone, PartialEq)]
pub enum Item<'input> {
    /// `def name(params) -> Ret { body }` — a function definition.
    FunctionDef {
        span: Span,
        attributes: &'input [Attribute<'input>],
        contracts: &'input [Contract<'input>],
        name: Symbol,
        params: &'input [Param<'input>],
        return_type: Option<Type<'input>>,
        body: Option<&'input [&'input Stmt<'input>]>,
        type_params: &'input [TypeParam<'input>],
        where_clause: Option<WhereClause<'input>>,
        finally: Option<&'input [&'input Stmt<'input>]>,
        is_comptime: bool,
        is_async: bool,
        is_pub: bool,
    },
    /// `type Name = ...` — a type definition (alias, struct, enum,
    /// trait body, impl block, constraint, or opaque type).
    TypeDef {
        span: Span,
        attributes: &'input [Attribute<'input>],
        name: Symbol,
        params: &'input [TypeParam<'input>],
        definition: TypeDefinition<'input>,
        contracts: &'input [Contract<'input>],
        is_pub: bool,
    },
    /// `trait Name<T, U> { ... }` — a generic trait definition.
    TraitDef {
        span: Span,
        attributes: &'input [Attribute<'input>],
        name: Symbol,
        /// Trait generic parameters. Indexing follows rustc's model: `Self`
        /// is the implicit parameter at index 0 and these parameters occupy
        /// indices 1.., so trait generic arguments line up with `Predicate::Trait.args`.
        type_params: &'input [TypeParam<'input>],
        /// `trait Derived: Base + Other { … }` — the traits this one extends. Every implementation of
        /// `Derived` also owes each supertrait's declared contract.
        super_traits: &'input [Type<'input>],
        where_clause: Option<WhereClause<'input>>,
        methods: &'input [TraitMethod<'input>],
        associated_types: &'input [AssociatedType<'input>],
        is_pub: bool,
    },
    /// `impl Trait for Type { ... }` — an impl block.
    ImplBlock {
        span: Span,
        attributes: &'input [Attribute<'input>],
        /// The trait path (`Add<Int<32>>`), or `None` for inherent impls.
        trait_path: Option<&'input Type<'input>>,
        for_type: Type<'input>,
        methods: &'input [ImplMethod<'input>],
        associated_types: &'input [AssociatedType<'input>],
        where_clause: Option<WhereClause<'input>>,
        type_params: &'input [TypeParam<'input>],
    },
    /// `import a::b::c` or `import a::b::{x, y}` — a module import.
    Import {
        path: &'input [Symbol],
        items: Option<&'input [Symbol]>,
        alias: Option<Symbol>,
        span: Span,
    },
    /// `extern "ABI" def name(params) -> Ret;` — a foreign function
    /// declaration.
    ExternFunction {
        abi: String,
        name: Symbol,
        params: &'input [Param<'input>],
        return_type: Type<'input>,
        span: Span,
        attributes: &'input [Attribute<'input>],
        is_pub: bool,
    },
    /// `constraint Name<T> { T: Bound + ... }` — a named constraint
    /// (where-clause bundle).
    Constraint {
        name: Symbol,
        params: &'input [TypeParam<'input>],
        predicates: &'input [WherePredicate<'input>],
        span: Span,
        is_pub: bool,
    },
    /// `edition = "2024";` — language edition declaration.
    Edition(String, Span),
    /// `const NAME: T = expr;` — compile-time constant binding.
    Const {
        span: Span,
        attributes: &'input [Attribute<'input>],
        name: Symbol,
        ty: &'input Type<'input>,
        value: &'input Expr<'input>,
        is_pub: bool,
    },
    /// `static NAME: T = expr;` / `static NAME: T;` — immutable runtime
    /// binding with a single storage location.
    Static {
        span: Span,
        attributes: &'input [Attribute<'input>],
        name: Symbol,
        ty: &'input Type<'input>,
        value: Option<&'input Expr<'input>>,
        is_pub: bool,
    },
    /// `layout Name { packed, little_endian; }` — a layout alias.
    LayoutDef {
        name: Symbol,
        attributes: &'input [Attribute<'input>],
        span: Span,
        is_pub: bool,
    },
    /// `comptime { ... }` — a comptime evaluation block.
    ComptimeBlock {
        captures: &'input [(Symbol, Span)],
        trusted: bool,
        attributes: &'input [Attribute<'input>],
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    /// `generate for Type { ... }` — a declarative code-generation
    /// block attached to a type.
    Generate {
        attributes: &'input [Attribute<'input>],
        for_type: &'input Type<'input>,
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    /// Parse error sentinel — a top-level item that failed to parse.
    /// The span is always `Span::new(file_id, 0, 0)`.
    Error(Span),
}

impl<'input> Item<'input> {
    /// The source span of the item.
    pub fn span(&self) -> Span {
        match self {
            Item::FunctionDef { span, .. }
            | Item::TypeDef { span, .. }
            | Item::TraitDef { span, .. }
            | Item::ImplBlock { span, .. }
            | Item::Import { span, .. }
            | Item::ExternFunction { span, .. }
            | Item::Constraint { span, .. }
            | Item::LayoutDef { span, .. }
            | Item::ComptimeBlock { span, .. }
            | Item::Generate { span, .. }
            | Item::Const { span, .. }
            | Item::Static { span, .. } => *span,
            Item::Edition(_, span) => *span,
            Item::Error(span) => *span,
        }
    }

    /// Whether this item is exported from its module with `pub`.
    pub fn is_pub(&self) -> bool {
        match self {
            Item::FunctionDef { is_pub, .. }
            | Item::TypeDef { is_pub, .. }
            | Item::TraitDef { is_pub, .. }
            | Item::ExternFunction { is_pub, .. }
            | Item::Constraint { is_pub, .. }
            | Item::Const { is_pub, .. }
            | Item::Static { is_pub, .. }
            | Item::LayoutDef { is_pub, .. } => *is_pub,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Stmt<'input> {
    VariableDef {
        kind: VariableKind,
        mutable: bool,
        name: Option<Symbol>,
        pattern: Option<&'input Pattern<'input>>,
        ty: Option<&'input Type<'input>>,
        value: Option<&'input Expr<'input>>,
        else_branch: Option<&'input [&'input Stmt<'input>]>,
        span: Span,
        attributes: &'input [Attribute<'input>],
        /// Type/const captures: `set auto<T, N, L> = expr`.
        /// Bound at comptime after inferring `expr`'s type.
        type_captures: &'input [TypeParam<'input>],
        /// Type-level modifiers (`with overflow = saturate` etc.) on the
        /// annotated type — applied by the checker when the type is
        /// resolved.
        type_modifiers: &'input [TypeModifier<'input>],
    },
    /// A block-level item (function, type, trait, impl, import, etc.).
    ///
    /// Items parsed inside a block are arena-allocated and wrapped here
    /// so that `Stmt` stays a flat, cache-friendly enum with a single
    /// pointer payload for items.  Top-level items appear in
    /// [`Program::items`] instead of being wrapped.
    Item(&'input Item<'input>),
    Expression(&'input Expr<'input>),
    If {
        cond: &'input Expr<'input>,
        then_branch: &'input [&'input Stmt<'input>],
        else_branch: Option<&'input [&'input Stmt<'input>]>,
        span: Span,
    },
    IfLet {
        // Arena reference: an inline `Pattern` (56 B) was the widest field in `Expr`, and the same
        // applies to the statement form.
        pattern: &'input Pattern<'input>,
        scrutinee: &'input Expr<'input>,
        then_branch: &'input [&'input Stmt<'input>],
        else_branch: Option<&'input [&'input Stmt<'input>]>,
        span: Span,
    },
    While {
        label: Option<Symbol>,
        cond: &'input Expr<'input>,
        body: &'input [&'input Stmt<'input>],
        /// Loop contracts are **arena references**, not owned expressions: two owned `Expr`s per
        /// loop node were the whole reason `Stmt` weighed 432 bytes (the parser already allocates
        /// every expression in the arena, so the owned copy was pure duplication).
        invariant: Option<&'input Expr<'input>>,
        decreases: Option<&'input Expr<'input>>,
        span: Span,
    },
    WhileLet {
        label: Option<Symbol>,
        pattern: &'input Pattern<'input>,
        scrutinee: &'input Expr<'input>,
        body: &'input [&'input Stmt<'input>],
        /// Loop contracts are **arena references**, not owned expressions: two owned `Expr`s per
        /// loop node were the whole reason `Stmt` weighed 432 bytes (the parser already allocates
        /// every expression in the arena, so the owned copy was pure duplication).
        invariant: Option<&'input Expr<'input>>,
        decreases: Option<&'input Expr<'input>>,
        span: Span,
    },
    For {
        label: Option<Symbol>,
        pattern: &'input Pattern<'input>,
        iterable: &'input Expr<'input>,
        body: &'input [&'input Stmt<'input>],
        /// Loop contracts are **arena references**, not owned expressions: two owned `Expr`s per
        /// loop node were the whole reason `Stmt` weighed 432 bytes (the parser already allocates
        /// every expression in the arena, so the owned copy was pure duplication).
        invariant: Option<&'input Expr<'input>>,
        decreases: Option<&'input Expr<'input>>,
        span: Span,
    },
    Loop {
        label: Option<Symbol>,
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    Leave {
        label: Option<Symbol>,
        span: Span,
    },
    Continue {
        label: Option<Symbol>,
        span: Span,
    },
    Return {
        value: Option<&'input Expr<'input>>,
        /// Path labels attached to this return: `return @label1 @label2 expr`.
        /// Used to match specific return paths to `ensures @label` clauses.
        labels: &'input [Symbol],
        span: Span,
    },
    Assign {
        target: LValue<'input>,
        op: Option<BinOp>,
        value: &'input Expr<'input>,
        span: Span,
    },
    ScopeCleanup {
        name: Symbol,
        when_condition: Option<&'input Expr<'input>>,
        body: &'input [&'input Stmt<'input>],
        propagates: bool,
        overrides: bool,
        span: Span,
    },
    Trigger {
        name: Symbol,
        span: Span,
    },
    Unsafe {
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    GhostVariableDef {
        inner: &'input Stmt<'input>,
        span: Span,
    },
    Isolate {
        attributes: &'input [Attribute<'input>],
        body: &'input [&'input Stmt<'input>],
        span: Span,
    },
    Error(Span),
}

/// An assignment TARGET — the subset of expressions that may appear on
/// the left of `=`: identifiers, paths, field/index accesses, and `*deref`.
/// The parser validates this when building the [`Stmt::Assign`] node, so
/// downstream matching never re-checks "is this an lvalue" (the checker's
/// `1 = 2` rejection happens at parse time, with the span in hand).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LValue<'input>(&'input Expr<'input>);

impl<'input> LValue<'input> {
    /// Validate `e` as an assignment target and wrap it.
    /// `Err(span)` carries the expression's own span for the diagnostic.
    pub fn try_from_expr(e: &'input Expr<'input>) -> Result<Self, Span> {
        match e {
            Expr::Ident(..)
            | Expr::Path(..)
            | Expr::GenericPath(..)
            | Expr::FieldAccess { .. }
            | Expr::Index { .. }
            | Expr::AttrAccess { .. }
            | Expr::UnaryOp {
                op: UnaryOp::Deref, ..
            } => Ok(LValue(e)),
            _ => Err(e.span()),
        }
    }

    /// The wrapped expression (for inference — the target IS an expression
    /// once the lvalue invariant is established).
    pub fn expr(&self) -> &'input Expr<'input> {
        self.0
    }

    pub fn span(&self) -> Span {
        self.0.span()
    }
}

impl<'input> TryFrom<&'input Expr<'input>> for LValue<'input> {
    type Error = Span;

    fn try_from(e: &'input Expr<'input>) -> Result<Self, Span> {
        LValue::try_from_expr(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariableKind {
    Let,
    Set,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param<'input> {
    pub name: Symbol,
    pub ty: Option<Type<'input>>,
    pub default: Option<Expr<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeParamKind<'input> {
    Type,
    Lifetime,
    Const {
        ty: Type<'input>,
        default: Option<&'input Expr<'input>>,
    },
    /// `ghost n: usize` — proof-layer value index: never stored, never
    /// monomorphizes, exists in types/contracts only.
    Ghost {
        ty: Type<'input>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypeParam<'input> {
    pub name: Symbol,
    pub bounds: &'input [Type<'input>],
    pub kind: TypeParamKind<'input>,
    pub span: Span,
}

/// An anonymous constant expression — used for const generic arguments,
/// array sizes, etc. Analogous to rustc's `AnonConst<'input>`.
#[derive(Debug, Clone, PartialEq)]
pub struct AnonConst<'input> {
    pub value: &'input Expr<'input>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeDefinition<'input> {
    Struct(
        &'input [StructField<'input>],
        &'input [TypeModifier<'input>],
    ),
    /// `type T = enum { ... }`: the variant list, the optional `missing_match`
    /// message supplied by `@missing_match("...")` (what an exhaustive enum
    /// reports when no variant matches), and the modifiers.
    Enum(
        &'input [EnumVariant<'input>],
        Option<String>,
        &'input [TypeModifier<'input>],
    ),
    TraitDef {
        methods: &'input [TraitMethod<'input>],
        associated_types: &'input [AssociatedType<'input>],
    },
    ImplBlock {
        /// The trait path as bare symbols — the **span-less** mirror of
        /// `Item::ImplBlock.trait_path` (which carries a `Type`).  Tooling that
        /// needs spans or generic arguments must read the `Item` form.
        trait_path: Option<&'input [Symbol]>,
        for_type: Type<'input>,
        methods: &'input [ImplMethod<'input>],
    },
    Constraint(&'input [Type<'input>]),
    Alias(Type<'input>, &'input [TypeModifier<'input>]),
    /// Type alias with `impl Trait` (TAIT) — opaque type.
    /// The `Type` is the trait bound (e.g. `Iterator<Item = u32>`).
    Opaque(Type<'input>, &'input [TypeModifier<'input>]),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeModifier<'input> {
    Overflow(OverflowPolicy),
    Default(Expr<'input>),
    Validate(Expr<'input>),
    NoDefault,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverflowPolicy {
    Wrap,
    Saturate,
    Trap,
    /// IEEE 754 semantics for floats (`with overflow = ieee` — explicit
    /// opt-in; the default is `trap`).
    Ieee,
}

/// Byte order for `@endian` attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endianness {
    Little,
    Big,
}

/// Bit field fill order for `@bit_order` attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitOrder {
    LsbToMsb,
    MsbToLsb,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WherePredicate<'input> {
    pub ty: Type<'input>,
    pub bounds: &'input [Type<'input>],
    pub span: Span,
}

/// An equality constraint in a where clause: `where T == Int<32>`.
/// The left side must name a generic parameter; the right side is the
/// concrete type it is constrained to.
#[derive(Debug, Clone, PartialEq)]
pub struct WhereEquality<'input> {
    pub left: Type<'input>,
    pub right: Type<'input>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WhereClause<'input> {
    pub predicates: &'input [WherePredicate<'input>],
    /// Equality constraints: `where T == Int<32>`.
    /// Params constrained here are exempt from the E104 generality check.
    pub equalities: &'input [WhereEquality<'input>],
    /// LIFETIME outlives constraints: `where 'a: 'b` (each entry is the
    /// left lifetime followed by the lifetimes it must outlive — rustc's
    /// `WherePredicateKind::RegionPredicate` `'a: 'b + 'c`).  Collected
    /// into the region solver's constraint graph and verified at the
    /// signature boundary (SYNTAX.md §Explicit Lifetime Parameters —
    /// "verified by the borrow checker; mismatches cause compile
    /// errors").
    pub lifetime_outlives: &'input [(Symbol, &'input [Symbol])],
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructField<'input> {
    pub name: Symbol,
    pub ty: Type<'input>,
    pub default: Option<Expr<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnumVariant<'input> {
    pub name: Symbol,
    pub payload: Option<Type<'input>>,
    /// GADT constraints: `(T, Int<32>)` means `T == Int<32>`.
    /// Parsed from `when T == ConcreteType [and ...]`.
    /// Only type equality constraints are supported.
    pub eq_spec: Vec<(Symbol, Type<'input>)>,
    /// Existentially quantified type variables: `exists X, Y`.
    /// These are scoped to the variant's fields and `when` clause.
    pub exists_params: Vec<Symbol>,
    pub span: Span,
}

impl<'input> EnumVariant<'input> {
    /// Whether this variant is a GADT constructor — i.e. it carries either
    /// `when` type constraints (`eq_spec`) or existentially quantified
    /// type variables (`exists_params`).  An explicit predicate (mirroring
    /// Dromedary's `is_constr_generalized`) so call sites do not have to
    /// inline `!eq_spec.is_empty() || !exists_params.is_empty()`.
    pub fn is_gadt(&self) -> bool {
        !self.eq_spec.is_empty() || !self.exists_params.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraitMethod<'input> {
    pub name: Symbol,
    /// Method-scoped generic parameters (`def next<'a, T>(...)`).
    pub type_params: Vec<TypeParam<'input>>,
    pub params: &'input [Param<'input>],
    pub return_type: Type<'input>,
    /// Attributes attached to the declaration. Graded parameters (`@consume(...)`) are
    /// encoded here as synthetic attributes, exactly like free functions and impl methods.
    pub attributes: Vec<Attribute<'input>>,
    /// A default implementation (`def f(self) -> T { … }` inside the trait body).
    ///
    /// The declaration alone binds callers; the body is what an implementation that omits the method
    /// inherits, so the parser must keep it rather than reject it.
    pub body: Option<&'input [&'input Stmt<'input>]>,
    /// The contract the trait *declares*: every implementation inherits the obligation, and every caller
    /// owes it. Parsed by the same parser the function and impl-method forms use.
    pub contracts: &'input [Contract<'input>],
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssociatedType<'input> {
    pub name: Symbol,
    /// GAT lifetime parameters: `type Item<'a> [where ...] = ...;`
    /// (SYNTAX.md §GAT Declaration — a GAT may be parameterized by
    /// lifetimes; no new TYPE parameters are permitted).  Empty for a
    /// plain associated type.
    pub lifetime_params: Vec<Symbol>,
    /// GAT compile-time value parameters (`type Map<'a, const N: usize>`).
    pub const_params: Vec<TypeParam<'input>>,
    /// Optional GAT `where` constraints (e.g. `where Self: 'a`).
    pub where_clause: Option<WhereClause<'input>>,
    pub default: Option<Type<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImplMethod<'input> {
    pub name: Symbol,
    /// Method-scoped generic parameters (`def map<'a, T>(...)`).
    pub type_params: Vec<TypeParam<'input>>,
    pub attributes: Vec<Attribute<'input>>,
    pub params: &'input [Param<'input>],
    pub return_type: Type<'input>,
    /// `requires` / `ensures` / `invariant` / `decreases` / `terminates` written on the method.
    ///
    /// A method owes and yields contracts exactly like a free function — a chained call is still a call —
    /// so the clauses are parsed by the same parser and checked by the same machinery.
    pub contracts: Vec<Contract<'input>>,
    pub body: Option<&'input [&'input Stmt<'input>]>,
    pub span: Span,
}

/// A single generic argument, either positional (`T`) or named (`size = T`).
#[derive(Debug, Clone, PartialEq)]
pub enum GenericArg<'input> {
    Positional(Type<'input>),
    Named(Symbol, Type<'input>),
    Const(AnonConst<'input>),
    NamedConst(Symbol, AnonConst<'input>),
}

impl<'input> GenericArg<'input> {
    pub fn ty(&self) -> Cow<'_, Type<'input>> {
        match self {
            GenericArg::Positional(ty) | GenericArg::Named(_, ty) => Cow::Borrowed(ty),
            GenericArg::Const(ac) | GenericArg::NamedConst(_, ac) => {
                Cow::Owned(Type::Expr(ac.value, ac.span))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Type<'input> {
    Path(&'input [Symbol], Span),
    Generic(&'input Type<'input>, &'input [GenericArg<'input>], Span),
    Reference {
        inner: &'input Type<'input>,
        mutable: bool,
        lifetime: Option<Symbol>,
        span: Span,
    },
    Pointer(&'input Type<'input>, bool, Span),
    Slice(&'input Type<'input>, Span),
    Array(&'input Type<'input>, &'input Expr<'input>, Span),
    Tuple(&'input [Type<'input>], Span),
    Function {
        params: &'input [Type<'input>],
        ret: &'input Type<'input>,
        span: Span,
    },
    /// Qualified path projection: `<ImplType as TraitPath>::AssocName`
    Projection {
        impl_type: &'input Type<'input>,
        trait_path: &'input Type<'input>,
        assoc_name: Symbol,
        span: Span,
    },
    DynTrait(&'input [Type<'input>], Span),
    /// Higher-ranked type: `for<'a> T` (SYNTAX.md §Higher-Ranked Trait
    /// Bounds — "for<'a> introduces one or more lifetime parameters scoped
    /// over the subsequent trait bound").  The lifetime is universally
    /// quantified over `body`; the checker skolemizes it at the call site
    /// (rustc's HRTB instantiation) and rejects if it escapes.
    Forall {
        lifetime: Symbol,
        body: &'input Type<'input>,
        span: Span,
    },
    Exists {
        name: Symbol,
        base: &'input Type<'input>,
        invariant: &'input Expr<'input>,
        span: Span,
    },
    /// Shorthand `type T = Base where value > 0` — the parser produces this instead of
    /// doing semantic name generation. A later desugaring pass rewrites it to `Exists`.
    WhereShorthand {
        base: &'input Type<'input>,
        invariant: &'input Expr<'input>,
        span: Span,
    },
    Literal(&'input Expr<'input>, Span),
    Never(Span),
    Union(&'input [Type<'input>], Span),
    /// A constant expression where a type is expected, e.g. array sizes
    /// `[Int<32>; N + 1]` or generic const args `<Array<Int, N>>`.
    Expr(&'input Expr<'input>, Span),
    /// A compile-time validated regular expression: `Regex<"pattern">`.
    Regex(&'input str, Span),
    Error(Span),
}

/// A polymorphic type scheme: `forall T1, T2, ... . body`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypeScheme<'input> {
    pub quantifiers: &'input [(Span, Symbol)],
    pub body: &'input Type<'input>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pattern<'input> {
    Wildcard(Span),
    Ident(Symbol, Span),
    Literal(&'input Expr<'input>, Span),
    Tuple(&'input [Pattern<'input>], Span),
    Struct {
        path: &'input [Symbol],
        fields: &'input [(Symbol, Pattern<'input>)],
        rest: bool,
        span: Span,
    },
    Enum {
        path: &'input [Symbol],
        variant: Symbol,
        inner: Option<&'input Pattern<'input>>,
        span: Span,
    },
    /// Type-annotated pattern: `(pat : Type)`.
    Annotated {
        inner: &'input Pattern<'input>,
        ty: &'input Type<'input>,
        span: Span,
    },
    Or(&'input [Pattern<'input>], Span),
    Slice(
        &'input [Pattern<'input>],
        Option<&'input Pattern<'input>>,
        &'input [Pattern<'input>],
        Span,
    ),
    Error(Span),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attribute<'input> {
    pub name: Symbol,
    pub args: Vec<Expr<'input>>,
    pub named_args: Vec<(Symbol, Expr<'input>)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EnsuresTarget<'input> {
    Unconditional,
    OnOk(Option<Pattern<'input>>),
    OnErr(Option<Pattern<'input>>),
    OnTimeout,
    OnCancel,
}

pub fn collect_path_labels_in_expr<'input>(expr: &Expr<'input>, out: &mut Vec<Symbol>) {
    fn push_label(out: &mut Vec<Symbol>, label: Symbol) {
        if !out.contains(&label) {
            out.push(label);
        }
    }
    fn collect_stmts<'input>(stmts: &[&'input Stmt<'input>], out: &mut Vec<Symbol>) {
        for stmt in stmts {
            collect_path_labels_in_stmt(stmt, out);
        }
    }
    match expr {
        Expr::Ident(name, _) if name.as_str().starts_with('@') => push_label(out, *name),
        Expr::Ident(..)
        | Expr::Literal(..)
        | Expr::Path(..)
        | Expr::GenericPath(..)
        | Expr::TypeInfo(..)
        | Expr::LayoutOf(..)
        | Expr::CompileError(..)
        | Expr::Error(..) => {}
        Expr::TypeAnnotated { expr, .. }
        | Expr::UnaryOp { expr, .. }
        | Expr::Move(expr, _)
        | Expr::Cast { expr, .. }
        | Expr::Try { expr, .. }
        | Expr::LeaveWith { expr, .. }
        | Expr::Await { expr, .. }
        | Expr::PolyBox { expr, .. }
        | Expr::PolyUnbox { expr, .. }
        | Expr::Old(expr, _) => collect_path_labels_in_expr(expr, out),
        Expr::BinaryOp { left, right, .. } => {
            collect_path_labels_in_expr(left, out);
            collect_path_labels_in_expr(right, out);
        }
        Expr::Call { callee, args, .. } => {
            collect_path_labels_in_expr(callee, out);
            for arg in *args {
                collect_path_labels_in_expr(arg, out);
            }
        }
        Expr::Index { base, index, .. } => {
            collect_path_labels_in_expr(base, out);
            collect_path_labels_in_expr(index, out);
        }
        Expr::FieldAccess { base, .. } | Expr::AttrAccess { base, .. } => {
            collect_path_labels_in_expr(base, out);
        }
        Expr::Range { start, end, .. } => {
            if let Some(start) = start {
                collect_path_labels_in_expr(start, out);
            }
            if let Some(end) = end {
                collect_path_labels_in_expr(end, out);
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, value) in *fields {
                collect_path_labels_in_expr(value, out);
            }
        }
        Expr::EnumLit { payload, .. } => {
            if let Some(payload) = payload {
                collect_path_labels_in_expr(payload, out);
            }
        }
        Expr::Tuple(elems, _) | Expr::Array(elems, _) => {
            for elem in *elems {
                collect_path_labels_in_expr(elem, out);
            }
        }
        Expr::Closure { body, .. } => collect_stmts(body, out),
        Expr::UnsafeBlock { body, .. } | Expr::Task { body, .. } => collect_stmts(body, out),
        Expr::Catch { expr, branches, .. } => {
            collect_path_labels_in_expr(expr, out);
            for branch in *branches {
                collect_stmts(branch.body, out);
            }
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_path_labels_in_expr(cond, out);
            collect_stmts(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts(else_branch, out);
            }
        }
        Expr::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            collect_path_labels_in_expr(scrutinee, out);
            collect_stmts(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts(else_branch, out);
            }
        }
        Expr::Match {
            scrutinee, arms, ..
        } => {
            collect_path_labels_in_expr(scrutinee, out);
            for arm in *arms {
                if let Some(guard) = arm.guard {
                    collect_path_labels_in_expr(guard, out);
                }
                collect_path_labels_in_expr(&arm.body, out);
            }
        }
        Expr::Block(stmts, _) => collect_stmts(stmts, out),
        Expr::Quantified { range, body, .. } => {
            collect_path_labels_in_expr(range, out);
            collect_path_labels_in_expr(body, out);
        }
    }
}

pub fn collect_path_labels_in_stmt<'input>(stmt: &Stmt<'input>, out: &mut Vec<Symbol>) {
    fn collect_stmts<'input>(stmts: &[&'input Stmt<'input>], out: &mut Vec<Symbol>) {
        for stmt in stmts {
            collect_path_labels_in_stmt(stmt, out);
        }
    }
    match stmt {
        Stmt::Expression(expr) => collect_path_labels_in_expr(expr, out),
        Stmt::Item(_) | Stmt::Trigger { .. } => {}
        Stmt::VariableDef {
            value,
            else_branch,
            ..
        } => {
            if let Some(value) = value {
                collect_path_labels_in_expr(value, out);
            }
            if let Some(else_branch) = else_branch {
                collect_stmts(else_branch, out);
            }
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_path_labels_in_expr(cond, out);
            collect_stmts(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts(else_branch, out);
            }
        }
        Stmt::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            collect_path_labels_in_expr(scrutinee, out);
            collect_stmts(then_branch, out);
            if let Some(else_branch) = else_branch {
                collect_stmts(else_branch, out);
            }
        }
        Stmt::While {
            cond, body, ..
        } => {
            collect_path_labels_in_expr(cond, out);
            collect_stmts(body, out);
        }
        Stmt::WhileLet {
            scrutinee, body, ..
        } => {
            collect_path_labels_in_expr(scrutinee, out);
            collect_stmts(body, out);
        }
        Stmt::For {
            iterable, body, ..
        } => {
            collect_path_labels_in_expr(iterable, out);
            collect_stmts(body, out);
        }
        Stmt::Loop { body, .. } => collect_stmts(body, out),
        Stmt::Return { value, .. } => {
            if let Some(value) = value {
                collect_path_labels_in_expr(value, out);
            }
        }
        Stmt::Assign { target, value, .. } => {
            collect_path_labels_in_expr(target.expr(), out);
            collect_path_labels_in_expr(value, out);
        }
        Stmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                collect_path_labels_in_expr(cond, out);
            }
            collect_stmts(body, out);
        }
        Stmt::Unsafe { body, .. } | Stmt::Isolate { body, .. } => collect_stmts(body, out),
        Stmt::GhostVariableDef { inner, .. } => collect_path_labels_in_stmt(inner, out),
        Stmt::Leave { .. }
        | Stmt::Continue { .. }
        | Stmt::Error(_) => {}
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Contract<'input> {
    Requires(&'input Expr<'input>, Span),
    Ensures {
        expr: &'input Expr<'input>,
        span: Span,
        target: EnsuresTarget<'input>,
        /// Path labels referenced in this ensures clause: `ensures @label expr`.
        /// Each label acts as a placeholder for the value returned on paths
        /// marked with that label.
        labels: Vec<Symbol>,
    },
    Invariant(&'input Expr<'input>, Span),
    Decreases(&'input Expr<'input>, Span),
    Terminates(&'input Expr<'input>, Span),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program<'input, 'src> {
    /// Top-level items — the document's primary structure.  Each entry is
    /// an `Item` (function, type, trait, impl, import, extern fn,
    /// constraint, edition, layout, comptime block, or generate block),
    /// NOT a `Stmt`.  Block-level items appear inside `Stmt::Item`.
    pub items: Vec<Item<'input>>,
    pub span: Span,
    /// Doc/trivia side channel (never part of any query fingerprint).
    pub doc_map: DocMap<'src>,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

impl<'input> Type<'input> {
    pub fn span(&self) -> Span {
        match self {
            Type::Path(_, span)
            | Type::Reference { span, .. }
            | Type::Pointer(_, _, span)
            | Type::Slice(_, span)
            | Type::Array(_, _, span)
            | Type::Tuple(_, span)
            | Type::Function { span, .. }
            | Type::Projection { span, .. }
            | Type::DynTrait(_, span)
            | Type::Exists { span, .. }
            | Type::WhereShorthand { span, .. }
            | Type::Forall { span, .. }
            | Type::Literal(_, span)
            | Type::Never(span)
            | Type::Union(_, span)
            | Type::Expr(_, span)
            | Type::Regex(_, span)
            | Type::Error(span) => *span,
            Type::Generic(_, _, span) => *span,
        }
    }
}

impl<'input> Stmt<'input> {
    pub fn span(&self) -> Span {
        match self {
            Stmt::VariableDef { span, .. } => *span,
            Stmt::Item(item) => item.span(),
            Stmt::Expression(expr) => expr.span(),
            Stmt::If { span, .. } => *span,
            Stmt::IfLet { span, .. } => *span,
            Stmt::While { span, .. } => *span,
            Stmt::WhileLet { span, .. } => *span,
            Stmt::For { span, .. } => *span,
            Stmt::Loop { span, .. } => *span,
            Stmt::Leave { span, .. } => *span,
            Stmt::Continue { span, .. } => *span,
            Stmt::Return { span, .. } => *span,
            Stmt::Assign { span, .. } => *span,
            Stmt::ScopeCleanup { span, .. } => *span,
            Stmt::Trigger { span, .. } => *span,
            Stmt::Unsafe { span, .. } => *span,
            Stmt::GhostVariableDef { span, .. } => *span,
            Stmt::Isolate { span, .. } => *span,
            Stmt::Error(span) => *span,
        }
    }
}

impl<'input> Expr<'input> {
    pub fn span(&self) -> Span {
        match self {
            Expr::Literal(_, span) => *span,
            Expr::Ident(_, span) => *span,
            Expr::TypeAnnotated { span, .. } => *span,
            Expr::BinaryOp { span, .. } => *span,
            Expr::UnaryOp { span, .. } => *span,
            Expr::Call { span, .. } => *span,
            Expr::Index { span, .. } => *span,
            Expr::FieldAccess { span, .. } => *span,
            Expr::AttrAccess { span, .. } => *span,
            Expr::Cast { span, .. } => *span,
            Expr::Range { span, .. } => *span,
            Expr::StructLit { span, .. } => *span,
            Expr::EnumLit { span, .. } => *span,
            Expr::Path(_, span) => *span,
            Expr::GenericPath(_, _, span) => *span,
            Expr::Move(_, span) => *span,
            Expr::Tuple(_, span) => *span,
            Expr::Array(_, span) => *span,
            Expr::Closure { span, .. } => *span,
            Expr::Try { span, .. } => *span,
            Expr::UnsafeBlock { span, .. } => *span,
            Expr::Catch { span, .. } => *span,
            Expr::LeaveWith { span, .. } => *span,
            Expr::Await { span, .. } => *span,
            Expr::If { span, .. } => *span,
            Expr::IfLet { span, .. } => *span,
            Expr::Match { span, .. } => *span,
            Expr::Block(_, span) => *span,
            Expr::PolyBox { span, .. } => *span,
            Expr::PolyUnbox { span, .. } => *span,
            Expr::Quantified { span, .. } => *span,
            Expr::Old(_, span) => *span,
            Expr::Task { span, .. } => *span,
            Expr::TypeInfo(_, span) => *span,
            Expr::LayoutOf(_, span) => *span,
            Expr::CompileError(_, span) => *span,
            Expr::Error(span) => *span,
        }
    }
}

/// An exact-preallocation `join` — no intermediate `Vec`, and the preallocated
/// capacity is exact.  The standard library `[&str]::join` can preallocate
/// exactly because it receives a slice (which can be traversed twice);
/// `itertools::join` receives an arbitrary iterator, so it can only preallocate
/// roughly using `size_hint`.  Here the iterator is required to be `Clone`
/// (slice iterators naturally satisfy this).  First clone and traverse once to
/// count the total length and the number of elements, then concatenate in one
/// pass with exact capacity.
pub(crate) trait JoinExact: Iterator + Sized
where
    Self: Clone,
    Self::Item: AsRef<str>,
{
    fn join_exact(self, sep: &str) -> String {
        // Materialize **once**.  The two-pass form folded a *clone of the iterator*, which for
        // `args.iter().map(ast_expr_display)` re-ran the whole recursive, allocation-heavy
        // formatting pass to measure lengths and then ran it again to write — trading one
        // possible realloc for a 100% recompute of the expensive part.  Measuring the
        // materialized items keeps the exact-capacity guarantee with a single evaluation.
        let items: Vec<Self::Item> = self.collect();
        let total_len = items.iter().map(|s| s.as_ref().len()).sum::<usize>();
        let capacity =
            total_len.saturating_add(sep.len().saturating_mul(items.len().saturating_sub(1)));
        let mut out = String::with_capacity(capacity);
        for (i, s) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            out.push_str(s.as_ref());
        }
        out
    }
}

impl<I> JoinExact for I
where
    I: Iterator + Clone,
    I::Item: AsRef<str>,
{
}

/// Display an AST type as a human-readable string (path/generic/literal
/// recursion).  Single source of truth — previously duplicated verbatim in
/// `checker::fn_ctxt::ast_type_display` and `resolver::ast_type_display`.
/// Render a literal in source form (never `Debug`).
fn ast_literal_display(lit: &Literal<'_>) -> String {
    match lit {
        Literal::Int(n) => n.to_string(),
        Literal::Float(v) => {
            let s = v.to_string();
            // `f64::to_string` drops the fraction for `1.0`; keep the literal
            // recognisable as a float.
            if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
                s
            } else {
                format!("{s}.0")
            }
        }
        Literal::Char(c) => match char::from_u32(*c) {
            Some(ch) => format!("'{}'", ch.escape_default()),
            None => format!("'\\u{{{c:x}}}'"),
        },
        Literal::Byte(b) => {
            if b.is_ascii_graphic() || *b == b' ' {
                format!("b'{}'", (*b as char).escape_default())
            } else {
                format!("b'\\x{b:02x}'")
            }
        }
        Literal::String(s) => format!("\"{}\"", s.escape_default()),
        Literal::ByteString(bs) => {
            let mut out = String::from("b\"");
            for b in *bs {
                out.extend((*b as char).escape_default());
            }
            out.push('"');
            out
        }
        Literal::Bool(b) => b.to_string(),
    }
}

fn ast_bin_op_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::AddWrap => "+%",
        BinOp::SubWrap => "-%",
        BinOp::MulWrap => "*%",
        BinOp::AddSaturate => "+?",
        BinOp::SubSaturate => "-?",
        BinOp::MulSaturate => "*?",
        BinOp::AddTrap => "+!",
        BinOp::SubTrap => "-!",
        BinOp::MulTrap => "*!",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::Shl => "<<",
        BinOp::Shr => ">>",
        BinOp::Eq => "==",
        BinOp::Neq => "!=",
        BinOp::Lt => "<",
        BinOp::Gt => ">",
        BinOp::Le => "<=",
        BinOp::Ge => ">=",
        BinOp::And => "and",
        BinOp::Or => "or",
    }
}

fn ast_unary_op_str(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "-",
        UnaryOp::Not => "not ",
        UnaryOp::BitNot => "~",
        UnaryOp::Deref => "*",
        UnaryOp::Ref => "&",
        UnaryOp::RefMut => "&mut ",
        UnaryOp::Ro => "&ro ",
    }
}

/// Source-level rendering of the expression subset reachable from type and
/// const-arg positions.  Anything outside that subset prints `<expr>` rather
/// than a `Debug` dump (which leaked spans and internal node names).
pub fn ast_expr_display(e: &Expr<'_>) -> String {
    match e {
        Expr::Literal(l, _) => ast_literal_display(l),
        Expr::Ident(s, _) => s.to_string(),
        Expr::Path(p, _) => p.iter().map(|s| s.as_str()).join_exact("::"),
        Expr::GenericPath(p, _, _) => p.iter().map(|s| s.as_str()).join_exact("::"),
        Expr::UnaryOp { op, expr, .. } => {
            format!("{}{}", ast_unary_op_str(*op), ast_expr_display(expr))
        }
        Expr::BinaryOp { left, op, right, .. } => format!(
            "({} {} {})",
            ast_expr_display(left),
            ast_bin_op_str(*op),
            ast_expr_display(right)
        ),
        Expr::Cast { expr, ty, .. } => {
            format!("{} as {}", ast_expr_display(expr), ast_type_display(ty))
        }
        Expr::Index { base, index, .. } => {
            format!("{}[{}]", ast_expr_display(base), ast_expr_display(index))
        }
        Expr::FieldAccess { base, field, .. } => {
            format!("{}.{}", ast_expr_display(base), field)
        }
        Expr::Call {
            callee,
            args,
            comptime,
            ..
        } => format!(
            "{}{}({})",
            ast_expr_display(callee),
            if *comptime { "!" } else { "" },
            args.iter().map(ast_expr_display).join_exact(", ")
        ),
        // Forms whose rendering is one line: printing `<expr>` here lost real text in diagnostics
        // (`[Int; old(n)]` used to render as `<expr>`), which is the reason this renderer exists.
        Expr::Tuple(es, _) => {
            format!("({})", es.iter().map(ast_expr_display).join_exact(", "))
        }
        Expr::Array(es, _) => {
            format!("[{}]", es.iter().map(ast_expr_display).join_exact(", "))
        }
        Expr::Range { start, end, .. } => format!(
            "{}..{}",
            start.map_or(String::new(), |e| ast_expr_display(e)),
            end.map_or(String::new(), |e| ast_expr_display(e))
        ),
        Expr::Old(inner, _) => format!("old({})", ast_expr_display(inner)),
        Expr::Await { expr, .. } => format!("{}.await", ast_expr_display(expr)),
        Expr::Move(inner, _) => format!("move {}", ast_expr_display(inner)),
        _ => "<expr>".to_string(),
    }
}

pub(crate) fn ast_type_display(ty: &Type) -> String {
    match ty {
        Type::Path(p, _) => p.iter().map(|s| s.as_str()).join_exact("::"),
        Type::Generic(base, args, _) => {
            let args = args
                .iter()
                .map(|a| match a {
                    GenericArg::Positional(t) => ast_type_display(t),
                    GenericArg::Named(n, t) => format!("{}: {}", n, ast_type_display(t)),
                    GenericArg::NamedConst(n, ac) => {
                        format!("{}: {}", n, ast_expr_display(ac.value))
                    }
                    GenericArg::Const(ac) => ast_expr_display(ac.value),
                })
                .join_exact(", ");
            format!("{}<{}>", ast_type_display(base), args)
        }
        Type::Reference {
            inner,
            mutable,
            lifetime,
            ..
        } => {
            let lt = lifetime.as_ref().map(|l| format!("'{l} ")).unwrap_or_default();
            let m = if *mutable { "mut " } else { "" };
            format!("&{lt}{m}{}", ast_type_display(inner))
        }
        Type::Pointer(inner, mutable, _) => {
            format!("{} {}", if *mutable { "*mut" } else { "*const" }, ast_type_display(inner))
        }
        Type::Slice(inner, _) => format!("[{}]", ast_type_display(inner)),
        Type::Array(inner, len, _) => {
            format!("[{}; {}]", ast_type_display(inner), ast_expr_display(len))
        }
        Type::Tuple(ts, _) => {
            if ts.len() == 1 {
                format!("({},)", ast_type_display(&ts[0]))
            } else {
                format!("({})", ts.iter().map(ast_type_display).join_exact(", "))
            }
        }
        Type::Function { params, ret, .. } => format!(
            "fn({}) -> {}",
            params.iter().map(ast_type_display).join_exact(", "),
            ast_type_display(ret)
        ),
        Type::Projection {
            impl_type,
            trait_path,
            assoc_name,
            ..
        } => format!(
            "<{} as {}>::{}",
            ast_type_display(impl_type),
            ast_type_display(trait_path),
            assoc_name
        ),
        Type::DynTrait(ts, _) => {
            format!("dyn {}", ts.iter().map(ast_type_display).join_exact(" + "))
        }
        Type::Forall { lifetime, body, .. } => {
            format!("for<'{lifetime}> {}", ast_type_display(body))
        }
        Type::Exists {
            name,
            base,
            invariant,
            ..
        } => format!(
            "exists {name}: {} invariant {}",
            ast_type_display(base),
            ast_expr_display(invariant)
        ),
        Type::WhereShorthand { base, invariant, .. } => {
            format!("{} where {}", ast_type_display(base), ast_expr_display(invariant))
        }
        Type::Literal(e, _) | Type::Expr(e, _) => ast_expr_display(e),
        Type::Never(_) => "!".to_string(),
        Type::Union(ts, _) => ts.iter().map(ast_type_display).join_exact(" | "),
        Type::Regex(s, _) => format!("Regex<\"{}\">", s.escape_default()),
        Type::Error(_) => "<error>".to_string(),
    }
}

// Gated like every other test module that interns symbols: under `--features shuttle` the interner
// is a `shuttle_std` RwLock, whose lock panics outside a Shuttle execution (`ExecutionState::NotSet`).
// These are display/parse assertions with no concurrency content, so they belong to the ordinary
// test build only.
#[cfg(all(test, not(feature = "shuttle")))]
mod int_lit_edge_tests {
    use super::*;

    #[test]
    fn int_lit_edge_contracts_fail_closed() {
        // `fits_signed(0)` used to compute `bits - 1` on both arms: the Small
        // arm guarded it, the Large arm shifted by `usize::MAX`.
        assert!(!IntLit::Small(1).fits_signed(0));
        let bump = bumpalo::Bump::new();
        let large = IntLit::Large(bump.alloc(BigInt::from(1) << 200usize));
        assert!(!large.fits_signed(0));
        assert!(!large.negated_fits(128, false));

        // `Small(i128::MIN)` negation fails closed instead of wrapping.
        assert_eq!(-&IntLit::Small(i128::MIN), i128::MIN);
        // 2^127 is the one Large whose negation still fits a signed 128-bit type.
        let half = IntLit::Large(bump.alloc(BigInt::from(1) << 127usize));
        assert!(half.negated_fits(128, false));

        // A negative Large (comptime normalization) is sign-aware, not "always
        // positive": its negation is a huge positive and fits nothing.
        let neg = IntLit::Large(bump.alloc(-(BigInt::from(1) << 200usize)));
        assert!(!neg.negated_fits(128, false));
        assert!(IntLit::Small(-1).negated_fits(8, false));
    }

    #[test]
    fn ast_enum_sizes_are_pinned() {
        // C3: measured layout.  Growth beyond these bounds is a regression
        // (box the rare fat variant rather than widen the enum).
        // C4 removed `Item`'s inline `doc: Option<String>` (232 → 208).
        //
        // The `Stmt`/`Contract` drop is the arena-reference sweep: every owned `Expr` inside a
        // statement or contract became `&'input Expr` (432 → 192, 224 → 112), which also made
        // blocks slices of statement *references*, so a rename can share unchanged nodes.
        //
        // The second drop boxes the remaining inline fat payloads: `Option<Type>` (40 B) in
        // `Closure::return_type`, `Option<TypeScheme>` (40 B) in the poly operators, and `Pattern`
        // (56 B) in if-let/while-let/for/`set` (Expr 112 → 80, Stmt 192 → 112).  Measured, not
        // estimated — the pin below is the enforcement mechanism.
        assert_eq!(std::mem::size_of::<Item<'static>>(), 208);
        assert_eq!(std::mem::size_of::<Stmt<'static>>(), 112);
        assert_eq!(std::mem::size_of::<Expr<'static>>(), 80);
        assert_eq!(std::mem::size_of::<Type<'static>>(), 40);
        assert_eq!(std::mem::size_of::<Contract<'static>>(), 112);
    }

    #[test]
    fn ast_type_display_renders_source_forms() {
        let bump = bumpalo::Bump::new();
        let sp = Span::new(crate::ast::FileId::DUMMY, 0, 0);
        let path = bump.alloc_slice_copy(&[Symbol::intern("Int")]);
        assert_eq!(ast_type_display(&Type::Path(path, sp)), "Int");

        // The confirmed defect: `Int<32>` used to render as
        // `Int<Int(Small(32))>`, and a non-literal const arg as a `Debug` dump
        // with byte offsets.
        let base = bump.alloc(Type::Path(path, sp));
        let args: &[GenericArg] = bump.alloc_slice_clone(&[GenericArg::Const(AnonConst {
            value: bump.alloc(Expr::Literal(Literal::Int(IntLit::Small(32)), sp)),
            span: sp,
        })]);
        assert_eq!(ast_type_display(&Type::Generic(base, args, sp)), "Int<32>");

        assert_eq!(ast_type_display(&Type::Never(sp)), "!");
        assert_eq!(
            ast_type_display(&Type::Reference {
                inner: bump.alloc(Type::Path(path, sp)),
                mutable: true,
                lifetime: Some(Symbol::intern("a")),
                span: sp,
            }),
            "&'a mut Int"
        );
    }
}





