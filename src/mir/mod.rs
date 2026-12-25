//! MIR — Mid-level IR for Ponent.
//!
//! Lowers type-checked HIR bodies into a control-flow graph of basic blocks with
//! explicit places, rvalues, statements, and terminators.  The design keeps a
//! small, validated core: every block has exactly one terminator, every operand
//! and place names an existing local, and every terminator edge names an
//! existing block.  Consumers such as move/borrow checking, optimizations, and
//! later code generation walk `MirBody` instead of re-traversing `HirExpr`.
//!
//! Design notes:
//! - Locals are indexed `LocalId(u32)`; params occupy `0..arg_count`.
//! - `RegionId` remains in `hir::types` so borrow facts can be lifted without
//!   renumbering.
//! - Ghost/contract statements keep their own variant so the ghost/runtime
//!   separation is preserved.
//! - `MirBody::validate` checks the structural invariants; lowering runs it in
//!   debug builds so malformed IR fails at its producer.

use crate::ast::{BinOp, CaptureMode, Rounding, Span, UnaryOp};
use crate::hir::types::TypeId;
use crate::symbol::Symbol;
use std::fmt;

// ---------------------------------------------------------------------------
// Identifiers
// ---------------------------------------------------------------------------

/// Index into `MirBody::locals`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalId(pub u32);

impl LocalId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Index into `MirBody::blocks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub usize);

/// Index into `MirBody::deferred`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeferredId(pub u32);

/// Field name within a struct/enum-variant payload.  Symbolic until a layout
/// pass resolves field indices; tuple and single-payload fields use the
/// interned decimal name ("0", "1", ...).
pub type FieldName = Symbol;

// ---------------------------------------------------------------------------
// Places
// ---------------------------------------------------------------------------

/// An lvalue: a local root plus projections.
#[derive(Debug, Clone, PartialEq)]
pub enum Place {
    Local(LocalId),
    /// Reference to a module-level symbol (const/static/global) resolved
    /// outside the local scope.
    Global(Symbol),
    Field(Box<Place>, FieldName, TypeId),
    /// Dynamic index `a[i]` — the index lives in a temp local.
    Index(Box<Place>, LocalId, TypeId),
    /// Constant index `a[0]`.
    ConstIndex(Box<Place>, u64, TypeId),
    Deref(Box<Place>, TypeId),
    /// Enum variant narrowing used by pattern matching; the place still names
    /// the enum value, restricted to `variant`'s payload.
    Downcast(Box<Place>, Symbol),
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Place::Local(id) => write!(f, "_{}", id.0),
            Place::Global(name) => write!(f, "global {}", name),
            Place::Field(base, idx, _) => write!(f, "{}.{}", base, idx),
            Place::Index(base, idx, _) => write!(f, "{}[_{}]", base, idx.0),
            Place::ConstIndex(base, idx, _) => write!(f, "{}[{}]", base, idx),
            Place::Deref(base, _) => write!(f, "(*{})", base),
            Place::Downcast(base, variant) => write!(f, "{} as {}", base, variant),
        }
    }
}

impl Place {
    /// The local this place is rooted at (follows through all projections).
    pub fn root_local(&self) -> Option<LocalId> {
        match self {
            Place::Local(id) => Some(*id),
            Place::Global(_) => None,
            Place::Field(base, ..)
            | Place::Index(base, ..)
            | Place::ConstIndex(base, ..)
            | Place::Deref(base, ..)
            | Place::Downcast(base, ..) => base.root_local(),
        }
    }

    /// Visit every projected place root to tip, including `self`.
    pub fn for_each_projection<'a>(&'a self, mut f: impl FnMut(&'a Place)) {
        let mut cur = self;
        loop {
            f(cur);
            match cur {
                Place::Local(_) | Place::Global(_) => break,
                Place::Field(base, ..)
                | Place::Index(base, ..)
                | Place::ConstIndex(base, ..)
                | Place::Deref(base, ..)
                | Place::Downcast(base, ..) => cur = base,
            }
        }
    }

    /// The result type of this place when it can be determined from its root
    /// declaration or projection annotation.
    pub fn ty(&self, locals: &[LocalDecl]) -> Option<TypeId> {
        match self {
            Place::Local(id) => locals.get(id.index()).map(|d| d.ty),
            Place::Global(_) => None,
            Place::Field(_, _, ty)
            | Place::Index(_, _, ty)
            | Place::ConstIndex(_, _, ty)
            | Place::Deref(_, ty) => Some(*ty),
            Place::Downcast(base, _) => base.ty(locals),
        }
    }
}

// ---------------------------------------------------------------------------
// Operands & rvalues
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorrowKind {
    Shared,
    Mut,
    /// `&ro` — read-only borrow that freezes a `&mut`.
    Ro,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    Copy(Place),
    Move(Place),
    Const(MirConst),
}

impl Operand {
    /// The root place, when this operand reads/moves a place.
    pub fn place(&self) -> Option<&Place> {
        match self {
            Operand::Copy(p) | Operand::Move(p) => Some(p),
            Operand::Const(_) => None,
        }
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Copy(p) => write!(f, "copy {}", p),
            Operand::Move(p) => write!(f, "move {}", p),
            Operand::Const(c) => write!(f, "{}", c),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MirConst {
    Int(i128),
    Float(f64),
    Bool(bool),
    Char(u32),
    Str(Symbol),
    ByteStr(Symbol),
    /// Arbitrary-precision integer literal beyond `i128`.
    BigInt(Symbol),
    /// Raw byte string payload (lost by `ByteStr` only for valid UTF-8).
    Bytes(Vec<u8>),
    /// Compile-time reflection values preserved structurally.
    TypeInfo(TypeId),
    LayoutOf(Symbol),
    CompileError(Symbol),
    /// Reference to a module-level symbol (const/static/global).
    Global(Symbol),
    /// Erased compile-time contract expression value (quantified/`old`).
    Contract(TypeId),
    Unit,
    /// Unknown/unlowered constant — retained only for genuine lowering failure
    /// markers; no supported construct produces it silently.
    Opaque,
}

impl fmt::Display for MirConst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MirConst::Int(v) => write!(f, "{}", v),
            MirConst::Float(v) => write!(f, "{}", v),
            MirConst::Bool(v) => write!(f, "{}", v),
            MirConst::Char(v) => match char::from_u32(*v) {
                Some(c) => write!(f, "{:?}", c),
                None => write!(f, "char({})", v),
            },
            MirConst::Str(s) => write!(f, "{:?}", s.as_str()),
            MirConst::ByteStr(s) => write!(f, "b{:?}", s.as_str()),
            MirConst::BigInt(s) => write!(f, "{}", s.as_str()),
            MirConst::Bytes(bytes) => write!(f, "b{:?}", bytes),
            MirConst::TypeInfo(ty) => write!(f, "type_info({:?})", ty),
            MirConst::LayoutOf(ty) => write!(f, "layout_of({})", ty.as_str()),
            MirConst::CompileError(msg) => write!(f, "compile_error({:?})", msg.as_str()),
            MirConst::Global(name) => write!(f, "global {}", name),
            MirConst::Contract(ty) => write!(f, "contract({:?})", ty),
            MirConst::Unit => write!(f, "()"),
            MirConst::Opaque => write!(f, "<opaque>"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastKind {
    /// Numeric / safe cast.
    Prim,
    /// `as!` unsafe cast.
    Unsafe,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Callee {
    /// Direct call to a resolved function.
    Fn(Symbol),
    /// Method call: `receiver.name(args...)`.
    Method { receiver: Operand, name: Symbol },
    /// Call through a first-class callable value (closure, function value, ...).
    Value(Operand),
    /// Unresolved / foreign / comptime — emitted as an opaque call.
    Opaque(Symbol),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Rvalue {
    Use(Operand),
    Ref(Place, BorrowKind),
    UnaryOp(UnaryOp, Operand),
    BinaryOp(BinOp, Operand, Operand),
    Cast {
        kind: CastKind,
        rounding: Option<Rounding>,
        operand: Operand,
        ty: TypeId,
    },
    /// Struct / tuple / array / enum-variant construction.
    Aggregate(AggregateKind, Vec<Operand>),
    /// Length of an array or slice view.
    Len(Place),
    /// A sub-slice view `base[start..end]`; `end == None` means `base.len()`.
    Slice {
        place: Place,
        start: Operand,
        end: Option<Operand>,
        ty: TypeId,
    },
    /// Closure value: the body lives in `MirBody::deferred[id]`, while the
    /// evaluated captures are stored in source order.
    Closure {
        deferred: DeferredId,
        captures: Vec<Operand>,
    },
    /// Spawned task value: same deferred-body representation as closures, with
    /// all captured values moved into the task body.
    Task {
        deferred: DeferredId,
        captures: Vec<Operand>,
    },
    /// First-class polymorphism boxing/unboxing; erased by later codegen where
    /// the representation is uniform, but preserved for type-directed passes.
    PolyBox(Operand),
    PolyUnbox(Operand),
    /// Attribute access expression `base'attr`.
    AttrAccess { base: Place, attr: Symbol },
    /// Error-type conversion required by `?` / implicit `catch` propagation:
    /// resolves a `From<from> for to` implementation at codegen/lowering.
    ErrorConvert {
        operand: Operand,
        from: TypeId,
        to: TypeId,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum AggregateKind {
    Tuple,
    Array,
    Struct(Vec<FieldName>),
    Enum { variant: Symbol, field_count: usize },
}

// ---------------------------------------------------------------------------
// Statements & terminators
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    Assign(Place, Rvalue, Span),
    StorageLive(LocalId, Span),
    StorageDead(LocalId, Span),
    /// Runtime destructor / `scope_cleanup` body invocation.
    ///
    /// Dropping a place invokes the value's drop glue for its type.  Lowering
    /// expands aggregates without their own `Drop` impl into per-field drops
    /// so moved fields can be skipped; a type with its own `Drop` impl is
    /// emitted as a whole-place drop and its glue drops fields in declaration
    /// order.  The pass boundary is the MIR-level moved set
    /// (`moved_locals`/`moved_fields`): MIR does not model runtime drop flags
    /// for partially initialized places beyond those lowering marks.
    Drop(Place, Span),
    /// Erased ghost variable definition: the local exists for compile-time
    /// predicates only and has no runtime storage or destructor.
    GhostDef(LocalId, Operand, Span),
    /// Compile-time block already evaluated by the checker; erased at runtime.
    ComptimeBlock(TypeId, Span),
    /// Ghost (contract/proof) content — erased before codegen.
    Ghost(String, Span),
    /// Anything the lowering does not yet model; never in a finished pass.
    Unsupported(String, Span),
}

impl Statement {
    pub fn span(&self) -> Span {
        match self {
            Statement::Assign(_, _, s)
            | Statement::StorageLive(_, s)
            | Statement::StorageDead(_, s)
            | Statement::Drop(_, s)
            | Statement::GhostDef(_, _, s)
            | Statement::ComptimeBlock(_, s)
            | Statement::Ghost(_, s)
            | Statement::Unsupported(_, s) => *s,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SwitchTarget {
    /// Integer-scrutinee switch: `(value, target)` arms plus a fallback.
    Int(Vec<(i128, BlockId)>, BlockId),
    /// Enum-scrutinee switch: `(variant_name, target)` arms plus a fallback.
    Enum(Vec<(Symbol, BlockId)>, BlockId),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Goto(BlockId),
    /// Conditional branch on a boolean operand.
    Branch {
        cond: Operand,
        then_block: BlockId,
        else_block: BlockId,
    },
    Switch {
        discr: Operand,
        targets: SwitchTarget,
    },
    /// A call always names its normal-return continuation block.  The
    /// destination is optional because a call whose value is ignored still
    /// continues at `target`.
    Call {
        callee: Callee,
        args: Vec<Operand>,
        destination: Option<Place>,
        target: BlockId,
    },
    /// Suspension point at `await`; resuming continues at `target`.
    Await {
        future: Operand,
        destination: Option<Place>,
        target: BlockId,
    },
    Return(Option<Operand>),
    /// `leave with expr` — the error exit, kept distinct from successful
    /// `Return` so contracts, audit information, and cleanup can distinguish
    /// the two paths.
    LeaveWith(Option<Operand>),
    Unreachable,
}

// ---------------------------------------------------------------------------
// Bodies
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct LocalDecl {
    pub name: Option<Symbol>,
    pub ty: TypeId,
    pub mutable: bool,
    /// Whether this local is a lowering temp (no source name).
    pub is_temp: bool,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BasicBlock {
    pub stmts: Vec<Statement>,
    pub terminator: Terminator,
}

/// Kind of a deferred body stored in `MirBody::deferred`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferredKind {
    Closure,
    Task,
}

/// One capture exposed to a deferred body.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureDecl {
    pub name: Symbol,
    pub mode: CaptureMode,
    /// The local inside the deferred body that holds the capture.
    pub local: LocalId,
    pub ty: TypeId,
}

/// A closure or task body together with its parameter/capture interface.
#[derive(Debug, Clone)]
pub struct MirDeferred {
    pub kind: DeferredKind,
    pub name: Option<Symbol>,
    pub params: Vec<LocalDecl>,
    pub captures: Vec<CaptureDecl>,
    pub body: Box<MirBody>,
}

/// A fully lowered function body.
#[derive(Debug, Clone)]
pub struct MirBody {
    pub blocks: Vec<BasicBlock>,
    pub locals: Vec<LocalDecl>,
    pub arg_count: usize,
    pub entry: BlockId,
    pub return_ty: Option<TypeId>,
    /// Name of the function this body belongs to (for pretty printing).
    pub func_name: Symbol,
    /// Nested closure/task bodies referenced by `Rvalue::Closure`/`Rvalue::Task`.
    pub deferred: Vec<MirDeferred>,
}

impl MirBody {
    pub fn block(&self, id: BlockId) -> &BasicBlock {
        &self.blocks[id.0]
    }

    pub fn successors(&self, id: BlockId) -> Vec<BlockId> {
        match &self.block(id).terminator {
            Terminator::Goto(b) => vec![*b],
            Terminator::Branch {
                then_block,
                else_block,
                ..
            } => vec![*then_block, *else_block],
            Terminator::Switch { targets, .. } => match targets {
                SwitchTarget::Int(arms, fallback) => {
                    let mut out: Vec<BlockId> = arms.iter().map(|(_, b)| *b).collect();
                    out.push(*fallback);
                    out
                }
                SwitchTarget::Enum(arms, fallback) => {
                    let mut out: Vec<BlockId> = arms.iter().map(|(_, b)| *b).collect();
                    out.push(*fallback);
                    out
                }
            },
            Terminator::Call { target, .. } | Terminator::Await { target, .. } => vec![*target],
            Terminator::Return(_) | Terminator::LeaveWith(_) | Terminator::Unreachable => vec![],
        }
    }

    /// Build a map of block predecessors in one edge scan.
    pub fn predecessors(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (i, _) in self.blocks.iter().enumerate() {
            let from = BlockId(i);
            for target in self.successors(from) {
                if let Some(list) = preds.get_mut(target.0) {
                    list.push(from);
                }
            }
        }
        preds
    }
}

pub mod bc;
pub mod build;
pub mod pretty;
pub mod validate;
