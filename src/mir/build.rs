//! HIR -> MIR lowering.
//!
//! The builder maintains explicit block-open state (`cur: Option<BlockId>`):
//! emitting into a terminated block is a no-op (dead code), and every branch
//! join is patched only on paths that actually fall through.  Statement and
//! expression lowering share scoped locals, loop targets, storage-live/dead
//! markers, and real return operands so the resulting CFG is structurally
//! valid and directly consumable by analyses and codegen.

use super::{
    AggregateKind, BasicBlock, BlockId, BorrowKind, Callee, CaptureDecl, CastKind, DeferredId,
    DeferredKind, LocalDecl, LocalId, MirBody, MirConst, MirDeferred, Operand, Place, Rvalue,
    Statement, SwitchTarget, Terminator,
};
use crate::ast::{BinOp, Literal, Span, UnaryOp};
use crate::hir::hir::{CallKind, HirCatchBranch, HirExpr, HirMatchArm, HirPattern, HirStmt};
use crate::hir::types::TypeId;
use crate::symbol::Symbol;
use std::collections::{HashMap, HashSet};

/// Type information needed by MIR lowering beyond the function body itself.
#[derive(Default, Clone)]
pub struct MirLoweringContext {
    drop_types: HashSet<TypeId>,
    drop_fields: HashMap<TypeId, Vec<(Symbol, TypeId)>>,
    globals: HashSet<Symbol>,
}

impl MirLoweringContext {
    pub fn from_program(program: &crate::hir::hir::HirProgram<'_>) -> Self {
        let mut context = Self::default();
        for item in &program.items {
            match item {
                HirStmt::ImplBlock {
                    is_drop: true,
                    for_type,
                    ..
                } => {
                    context.drop_types.insert(*for_type);
                }
                HirStmt::Const { name, .. } | HirStmt::Static { name, .. } => {
                    context.globals.insert(*name);
                }
                _ => {}
            }
        }
        context.drop_types.extend(program.drop_type_ids.iter().copied());
        context
            .drop_fields
            .extend(program.drop_fields.iter().cloned());
        context
    }

    pub fn insert_drop_type(&mut self, ty: TypeId) {
        self.drop_types.insert(ty);
    }
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

struct LoopFrame {
    label: Option<Symbol>,
    break_block: BlockId,
    continue_block: BlockId,
    cleanup_depth: usize,
}

/// Lowered template for one `scope_cleanup` / `finally` body.  Blocks use
/// template-local block ids and `local_map` maps template locals to the main
/// body's locals; the template is cloned into each invocation site so cleanup
/// control flow participates directly in the function CFG.
#[derive(Clone)]
struct CleanupTemplate {
    blocks: Vec<BasicBlock>,
    entry: BlockId,
    fallthrough: Option<BlockId>,
    local_map: Vec<LocalId>,
    span: Span,
}

#[derive(Clone)]
struct CleanupBinding {
    template: usize,
    active: LocalId,
    name: Symbol,
    propagates: bool,
    overrides: bool,
    span: Span,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockState {
    Open,
    Closed,
}

#[derive(Clone)]
enum CleanupFinalMode {
    Error,
    Return(Option<Operand>),
    Goto(BlockId),
    Open,
}

pub struct MirBuilder {
    locals: Vec<LocalDecl>,
    blocks: Vec<BasicBlock>,
    closed: Vec<BlockState>,
    /// Currently open block.  `None` while lowering dead code after a
    /// terminator; `emit` then drops statements instead of corrupting an
    /// already-terminated block.
    cur: Option<BlockId>,
    scopes: Vec<HashMap<Symbol, LocalId>>,
    scope_locals: Vec<Vec<(LocalId, Span)>>,
    cleanup_scopes: Vec<Vec<CleanupBinding>>,
    cleanup_templates: Vec<CleanupTemplate>,
    predeclared: Vec<(Symbol, u32, LocalId)>,
    loops: Vec<LoopFrame>,
    arg_count: usize,
    func_name: Symbol,
    return_ty: Option<TypeId>,
    deferred: Vec<MirDeferred>,
    drop_types: HashSet<TypeId>,
    drop_fields: HashMap<TypeId, Vec<(Symbol, TypeId)>>,
    globals: HashSet<Symbol>,
    moved_locals: HashSet<LocalId>,
    moved_fields: HashSet<(LocalId, Symbol)>,
    /// Runtime drop flags for named locals (and pattern bindings).  A flag is
    /// true exactly while the local currently holds a live drop value on the
    /// executing path; scope exits branch on it before dropping.
    drop_flags: HashMap<LocalId, LocalId>,
    /// Runtime drop flags for individual fields of field-only aggregates
    /// (types without their own `Drop` impl).  Each flag tracks the live
    /// status of that field independently so partial/conditional field moves
    /// drop only the fields actually still owned on the executing path.
    field_drop_flags: HashMap<(LocalId, Symbol), LocalId>,
}

impl MirBuilder {
    pub fn new(func_name: Symbol) -> Self {
        MirBuilder {
            locals: Vec::new(),
            blocks: Vec::new(),
            closed: Vec::new(),
            cur: None,
            scopes: Vec::new(),
            scope_locals: Vec::new(),
            cleanup_scopes: Vec::new(),
            cleanup_templates: Vec::new(),
            predeclared: Vec::new(),
            loops: Vec::new(),
            arg_count: 0,
            func_name,
            return_ty: None,
            deferred: Vec::new(),
            drop_types: HashSet::new(),
            drop_fields: HashMap::new(),
            globals: HashSet::new(),
            moved_locals: HashSet::new(),
            moved_fields: HashSet::new(),
            drop_flags: HashMap::new(),
            field_drop_flags: HashMap::new(),
        }
    }

    fn new_local(&mut self, decl: LocalDecl) -> LocalId {
        let id = LocalId(self.locals.len() as u32);
        self.locals.push(decl);
        id
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len());
        self.blocks.push(BasicBlock {
            stmts: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        self.closed.push(BlockState::Open);
        id
    }

    fn open_block(&mut self, id: BlockId) {
        debug_assert!(
            self.closed[id.0] == BlockState::Open,
            "block bb{} reopened after termination",
            id.0
        );
        debug_assert!(
            self.cur.is_none(),
            "opening bb{} while bb{} is still open",
            id.0,
            self.cur.map_or(usize::MAX, |b| b.0)
        );
        self.cur = Some(id);
    }

    fn current(&self) -> Option<BlockId> {
        self.cur
    }

    /// Detach the current open block without terminating it, so a branch tail
    /// can be terminated after the other branch has been lowered.
    fn detach_current(&mut self) -> Option<BlockId> {
        self.cur.take()
    }

    fn is_open(&self) -> bool {
        self.cur.is_some()
    }

    fn emit(&mut self, stmt: Statement) {
        if let Some(id) = self.cur {
            self.blocks[id.0].stmts.push(stmt);
        }
    }

    /// Close the current block if one is open.  No-op in dead code.
    fn terminate(&mut self, terminator: Terminator) {
        if let Some(id) = self.cur.take() {
            debug_assert!(
                self.closed[id.0] == BlockState::Open,
                "block bb{} terminated twice",
                id.0
            );
            self.blocks[id.0].terminator = terminator;
            self.closed[id.0] = BlockState::Closed;
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.scope_locals.push(Vec::new());
        self.cleanup_scopes.push(Vec::new());
    }

    fn collect_drops(&self, min_depth: usize, max_depth: usize) -> Vec<(LocalId, Span)> {
        let mut drops = Vec::new();
        for scope in self
            .scope_locals
            .iter()
            .take(max_depth)
            .skip(min_depth)
        {
            for &(id, span) in scope {
                drops.push((id, span));
            }
        }
        drops.reverse();
        drops
    }

    fn local_needs_drop(&self, id: LocalId) -> bool {
        let ty = self
            .locals
            .get(id.index())
            .map(|decl| decl.ty)
            .unwrap_or(TypeId::NONE);
        self.drop_types.contains(&ty)
            || self
                .drop_fields
                .get(&ty)
                .is_some_and(|fields| fields.iter().any(|(_, field_ty)| self.drop_types.contains(field_ty)))
    }

    fn register_drop_flag(&mut self, id: LocalId, span: Span, initialized: bool) {
        let ty = self
            .locals
            .get(id.index())
            .map(|decl| decl.ty)
            .unwrap_or(TypeId::NONE);
        let droppable: Vec<(Symbol, TypeId)> = self
            .drop_fields
            .get(&ty)
            .into_iter()
            .flatten()
            .filter(|(_, field_ty)| self.drop_types.contains(field_ty))
            .copied()
            .collect();
        if !droppable.is_empty() {
            for (field, _) in droppable {
                let key = (id, field);
                if let Some(&flag) = self.field_drop_flags.get(&key) {
                    if initialized {
                        self.emit(Statement::Assign(
                            Place::Local(flag),
                            Rvalue::Use(Operand::Const(MirConst::Bool(true))),
                            span,
                        ));
                    }
                    continue;
                }
                let flag = self.declare_local(LocalDecl {
                    name: None,
                    ty: TypeId::NONE,
                    mutable: true,
                    is_temp: true,
                    span,
                });
                self.field_drop_flags.insert(key, flag);
                self.emit(Statement::Assign(
                    Place::Local(flag),
                    Rvalue::Use(Operand::Const(MirConst::Bool(initialized))),
                    span,
                ));
            }
            return;
        }
        if self.drop_types.contains(&ty) {
            if let Some(&flag) = self.drop_flags.get(&id) {
                if initialized {
                    self.emit(Statement::Assign(
                        Place::Local(flag),
                        Rvalue::Use(Operand::Const(MirConst::Bool(true))),
                        span,
                    ));
                }
                return;
            }
            let flag = self.declare_local(LocalDecl {
                name: None,
                ty: TypeId::NONE,
                mutable: true,
                is_temp: true,
                span,
            });
            self.drop_flags.insert(id, flag);
            self.emit(Statement::Assign(
                Place::Local(flag),
                Rvalue::Use(Operand::Const(MirConst::Bool(initialized))),
                span,
            ));
        }
    }

    fn set_place_flag(&mut self, place: &Place, initialized: bool, span: Span) {
        let Some(root) = place.root_local() else {
            return;
        };
        if let Some((field_local, field)) = top_level_field(place) {
            if let Some(&flag) = self.field_drop_flags.get(&(field_local, field)) {
                self.emit(Statement::Assign(
                    Place::Local(flag),
                    Rvalue::Use(Operand::Const(MirConst::Bool(initialized))),
                    span,
                ));
            }
            if initialized {
                self.moved_fields.remove(&(field_local, field));
            } else {
                self.moved_fields.insert((field_local, field));
            }
            return;
        }
        if let Some(&flag) = self.drop_flags.get(&root) {
            self.emit(Statement::Assign(
                Place::Local(flag),
                Rvalue::Use(Operand::Const(MirConst::Bool(initialized))),
                span,
            ));
            if initialized {
                self.moved_locals.remove(&root);
            } else {
                self.moved_locals.insert(root);
            }
            return;
        }
        let flags: Vec<(Symbol, LocalId)> = self
            .field_drop_flags
            .iter()
            .filter_map(|((local, field), flag)| (*local == root).then_some((*field, *flag)))
            .collect();
        for (field, flag) in flags {
            self.emit(Statement::Assign(
                Place::Local(flag),
                Rvalue::Use(Operand::Const(MirConst::Bool(initialized))),
                span,
            ));
            if initialized {
                self.moved_fields.remove(&(root, field));
            } else {
                self.moved_fields.insert((root, field));
            }
        }
        if initialized {
            self.moved_locals.remove(&root);
        } else {
            self.moved_locals.insert(root);
        }
    }

    fn emit_guarded_drop(&mut self, place: Place, flag: LocalId, span: Span) {
        if !self.is_open() {
            return;
        }
        let drop_block = self.new_block();
        let cont = self.new_block();
        self.terminate(Terminator::Branch {
            cond: Operand::Copy(Place::Local(flag)),
            then_block: drop_block,
            else_block: cont,
        });
        self.open_block(drop_block);
        self.emit(Statement::Drop(place, span));
        self.emit(Statement::Assign(
            Place::Local(flag),
            Rvalue::Use(Operand::Const(MirConst::Bool(false))),
            span,
        ));
        self.terminate(Terminator::Goto(cont));
        self.open_block(cont);
    }

    fn detach_non_drop_temps_since(&mut self, mark: usize) -> Vec<(LocalId, Span)> {
        let tail = match self.scope_locals.last_mut() {
            Some(locals) => {
                let start = mark.min(locals.len());
                locals.split_off(start)
            }
            None => Vec::new(),
        };
        let mut dead = Vec::new();
        for (id, span) in tail {
            if self.local_needs_drop(id) {
                if let Some(locals) = self.scope_locals.last_mut() {
                    locals.push((id, span));
                }
            } else {
                dead.push((id, span));
            }
        }
        dead
    }

    fn collect_exit_dead(&self, min_depth: usize) -> Vec<(LocalId, Span)> {
        let mut dead = Vec::new();
        for scope in self.scope_locals.iter().skip(min_depth) {
            for &(id, span) in scope.iter().rev() {
                dead.push((id, span));
            }
        }
        dead
    }

    fn emit_storage_dead(&mut self, locals: &[(LocalId, Span)]) {
        for &(id, span) in locals {
            self.emit(Statement::StorageDead(id, span));
        }
    }

    fn emit_drops(&mut self, drops: &[(LocalId, Span)]) {
        for &(id, span) in drops {
            let ty = self
                .locals
                .get(id.index())
                .map(|decl| decl.ty)
                .unwrap_or(TypeId::NONE);
            let has_flag = self.drop_flags.get(&id).copied();
            if has_flag.is_none() && self.moved_locals.contains(&id) {
                continue;
            }
            if !self.drop_types.contains(&ty) && !self.local_needs_drop(id) {
                continue;
            }
            let fields = self.drop_fields.get(&ty).cloned().unwrap_or_default();
            if !fields.is_empty() {
                if let Some(flag) = has_flag {
                    let drops = fields
                        .into_iter()
                        .filter(|(field, field_ty)| {
                            !self.moved_fields.contains(&(id, *field))
                                && self.drop_types.contains(field_ty)
                        })
                        .collect::<Vec<_>>();
                    if drops.is_empty() {
                        continue;
                    }
                    if !self.is_open() {
                        continue;
                    }
                    let drop_block = self.new_block();
                    let cont = self.new_block();
                    self.terminate(Terminator::Branch {
                        cond: Operand::Copy(Place::Local(flag)),
                        then_block: drop_block,
                        else_block: cont,
                    });
                    self.open_block(drop_block);
                    for (field, field_ty) in drops {
                        self.emit(Statement::Drop(
                            Place::Field(Box::new(Place::Local(id)), field, field_ty),
                            span,
                        ));
                    }
                    self.emit(Statement::Assign(
                        Place::Local(flag),
                        Rvalue::Use(Operand::Const(MirConst::Bool(false))),
                        span,
                    ));
                    self.terminate(Terminator::Goto(cont));
                    self.open_block(cont);
                } else {
                    for (field, field_ty) in fields {
                        if !self.drop_types.contains(&field_ty) {
                            continue;
                        }
                        let field_place =
                            Place::Field(Box::new(Place::Local(id)), field, field_ty);
                        if let Some(&flag) = self.field_drop_flags.get(&(id, field)) {
                            self.emit_guarded_drop(field_place, flag, span);
                        } else if !self.moved_fields.contains(&(id, field)) {
                            self.emit(Statement::Drop(field_place, span));
                        }
                    }
                }
            } else if let Some(flag) = has_flag {
                self.emit_guarded_drop(Place::Local(id), flag, span);
            } else {
                self.emit(Statement::Drop(Place::Local(id), span));
            }
        }
    }

    fn mark_moved_place(&mut self, place: &Place) {
        if let Some((field_local, field)) = top_level_field(place) {
            let span = self
                .locals
                .get(field_local.index())
                .map(|decl| decl.span)
                .unwrap_or_else(|| Span::new(crate::ast::FileId::DUMMY, 0, 0));
            if let Some(&flag) = self.field_drop_flags.get(&(field_local, field)) {
                self.emit(Statement::Assign(
                    Place::Local(flag),
                    Rvalue::Use(Operand::Const(MirConst::Bool(false))),
                    span,
                ));
            }
            self.moved_fields.insert((field_local, field));
            return;
        }
        if let Some(local) = place.root_local() {
            let span = self
                .locals
                .get(local.index())
                .map(|decl| decl.span)
                .unwrap_or_else(|| Span::new(crate::ast::FileId::DUMMY, 0, 0));
            self.set_place_flag(place, false, span);
            self.moved_locals.insert(local);
        }
    }

    fn mark_moved_if_drop_place(&mut self, place: &Place) {
        if let Some(local) = place.root_local() {
            let span = self
                .locals
                .get(local.index())
                .map(|decl| decl.span)
                .unwrap_or_else(|| Span::new(crate::ast::FileId::DUMMY, 0, 0));
            if let Some((field_local, field)) = top_level_field(place) {
                let field_needs_drop = self.field_drop_flags.contains_key(&(field_local, field))
                    || matches!(place, Place::Field(_, _, field_ty) if self.drop_types.contains(field_ty));
                if field_needs_drop {
                    self.set_place_flag(place, false, span);
                    self.moved_fields.insert((field_local, field));
                    return;
                }
            }
            let ty = self
                .locals
                .get(local.index())
                .map(|decl| decl.ty)
                .unwrap_or(TypeId::NONE);
            if self.drop_types.contains(&ty) || self.local_needs_drop(local) {
                self.set_place_flag(place, false, span);
                self.moved_locals.insert(local);
            }
        }
    }

    fn mark_moved_if_drop_operand(&mut self, operand: &Operand) {
        if let Operand::Copy(place) | Operand::Move(place) = operand {
            self.mark_moved_if_drop_place(place);
        }
    }

    fn pop_scope(&mut self) {
        let cleanups = self.cleanup_scopes.pop().unwrap_or_default();
        let span = cleanups
            .first()
            .map(|binding| binding.span)
            .unwrap_or_else(|| Span::new(crate::ast::FileId::DUMMY, 0, 0));
        let outer: Vec<CleanupBinding> = self
            .cleanup_scopes
            .iter()
            .flat_map(|scope| scope.iter().cloned())
            .collect();
        let scope_index = self.scope_locals.len().saturating_sub(1);
        let drops = self.collect_drops(scope_index, self.scope_locals.len());
        let outer_drops = self.collect_drops(0, scope_index);
        self.run_cleanup_sequence(
            &cleanups,
            None,
            CleanupFinalMode::Open,
            &outer,
            &drops,
            &outer_drops,
            &[],
            span,
        );
        if let Some(locals) = self.scope_locals.pop() {
            for (id, span) in locals.into_iter().rev() {
                self.emit(Statement::StorageDead(id, span));
            }
        }
        self.scopes.pop();
    }

    /// Run the given cleanup bindings in LIFO order on the current open block.
    /// Each step becomes a small CFG chain: skip when inactive, otherwise
    /// execute the cloned cleanup template and continue at the next step.
    fn run_cleanup_sequence(
        &mut self,
        cleanups: &[CleanupBinding],
        initial_error: Option<Operand>,
        final_mode: CleanupFinalMode,
        outer_cleanups: &[CleanupBinding],
        drops: &[(LocalId, Span)],
        outer_drops: &[(LocalId, Span)],
        exit_dead: &[(LocalId, Span)],
        span: Span,
    ) {
        if cleanups.is_empty() {
            match final_mode {
                CleanupFinalMode::Error => {
                    self.emit_drops(drops);
                    if let Some(value) = initial_error {
                        self.terminate(Terminator::LeaveWith(Some(value)));
                    } else {
                        self.terminate(Terminator::Unreachable);
                    }
                }
                CleanupFinalMode::Return(value) => {
                    self.emit_drops(drops);
                    self.terminate(Terminator::Return(value));
                }
                CleanupFinalMode::Goto(target) => {
                    self.emit_drops(drops);
                    self.emit_storage_dead(exit_dead);
                    self.terminate(Terminator::Goto(target));
                }
                CleanupFinalMode::Open => {
                    self.emit_drops(drops);
                }
            }
            return;
        }
        let failed = self.new_temp(TypeId::NONE, span);
        let error_slot = self.new_temp(TypeId::NONE, span);
        if let Some(value) = initial_error {
            self.emit(Statement::Assign(
                Place::Local(failed),
                Rvalue::Use(Operand::Const(MirConst::Bool(true))),
                span,
            ));
            self.emit(Statement::Assign(
                Place::Local(error_slot),
                Rvalue::Use(value),
                span,
            ));
        } else {
            self.emit(Statement::Assign(
                Place::Local(failed),
                Rvalue::Use(Operand::Const(MirConst::Bool(false))),
                span,
            ));
        }
        for binding in cleanups.iter().rev() {
            if !self.is_open() {
                return;
            }
            let continuation = self.new_block();
            let fail_block = self.new_block();
            let run_block = self.new_block();
            let cleanup_error = self.new_temp(TypeId::NONE, span);
            self.terminate(Terminator::Branch {
                cond: Operand::Copy(Place::Local(binding.active)),
                then_block: run_block,
                else_block: continuation,
            });
            self.open_block(run_block);
            let failure = if binding.propagates {
                Some((cleanup_error, fail_block))
            } else {
                None
            };
            self.inline_cleanup_template(binding.template, continuation, failure);
            self.open_block(fail_block);
            let already_failed = self.new_block();
            let first_failure = self.new_block();
            self.terminate(Terminator::Branch {
                cond: Operand::Copy(Place::Local(failed)),
                then_block: already_failed,
                else_block: first_failure,
            });
            self.open_block(first_failure);
            self.emit(Statement::Assign(
                Place::Local(failed),
                Rvalue::Use(Operand::Const(MirConst::Bool(true))),
                binding.span,
            ));
            self.emit(Statement::Assign(
                Place::Local(error_slot),
                Rvalue::Use(Operand::Copy(Place::Local(cleanup_error))),
                binding.span,
            ));
            self.terminate(Terminator::Goto(continuation));
            self.open_block(already_failed);
            if binding.overrides {
                self.emit(Statement::Assign(
                    Place::Local(error_slot),
                    Rvalue::Use(Operand::Copy(Place::Local(cleanup_error))),
                    binding.span,
                ));
            } else {
                self.emit(Statement::Ghost(
                    format!("cleanup error discarded (original error preserved): {}", binding.name),
                    binding.span,
                ));
            }
            self.terminate(Terminator::Goto(continuation));
            self.open_block(continuation);
        }
        if !self.is_open() {
            return;
        }
        match final_mode {
            CleanupFinalMode::Error => {
                self.emit_drops(drops);
                self.terminate(Terminator::LeaveWith(Some(Operand::Copy(
                    Place::Local(error_slot),
                ))));
            }
            CleanupFinalMode::Open | CleanupFinalMode::Return(_) | CleanupFinalMode::Goto(_) => {
                let error_exit = self.new_block();
                let normal_exit = self.new_block();
                self.terminate(Terminator::Branch {
                    cond: Operand::Copy(Place::Local(failed)),
                    then_block: error_exit,
                    else_block: normal_exit,
                });
                self.open_block(error_exit);
                self.emit_drops(drops);
                if outer_cleanups.is_empty() {
                    self.terminate(Terminator::LeaveWith(Some(Operand::Copy(
                        Place::Local(error_slot),
                    ))));
                } else {
                    self.run_cleanup_sequence(
                        outer_cleanups,
                        Some(Operand::Copy(Place::Local(error_slot))),
                        CleanupFinalMode::Error,
                        &[],
                        outer_drops,
                        &[],
                        &[],
                        span,
                    );
                }
                self.open_block(normal_exit);
                self.emit_drops(drops);
                match final_mode {
                    CleanupFinalMode::Return(value) => {
                        self.terminate(Terminator::Return(value));
                    }
                    CleanupFinalMode::Goto(target) => {
                        self.emit_storage_dead(exit_dead);
                        self.terminate(Terminator::Goto(target));
                    }
                    CleanupFinalMode::Open => {}
                    CleanupFinalMode::Error => unreachable!(),
                }
            }
        }
    }

    fn run_cleanups_for_exit(
        &mut self,
        min_depth: usize,
        initial_error: Option<Operand>,
        final_mode: CleanupFinalMode,
        span: Span,
    ) {
        let inner: Vec<CleanupBinding> = self
            .cleanup_scopes
            .iter()
            .skip(min_depth)
            .flat_map(|scope| scope.iter().cloned())
            .collect();
        let outer: Vec<CleanupBinding> = self
            .cleanup_scopes
            .iter()
            .take(min_depth)
            .flat_map(|scope| scope.iter().cloned())
            .collect();
        let drops = self.collect_drops(min_depth, self.scope_locals.len());
        let outer_drops = self.collect_drops(0, min_depth);
        let exit_dead = if matches!(final_mode, CleanupFinalMode::Goto(_)) {
            self.collect_exit_dead(min_depth)
        } else {
            Vec::new()
        };
        self.run_cleanup_sequence(
            &inner,
            initial_error,
            final_mode,
            &outer,
            &drops,
            &outer_drops,
            &exit_dead,
            span,
        );
    }

    fn inline_cleanup_template(
        &mut self,
        template_id: usize,
        continuation: BlockId,
        failure: Option<(LocalId, BlockId)>,
    ) {
        let template = match self.cleanup_templates.get(template_id) {
            Some(template) => template.clone(),
            None => {
                self.terminate(Terminator::Goto(continuation));
                return;
            }
        };
        let block_map: Vec<BlockId> = template
            .blocks
            .iter()
            .map(|_| self.new_block())
            .collect();
        for (old_index, block) in template.blocks.iter().enumerate() {
            let mut cloned = block.clone();
            for stmt in &mut cloned.stmts {
                remap_stmt_locals(stmt, &template.local_map);
            }
            let is_fallthrough = template.fallthrough == Some(BlockId(old_index));
            if is_fallthrough {
                cloned.terminator = Terminator::Goto(continuation);
            } else {
                remap_terminator_blocks(&mut cloned.terminator, &block_map);
                remap_terminator_locals(&mut cloned.terminator, &template.local_map);
                if let Some((error_slot, fail_block)) = failure {
                    if let Terminator::LeaveWith(Some(error)) = &cloned.terminator {
                        let error = error.clone();
                        cloned.stmts.push(Statement::Assign(
                            Place::Local(error_slot),
                            Rvalue::Use(error),
                            template.span,
                        ));
                        cloned.terminator = Terminator::Goto(fail_block);
                    }
                }
            }
            let new_id = block_map[old_index];
            self.blocks[new_id.0] = cloned;
            self.closed[new_id.0] = BlockState::Closed;
        }
        let entry = block_map
            .get(template.entry.0)
            .copied()
            .unwrap_or(continuation);
        self.terminate(Terminator::Goto(entry));
    }

    fn register_cleanup(
        &mut self,
        name: Symbol,
        when_condition: Option<&HirExpr<'_>>,
        body: &[HirStmt<'_>],
        propagates: bool,
        overrides: bool,
        span: Span,
    ) -> CleanupBinding {
        self.register_cleanup_with_extra(
            name,
            when_condition,
            body,
            propagates,
            overrides,
            span,
            HashMap::new(),
        )
    }

    fn register_cleanup_with_extra(
        &mut self,
        name: Symbol,
        when_condition: Option<&HirExpr<'_>>,
        body: &[HirStmt<'_>],
        propagates: bool,
        overrides: bool,
        span: Span,
        extra_visible: HashMap<Symbol, LocalId>,
    ) -> CleanupBinding {
        let template_id =
            self.build_cleanup_template(when_condition, body, span, &extra_visible);
        let bool_ty = TypeId::NONE;
        let active = self.new_temp(bool_ty, span);
        self.emit(Statement::Assign(
            Place::Local(active),
            Rvalue::Use(Operand::Const(MirConst::Bool(true))),
            span,
        ));
        CleanupBinding {
            template: template_id,
            active,
            name,
            propagates,
            overrides,
            span,
        }
    }

    fn build_cleanup_template(
        &mut self,
        when_condition: Option<&HirExpr<'_>>,
        body: &[HirStmt<'_>],
        span: Span,
        extra_visible: &HashMap<Symbol, LocalId>,
    ) -> usize {
        // Snapshot the visible outer bindings; each becomes a placeholder local
        // in the template that is remapped back to the outer main-body local.
        let mut visible: HashMap<Symbol, LocalId> = HashMap::new();
        for scope in &self.scopes {
            for (name, local) in scope {
                visible.insert(*name, *local);
            }
        }
        for (name, local) in extra_visible {
            visible.insert(*name, *local);
        }
        let mut temp = MirBuilder::new(Symbol::from("<cleanup>"));
        temp.return_ty = self.return_ty;
        temp.drop_types = self.drop_types.clone();
        temp.drop_fields = self.drop_fields.clone();
        temp.globals = self.globals.clone();
        temp.push_scope();
        let mut local_map = Vec::new();
        let mut visible_entries: Vec<(Symbol, LocalId)> = visible.into_iter().collect();
        visible_entries.sort_by(|(a, _), (b, _)| a.as_str().cmp(b.as_str()));
        let placeholder_count = visible_entries.len();
        for (name, main_local) in visible_entries {
            let temp_local = temp.new_local(LocalDecl {
                name: Some(name),
                ty: TypeId::NONE,
                mutable: false,
                is_temp: false,
                span,
            });
            temp.bind_name(name, temp_local);
            // Placeholder locals occupy indices in the order created; keep the
            // map indexed by temp_local index below.
            local_map.push((temp_local.index(), main_local));
        }
        let entry = temp.new_block();
        temp.open_block(entry);
        let mut fallthrough = None;
        if let Some(cond) = when_condition {
            let cond_operand = lower_expr(&mut temp, cond);
            let body_block = temp.new_block();
            let skip_block = temp.new_block();
            let exit_block = temp.new_block();
            temp.terminate(Terminator::Branch {
                cond: cond_operand,
                then_block: body_block,
                else_block: skip_block,
            });
            temp.open_block(body_block);
            lower_block(&mut temp, body);
            if temp.is_open() {
                temp.terminate(Terminator::Goto(exit_block));
            }
            temp.open_block(skip_block);
            temp.terminate(Terminator::Goto(exit_block));
            temp.open_block(exit_block);
            temp.terminate(Terminator::Unreachable);
            fallthrough = Some(exit_block);
        } else {
            lower_block(&mut temp, body);
            if let Some(cur) = temp.current() {
                temp.terminate(Terminator::Unreachable);
                fallthrough = Some(cur);
            }
        }
        // Emit storage-live/dead for internal locals? Template lowering already
        // emitted them relative to template blocks. Remap all template locals:
        // placeholders reuse the outer main locals; fresh locals are appended
        // to the main body.
        let mut map = vec![LocalId(0); temp.locals.len()];
        for &(temp_index, main_local) in &local_map {
            if let Some(slot) = map.get_mut(temp_index) {
                *slot = main_local;
            }
        }
        for index in placeholder_count..temp.locals.len() {
            let decl = temp.locals[index].clone();
            let main_local = self.new_local(decl);
            map[index] = main_local;
        }
        let template = CleanupTemplate {
            blocks: temp.blocks,
            entry: BlockId(0),
            fallthrough,
            local_map: map,
            span,
        };
        let id = self.cleanup_templates.len();
        self.cleanup_templates.push(template);
        id
    }

    fn bind_name(&mut self, name: Symbol, id: LocalId) {
        if self.scopes.is_empty() {
            self.push_scope();
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, id);
        }
    }

    fn lookup(&self, name: Symbol) -> Option<LocalId> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&name).copied())
    }

    fn declare_local(&mut self, decl: LocalDecl) -> LocalId {
        let span = decl.span;
        let name = decl.name;
        let id = self.new_local(decl);
        self.emit(Statement::StorageLive(id, span));
        if self.scope_locals.is_empty() {
            self.push_scope();
        }
        if let Some(locals) = self.scope_locals.last_mut() {
            locals.push((id, span));
        }
        if let Some(name) = name {
            self.bind_name(name, id);
            self.register_drop_flag(id, span, false);
        }
        id
    }

    fn new_named_local(&mut self, decl: LocalDecl) -> LocalId {
        self.declare_local(decl)
    }

    fn new_temp(&mut self, ty: TypeId, span: Span) -> LocalId {
        self.declare_local(LocalDecl {
            name: None,
            ty,
            mutable: false,
            is_temp: true,
            span,
        })
    }

    fn loop_target(&self, label: Option<Symbol>) -> Option<(BlockId, BlockId, usize)> {
        match label {
            Some(label) => self
                .loops
                .iter()
                .rev()
                .find(|frame| frame.label == Some(label))
                .map(|frame| (frame.break_block, frame.continue_block, frame.cleanup_depth)),
            None => self
                .loops
                .last()
                .map(|frame| (frame.break_block, frame.continue_block, frame.cleanup_depth)),
        }
    }

    fn finish(self) -> MirBody {
        debug_assert!(
            self.blocks
                .iter()
                .enumerate()
                .all(|(i, _)| self.closed[i] == BlockState::Closed),
            "lowering left an unterminated MIR block"
        );
        let body = MirBody {
            blocks: self.blocks,
            locals: self.locals,
            arg_count: self.arg_count,
            entry: BlockId(0),
            return_ty: self.return_ty,
            func_name: self.func_name,
            deferred: self.deferred,
        };
        let body = compact_reachable(body);
        if let Err(err) = body.validate() {
            panic!(
                "lowering produced invalid MIR for {}: {err}\n{}",
                body.func_name,
                body.pretty()
            );
        }
        body
    }
}

fn top_level_field(place: &Place) -> Option<(LocalId, Symbol)> {
    match place {
        Place::Field(base, field, _) => match base.as_ref() {
            Place::Local(local) => Some((*local, *field)),
            _ => top_level_field(base),
        },
        _ => None,
    }
}

fn direct_field(place: &Place) -> Option<(LocalId, Symbol)> {
    match place {
        Place::Field(base, field, _) => match base.as_ref() {
            Place::Local(local) => Some((*local, *field)),
            _ => None,
        },
        _ => None,
    }
}

fn remap_target(target: &mut BlockId, map: &[Option<BlockId>]) {
    let new = map[target.0].expect("reachable successor must be kept");
    *target = new;
}

fn remap_terminator(term: &mut Terminator, map: &[Option<BlockId>]) {
    match term {
        Terminator::Goto(target) => remap_target(target, map),
        Terminator::Branch {
            then_block,
            else_block,
            ..
        } => {
            remap_target(then_block, map);
            remap_target(else_block, map);
        }
        Terminator::Switch { targets, .. } => match targets {
            SwitchTarget::Int(arms, fallback) => {
                for (_, target) in arms {
                    remap_target(target, map);
                }
                remap_target(fallback, map);
            }
            SwitchTarget::Enum(arms, fallback) => {
                for (_, target) in arms {
                    remap_target(target, map);
                }
                remap_target(fallback, map);
            }
        },
        Terminator::Call { target, .. } | Terminator::Await { target, .. } => {
            remap_target(target, map)
        }
        Terminator::Return(_) | Terminator::LeaveWith(_) | Terminator::Unreachable => {}
    }
}

fn remap_local_id(local: &mut LocalId, map: &[LocalId]) {
    if let Some(new) = map.get(local.index()) {
        *local = *new;
    }
}

fn remap_place_locals(place: &mut Place, map: &[LocalId]) {
    match place {
        Place::Local(local) => remap_local_id(local, map),
        Place::Global(_) => {}
        Place::Field(base, _, _)
        | Place::ConstIndex(base, _, _)
        | Place::Deref(base, _)
        | Place::Downcast(base, _) => remap_place_locals(base, map),
        Place::Index(base, index, _) => {
            remap_place_locals(base, map);
            remap_local_id(index, map);
        }
    }
}

fn remap_operand_locals(operand: &mut Operand, map: &[LocalId]) {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => remap_place_locals(place, map),
        Operand::Const(_) => {}
    }
}

fn remap_rvalue_locals(rvalue: &mut Rvalue, map: &[LocalId]) {
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::UnaryOp(_, operand)
        | Rvalue::PolyBox(operand)
        | Rvalue::PolyUnbox(operand) => remap_operand_locals(operand, map),
        Rvalue::AttrAccess { base, .. } => remap_place_locals(base, map),
        Rvalue::ErrorConvert { operand, .. } => remap_operand_locals(operand, map),
        Rvalue::Ref(place, _) | Rvalue::Len(place) => remap_place_locals(place, map),
        Rvalue::BinaryOp(_, left, right) => {
            remap_operand_locals(left, map);
            remap_operand_locals(right, map);
        }
        Rvalue::Cast { operand, .. } => remap_operand_locals(operand, map),
        Rvalue::Slice {
            place,
            start,
            end,
            ..
        } => {
            remap_place_locals(place, map);
            remap_operand_locals(start, map);
            if let Some(end) = end {
                remap_operand_locals(end, map);
            }
        }
        Rvalue::Closure { captures, .. } | Rvalue::Task { captures, .. } => {
            for capture in captures {
                remap_operand_locals(capture, map);
            }
        }
        Rvalue::Aggregate(_, operands) => {
            for operand in operands {
                remap_operand_locals(operand, map);
            }
        }
    }
}

fn remap_stmt_locals(stmt: &mut Statement, map: &[LocalId]) {
    match stmt {
        Statement::Assign(place, rvalue, _) => {
            remap_place_locals(place, map);
            remap_rvalue_locals(rvalue, map);
        }
        Statement::StorageLive(local, _) | Statement::StorageDead(local, _) => {
            remap_local_id(local, map)
        }
        Statement::Drop(place, _) => remap_place_locals(place, map),
        Statement::GhostDef(local, value, _) => {
            remap_local_id(local, map);
            remap_operand_locals(value, map);
        }
        Statement::ComptimeBlock(_, _)
        | Statement::Ghost(_, _)
        | Statement::Unsupported(_, _) => {}
    }
}

fn remap_terminator_blocks(term: &mut Terminator, map: &[BlockId]) {
    let remap = |target: &mut BlockId| {
        if let Some(new) = map.get(target.0) {
            *target = *new;
        }
    };
    match term {
        Terminator::Goto(target) => remap(target),
        Terminator::Branch {
            then_block,
            else_block,
            ..
        } => {
            remap(then_block);
            remap(else_block);
        }
        Terminator::Switch { targets, .. } => match targets {
            SwitchTarget::Int(arms, fallback) => {
                for (_, target) in arms {
                    remap(target);
                }
                remap(fallback);
            }
            SwitchTarget::Enum(arms, fallback) => {
                for (_, target) in arms {
                    remap(target);
                }
                remap(fallback);
            }
        },
        Terminator::Call { target, .. } | Terminator::Await { target, .. } => remap(target),
        Terminator::Return(_) | Terminator::LeaveWith(_) | Terminator::Unreachable => {}
    }
}

fn remap_terminator_locals(term: &mut Terminator, map: &[LocalId]) {
    match term {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::Branch { cond, .. } => remap_operand_locals(cond, map),
        Terminator::Switch { discr, .. } => remap_operand_locals(discr, map),
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            if let Callee::Method { receiver, .. } = callee {
                remap_operand_locals(receiver, map);
            }
            if let Callee::Value(value) = callee {
                remap_operand_locals(value, map);
            }
            for arg in args {
                remap_operand_locals(arg, map);
            }
            if let Some(destination) = destination {
                remap_place_locals(destination, map);
            }
        }
        Terminator::Await {
            future,
            destination,
            ..
        } => {
            remap_operand_locals(future, map);
            if let Some(destination) = destination {
                remap_place_locals(destination, map);
            }
        }
        Terminator::Return(value) | Terminator::LeaveWith(value) => {
            if let Some(value) = value {
                remap_operand_locals(value, map);
            }
        }
    }
}

/// Drop blocks unreachable from entry and renumber the survivors.
fn compact_reachable(mut body: MirBody) -> MirBody {
    let mut seen = vec![false; body.blocks.len()];
    let mut stack = vec![body.entry];
    while let Some(block) = stack.pop() {
        let Some(slot) = seen.get_mut(block.0) else {
            continue;
        };
        if *slot {
            continue;
        }
        *slot = true;
        for target in body.successors(block) {
            if target.0 < body.blocks.len() && !seen[target.0] {
                stack.push(target);
            }
        }
    }
    let mut map = vec![None; body.blocks.len()];
    let mut next = 0usize;
    for (old, keep) in seen.iter().copied().enumerate() {
        if keep {
            map[old] = Some(BlockId(next));
            next += 1;
        }
    }
    if next == body.blocks.len() {
        return body;
    }
    let old_blocks = std::mem::take(&mut body.blocks);
    let mut blocks = Vec::with_capacity(next);
    for (old, block) in old_blocks.into_iter().enumerate() {
        if seen[old] {
            blocks.push(block);
        }
    }
    for block in &mut blocks {
        remap_terminator(&mut block.terminator, &map);
    }
    body.entry = map[body.entry.0].expect("entry is reachable from itself");
    body.blocks = blocks;
    body
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Lower a type-checked function definition into a `MirBody`.
pub fn lower_function(func: &HirStmt<'_>) -> MirBody {
    lower_function_with_context(func, &MirLoweringContext::default())
}

/// Lower a top-level `const` / `static` initializer into a standalone
/// `MirBody`.  A `static` declared without an explicit initializer carries
/// its resolved type-default expression when one exists; builtin zero-default
/// types have no explicit operand.
pub fn lower_global_binding(
    stmt: &HirStmt<'_>,
    context: &MirLoweringContext,
) -> Option<MirBody> {
    let (name, ty, value) = match stmt {
        HirStmt::Const {
            name, ty, value, ..
        } => (*name, *ty, Some(value.as_ref())),
        HirStmt::Static {
            name, ty, value, ..
        } => (*name, *ty, value.as_deref()),
        _ => return None,
    };
    let mut b = MirBuilder::new(name);
    b.return_ty = Some(ty);
    b.drop_types = context.drop_types.clone();
    b.drop_fields = context.drop_fields.clone();
    b.globals = context.globals.clone();
    b.push_scope();
    let entry = b.new_block();
    b.open_block(entry);
    let operand = value.map(|value| lower_expr(&mut b, value));
    b.terminate(Terminator::Return(operand));
    Some(b.finish())
}

/// Lower a function with program-derived type metadata such as Drop impls.
pub fn lower_function_with_context(
    func: &HirStmt<'_>,
    context: &MirLoweringContext,
) -> MirBody {
    let HirStmt::FunctionDef {
        name,
        params,
        body,
        return_type,
        finally,
        span,
        ..
    } = func
    else {
        let mut b = MirBuilder::new(Symbol::from("??"));
        let entry = b.new_block();
        b.open_block(entry);
        b.terminate(Terminator::Return(None));
        return b.finish();
    };

    let mut b = MirBuilder::new(*name);
    b.return_ty = *return_type;
    b.drop_types = context.drop_types.clone();
    b.drop_fields = context.drop_fields.clone();
    b.globals = context.globals.clone();
    b.arg_count = params.len();
    b.push_scope();

    let entry = b.new_block();
    b.open_block(entry);
    for p in params {
        let id = b.new_local(LocalDecl {
            name: Some(p.name),
            ty: p.ty,
            mutable: false,
            is_temp: false,
            span: p.span,
        });
        b.bind_name(p.name, id);
        if let Some(locals) = b.scope_locals.last_mut() {
            locals.push((id, p.span));
        }
        b.emit(Statement::StorageLive(id, p.span));
        b.register_drop_flag(id, p.span, true);
    }

    // The body is its own lexical scope so that function-level `finally`
    // executes before body locals die, after all inner scope cleanups.
    b.push_scope();
    if let Some(stmts) = body {
        for stmt in stmts {
            match stmt {
                HirStmt::VariableDef {
                    name: Some(binding_name),
                    ty,
                    mutable,
                    span: binding_span,
                    ..
                } => {
                    let id = b.new_local(LocalDecl {
                        name: Some(*binding_name),
                        ty: *ty,
                        mutable: *mutable,
                        is_temp: false,
                        span: *binding_span,
                    });
                    b.predeclared.push((*binding_name, binding_span.start, id));
                }
                HirStmt::VariableDef {
                    pattern: Some(pattern),
                    ..
                } => {
                    let mut seen = std::collections::HashSet::new();
                    predeclare_top_level_pattern(&mut b, pattern, &mut seen);
                }
                _ => {}
            }
        }
        if let Some(finally_body) = finally {
            let extra_visible: HashMap<Symbol, LocalId> = b
                .predeclared
                .iter()
                .map(|(name, _, local)| (*name, *local))
                .collect();
            let binding = b.register_cleanup_with_extra(
                Symbol::from("<finally>"),
                None,
                finally_body,
                false,
                false,
                *span,
                extra_visible,
            );
            if let Some(scope) = b.cleanup_scopes.last_mut() {
                scope.push(binding);
            }
        }
        lower_stmts(&mut b, stmts);
    }
    if b.is_open() {
        b.pop_scope(); // body scope: cleanups (including finally), then body locals
        b.pop_scope(); // parameter/root scope
        b.terminate(Terminator::Return(None));
    } else {
        b.pop_scope();
        b.pop_scope();
    }
    b.finish()
}

fn predeclare_top_level_pattern(
    b: &mut MirBuilder,
    pattern: &HirPattern<'_>,
    seen: &mut std::collections::HashSet<Symbol>,
) {
    match pattern {
        HirPattern::Ident(name, ty, span) => {
            if seen.insert(*name) {
                let local = b.new_local(LocalDecl {
                    name: Some(*name),
                    ty: *ty,
                    mutable: false,
                    is_temp: false,
                    span: *span,
                });
                b.predeclared.push((*name, span.start, local));
            }
        }
        HirPattern::Tuple(subs, _) | HirPattern::Or(subs, _) => {
            for sub in subs {
                predeclare_top_level_pattern(b, sub, seen);
            }
        }
        HirPattern::Struct { fields, .. } => {
            for (_, sub) in fields {
                predeclare_top_level_pattern(b, sub, seen);
            }
        }
        HirPattern::Enum {
            inner: Some(inner), ..
        } => predeclare_top_level_pattern(b, inner, seen),
        HirPattern::Slice(prefix, middle, suffix, _) => {
            for sub in prefix {
                predeclare_top_level_pattern(b, sub, seen);
            }
            if let Some(middle) = middle {
                predeclare_top_level_pattern(b, middle, seen);
            }
            for sub in suffix {
                predeclare_top_level_pattern(b, sub, seen);
            }
        }
        HirPattern::Wildcard(_) | HirPattern::Literal(_, _) | HirPattern::Error(_) => {}
        HirPattern::Enum { inner: None, .. } => {}
    }
}

fn lower_local_binding(
    b: &mut MirBuilder,
    name: Symbol,
    ty: TypeId,
    value: Option<&HirExpr<'_>>,
    span: Span,
) {
    let local = b.new_named_local(LocalDecl {
        name: Some(name),
        ty,
        mutable: false,
        is_temp: false,
        span,
    });
    if let Some(value) = value {
        let operand = lower_expr(b, value);
        b.mark_moved_if_drop_operand(&operand);
        b.emit(Statement::Assign(
            Place::Local(local),
            Rvalue::Use(operand),
            span,
        ));
        b.set_place_flag(&Place::Local(local), true, span);
    }
    let _ = local;
}

fn lower_block(b: &mut MirBuilder, stmts: &[HirStmt<'_>]) {
    b.push_scope();
    lower_stmts(b, stmts);
    b.pop_scope();
}

fn lower_stmts(b: &mut MirBuilder, stmts: &[HirStmt<'_>]) {
    for stmt in stmts {
        if !b.is_open() {
            break;
        }
        lower_stmt(b, stmt);
    }
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

fn lower_stmt(b: &mut MirBuilder, stmt: &HirStmt<'_>) {
    match stmt {
        HirStmt::VariableDef {
            mutable,
            name,
            pattern,
            ty,
            value,
            else_branch,
            span,
            ..
        } => {
            let predeclared = name.and_then(|binding_name| {
                b.predeclared
                    .iter()
                    .find(|(n, start, _)| *n == binding_name && *start == span.start)
                    .map(|(_, _, local)| *local)
            });
            let local = match predeclared {
                Some(local) => {
                    b.emit(Statement::StorageLive(local, *span));
                    if b.scope_locals.is_empty() {
                        b.push_scope();
                    }
                    if let Some(locals) = b.scope_locals.last_mut() {
                        locals.push((local, *span));
                    }
                    if let Some(binding_name) = name {
                        b.bind_name(*binding_name, local);
                    }
                    b.register_drop_flag(local, *span, false);
                    local
                }
                None => b.new_named_local(LocalDecl {
                    name: *name,
                    ty: *ty,
                    mutable: *mutable,
                    is_temp: false,
                    span: *span,
                }),
            };
            if let Some(value) = value {
                let operand = lower_expr(b, value);
                b.mark_moved_if_drop_operand(&operand);
                b.emit(Statement::Assign(
                    Place::Local(local),
                    Rvalue::Use(operand),
                    *span,
                ));
                b.set_place_flag(&Place::Local(local), true, *span);
            }
            if let Some(pattern) = pattern {
                let place = Place::Local(local);
                let mut bindings = PatternBindings::empty();
                collect_pattern_bindings(b, pattern, &mut bindings);
                if let Some(else_branch) = else_branch {
                    let ok_block = b.new_block();
                    let else_block = b.new_block();
                    let join = b.new_block();
                    lower_pattern_with_bindings(
                        b,
                        &place,
                        pattern,
                        &bindings,
                        ok_block,
                        else_block,
                        *span,
                    );
                    b.open_block(ok_block);
                    b.terminate(Terminator::Goto(join));
                    b.open_block(else_block);
                    lower_block(b, else_branch);
                    if b.is_open() {
                        b.terminate(Terminator::Goto(join));
                    }
                    b.open_block(join);
                    bindings.bind_scope(b);
                } else {
                    let ok_block = b.new_block();
                    let fail_block = b.new_block();
                    let join = b.new_block();
                    lower_pattern_with_bindings(
                        b,
                        &place,
                        pattern,
                        &bindings,
                        ok_block,
                        fail_block,
                        *span,
                    );
                    b.open_block(ok_block);
                    b.terminate(Terminator::Goto(join));
                    b.open_block(fail_block);
                    b.emit(Statement::Ghost(
                        "irrefutable let pattern failed".into(),
                        *span,
                    ));
                    b.terminate(Terminator::Unreachable);
                    b.open_block(join);
                    bindings.bind_scope(b);
                }
            }
        }

        HirStmt::Assign {
            target,
            op,
            value,
            span,
        } => {
            if let Some(op) = op {
                let lhs = lower_place(b, target);
                let lhs_ty = target.ty();
                let lhs_val = operand_of_place(lhs.clone(), lhs_ty);
                let rhs = lower_expr(b, value);
                let tmp = b.new_temp(lhs_ty, *span);
                b.emit(Statement::Assign(
                    Place::Local(tmp),
                    Rvalue::BinaryOp(*op, lhs_val, rhs),
                    *span,
                ));
                b.emit(Statement::Assign(
                    lhs.clone(),
                    Rvalue::Use(Operand::Copy(Place::Local(tmp))),
                    *span,
                ));
                b.set_place_flag(&lhs, true, *span);
            } else {
                let place = lower_place(b, target);
                let operand = lower_expr(b, value);
                b.mark_moved_if_drop_operand(&operand);
                b.emit(Statement::Assign(place.clone(), Rvalue::Use(operand), *span));
                b.set_place_flag(&place, true, *span);
            }
        }

        HirStmt::Return { value, span, .. } => {
            let value = value.as_ref().map(|value| {
                let operand = lower_expr(b, value);
                b.mark_moved_if_drop_operand(&operand);
                operand
            });
            b.run_cleanups_for_exit(0, None, CleanupFinalMode::Return(value), *span);
        }

        HirStmt::Expression(expr) => {
            let _ = lower_expr(b, expr);
        }

        HirStmt::If {
            cond,
            then_branch,
            else_branch,
            span,
        } => {
            lower_if_stmt(b, cond, then_branch, else_branch.as_ref(), *span);
        }

        HirStmt::IfLet {
            pattern,
            scrutinee,
            then_branch,
            else_branch,
            span,
        } => {
            lower_if_let_stmt(
                b,
                pattern,
                scrutinee,
                then_branch,
                else_branch.as_ref(),
                *span,
            );
        }

        HirStmt::While {
            label,
            cond,
            body,
            span,
            ..
        } => {
            lower_while(b, *label, cond, body, *span);
        }

        HirStmt::WhileLet {
            label,
            pattern,
            scrutinee,
            body,
            span,
            ..
        } => {
            lower_while_let(b, *label, pattern, scrutinee, body, *span);
        }

        HirStmt::Loop { label, body, span } => {
            lower_loop(b, *label, body, *span);
        }

        HirStmt::Leave { label, span } => {
            match b.loop_target(*label) {
                Some((break_block, _, cleanup_depth)) => {
                    b.run_cleanups_for_exit(
                        cleanup_depth,
                        None,
                        CleanupFinalMode::Goto(break_block),
                        *span,
                    );
                }
                None => {
                    b.emit(Statement::Ghost("unresolved leave target".into(), *span));
                    b.terminate(Terminator::Unreachable);
                }
            }
        }

        HirStmt::Continue { label, span } => match b.loop_target(*label) {
            Some((_, continue_block, cleanup_depth)) => {
                b.run_cleanups_for_exit(
                    cleanup_depth,
                    None,
                    CleanupFinalMode::Goto(continue_block),
                    *span,
                );
            }
            None => {
                b.emit(Statement::Ghost("unresolved continue target".into(), *span));
                b.terminate(Terminator::Unreachable);
            }
        },

        HirStmt::Unsafe { body, .. } => lower_block(b, body),

        HirStmt::ScopeCleanup {
            name,
            when_condition,
            body,
            propagates,
            overrides,
            span,
        } => {
            let binding = b.register_cleanup(
                *name,
                when_condition.as_deref(),
                body,
                *propagates,
                *overrides,
                *span,
            );
            if b.cleanup_scopes.is_empty() {
                b.push_scope();
            }
            if let Some(scope) = b.cleanup_scopes.last_mut() {
                scope.push(binding);
            }
        }

        HirStmt::GhostVariableDef { inner, span } => match inner.as_ref() {
            HirStmt::VariableDef {
                name: Some(name),
                ty,
                value,
                ..
            } => {
                let operand = value
                    .as_ref()
                    .map(|value| lower_expr(b, value))
                    .unwrap_or(Operand::Const(MirConst::Unit));
                let local = b.new_local(LocalDecl {
                    name: Some(*name),
                    ty: *ty,
                    mutable: false,
                    is_temp: false,
                    span: *span,
                });
                b.bind_name(*name, local);
                b.emit(Statement::GhostDef(local, operand, *span));
            }
            _ => {
                b.emit(Statement::Ghost("ghost var".into(), *span));
                lower_stmt(b, inner);
            }
        },

        HirStmt::ComptimeBlock { ty, span, .. } => {
            b.emit(Statement::ComptimeBlock(*ty, *span));
        }

        HirStmt::Trigger { name, span } => {
            let binding = b
                .cleanup_scopes
                .iter()
                .rev()
                .flat_map(|scope| scope.iter().rev())
                .find(|binding| binding.name == *name)
                .cloned();
            match binding {
                Some(binding) => {
                    let continuation = b.new_block();
                    let run_block = b.new_block();
                    b.terminate(Terminator::Branch {
                        cond: Operand::Copy(Place::Local(binding.active)),
                        then_block: run_block,
                        else_block: continuation,
                    });
                    b.open_block(run_block);
                    b.emit(Statement::Assign(
                        Place::Local(binding.active),
                        Rvalue::Use(Operand::Const(MirConst::Bool(false))),
                        *span,
                    ));
                    let cleanup_error = b.new_temp(TypeId::NONE, *span);
                    let fail_block = b.new_block();
                    let failure = if binding.propagates {
                        Some((cleanup_error, fail_block))
                    } else {
                        None
                    };
                    b.inline_cleanup_template(binding.template, continuation, failure);
                    b.open_block(fail_block);
                    let outer: Vec<CleanupBinding> = b
                        .cleanup_scopes
                        .iter()
                        .flat_map(|scope| scope.iter().cloned())
                        .collect();
                    let drops = b.collect_drops(0, b.scope_locals.len());
                    b.run_cleanup_sequence(
                        &outer,
                        Some(Operand::Copy(Place::Local(cleanup_error))),
                        CleanupFinalMode::Error,
                        &[],
                        &drops,
                        &[],
                        &[],
                        *span,
                    );
                    b.open_block(continuation);
                }
                None => {
                    b.emit(Statement::Ghost(
                        format!("trigger unknown cleanup {name}"),
                        *span,
                    ));
                }
            }
        }

        HirStmt::Const {
            name, ty, value, span, ..
        } => {
            lower_local_binding(b, *name, *ty, Some(value.as_ref()), *span);
        }
        HirStmt::Static {
            name, ty, value, span, ..
        } => {
            lower_local_binding(b, *name, *ty, value.as_deref(), *span);
        }
        HirStmt::Isolate { body, .. } => lower_block(b, body),

        HirStmt::FunctionDef { .. }
        | HirStmt::TypeDef { .. }
        | HirStmt::TraitDef { .. }
        | HirStmt::Import { .. }
        | HirStmt::ExternFunction { .. }
        | HirStmt::Constraint { .. }
        | HirStmt::Edition(..)
        | HirStmt::LayoutDef { .. }
        | HirStmt::ImplBlock { .. }
        | HirStmt::Generate { .. }
        | HirStmt::Stripped { .. }
        | HirStmt::Error => {}

        HirStmt::For {
            label,
            pattern,
            iterable,
            body,
            span,
            ..
        } => lower_for(b, *label, pattern, iterable, body, *span),
    }
}

// ---------------------------------------------------------------------------
// Control flow
// ---------------------------------------------------------------------------

fn lower_if_stmt(
    b: &mut MirBuilder,
    cond: &HirExpr<'_>,
    then_branch: &[HirStmt<'_>],
    else_branch: Option<&Vec<HirStmt<'_>>>,
    span: Span,
) {
    let cond_operand = lower_expr(b, cond);
    let then_block = b.new_block();
    let else_block = b.new_block();
    b.terminate(Terminator::Branch {
        cond: cond_operand,
        then_block,
        else_block,
    });

    b.open_block(then_block);
    lower_block(b, then_branch);
    let then_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    b.open_block(else_block);
    if let Some(else_branch) = else_branch {
        lower_block(b, else_branch);
    }
    let else_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    match (then_tail, else_tail) {
        (Some(_), Some(_)) | (Some(_), None) | (None, Some(_)) => {
            let join = b.new_block();
            if let Some(block) = then_tail {
                b.open_block(block);
                b.terminate(Terminator::Goto(join));
            }
            if let Some(block) = else_tail {
                b.open_block(block);
                b.terminate(Terminator::Goto(join));
            }
            b.open_block(join);
        }
        (None, None) => {}
    }
    let _ = span;
}

fn lower_if_let_stmt(
    b: &mut MirBuilder,
    pattern: &HirPattern<'_>,
    scrutinee: &HirExpr<'_>,
    then_branch: &[HirStmt<'_>],
    else_branch: Option<&Vec<HirStmt<'_>>>,
    span: Span,
) {
    let scrutinee_place = lower_expr_place(b, scrutinee);
    let mut bindings = PatternBindings::empty();
    collect_pattern_bindings(b, pattern, &mut bindings);
    let then_block = b.new_block();
    let else_block = b.new_block();
    lower_pattern_with_bindings(
        b,
        &scrutinee_place,
        pattern,
        &bindings,
        then_block,
        else_block,
        span,
    );

    b.open_block(then_block);
    b.push_scope();
    bindings.bind_scope(b);
    lower_stmts(b, then_branch);
    b.pop_scope();
    let then_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    b.open_block(else_block);
    if let Some(else_branch) = else_branch {
        lower_block(b, else_branch);
    }
    let else_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    if then_tail.is_some() || else_tail.is_some() {
        let join = b.new_block();
        if let Some(tail) = then_tail {
            b.open_block(tail);
            b.terminate(Terminator::Goto(join));
        }
        if let Some(tail) = else_tail {
            b.open_block(tail);
            b.terminate(Terminator::Goto(join));
        }
        b.open_block(join);
    }
}

fn lower_while(
    b: &mut MirBuilder,
    label: Option<Symbol>,
    cond: &HirExpr<'_>,
    body: &[HirStmt<'_>],
    span: Span,
) {
    let head = b.new_block();
    let body_block = b.new_block();
    let exit = b.new_block();
    b.terminate(Terminator::Goto(head));

    b.open_block(head);
    let cond_mark = b.scope_locals.last().map_or(0, Vec::len);
    let cond_operand = lower_expr(b, cond);
    let cond_temps = b.detach_non_drop_temps_since(cond_mark);
    if b.is_open() {
        b.terminate(Terminator::Branch {
            cond: cond_operand,
            then_block: body_block,
            else_block: exit,
        });
    }

    b.open_block(body_block);
    b.emit_storage_dead(&cond_temps);
    b.loops.push(LoopFrame {
        label,
        break_block: exit,
        continue_block: head,
        cleanup_depth: b.cleanup_scopes.len(),
    });
    lower_block(b, body);
    b.loops.pop();
    if b.is_open() {
        b.terminate(Terminator::Goto(head));
    }

    b.open_block(exit);
    let _ = span;
}

fn lower_while_let(
    b: &mut MirBuilder,
    label: Option<Symbol>,
    pattern: &HirPattern<'_>,
    scrutinee: &HirExpr<'_>,
    body: &[HirStmt<'_>],
    span: Span,
) {
    let head = b.new_block();
    let body_block = b.new_block();
    let exit = b.new_block();
    b.terminate(Terminator::Goto(head));

    b.open_block(head);
    let scrutinee_mark = b.scope_locals.last().map_or(0, Vec::len);
    let scrutinee_place = lower_expr_place(b, scrutinee);
    let scrutinee_temps = b.detach_non_drop_temps_since(scrutinee_mark);
    let mut bindings = PatternBindings::empty();
    collect_pattern_bindings(b, pattern, &mut bindings);
    lower_pattern_with_bindings(
        b,
        &scrutinee_place,
        pattern,
        &bindings,
        body_block,
        exit,
        span,
    );

    b.open_block(body_block);
    b.emit_storage_dead(&scrutinee_temps);
    b.push_scope();
    bindings.bind_scope(b);
    b.loops.push(LoopFrame {
        label,
        break_block: exit,
        continue_block: head,
        cleanup_depth: b.cleanup_scopes.len(),
    });
    lower_stmts(b, body);
    b.loops.pop();
    b.pop_scope();
    if b.is_open() {
        b.terminate(Terminator::Goto(head));
    }

    b.open_block(exit);
}

fn lower_loop(b: &mut MirBuilder, label: Option<Symbol>, body: &[HirStmt<'_>], span: Span) {
    let head = b.new_block();
    let exit = b.new_block();
    b.terminate(Terminator::Goto(head));

    b.open_block(head);
    b.loops.push(LoopFrame {
        label,
        break_block: exit,
        continue_block: head,
        cleanup_depth: b.cleanup_scopes.len(),
    });
    lower_block(b, body);
    b.loops.pop();
    if b.is_open() {
        b.terminate(Terminator::Goto(head));
    }
    b.open_block(exit);
    let _ = span;
}

fn lower_for(
    b: &mut MirBuilder,
    label: Option<Symbol>,
    pattern: &HirPattern<'_>,
    iterable: &HirExpr<'_>,
    body: &[HirStmt<'_>],
    span: Span,
) {
    let head = b.new_block();
    let item_block = b.new_block();
    let body_block = b.new_block();
    let increment = b.new_block();
    let exit = b.new_block();

    match iterable {
        HirExpr::Range {
            start,
            end,
            inclusive,
            ..
        } => {
            let elem_ty = start
                .as_deref()
                .map(|e| e.ty())
                .filter(|ty| *ty != TypeId::NONE)
                .or_else(|| end.as_deref().map(|e| e.ty()))
                .unwrap_or(TypeId::NONE);
            let start_operand = match start.as_deref() {
                Some(start) => lower_expr(b, start),
                None => Operand::Const(MirConst::Int(0)),
            };
            let end_operand = end.as_deref().map(|end| lower_expr(b, end));
            let current = b.new_temp(elem_ty, span);
            b.emit(Statement::Assign(
                Place::Local(current),
                Rvalue::Use(start_operand),
                span,
            ));
            let end_local = end_operand.map(|operand| {
                let local = b.new_temp(elem_ty, span);
                b.emit(Statement::Assign(
                    Place::Local(local),
                    Rvalue::Use(operand),
                    span,
                ));
                local
            });

            b.terminate(Terminator::Goto(head));
            b.open_block(head);
            let head_mark = b.scope_locals.last().map_or(0, Vec::len);
            if let Some(end_local) = end_local {
                let cond = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(cond),
                    Rvalue::BinaryOp(
                        if *inclusive { BinOp::Le } else { BinOp::Lt },
                        Operand::Copy(Place::Local(current)),
                        Operand::Copy(Place::Local(end_local)),
                    ),
                    span,
                ));
                b.terminate(Terminator::Branch {
                    cond: Operand::Copy(Place::Local(cond)),
                    then_block: item_block,
                    else_block: exit,
                });
            } else {
                b.terminate(Terminator::Goto(item_block));
            }
            let cond_temps = b.detach_non_drop_temps_since(head_mark);

            let mut bindings = PatternBindings::empty();
            collect_pattern_bindings(b, pattern, &mut bindings);
            b.open_block(item_block);
            b.emit_storage_dead(&cond_temps);
            lower_pattern_with_bindings(
                b,
                &Place::Local(current),
                pattern,
                &bindings,
                body_block,
                increment,
                span,
            );

            b.open_block(body_block);
            b.push_scope();
            bindings.bind_scope(b);
            b.loops.push(LoopFrame {
                label,
                break_block: exit,
                continue_block: increment,
                cleanup_depth: b.cleanup_scopes.len(),
            });
            lower_stmts(b, body);
            b.loops.pop();
            b.pop_scope();
            if b.is_open() {
                b.terminate(Terminator::Goto(increment));
            }

            b.open_block(increment);
            b.emit(Statement::Assign(
                Place::Local(current),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    Operand::Copy(Place::Local(current)),
                    Operand::Const(MirConst::Int(1)),
                ),
                span,
            ));
            b.terminate(Terminator::Goto(head));
        }
        _ => {
            let iterable_place = lower_expr_place(b, iterable);
            let len_local = b.new_temp(TypeId::NONE, span);
            b.emit(Statement::Assign(
                Place::Local(len_local),
                Rvalue::Len(iterable_place.clone()),
                span,
            ));
            let idx_local = b.new_temp(TypeId::NONE, span);
            b.emit(Statement::Assign(
                Place::Local(idx_local),
                Rvalue::Use(Operand::Const(MirConst::Int(0))),
                span,
            ));
            b.terminate(Terminator::Goto(head));
            b.open_block(head);
            let head_mark = b.scope_locals.last().map_or(0, Vec::len);
            let cond = b.new_temp(TypeId::NONE, span);
            b.emit(Statement::Assign(
                Place::Local(cond),
                Rvalue::BinaryOp(
                    BinOp::Lt,
                    Operand::Copy(Place::Local(idx_local)),
                    Operand::Copy(Place::Local(len_local)),
                ),
                span,
            ));
            b.terminate(Terminator::Branch {
                cond: Operand::Copy(Place::Local(cond)),
                then_block: item_block,
                else_block: exit,
            });
            let cond_temps = b.detach_non_drop_temps_since(head_mark);

            let item_ty = pattern_ty(pattern);
            let item_place = Place::Index(
                Box::new(iterable_place),
                idx_local,
                item_ty,
            );
            let mut bindings = PatternBindings::empty();
            collect_pattern_bindings(b, pattern, &mut bindings);
            b.open_block(item_block);
            b.emit_storage_dead(&cond_temps);
            lower_pattern_with_bindings(
                b,
                &item_place,
                pattern,
                &bindings,
                body_block,
                increment,
                span,
            );

            b.open_block(body_block);
            b.push_scope();
            bindings.bind_scope(b);
            b.loops.push(LoopFrame {
                label,
                break_block: exit,
                continue_block: increment,
                cleanup_depth: b.cleanup_scopes.len(),
            });
            lower_stmts(b, body);
            b.loops.pop();
            b.pop_scope();
            if b.is_open() {
                b.terminate(Terminator::Goto(increment));
            }

            b.open_block(increment);
            b.emit(Statement::Assign(
                Place::Local(idx_local),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    Operand::Copy(Place::Local(idx_local)),
                    Operand::Const(MirConst::Int(1)),
                ),
                span,
            ));
            b.terminate(Terminator::Goto(head));
        }
    }
    b.open_block(exit);
}

fn lower_match_stmt(
    b: &mut MirBuilder,
    scrutinee: &HirExpr<'_>,
    arms: &[HirMatchArm<'_>],
    span: Span,
) {
    let _ = lower_match_value(b, scrutinee, arms, None, span);
}

/// Lower a match expression/statement.  `result` is `Some((ty, temp))` for an
/// expression result, `None` for a statement match.
fn lower_match_value(
    b: &mut MirBuilder,
    scrutinee: &HirExpr<'_>,
    arms: &[HirMatchArm<'_>],
    result: Option<(TypeId, LocalId)>,
    span: Span,
) -> Option<Operand> {
    let result_temp = result.map(|(_, temp)| temp);
    let scrutinee_place = lower_expr_place(b, scrutinee);

    // General pattern chain: each arm tests its pattern and guard, binds on the
    // success path, and falls through to the next arm on mismatch.
    let mut arm_tails = Vec::new();
    for arm in arms {
        if !b.is_open() {
            break;
        }
        let mut bindings = PatternBindings::empty();
        collect_pattern_bindings(b, &arm.pattern, &mut bindings);
        b.push_scope();
        bindings.bind_scope(b);
        let body_block = b.new_block();
        let next_arm = b.new_block();
        let guard_block = arm.guard.as_ref().map(|_| b.new_block());
        let test_success = guard_block.unwrap_or(body_block);
        lower_pattern_with_bindings(
            b,
            &scrutinee_place,
            &arm.pattern,
            &bindings,
            test_success,
            next_arm,
            arm.span,
        );

        if let Some(guard_block) = guard_block {
            b.open_block(guard_block);
            let guard = lower_expr(b, arm.guard.as_ref().unwrap());
            if b.is_open() {
                let guard_fail = b.new_block();
                b.terminate(Terminator::Branch {
                    cond: guard,
                    then_block: body_block,
                    else_block: guard_fail,
                });
                b.open_block(guard_fail);
                let scope_index = b.scope_locals.len().saturating_sub(1);
                let binding_drops = b.collect_drops(scope_index, b.scope_locals.len());
                b.emit_drops(&binding_drops);
                bindings.emit_dead(b);
                b.terminate(Terminator::Goto(next_arm));
            }
        }

        b.open_block(body_block);
        if let Some(temp) = result_temp {
            let value = lower_expr(b, &arm.body);
            if b.is_open() {
                b.emit(Statement::Assign(
                    Place::Local(temp),
                    Rvalue::Use(value),
                    arm.body.span(),
                ));
            }
        } else {
            let _ = lower_expr(b, &arm.body);
        }
        if b.is_open() {
            b.pop_scope();
            arm_tails.push(b.detach_current().unwrap());
        } else {
            b.pop_scope();
        }
        b.open_block(next_arm);
    }

    b.emit(Statement::Ghost(
        "unreachable match fallback".into(),
        span,
    ));
    b.terminate(Terminator::Unreachable);

    if let Some(temp) = result_temp {
        if !arm_tails.is_empty() {
            let join = b.new_block();
            for tail in arm_tails {
                b.open_block(tail);
                b.terminate(Terminator::Goto(join));
            }
            b.open_block(join);
        }
        Some(Operand::Copy(Place::Local(temp)))
    } else {
        if !arm_tails.is_empty() {
            let join = b.new_block();
            for tail in arm_tails {
                b.open_block(tail);
                b.terminate(Terminator::Goto(join));
            }
            b.open_block(join);
        }
        None
    }
}

fn lower_if_expr(
    b: &mut MirBuilder,
    cond: &HirExpr<'_>,
    then_branch: &[HirStmt<'_>],
    else_branch: Option<&Vec<HirStmt<'_>>>,
    is_expression: bool,
    ty: TypeId,
    span: Span,
) -> Operand {
    let result = b.new_temp(ty, span);
    let cond_operand = lower_expr(b, cond);
    let then_block = b.new_block();
    let else_block = b.new_block();
    b.terminate(Terminator::Branch {
        cond: cond_operand,
        then_block,
        else_block,
    });

    b.open_block(then_block);
    if is_expression {
        let _ = lower_arm_value_into(b, result, then_branch, ty, span);
    } else {
        lower_block(b, then_branch);
    }
    let then_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    b.open_block(else_block);
    if let Some(else_branch) = else_branch {
        if is_expression {
            let _ = lower_arm_value_into(b, result, else_branch, ty, span);
        } else {
            lower_block(b, else_branch);
        }
    } else if is_expression {
        b.emit(Statement::Assign(
            Place::Local(result),
            Rvalue::Use(Operand::Const(MirConst::Unit)),
            span,
        ));
    }
    let else_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    match (then_tail, else_tail) {
        (Some(_), Some(_)) | (Some(_), None) | (None, Some(_)) => {
            let join = b.new_block();
            if let Some(then_tail) = then_tail {
                b.open_block(then_tail);
                b.terminate(Terminator::Goto(join));
            }
            if let Some(else_tail) = else_tail {
                b.open_block(else_tail);
                b.terminate(Terminator::Goto(join));
            }
            b.open_block(join);
        }
        (None, None) => {}
    }
    Operand::Copy(Place::Local(result))
}

fn lower_arm_value_into(
    b: &mut MirBuilder,
    result: LocalId,
    stmts: &[HirStmt<'_>],
    ty: TypeId,
    span: Span,
) -> Option<BlockId> {
    b.push_scope();
    let mut value = None;
    for (index, stmt) in stmts.iter().enumerate() {
        if !b.is_open() {
            break;
        }
        let is_last = index + 1 == stmts.len();
        if is_last {
            if let HirStmt::Expression(expr) = stmt {
                value = Some(lower_expr(b, expr));
                break;
            }
        }
        lower_stmt(b, stmt);
    }
    if b.is_open() {
        let value = value.unwrap_or(Operand::Const(MirConst::Unit));
        b.emit(Statement::Assign(
            Place::Local(result),
            Rvalue::Use(value),
            span,
        ));
        b.pop_scope();
        let _ = ty;
        b.current()
    } else {
        b.pop_scope();
        None
    }
}

fn lower_if_let_expr(
    b: &mut MirBuilder,
    pattern: &HirPattern<'_>,
    scrutinee: &HirExpr<'_>,
    then_branch: &[HirStmt<'_>],
    else_branch: Option<&Vec<HirStmt<'_>>>,
    ty: TypeId,
    span: Span,
) -> Operand {
    let result = b.new_temp(ty, span);
    let scrutinee_place = lower_expr_place(b, scrutinee);
    let mut bindings = PatternBindings::empty();
    collect_pattern_bindings(b, pattern, &mut bindings);
    let then_block = b.new_block();
    let else_block = b.new_block();
    lower_pattern_with_bindings(
        b,
        &scrutinee_place,
        pattern,
        &bindings,
        then_block,
        else_block,
        span,
    );

    b.open_block(then_block);
    b.push_scope();
    bindings.bind_scope(b);
    let _ = lower_arm_body_with_scope(b, then_branch, result, ty, span);
    b.pop_scope();
    let then_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };

    b.open_block(else_block);
    if let Some(else_branch) = else_branch {
        let _ = lower_arm_value_into(b, result, else_branch, ty, span);
    } else {
        b.emit(Statement::Assign(
            Place::Local(result),
            Rvalue::Use(Operand::Const(MirConst::Unit)),
            span,
        ));
    }
    let else_tail = if b.is_open() {
        b.detach_current()
    } else {
        None
    };
    match (then_tail, else_tail) {
        (Some(_), Some(_)) | (Some(_), None) | (None, Some(_)) => {
            let join = b.new_block();
            if let Some(then_tail) = then_tail {
                b.open_block(then_tail);
                b.terminate(Terminator::Goto(join));
            }
            if let Some(else_tail) = else_tail {
                b.open_block(else_tail);
                b.terminate(Terminator::Goto(join));
            }
            b.open_block(join);
        }
        (None, None) => {}
    }
    Operand::Copy(Place::Local(result))
}

/// `lower_arm_value_into` for a path whose inner scope was already pushed by the caller.
fn lower_arm_body_with_scope(
    b: &mut MirBuilder,
    stmts: &[HirStmt<'_>],
    result: LocalId,
    ty: TypeId,
    span: Span,
) -> Option<BlockId> {
    b.push_scope();
    let mut value = None;
    for (index, stmt) in stmts.iter().enumerate() {
        if !b.is_open() {
            break;
        }
        let is_last = index + 1 == stmts.len();
        if is_last {
            if let HirStmt::Expression(expr) = stmt {
                value = Some(lower_expr(b, expr));
                break;
            }
        }
        lower_stmt(b, stmt);
    }
    if b.is_open() {
        let value = value.unwrap_or(Operand::Const(MirConst::Unit));
        b.emit(Statement::Assign(
            Place::Local(result),
            Rvalue::Use(value),
            span,
        ));
        b.pop_scope();
        let _ = ty;
        Some(b.current().unwrap())
    } else {
        b.pop_scope();
        None
    }
}

fn lower_block_value(
    b: &mut MirBuilder,
    stmts: &[HirStmt<'_>],
    ty: TypeId,
    span: Span,
) -> Operand {
    let result = b.new_temp(ty, span);
    lower_arm_value_into(b, result, stmts, ty, span);
    Operand::Copy(Place::Local(result))
}

fn lower_deferred_body(
    kind: DeferredKind,
    name: Option<Symbol>,
    params: &[crate::hir::hir::HirParam<'_>],
    captures: &[crate::ast::Capture],
    body: &[HirStmt<'_>],
    return_ty: TypeId,
    span: Span,
    drop_types: &HashSet<TypeId>,
    drop_fields: &HashMap<TypeId, Vec<(Symbol, TypeId)>>,
    globals: &HashSet<Symbol>,
) -> MirDeferred {
    let mut b = MirBuilder::new(name.unwrap_or_else(|| Symbol::from("<deferred>")));
    b.return_ty = if return_ty == TypeId::NONE {
        None
    } else {
        Some(return_ty)
    };
    b.drop_types = drop_types.clone();
    b.drop_fields = drop_fields.clone();
    b.globals = globals.clone();
    b.arg_count = params.len();
    b.push_scope();
    let entry = b.new_block();
    b.open_block(entry);
    for p in params {
        let id = b.new_local(LocalDecl {
            name: Some(p.name),
            ty: p.ty,
            mutable: true,
            is_temp: false,
            span: p.span,
        });
        b.bind_name(p.name, id);
        if let Some(locals) = b.scope_locals.last_mut() {
            locals.push((id, p.span));
        }
        b.emit(Statement::StorageLive(id, p.span));
        b.register_drop_flag(id, p.span, true);
    }
    let mut capture_decls = Vec::with_capacity(captures.len());
    for capture in captures {
        let id = b.new_local(LocalDecl {
            name: Some(capture.name),
            ty: TypeId::NONE,
            mutable: matches!(capture.mode, crate::ast::CaptureMode::ByMutRef),
            is_temp: false,
            span: capture.span,
        });
        b.bind_name(capture.name, id);
        if let Some(locals) = b.scope_locals.last_mut() {
            locals.push((id, capture.span));
        }
        b.emit(Statement::StorageLive(id, capture.span));
        capture_decls.push(CaptureDecl {
            name: capture.name,
            mode: capture.mode,
            local: id,
            ty: TypeId::NONE,
        });
    }

    let result_ty = if return_ty == TypeId::NONE {
        TypeId::NONE
    } else {
        return_ty
    };
    let result = b.new_temp(result_ty, span);
    let _ = lower_arm_value_into(&mut b, result, body, result_ty, span);
    if b.is_open() {
        let ret_slot = if kind == DeferredKind::Task {
            None
        } else {
            let slot = b.new_local(LocalDecl {
                name: None,
                ty: result_ty,
                mutable: false,
                is_temp: true,
                span,
            });
            b.emit(Statement::StorageLive(slot, span));
            b.emit(Statement::Assign(
                Place::Local(slot),
                Rvalue::Use(Operand::Copy(Place::Local(result))),
                span,
            ));
            Some(slot)
        };
        b.pop_scope();
        let ret = if kind == DeferredKind::Task {
            Operand::Const(MirConst::Unit)
        } else {
            Operand::Copy(Place::Local(ret_slot.expect("closure return slot")))
        };
        b.terminate(Terminator::Return(Some(ret)));
    } else {
        b.pop_scope();
    }
    let body = b.finish();
    MirDeferred {
        kind,
        name,
        params: params
            .iter()
            .map(|p| LocalDecl {
                name: Some(p.name),
                ty: p.ty,
                mutable: true,
                is_temp: false,
                span: p.span,
            })
            .collect(),
        captures: capture_decls,
        body: Box::new(body),
    }
}

fn lower_catch_expr(
    b: &mut MirBuilder,
    inner: &HirExpr<'_>,
    branches: &[HirCatchBranch<'_>],
    error_conversion: Option<crate::hir::hir::HirErrorConversion>,
    ty: TypeId,
    error_ty: TypeId,
    span: Span,
) -> Operand {
    let inner_place = lower_expr_place(b, inner);
    let result = b.new_temp(ty, span);
    // The error value and its drop flag are created before the Ok/Err split so
    // their StorageLive dominates every path; only the Err path sets the flag.
    let err_drop = b.drop_types.contains(&error_ty);
    let err_value = b.new_temp(error_ty, span);
    b.register_drop_flag(err_value, span, false);
    let ok_block = b.new_block();
    let err_block = b.new_block();
    let join = b.new_block();
    b.terminate(Terminator::Switch {
        discr: operand_of_place(inner_place.clone(), inner.ty()),
        targets: SwitchTarget::Enum(vec![(Symbol::intern("Ok"), ok_block)], err_block),
    });

    b.open_block(ok_block);
    let ok_payload = Place::Field(
        Box::new(Place::Downcast(
            Box::new(inner_place.clone()),
            Symbol::intern("Ok"),
        )),
        Symbol::intern("0"),
        ty,
    );
    b.emit(Statement::Assign(
        Place::Local(result),
        Rvalue::Use(operand_of_place(ok_payload, ty)),
        span,
    ));
    b.terminate(Terminator::Goto(join));

    b.open_block(err_block);
    let err_payload = Place::Field(
        Box::new(Place::Downcast(
            Box::new(inner_place),
            Symbol::intern("Err"),
        )),
        Symbol::intern("0"),
        error_ty,
    );
    if err_drop {
        b.mark_moved_place(&err_payload);
    }
    b.emit(Statement::Assign(
        Place::Local(err_value),
        Rvalue::Use(if err_drop {
            Operand::Move(err_payload)
        } else {
            operand_of_place(err_payload, error_ty)
        }),
        span,
    ));
    b.set_place_flag(&Place::Local(err_value), true, span);

    let mut tails = Vec::new();
    for branch in branches {
        let mut bindings = PatternBindings::empty();
        collect_pattern_bindings(b, &branch.pattern, &mut bindings);
        b.push_scope();
        let alias_local = branch.bind.map(|alias| {
            b.new_named_local(LocalDecl {
                name: Some(alias),
                ty: error_ty,
                mutable: false,
                is_temp: false,
                span: branch.span,
            })
        });
        bindings.bind_scope(b);
        let body_block = b.new_block();
        let next_branch = b.new_block();
        lower_pattern_with_bindings(
            b,
            &Place::Local(err_value),
            &branch.pattern,
            &bindings,
            body_block,
            next_branch,
            branch.span,
        );
        b.open_block(body_block);
        if let Some(local) = alias_local {
            let operand = if err_drop {
                b.mark_moved_place(&Place::Local(err_value.clone()));
                Operand::Move(Place::Local(err_value.clone()))
            } else {
                Operand::Copy(Place::Local(err_value))
            };
            b.emit(Statement::Assign(
                Place::Local(local),
                Rvalue::Use(operand),
                branch.span,
            ));
            b.set_place_flag(&Place::Local(local), true, branch.span);
        }
        let _ = lower_arm_value_into(b, result, &branch.body, ty, branch.span);
        if b.is_open() {
            b.pop_scope();
            tails.push(b.detach_current().unwrap());
        } else {
            b.pop_scope();
        }
        b.open_block(next_branch);
    }

    b.emit(Statement::Ghost(
        "unmatched catch error propagates".into(),
        span,
    ));
    let propagated = match error_conversion {
        Some(conversion) => {
            let converted = b.new_temp(conversion.to, span);
            b.emit(Statement::Assign(
                Place::Local(converted),
                Rvalue::ErrorConvert {
                    operand: Operand::Copy(Place::Local(err_value)),
                    from: conversion.from,
                    to: conversion.to,
                },
                span,
            ));
            Operand::Copy(Place::Local(converted))
        }
        None => Operand::Copy(Place::Local(err_value)),
    };
    b.run_cleanups_for_exit(
        0,
        Some(propagated),
        CleanupFinalMode::Error,
        span,
    );

    for tail in tails {
        b.open_block(tail);
        b.terminate(Terminator::Goto(join));
    }
    b.open_block(join);
    Operand::Copy(Place::Local(result))
}

// ---------------------------------------------------------------------------
// Pattern matching
// ---------------------------------------------------------------------------

/// Canonical locals for every binding name in one pattern.  Or-pattern
/// alternatives share these locals, so each successful alternative writes the
/// same canonical slot before control reaches the shared body/guard.
struct PatternBindings {
    names: HashMap<Symbol, LocalId>,
    locals: Vec<(LocalId, Span)>,
}

impl PatternBindings {
    fn empty() -> Self {
        Self {
            names: HashMap::new(),
            locals: Vec::new(),
        }
    }

    fn bind_scope(&self, b: &mut MirBuilder) {
        for (name, local) in &self.names {
            b.bind_name(*name, *local);
        }
        for (local, span) in &self.locals {
            if b.scope_locals.is_empty() {
                b.push_scope();
            }
            if let Some(locals) = b.scope_locals.last_mut() {
                locals.push((*local, *span));
            }
        }
    }

    fn emit_live(&self, b: &mut MirBuilder) {
        for (local, span) in &self.locals {
            b.emit(Statement::StorageLive(*local, *span));
        }
    }

    fn emit_dead(&self, b: &mut MirBuilder) {
        for (local, span) in self.locals.iter().rev() {
            b.emit(Statement::StorageDead(*local, *span));
        }
    }
}

fn collect_pattern_bindings(
    b: &mut MirBuilder,
    pattern: &HirPattern<'_>,
    out: &mut PatternBindings,
) {
    match pattern {
        HirPattern::Wildcard(_) | HirPattern::Error(_) | HirPattern::Literal(_, _) => {}
        HirPattern::Ident(name, ty, span) => {
            if !out.names.contains_key(name) {
                let local = b
                    .predeclared
                    .iter()
                    .find(|(pre_name, start, _)| *pre_name == *name && *start == span.start)
                    .map(|(_, _, local)| *local)
                    .unwrap_or_else(|| {
                        b.new_local(LocalDecl {
                            name: Some(*name),
                            ty: *ty,
                            mutable: false,
                            is_temp: false,
                            span: *span,
                        })
                    });
                out.names.insert(*name, local);
                out.locals.push((local, *span));
                b.register_drop_flag(local, *span, false);
            }
        }
        HirPattern::Tuple(subs, _) => {
            for sub in subs {
                collect_pattern_bindings(b, sub, out);
            }
        }
        HirPattern::Struct { fields, .. } => {
            for (_, sub) in fields {
                collect_pattern_bindings(b, sub, out);
            }
        }
        HirPattern::Enum { inner: Some(inner), .. } => collect_pattern_bindings(b, inner, out),
        HirPattern::Enum { inner: None, .. } => {}
        HirPattern::Or(subs, _) => {
            for sub in subs {
                collect_pattern_bindings(b, sub, out);
            }
        }
        HirPattern::Slice(prefix, middle, suffix, _) => {
            for sub in prefix {
                collect_pattern_bindings(b, sub, out);
            }
            if let Some(middle) = middle {
                collect_pattern_bindings(b, middle, out);
            }
            for sub in suffix {
                collect_pattern_bindings(b, sub, out);
            }
        }
    }
}

fn lower_pattern_bindings_into(
    b: &mut MirBuilder,
    place: &Place,
    pattern: &HirPattern<'_>,
    bindings: &PatternBindings,
) {
    match pattern {
        HirPattern::Wildcard(_) | HirPattern::Error(_) | HirPattern::Literal(_, _) => {}
        HirPattern::Ident(name, ty, span) => {
            let local = bindings.names.get(name).copied().unwrap_or_else(|| {
                b.emit(Statement::Ghost(
                    format!("missing binding local for {name}"),
                    *span,
                ));
                b.new_temp(*ty, *span)
            });
            let is_drop = b.drop_types.contains(ty);
            if is_drop {
                b.mark_moved_place(&place);
            }
            let operand = if is_drop {
                Operand::Move(place.clone())
            } else {
                operand_of_place(place.clone(), *ty)
            };
            b.emit(Statement::Assign(
                Place::Local(local),
                Rvalue::Use(operand),
                *span,
            ));
            b.set_place_flag(&Place::Local(local), true, *span);
        }
        HirPattern::Tuple(subs, _) => {
            for (index, sub) in subs.iter().enumerate() {
                let field = Place::Field(
                    Box::new(place.clone()),
                    Symbol::intern(&index.to_string()),
                    TypeId::NONE,
                );
                lower_pattern_bindings_into(b, &field, sub, bindings);
            }
        }
        HirPattern::Struct { fields, .. } => {
            for (name, sub) in fields {
                let field = Place::Field(Box::new(place.clone()), *name, TypeId::NONE);
                lower_pattern_bindings_into(b, &field, sub, bindings);
            }
        }
        HirPattern::Enum { variant, inner, .. } => {
            if let Some(inner) = inner {
                let payload = Place::Field(
                    Box::new(Place::Downcast(Box::new(place.clone()), *variant)),
                    Symbol::intern("0"),
                    TypeId::NONE,
                );
                lower_pattern_bindings_into(b, &payload, inner, bindings);
            }
        }
        HirPattern::Or(subs, _) => {
            if let Some(first) = subs.first() {
                lower_pattern_bindings_into(b, place, first, bindings);
            }
        }
        HirPattern::Slice(prefix, middle, suffix, _) => {
            let len_local = b.new_temp(TypeId::NONE, pattern_span(pattern));
            b.emit(Statement::Assign(
                Place::Local(len_local),
                Rvalue::Len(place.clone()),
                pattern_span(pattern),
            ));
            for (index, sub) in prefix.iter().enumerate() {
                let idx = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(idx),
                    Rvalue::Use(Operand::Const(MirConst::Int(index as i128))),
                    pattern_span(pattern),
                ));
                let field = Place::Index(Box::new(place.clone()), idx, TypeId::NONE);
                let element_ref = element_ref_for_slice(b, &field, pattern_span(pattern));
                lower_pattern_bindings_into(b, &element_ref, sub, bindings);
            }
            if let Some(middle) = middle {
                let start = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(start),
                    Rvalue::Use(Operand::Const(MirConst::Int(prefix.len() as i128))),
                    pattern_span(pattern),
                ));
                let end = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(end),
                    Rvalue::Use(Operand::Const(MirConst::Int(
                        suffix.len() as i128,
                    ))),
                    pattern_span(pattern),
                ));
                let subslice_ty = pattern_ty(middle);
                let view = b.new_temp(subslice_ty, pattern_span(pattern));
                // The end operand is `len - suffix.len()`.
                let end_len = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(end_len),
                    Rvalue::BinaryOp(
                        BinOp::Sub,
                        Operand::Copy(Place::Local(len_local)),
                        Operand::Copy(Place::Local(end)),
                    ),
                    pattern_span(pattern),
                ));
                b.emit(Statement::Assign(
                    Place::Local(view),
                    Rvalue::Slice {
                        place: place.clone(),
                        start: Operand::Copy(Place::Local(start)),
                        end: Some(Operand::Copy(Place::Local(end_len))),
                        ty: subslice_ty,
                    },
                    pattern_span(pattern),
                ));
                lower_pattern_bindings_into(b, &Place::Local(view), middle, bindings);
            }
            for (index, sub) in suffix.iter().enumerate() {
                let offset = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(offset),
                    Rvalue::Use(Operand::Const(MirConst::Int(
                        (suffix.len() - index) as i128,
                    ))),
                    pattern_span(pattern),
                ));
                let idx = b.new_temp(TypeId::NONE, pattern_span(pattern));
                b.emit(Statement::Assign(
                    Place::Local(idx),
                    Rvalue::BinaryOp(
                        BinOp::Sub,
                        Operand::Copy(Place::Local(len_local)),
                        Operand::Copy(Place::Local(offset)),
                    ),
                    pattern_span(pattern),
                ));
                let field = Place::Index(Box::new(place.clone()), idx, TypeId::NONE);
                let element_ref = element_ref_for_slice(b, &field, pattern_span(pattern));
                lower_pattern_bindings_into(b, &element_ref, sub, bindings);
            }
        }
    }
}

fn pattern_span(pattern: &HirPattern<'_>) -> Span {
    match pattern {
        HirPattern::Wildcard(s)
        | HirPattern::Ident(_, _, s)
        | HirPattern::Literal(_, s)
        | HirPattern::Tuple(_, s)
        | HirPattern::Struct { span: s, .. }
        | HirPattern::Enum { span: s, .. }
        | HirPattern::Or(_, s)
        | HirPattern::Slice(_, _, _, s)
        | HirPattern::Error(s) => *s,
    }
}

fn pattern_ty(pattern: &HirPattern<'_>) -> TypeId {
    match pattern {
        HirPattern::Ident(_, ty, _) => *ty,
        _ => TypeId::NONE,
    }
}

fn element_ref_for_slice(b: &mut MirBuilder, place: &Place, span: Span) -> Place {
    let ty = place.ty(&b.locals).unwrap_or(TypeId::NONE);
    let tmp = b.new_temp(ty, span);
    b.emit(Statement::Assign(
        Place::Local(tmp),
        Rvalue::Ref(place.clone(), BorrowKind::Shared),
        span,
    ));
    Place::Deref(Box::new(Place::Local(tmp)), ty)
}

fn pattern_has_bindings(pattern: &HirPattern<'_>) -> bool {
    match pattern {
        HirPattern::Ident(..) => true,
        HirPattern::Tuple(subs, _) | HirPattern::Or(subs, _) => {
            subs.iter().any(pattern_has_bindings)
        }
        HirPattern::Struct { fields, .. } => fields.iter().any(|(_, p)| pattern_has_bindings(p)),
        HirPattern::Enum { inner: Some(inner), .. } => pattern_has_bindings(inner),
        HirPattern::Slice(prefix, middle, suffix, _) => {
            prefix.iter().any(pattern_has_bindings)
                || middle.as_deref().is_some_and(pattern_has_bindings)
                || suffix.iter().any(pattern_has_bindings)
        }
        _ => false,
    }
}

/// Emit pattern-test control flow from the current block.  Bindings are
/// written on each successful path into the canonical locals in `bindings`,
/// which is what makes or-pattern alternatives share one binding environment.
fn lower_pattern_test(
    b: &mut MirBuilder,
    place: &Place,
    pattern: &HirPattern<'_>,
    bindings: &PatternBindings,
    success: BlockId,
    failure: BlockId,
    span: Span,
) {
    match pattern {
        HirPattern::Wildcard(_) | HirPattern::Error(_) => {
            b.terminate(Terminator::Goto(success));
        }
        HirPattern::Ident(..) => {
            lower_pattern_bindings_into(b, place, pattern, bindings);
            b.terminate(Terminator::Goto(success));
        }
        HirPattern::Literal(literal, lit_span) => {
            let expected = lower_expr(b, literal);
            let actual = operand_of_place(place.clone(), literal.ty());
            let cond = b.new_temp(TypeId::NONE, *lit_span);
            b.emit(Statement::Assign(
                Place::Local(cond),
                Rvalue::BinaryOp(BinOp::Eq, actual, expected),
                *lit_span,
            ));
            b.terminate(Terminator::Branch {
                cond: Operand::Copy(Place::Local(cond)),
                then_block: success,
                else_block: failure,
            });
        }
        HirPattern::Or(subs, _) => {
            if subs.is_empty() {
                b.terminate(Terminator::Goto(failure));
                return;
            }
            for (index, sub) in subs.iter().enumerate() {
                let next = if index + 1 == subs.len() {
                    failure
                } else {
                    b.new_block()
                };
                lower_pattern_test(b, place, sub, bindings, success, next, span);
                if index + 1 != subs.len() {
                    b.open_block(next);
                }
            }
        }
        HirPattern::Tuple(subs, _) => {
            if subs.is_empty() {
                b.terminate(Terminator::Goto(success));
                return;
            }
            for (index, sub) in subs.iter().enumerate() {
                let next = if index + 1 == subs.len() {
                    success
                } else {
                    b.new_block()
                };
                let field = Place::Field(
                    Box::new(place.clone()),
                    Symbol::intern(&index.to_string()),
                    TypeId::NONE,
                );
                lower_pattern_test(b, &field, sub, bindings, next, failure, span);
                if index + 1 != subs.len() {
                    b.open_block(next);
                }
            }
        }
        HirPattern::Struct { fields, .. } => {
            if fields.is_empty() {
                b.terminate(Terminator::Goto(success));
                return;
            }
            for (index, (name, sub)) in fields.iter().enumerate() {
                let next = if index + 1 == fields.len() {
                    success
                } else {
                    b.new_block()
                };
                let field = Place::Field(Box::new(place.clone()), *name, TypeId::NONE);
                lower_pattern_test(b, &field, sub, bindings, next, failure, span);
                if index + 1 != fields.len() {
                    b.open_block(next);
                }
            }
        }
        HirPattern::Enum { variant, inner, .. } => {
            let match_block = b.new_block();
            b.terminate(Terminator::Switch {
                discr: operand_of_place(place.clone(), TypeId::NONE),
                targets: SwitchTarget::Enum(vec![(*variant, match_block)], failure),
            });
            b.open_block(match_block);
            if let Some(inner) = inner {
                let payload = Place::Field(
                    Box::new(Place::Downcast(Box::new(place.clone()), *variant)),
                    Symbol::intern("0"),
                    TypeId::NONE,
                );
                lower_pattern_test(b, &payload, inner, bindings, success, failure, span);
            } else {
                b.terminate(Terminator::Goto(success));
            }
        }
        HirPattern::Slice(prefix, middle, suffix, slice_span) => {
            // Length check:
            //   without middle: len == prefix.len() + suffix.len()
            //   with middle:    len >= prefix.len() + suffix.len()
            let len_temp = b.new_temp(TypeId::NONE, span);
            b.emit(Statement::Assign(
                Place::Local(len_temp),
                Rvalue::Len(place.clone()),
                span,
            ));
            let expected = b.new_temp(TypeId::NONE, span);
            b.emit(Statement::Assign(
                Place::Local(expected),
                Rvalue::Use(Operand::Const(MirConst::Int(
                    (prefix.len() + suffix.len()) as i128,
                ))),
                span,
            ));
            let cond = b.new_temp(TypeId::NONE, span);
            let op = if middle.is_some() {
                BinOp::Ge
            } else {
                BinOp::Eq
            };
            b.emit(Statement::Assign(
                Place::Local(cond),
                Rvalue::BinaryOp(
                    op,
                    Operand::Copy(Place::Local(len_temp)),
                    Operand::Copy(Place::Local(expected)),
                ),
                span,
            ));
            let length_ok = b.new_block();
            b.terminate(Terminator::Branch {
                cond: Operand::Copy(Place::Local(cond)),
                then_block: length_ok,
                else_block: failure,
            });
            b.open_block(length_ok);

            // Build the checks for prefix and suffix elements in order; the
            // final element check goes directly to `success`.
            let mut element_checks: Vec<(Place, &HirPattern<'_>)> = Vec::new();
            for (index, sub) in prefix.iter().enumerate() {
                let idx = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(idx),
                    Rvalue::Use(Operand::Const(MirConst::Int(index as i128))),
                    span,
                ));
                let field = Place::Index(Box::new(place.clone()), idx, TypeId::NONE);
                let element_ref = element_ref_for_slice(b, &field, span);
                element_checks.push((element_ref, sub));
            }
            for (index, sub) in suffix.iter().enumerate() {
                let offset = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(offset),
                    Rvalue::Use(Operand::Const(MirConst::Int(
                        (suffix.len() - index) as i128,
                    ))),
                    span,
                ));
                let idx = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(idx),
                    Rvalue::BinaryOp(
                        BinOp::Sub,
                        Operand::Copy(Place::Local(len_temp)),
                        Operand::Copy(Place::Local(offset)),
                    ),
                    span,
                ));
                let field = Place::Index(Box::new(place.clone()), idx, TypeId::NONE);
                let element_ref = element_ref_for_slice(b, &field, span);
                element_checks.push((element_ref, sub));
            }
            // The middle (if any) is a view of `place[prefix.len() .. len - suffix.len()]`.
            if let Some(middle) = middle {
                let start = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(start),
                    Rvalue::Use(Operand::Const(MirConst::Int(prefix.len() as i128))),
                    span,
                ));
                let end = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(end),
                    Rvalue::Use(Operand::Const(MirConst::Int(suffix.len() as i128))),
                    span,
                ));
                let end_len = b.new_temp(TypeId::NONE, span);
                b.emit(Statement::Assign(
                    Place::Local(end_len),
                    Rvalue::BinaryOp(
                        BinOp::Sub,
                        Operand::Copy(Place::Local(len_temp)),
                        Operand::Copy(Place::Local(end)),
                    ),
                    span,
                ));
                let sub_ty = pattern_ty(middle);
                let view = b.new_temp(sub_ty, span);
                b.emit(Statement::Assign(
                    Place::Local(view),
                    Rvalue::Slice {
                        place: place.clone(),
                        start: Operand::Copy(Place::Local(start)),
                        end: Some(Operand::Copy(Place::Local(end_len))),
                        ty: sub_ty,
                    },
                    span,
                ));
                let view_place = Place::Local(view);
                if let HirPattern::Ident(name, ty, ident_span) = &**middle {
                    let local = bindings.names.get(name).copied().unwrap_or(view);
                    b.emit(Statement::Assign(
                        Place::Local(local),
                        Rvalue::Use(operand_of_place(view_place, *ty)),
                        *ident_span,
                    ));
                } else if element_checks.is_empty() {
                    lower_pattern_test(
                        b, &view_place, middle, bindings, success, failure, span,
                    );
                    return;
                } else {
                    // Match middle before elements; chain through a block.
                    let middle_ok = b.new_block();
                    lower_pattern_test(
                        b, &view_place, middle, bindings, middle_ok, failure, span,
                    );
                    b.open_block(middle_ok);
                }
            }
            if element_checks.is_empty() {
                b.terminate(Terminator::Goto(success));
                return;
            }
            for (index, (element_ref, sub)) in element_checks.iter().enumerate() {
                let next = if index + 1 == element_checks.len() {
                    success
                } else {
                    b.new_block()
                };
                lower_pattern_test(b, element_ref, sub, bindings, next, failure, span);
                if index + 1 != element_checks.len() {
                    b.open_block(next);
                }
            }
            let _ = slice_span;
        }
    }
}

/// Pattern lowering with canonical binding setup + failure cleanup.
fn lower_pattern_with_bindings(
    b: &mut MirBuilder,
    place: &Place,
    pattern: &HirPattern<'_>,
    bindings: &PatternBindings,
    success: BlockId,
    failure: BlockId,
    span: Span,
) {
    bindings.emit_live(b);
    if bindings.locals.is_empty() {
        lower_pattern_test(b, place, pattern, bindings, success, failure, span);
        return;
    }
    let fail_cleanup = b.new_block();
    lower_pattern_test(b, place, pattern, bindings, success, fail_cleanup, span);
    b.open_block(fail_cleanup);
    bindings.emit_dead(b);
    b.terminate(Terminator::Goto(failure));
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

fn lower_expr_place(b: &mut MirBuilder, expr: &HirExpr<'_>) -> Place {
    let operand = lower_expr(b, expr);
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(c) => {
            let tmp = b.new_temp(expr.ty(), expr.span());
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(c)),
                expr.span(),
            ));
            Place::Local(tmp)
        }
    }
}

fn lower_expr(b: &mut MirBuilder, expr: &HirExpr<'_>) -> Operand {
    match expr {
        HirExpr::Literal(lit, _, _) => Operand::Const(lower_literal(lit)),
        HirExpr::Ident(name, _, span) => match b.lookup(*name) {
            Some(local) => Operand::Copy(Place::Local(local)),
            None if b.globals.contains(name) => Operand::Const(MirConst::Global(*name)),
            None => {
                b.emit(Statement::Ghost(format!("global reference {name}"), *span));
                Operand::Const(MirConst::Global(*name))
            }
        },
        HirExpr::TypeAnnotated { expr, .. } => lower_expr(b, expr),
        HirExpr::BinaryOp {
            left,
            op,
            right,
            ty,
            span,
        } => match op {
            BinOp::And | BinOp::Or => {
                lower_short_circuit(b, *op, left, right, *ty, *span)
            }
            _ => {
                let l = lower_expr(b, left);
                let r = lower_expr(b, right);
                let tmp = b.new_temp(*ty, *span);
                b.emit(Statement::Assign(
                    Place::Local(tmp),
                    Rvalue::BinaryOp(*op, l, r),
                    *span,
                ));
                Operand::Copy(Place::Local(tmp))
            }
        },
        HirExpr::UnaryOp {
            op,
            expr: inner,
            ty,
            span,
        } => match op {
            UnaryOp::Deref => {
                let place = lower_place(b, inner);
                let tmp = b.new_temp(*ty, *span);
                let deref = Place::Deref(Box::new(place), *ty);
                b.emit(Statement::Assign(
                    Place::Local(tmp),
                    Rvalue::Use(operand_of_place(deref, *ty)),
                    *span,
                ));
                Operand::Copy(Place::Local(tmp))
            }
            UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Ro => {
                let place = lower_place(b, inner);
                let kind = match op {
                    UnaryOp::Ref => BorrowKind::Shared,
                    UnaryOp::RefMut => BorrowKind::Mut,
                    _ => BorrowKind::Ro,
                };
                let tmp = b.new_temp(*ty, *span);
                b.emit(Statement::Assign(
                    Place::Local(tmp),
                    Rvalue::Ref(place, kind),
                    *span,
                ));
                Operand::Copy(Place::Local(tmp))
            }
            _ => {
                let operand = lower_expr(b, inner);
                let tmp = b.new_temp(*ty, *span);
                b.emit(Statement::Assign(
                    Place::Local(tmp),
                    Rvalue::UnaryOp(*op, operand),
                    *span,
                ));
                Operand::Copy(Place::Local(tmp))
            }
        },
        HirExpr::Call {
            callee,
            args,
            call_kind,
            ty,
            span,
            ..
        } => {
            let (callee_kind, mut args_operands): (Callee, Vec<Operand>) = match &**callee {
                HirExpr::Ident(name, _, _) => match b.lookup(*name) {
                    Some(local) => (
                        Callee::Value(Operand::Copy(Place::Local(local))),
                        Vec::new(),
                    ),
                    None => (Callee::Fn(*name), Vec::new()),
                },
                HirExpr::FieldAccess { base, field, .. } if *call_kind == CallKind::Field => {
                    let value = lower_expr(b, callee);
                    (Callee::Value(value), Vec::new())
                }
                HirExpr::FieldAccess { base, field, .. } => {
                    let receiver = lower_expr(b, base);
                    (Callee::Method { receiver, name: *field }, Vec::new())
                }
                HirExpr::AttrAccess { base, attr, .. } => {
                    let receiver = lower_expr(b, base);
                    (Callee::Method { receiver, name: *attr }, Vec::new())
                }
                other => (Callee::Value(lower_expr(b, other)), Vec::new()),
            };
            for arg in args {
                let operand = lower_expr(b, arg);
                b.mark_moved_if_drop_operand(&operand);
                args_operands.push(operand);
            }
            let destination = b.new_temp(*ty, *span);
            let target = b.new_block();
            b.terminate(Terminator::Call {
                callee: callee_kind,
                args: args_operands,
                destination: Some(Place::Local(destination)),
                target,
            });
            b.open_block(target);
            Operand::Copy(Place::Local(destination))
        }
        HirExpr::Index {
            base,
            index,
            ty,
            span,
        } => {
            let base_place = lower_place(b, base);
            let place = match constant_index(index) {
                Some(index) => Place::ConstIndex(Box::new(base_place), index, *ty),
                None => {
                    let idx_local = lower_index_operand(b, index);
                    Place::Index(Box::new(base_place), idx_local, *ty)
                }
            };
            let tmp = b.new_temp(*ty, *span);
            let source = if b.drop_types.contains(ty) {
                b.mark_moved_place(&place);
                Operand::Move(place.clone())
            } else {
                operand_of_place(place.clone(), *ty)
            };
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(source),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::FieldAccess {
            base,
            field,
            ty,
            span,
        } => {
            let base_place = lower_place(b, base);
            let place = Place::Field(Box::new(base_place), *field, *ty);
            let tmp = b.new_temp(*ty, *span);
            let source = if b.drop_types.contains(ty) {
                b.mark_moved_place(&place);
                Operand::Move(place.clone())
            } else {
                operand_of_place(place.clone(), *ty)
            };
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(source),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::AttrAccess {
            base,
            attr,
            ty,
            span,
        } => {
            let base_place = lower_place(b, base);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::AttrAccess {
                    base: base_place,
                    attr: *attr,
                },
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Cast {
            expr: inner,
            ty,
            safe,
            rounding,
            span,
        } => {
            let operand = lower_expr(b, inner);
            let kind = if *safe {
                CastKind::Prim
            } else {
                CastKind::Unsafe
            };
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Cast {
                    kind,
                    rounding: *rounding,
                    operand,
                    ty: *ty,
                },
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::StructLit {
            fields, ty, span, ..
        } => {
            let mut names = Vec::with_capacity(fields.len());
            let mut ops = Vec::with_capacity(fields.len());
            for (name, value) in fields {
                names.push(*name);
                let operand = lower_expr(b, value);
                b.mark_moved_if_drop_operand(&operand);
                ops.push(operand);
            }
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Aggregate(AggregateKind::Struct(names), ops),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::EnumLit {
            variant,
            payload,
            ty,
            span,
            ..
        } => {
            let ops: Vec<Operand> = match payload {
                Some(p) => {
                    let operand = lower_expr(b, p);
                    b.mark_moved_if_drop_operand(&operand);
                    vec![operand]
                }
                None => vec![],
            };
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Aggregate(
                    AggregateKind::Enum {
                        variant: *variant,
                        field_count: ops.len(),
                    },
                    ops,
                ),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Move(inner, _, _) => {
            let place = lower_place(b, inner);
            b.mark_moved_place(&place);
            Operand::Move(place)
        }
        HirExpr::Tuple(elems, ty, span) => {
            let ops: Vec<Operand> = elems
                .iter()
                .map(|e| {
                    let operand = lower_expr(b, e);
                    b.mark_moved_if_drop_operand(&operand);
                    operand
                })
                .collect();
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Aggregate(AggregateKind::Tuple, ops),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Array(elems, ty, span) => {
            let ops: Vec<Operand> = elems
                .iter()
                .map(|e| {
                    let operand = lower_expr(b, e);
                    b.mark_moved_if_drop_operand(&operand);
                    operand
                })
                .collect();
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Aggregate(AggregateKind::Array, ops),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Block(stmts, ty, span) => lower_block_value(b, stmts, *ty, *span),
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            is_expression,
            ty,
            span,
        } => lower_if_expr(
            b,
            cond,
            then_branch,
            else_branch.as_ref(),
            *is_expression,
            *ty,
            *span,
        ),
        HirExpr::IfLet {
            pattern,
            scrutinee,
            then_branch,
            else_branch,
            ty,
            span,
        } => lower_if_let_expr(
            b,
            pattern,
            scrutinee,
            then_branch,
            else_branch.as_ref(),
            *ty,
            *span,
        ),
        HirExpr::Match {
            scrutinee,
            arms,
            ty,
            span,
        } => {
            let result = b.new_temp(*ty, *span);
            lower_match_value(b, scrutinee, arms, Some((*ty, result)), *span);
            Operand::Copy(Place::Local(result))
        }
        HirExpr::Range {
            start,
            end,
            inclusive,
            ty,
            span,
        } => lower_range(b, start, end, *inclusive, *ty, *span, expr),
        HirExpr::Return {
            value,
            ty: _,
            span,
        } => {
            let operand = lower_expr(b, value);
            b.mark_moved_if_drop_operand(&operand);
            b.run_cleanups_for_exit(
                0,
                None,
                CleanupFinalMode::Return(Some(operand)),
                *span,
            );
            Operand::Const(MirConst::Opaque)
        }
        HirExpr::LeaveWith { expr: inner, ty, span } => {
            let operand = lower_expr(b, inner);
            b.run_cleanups_for_exit(
                0,
                Some(operand),
                CleanupFinalMode::Error,
                *span,
            );
            let tmp = b.new_temp(*ty, *span);
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Try {
            expr: inner,
            ty,
            error_ty,
            error_conversion,
            span,
            ..
        } => {
            let inner_place = lower_expr_place(b, inner);
            let result = b.new_temp(*ty, *span);
            let ok_block = b.new_block();
            let err_block = b.new_block();
            let join = b.new_block();
            b.terminate(Terminator::Switch {
                discr: operand_of_place(inner_place.clone(), inner.ty()),
                targets: SwitchTarget::Enum(
                    vec![(Symbol::intern("Ok"), ok_block)],
                    err_block,
                ),
            });
            b.open_block(ok_block);
            let ok_payload = Place::Field(
                Box::new(Place::Downcast(
                    Box::new(inner_place.clone()),
                    Symbol::intern("Ok"),
                )),
                Symbol::intern("0"),
                *ty,
            );
            b.emit(Statement::Assign(
                Place::Local(result),
                Rvalue::Use(operand_of_place(ok_payload, *ty)),
                *span,
            ));
            b.terminate(Terminator::Goto(join));
            b.open_block(err_block);
            let err_payload = Place::Field(
                Box::new(Place::Downcast(
                    Box::new(inner_place.clone()),
                    Symbol::intern("Err"),
                )),
                Symbol::intern("0"),
                *error_ty,
            );
            let err_operand = match error_conversion {
                Some(conversion) => {
                    let converted = b.new_temp(conversion.to, *span);
                    b.emit(Statement::Assign(
                        Place::Local(converted),
                        Rvalue::ErrorConvert {
                            operand: operand_of_place(err_payload, *error_ty),
                            from: conversion.from,
                            to: conversion.to,
                        },
                        *span,
                    ));
                    Operand::Copy(Place::Local(converted))
                }
                None => {
                    if b.drop_types.contains(error_ty) {
                        b.mark_moved_place(&err_payload);
                        Operand::Move(err_payload)
                    } else {
                        operand_of_place(err_payload, *error_ty)
                    }
                }
            };
            b.run_cleanups_for_exit(
                0,
                Some(err_operand),
                CleanupFinalMode::Error,
                *span,
            );
            b.open_block(join);
            Operand::Copy(Place::Local(result))
        }
        HirExpr::UnsafeBlock { body, ty, span } => {
            let value = lower_block_value(b, body, *ty, *span);
            value
        }
        HirExpr::Closure {
            params,
            return_type,
            captures,
            body,
            ty,
            span,
        } => {
            let deferred = lower_deferred_body(
                DeferredKind::Closure,
                Some(Symbol::from("<closure>")),
                params,
                captures,
                body,
                *return_type,
                *span,
                &b.drop_types,
                &b.drop_fields,
                &b.globals,
            );
            let mut capture_operands = Vec::with_capacity(captures.len());
            for capture in captures {
                let place = match b.lookup(capture.name) {
                    Some(local) => Place::Local(local),
                    None => Place::Global(capture.name),
                };
                let operand = match capture.mode {
                    crate::ast::CaptureMode::ByMove => Operand::Move(place),
                    crate::ast::CaptureMode::ByCopy => Operand::Copy(place),
                    crate::ast::CaptureMode::ByRef => {
                        let tmp = b.new_temp(TypeId::NONE, capture.span);
                        b.emit(Statement::Assign(
                            Place::Local(tmp),
                            Rvalue::Ref(place, BorrowKind::Shared),
                            capture.span,
                        ));
                        Operand::Copy(Place::Local(tmp))
                    }
                    crate::ast::CaptureMode::ByMutRef => {
                        let tmp = b.new_temp(TypeId::NONE, capture.span);
                        b.emit(Statement::Assign(
                            Place::Local(tmp),
                            Rvalue::Ref(place, BorrowKind::Mut),
                            capture.span,
                        ));
                        Operand::Copy(Place::Local(tmp))
                    }
                };
                capture_operands.push(operand);
            }
            let id = DeferredId(b.deferred.len() as u32);
            b.deferred.push(deferred);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Closure {
                    deferred: id,
                    captures: capture_operands,
                },
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Catch {
            expr: inner,
            branches,
            ty,
            error_ty,
            error_conversion,
            span,
        } => lower_catch_expr(
            b,
            inner,
            branches,
            *error_conversion,
            *ty,
            *error_ty,
            *span,
        ),
        HirExpr::Await { expr: inner, ty, span } => {
            let future = lower_expr(b, inner);
            let result = b.new_temp(*ty, *span);
            let target = b.new_block();
            b.terminate(Terminator::Await {
                future,
                destination: Some(Place::Local(result)),
                target,
            });
            b.open_block(target);
            Operand::Copy(Place::Local(result))
        }
        HirExpr::PolyBox { expr: inner, ty, span } => {
            let operand = lower_expr(b, inner);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::PolyBox(operand),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::PolyUnbox { expr: inner, ty, span } => {
            let operand = lower_expr(b, inner);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::PolyUnbox(operand),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Quantified {
            range,
            body,
            ty,
            span,
            ..
        } => {
            let _ = lower_expr(b, range);
            let _ = lower_expr(b, body);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::Contract(*ty))),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Old { expr: inner, ty, span } => {
            let _ = lower_expr(b, inner);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::Contract(*ty))),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Task { block, ty, span } => {
            let mut visible: HashMap<Symbol, LocalId> = HashMap::new();
            for scope in &b.scopes {
                for (name, local) in scope {
                    visible.insert(*name, *local);
                }
            }
            let mut used: Vec<Symbol> = Vec::new();
            for stmt in block {
                used.extend(crate::hir::cfg_graph::used_vars_in_stmt(stmt));
            }
            used.sort_by(|a, b| a.as_str().cmp(b.as_str()));
            used.dedup();
            let mut captures: Vec<crate::ast::Capture> = Vec::new();
            for name in used {
                if visible.contains_key(&name) {
                    captures.push(crate::ast::Capture {
                        name,
                        mode: crate::ast::CaptureMode::ByCopy,
                        span: *span,
                    });
                }
            }
            let deferred = lower_deferred_body(
                DeferredKind::Task,
                Some(Symbol::from("<task>")),
                &[],
                &captures,
                block,
                TypeId::NONE,
                *span,
                &b.drop_types,
                &b.drop_fields,
                &b.globals,
            );
            let capture_operands: Vec<Operand> = captures
                .iter()
                .filter_map(|capture| {
                    b.lookup(capture.name).map(|local| {
                        Operand::Copy(Place::Local(local))
                    })
                })
                .collect();
            let id = DeferredId(b.deferred.len() as u32);
            b.deferred.push(deferred);
            let tmp = b.new_temp(*ty, *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Task {
                    deferred: id,
                    captures: capture_operands,
                },
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::TypeInfo(ty, span) => {
            let tmp = b.new_temp(expr.ty(), *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::TypeInfo(*ty))),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::LayoutOf(ty, span) => {
            let tmp = b.new_temp(expr.ty(), *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::LayoutOf(Symbol::intern(&format!(
                    "{ty:?}"
                ))))),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::CompileError(msg, span) => {
            let tmp = b.new_temp(expr.ty(), *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::CompileError(Symbol::from(
                    msg.as_str(),
                )))),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
        HirExpr::Error(span) => {
            let tmp = b.new_temp(expr.ty(), *span);
            b.emit(Statement::Assign(
                Place::Local(tmp),
                Rvalue::Use(Operand::Const(MirConst::Unit)),
                *span,
            ));
            Operand::Copy(Place::Local(tmp))
        }
    }
}

fn lower_short_circuit(
    b: &mut MirBuilder,
    op: BinOp,
    left: &HirExpr<'_>,
    right: &HirExpr<'_>,
    ty: TypeId,
    span: Span,
) -> Operand {
    let result = b.new_temp(ty, span);
    let left = lower_expr(b, left);
    let rhs_block = b.new_block();
    let short_block = b.new_block();
    let (then_block, else_block) = match op {
        BinOp::And => (rhs_block, short_block),
        BinOp::Or => (short_block, rhs_block),
        _ => unreachable!("lower_short_circuit only called for And/Or"),
    };
    b.terminate(Terminator::Branch {
        cond: left,
        then_block,
        else_block,
    });

    b.open_block(short_block);
    b.emit(Statement::Assign(
        Place::Local(result),
        Rvalue::Use(Operand::Const(MirConst::Bool(matches!(op, BinOp::Or)))),
        span,
    ));
    let short_tail = b.detach_current().unwrap();

    b.open_block(rhs_block);
    let rhs = lower_expr(b, right);
    let rhs_tail = if b.is_open() {
        b.emit(Statement::Assign(
            Place::Local(result),
            Rvalue::Use(rhs),
            span,
        ));
        b.detach_current()
    } else {
        None
    };

    match rhs_tail {
        Some(rhs_tail) => {
            let join = b.new_block();
            b.open_block(short_tail);
            b.terminate(Terminator::Goto(join));
            b.open_block(rhs_tail);
            b.terminate(Terminator::Goto(join));
            b.open_block(join);
        }
        None => {
            let join = b.new_block();
            b.open_block(short_tail);
            b.terminate(Terminator::Goto(join));
            b.open_block(join);
        }
    }
    Operand::Copy(Place::Local(result))
}

fn lower_range(
    b: &mut MirBuilder,
    start: &Option<Box<HirExpr<'_>>>,
    end: &Option<Box<HirExpr<'_>>>,
    inclusive: bool,
    ty: TypeId,
    span: Span,
    _whole: &HirExpr<'_>,
) -> Operand {
    let mut names = Vec::new();
    let mut operands = Vec::new();
    if let Some(start) = start.as_deref() {
        names.push(Symbol::intern("start"));
        operands.push(lower_expr(b, start));
    }
    if let Some(end) = end.as_deref() {
        names.push(Symbol::intern("end"));
        operands.push(lower_expr(b, end));
    }
    names.push(Symbol::intern("inclusive"));
    operands.push(Operand::Const(MirConst::Bool(inclusive)));
    let tmp = b.new_temp(ty, span);
    b.emit(Statement::Assign(
        Place::Local(tmp),
        Rvalue::Aggregate(AggregateKind::Struct(names), operands),
        span,
    ));
    Operand::Copy(Place::Local(tmp))
}

fn lower_place(b: &mut MirBuilder, expr: &HirExpr<'_>) -> Place {
    match expr {
        HirExpr::Ident(name, _, _) => match b.lookup(*name) {
            Some(local) => Place::Local(local),
            None => Place::Global(*name),
        },
        HirExpr::TypeAnnotated { expr, .. } => lower_place(b, expr),
        HirExpr::FieldAccess {
            base, field, ty, ..
        } => Place::Field(Box::new(lower_place(b, base)), *field, *ty),
        HirExpr::Index {
            base, index, ty, ..
        } => {
            let base_place = lower_place(b, base);
            match constant_index(index) {
                Some(index) => Place::ConstIndex(Box::new(base_place), index, *ty),
                None => {
                    let idx_local = lower_index_operand(b, index);
                    Place::Index(Box::new(base_place), idx_local, *ty)
                }
            }
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr: inner,
            ty,
            ..
        } => Place::Deref(Box::new(lower_place(b, inner)), *ty),
        _ => {
            let operand = lower_expr(b, expr);
            match operand {
                Operand::Copy(place) | Operand::Move(place) => place,
                Operand::Const(c) => {
                    let tmp = b.new_temp(expr.ty(), expr.span());
                    b.emit(Statement::Assign(
                        Place::Local(tmp),
                        Rvalue::Use(Operand::Const(c)),
                        expr.span(),
                    ));
                    Place::Local(tmp)
                }
            }
        }
    }
}

fn constant_index(index: &HirExpr<'_>) -> Option<u64> {
    if let HirExpr::Literal(Literal::Int(crate::ast::IntLit::Small(v)), _, _) = index
        && *v >= 0
    {
        u64::try_from(*v).ok()
    } else {
        None
    }
}

fn lower_index_operand(b: &mut MirBuilder, index: &HirExpr<'_>) -> LocalId {
    let operand = lower_expr(b, index);
    match operand {
        Operand::Copy(Place::Local(local)) | Operand::Move(Place::Local(local)) => local,
        operand => {
            let idx = b.new_temp(index.ty(), index.span());
            b.emit(Statement::Assign(
                Place::Local(idx),
                Rvalue::Use(operand),
                index.span(),
            ));
            idx
        }
    }
}

fn operand_of_place(place: Place, _ty: TypeId) -> Operand {
    Operand::Copy(place)
}

fn lower_literal(lit: &Literal) -> MirConst {
    match lit {
        Literal::Int(crate::ast::IntLit::Small(v)) => MirConst::Int(*v),
        Literal::Int(crate::ast::IntLit::Large(v)) => {
            MirConst::BigInt(Symbol::intern(&v.to_string()))
        }
        Literal::Float(v) => MirConst::Float(*v),
        Literal::Bool(v) => MirConst::Bool(*v),
        Literal::Char(v) => MirConst::Char(*v),
        Literal::Byte(v) => MirConst::Int(*v as i128),
        Literal::String(s) => MirConst::Str(Symbol::from(*s)),
        Literal::ByteString(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) => MirConst::ByteStr(Symbol::from(text)),
            Err(_) => MirConst::Bytes(bytes.to_vec()),
        },
    }
}

// The helpers below live in `crate::hir::checker::tests`, which is gated to non-shuttle test builds
// (the checker suite is not Shuttle-compatible).  Without the same gate here, `--features shuttle`
// fails to resolve `check_source_keep_hir` and reports it as a missing module.
#[cfg(all(test, not(feature = "shuttle")))]
mod range_representation {
    use super::*;

    /// A range value has two observable bounds, so it must reach MIR as a two-field aggregate rather than
    /// an opaque temp: that aggregate is the state an iterator's `next` reads.
    #[test]
    fn a_doubly_bounded_range_is_a_two_field_aggregate() {
        let (program, errors) = crate::hir::checker::tests::check_source_keep_hir(
            "def main() -> UInt<32> { let r = 0..10; return 0; }",
        );
        assert!(errors.is_empty(), "the program must check: {errors:?}");
        let context = MirLoweringContext::from_program(&program);
        let body = program
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, .. } if name.eq_str("main") => {
                    Some(lower_function_with_context(item, &context))
                }
                _ => None,
            })
            .expect("`main` is lowered");
        let lowered = format!("{body:?}");
        assert!(
            lowered.contains("start") && lowered.contains("end"),
            "the range value must carry both bounds: {lowered}"
        );
        assert!(
            lowered.contains("Aggregate"),
            "the range value must be a constructed aggregate: {lowered}"
        );
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod lowering_tests {
    use super::*;

    fn lower_main(source: &'static str) -> MirBody {
        let program = crate::hir::checker::tests::check_source(source)
            .unwrap_or_else(|errors| panic!("program must check: {errors:?}"));
        let item = program
            .items
            .iter()
            .find_map(|item| match item {
                HirStmt::FunctionDef { name, .. } if name.eq_str("main") => Some(item),
                _ => None,
            })
            .expect("`main` must exist");
        let context = MirLoweringContext::from_program(&program);
        let body = lower_function_with_context(item, &context);
        if let Err(err) = body.validate() {
            panic!("lowered MIR must validate: {err}\n{}", body.pretty());
        }
        body
    }

    fn has_unsupported(body: &MirBody) -> bool {
        body.blocks.iter().any(|block| {
            block
                .stmts
                .iter()
                .any(|stmt| matches!(stmt, Statement::Unsupported(..)))
        })
    }

    #[test]
    fn return_value_is_carried_by_the_terminator() {
        let body = lower_main("def main() -> Int<32> { return 42; }");
        assert!(!has_unsupported(&body));
        assert!(body.blocks.iter().any(|block| matches!(
            &block.terminator,
            Terminator::Return(Some(Operand::Const(MirConst::Int(42))))
        )));
    }

    #[test]
    fn call_edge_targets_a_continuation_not_the_calling_block() {
        let body = lower_main(
            "def callee(x: Int<32>) -> Int<32> { return x; }
             def main() -> Int<32> {
                 set y = callee(1);
                 return y;
             }",
        );
        assert!(!has_unsupported(&body));
        let (index, block) = body
            .blocks
            .iter()
            .enumerate()
            .find(|(_, block)| matches!(block.terminator, Terminator::Call { .. }))
            .expect("a call terminator must exist");
        let Terminator::Call {
            destination,
            target,
            ..
        } = &block.terminator
        else {
            unreachable!()
        };
        assert!(destination.is_some());
        assert_ne!(target.0, index, "a call must continue in another block");
        assert!(target.0 < body.blocks.len());
    }

    #[test]
    fn callable_field_call_lowers_as_value_callee() {
        let body = lower_main(
            "type Holder = struct { f: (Int<32>) -> Int<32> }
             def main() -> Int<32> {
                 set h = Holder { f = |x: Int<32>| x + 1 };
                 return h.f(41);
             }",
        );
        assert!(!has_unsupported(&body));
        let saw_value_callee = body.blocks.iter().any(|block| {
            matches!(
                block.terminator,
                Terminator::Call {
                    callee: Callee::Value(_),
                    ..
                }
            )
        });
        assert!(
            saw_value_callee,
            "callable field must lower to Callee::Value\n{}",
            body.pretty()
        );
    }

    #[test]
    fn if_and_while_branches_merge_and_validate() {
        let body = lower_main(
            "def main() -> Int<32> {
                 set mut x = 0;
                 if x == 0 {
                     x = 1;
                 } else {
                     x = 2;
                 }
                 while x < 5 {
                     x = x + 1;
                 }
                 return x;
             }",
        );
        assert!(!has_unsupported(&body));
        let branches = body
            .blocks
            .iter()
            .filter(|block| matches!(block.terminator, Terminator::Branch { .. }))
            .count();
        assert!(branches >= 2, "if and while each need a branch terminator");
        let storage_live = body
            .blocks
            .iter()
            .flat_map(|block| block.stmts.iter())
            .filter(|stmt| matches!(stmt, Statement::StorageLive(..)))
            .count();
        let storage_dead = body
            .blocks
            .iter()
            .flat_map(|block| block.stmts.iter())
            .filter(|stmt| matches!(stmt, Statement::StorageDead(..)))
            .count();
        assert!(storage_live >= 2, "locals and temps must be storage-live");
        assert!(storage_dead >= 1, "branch/block scopes must emit storage-dead");
        let preds = body.predecessors();
        assert!(
            preds.iter().skip(1).all(|list| !list.is_empty()),
            "after compaction every non-entry block must have a predecessor"
        );
    }

    #[test]
    fn labeled_loop_resolves_continue_and_leave() {
        let body = lower_main(
            "def main() -> Int<32> {
                 set mut outer_count = 0;
                 set mut inner_count = 0;
                 'outer: loop {
                     outer_count = outer_count + 1;
                     loop {
                         inner_count = inner_count + 1;
                         if inner_count < 3 {
                             continue;
                         }
                         if outer_count < 2 {
                             continue 'outer;
                         }
                         leave 'outer;
                     }
                 }
                 return outer_count + inner_count;
             }",
        );
        assert!(
            !has_unsupported(&body),
            "labeled loop control flow must resolve without Unsupported: {}",
            body.pretty()
        );
    }

    #[test]
    fn short_circuit_operators_lower_to_branches() {
        let body = lower_main(
            "def main() -> Bool {
                 let a = true and false;
                 let b = true or false;
                 return a and b;
             }",
        );
        assert!(!has_unsupported(&body));
        let branches = body
            .blocks
            .iter()
            .filter(|block| matches!(block.terminator, Terminator::Branch { .. }))
            .count();
        assert!(branches >= 3, "each short-circuit operator adds a branch");
    }

    #[test]
    fn enum_match_and_if_let_bind_payloads() {
        let body = lower_main(
            "type Opt = enum { None, Some(Int<32>) }
             def main() -> Int<32> {
                 set opt = Opt::Some(42);
                 if let Some(x) = opt {
                     return x;
                 }
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(body
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Switch { .. })));

        let matched = lower_main(
            "type MyBool = enum { True, False }
             def main() -> Int<32> {
                 set b = MyBool::True;
                 return match b { MyBool::True => 1, MyBool::False => 0 };
             }",
        );
        assert!(!has_unsupported(&matched));
        assert!(matched
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Switch { .. })));
    }

    fn all_stmts(body: &MirBody) -> impl Iterator<Item = &Statement> {
        body.blocks.iter().flat_map(|block| block.stmts.iter())
    }

    #[test]
    fn or_pattern_bindings_share_canonical_locals() {
        let body = lower_main(
            "type Opt = enum { A(Int<32>), B(Int<32>), C }
             def main() -> Int<32> {
                 set opt = Opt::A(7);
                 return match opt { Opt::A(x) | Opt::B(x) => x, Opt::C => 0 };
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(body
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Switch { .. })));
    }

    #[test]
    fn slice_patterns_emit_length_checks_and_slice_views() {
        let body = lower_main(
            "def main() -> Int<32> {
                 let xs = [1, 2, 3];
                 return match xs { [_, ..middle] => 1, _ => 0 };
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::Len(..), _)
        )));
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::Slice { .. }, _)
        )));
    }

    #[test]
    fn for_loops_lower_range_and_array_iteration() {
        let range = lower_main(
            "def main() -> Int<32> {
                 set mut sum = 0;
                 for i in 0..5 { sum = sum + 1; }
                 return sum;
             }",
        );
        assert!(!has_unsupported(&range), "{}", range.pretty());
        assert!(range
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Branch { .. })));
        assert!(all_stmts(&range).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::BinaryOp(BinOp::Add, ..), _)
        )));

        let array = lower_main(
            "def main() -> Int<32> {
                 set mut sum = 0;
                 for x in [1, 2, 3] { sum = sum + x; }
                 return sum;
             }",
        );
        assert!(!has_unsupported(&array), "{}", array.pretty());
        assert!(all_stmts(&array).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::Len(..), _)
        )));
    }

    #[test]
    fn task_captures_only_used_outer_bindings() {
        let body = lower_main(
            "def main() -> () {
                 let a = 1;
                 let b = 2;
                 set t = task { let y = a; };
                 return ();
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let task = body
            .deferred
            .iter()
            .find(|d| d.kind == DeferredKind::Task)
            .expect("task deferred body");
        let names: Vec<&str> = task
            .captures
            .iter()
            .map(|capture| capture.name.as_str())
            .collect();
        assert_eq!(names, vec!["a"], "task must capture only used bindings");
    }

    #[test]
    fn catch_with_drop_error_type_moves_value_without_unsupported() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             type MyResult = Result<Int<32>, Token>
             def danger() -> MyResult {
                 if true { leave with Token { id = 1 }; }
                 return MyResult::Ok(0);
             }
             def main() -> MyResult {
                 let x = danger() catch {
                     |e| { leave with e; }
                 };
                 return MyResult::Ok(x);
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(body.validate().is_ok(), "{:?}", body.validate());
    }

    #[test]
    fn try_catch_and_leave_with_are_structural_terminators() {
        let try_body = lower_main(
            "def danger() -> Result<Int<32>, Int<32>> { return Result::Ok(1); }
             def main() -> Result<Int<32>, Int<32>> {
                 let x = danger()?;
                 return Result::Ok(x);
             }",
        );
        assert!(!has_unsupported(&try_body), "{}", try_body.pretty());
        assert!(try_body.blocks.iter().any(|block| matches!(
            block.terminator,
            Terminator::LeaveWith(Some(_))
        )));
        assert!(try_body
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Switch { .. })));

        let leave_body = lower_main(
            "def main() -> Result<Int<32>, Int<32>> {
                 if true { leave with 7; }
                 return Result::Ok(0);
             }",
        );
        assert!(!has_unsupported(&leave_body), "{}", leave_body.pretty());
        assert!(leave_body.blocks.iter().any(|block| matches!(
            block.terminator,
            Terminator::LeaveWith(Some(_))
        )));

        let catch_body = lower_main(
            "type MyResult = Result<Int<32>, Int<32>>
             def danger() -> MyResult {
                 if true { leave with 1; }
                 return MyResult::Ok(0);
             }
             def main() -> MyResult {
                 let x = danger() catch {
                     |e| { leave with e; }
                 };
                 return MyResult::Ok(x);
             }",
        );
        assert!(!has_unsupported(&catch_body), "{}", catch_body.pretty());
        assert!(catch_body
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Terminator::Switch { .. })));
    }

    #[test]
    fn closures_lower_to_deferred_bodies_with_capture_operands() {
        let body = lower_main(
            "def main() -> Int<32> {
                 set factor = 2;
                 set f = |x: Int<32>| x * factor;
                 return f(21);
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(!body.deferred.is_empty(), "closure body must be retained in MIR");
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::Closure { .. }, _)
        )));
    }

    #[test]
    fn try_error_conversion_emits_from_convert() {
        let body = lower_main(
            "type Src = enum { Bad }
             type Dst = enum { Wrapped }
             impl From<Src> for Dst {
                 def from(e: Src) -> Dst { return Dst::Wrapped; }
             }
             def dangerous() -> Result<Int<32>, Src> {
                 if true { leave with Src::Bad; }
                 return Result::Ok(1);
             }
             def main() -> Result<Int<32>, Dst> {
                 let x = dangerous()?;
                 return Result::Ok(x);
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::ErrorConvert { .. }, _)
        )));
        assert!(body.blocks.iter().any(|block| matches!(
            block.terminator,
            Terminator::LeaveWith(Some(_))
        )));
    }

    #[test]
    fn ghost_and_comptime_are_structured_and_erased() {
        let body = lower_main(
            "def main() -> Int<32> {
                 ghost set flag = true;
                 comptime { set tmp = 1; }
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::GhostDef(..)
        )));
        assert!(all_stmts(&body).any(|stmt| matches!(
            stmt,
            Statement::ComptimeBlock(..)
        )));
        assert!(body.pretty().contains("ghost _"), "{}", body.pretty());
    }

    #[test]
    fn drop_impl_elaborates_scope_exit_drops_in_reverse_order() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             def main() -> Int<32> {
                 set a = Token { id = 1 };
                 set b = Token { id = 2 };
                 return 3;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let drops: Vec<LocalId> = all_stmts(&body)
            .filter_map(|stmt| match stmt {
                Statement::Drop(Place::Local(local), _) => Some(*local),
                _ => None,
            })
            .collect();
        assert!(
            drops.len() >= 2,
            "both local Token values must be dropped: {}",
            body.pretty()
        );
        assert!(
            drops.windows(2).all(|w| w[0].0 > w[1].0),
            "drops must follow reverse declaration order: {:?}",
            drops
        );
    }

    #[test]
    fn top_level_const_static_initializers_lower_to_mir_bodies() {
        let (program, errors) = crate::hir::checker::tests::check_source_keep_hir(
            "const LIMIT: Int<32> = 7;
             static OFFSET: Int<32> = 2;
             static DEFAULT: Int<32>;",
        );
        assert!(errors.is_empty(), "bindings must check: {errors:?}");
        let context = MirLoweringContext::from_program(&program);
        let mut saw_const = false;
        let mut saw_static = false;
        let mut saw_default = false;
        for item in &program.items {
            let Some(body) = lower_global_binding(item, &context) else {
                continue;
            };
            assert!(body.validate().is_ok(), "{:?}", body.validate());
            match item {
                HirStmt::Const { name, .. } => {
                    saw_const = true;
                    assert_eq!(name.as_str(), "LIMIT");
                    assert!(matches!(
                        body.block(body.entry).terminator,
                        Terminator::Return(Some(Operand::Const(MirConst::Int(7))))
                    ));
                }
                HirStmt::Static {
                    name, value: Some(_), ..
                } => {
                    saw_static = true;
                    assert_eq!(name.as_str(), "OFFSET");
                    assert!(matches!(
                        body.block(body.entry).terminator,
                        Terminator::Return(Some(Operand::Const(MirConst::Int(2))))
                    ));
                }
                HirStmt::Static {
                    name, value: None, ..
                } => {
                    saw_default = true;
                    assert_eq!(name.as_str(), "DEFAULT");
                    assert!(matches!(
                        body.block(body.entry).terminator,
                        Terminator::Return(None)
                    ));
                }
                _ => {}
            }
        }
        assert!(saw_const && saw_static && saw_default);
    }

    #[test]
    fn top_level_static_type_default_lowers_to_mir_value() {
        let (program, errors) = crate::hir::checker::tests::check_source_keep_hir(
            "type Answer = Int<32> with default = 11;
             static DEFAULT: Answer;",
        );
        assert!(errors.is_empty(), "bindings must check: {errors:?}");
        let context = MirLoweringContext::from_program(&program);
        let body = program
            .items
            .iter()
            .find_map(|item| {
                matches!(item, HirStmt::Static { name, .. } if name.as_str() == "DEFAULT")
                    .then(|| lower_global_binding(item, &context))
                    .flatten()
            })
            .expect("static default body must be lowered");
        assert!(body.validate().is_ok(), "{:?}", body.validate());
        assert!(
            matches!(
                body.block(body.entry).terminator,
                Terminator::Return(Some(Operand::Const(MirConst::Int(11))))
            ),
            "type default must lower to the explicit initializer operand: {}",
            body.pretty()
        );
    }

    #[test]
    fn top_level_const_static_references_lower_as_globals() {
        let body = lower_main(
            "const LIMIT: Int<32> = 7;
             static OFFSET: Int<32> = 2;
             def main() -> Int<32> { return LIMIT + OFFSET; }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        assert!(
            !body.pretty().contains("ghost global reference"),
            "known top-level bindings must not lower to Ghost: {}",
            body.pretty()
        );
        assert!(
            body.pretty().contains("LIMIT") && body.pretty().contains("OFFSET"),
            "both top-level bindings must appear in the MIR body: {}",
            body.pretty()
        );
    }

    #[test]
    fn drop_flags_handle_reinitialization_after_move() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             def drop_token(t: Token) -> Int<32> { return 0; }
             def main() -> Int<32> {
                 set mut s = Token { id = 1 };
                 drop_token(move s);
                 s = Token { id = 2 };
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let s = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("s")))
            .expect("s local");
        let s = LocalId(s as u32);
        assert!(
            all_stmts(&body).any(|stmt| matches!(
                stmt,
                Statement::Drop(Place::Local(local), _) if *local == s
            )),
            "reinitialized drop local must still be dropped: {}",
            body.pretty()
        );
        assert!(body.validate().is_ok(), "{:?}", body.validate());
    }

    #[test]
    fn drop_flags_handle_conditional_move() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             def drop_token(t: Token) -> Int<32> { return 0; }
             def main() -> Int<32> {
                 let s = Token { id = 1 };
                 if 1 == 1 {
                     drop_token(move s);
                 }
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let s = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("s")))
            .expect("s local");
        let s = LocalId(s as u32);
        assert!(
            all_stmts(&body).any(|stmt| matches!(
                stmt,
                Statement::Drop(Place::Local(local), _) if *local == s
            )),
            "conditionally moved local must still drop on the non-moved path: {}",
            body.pretty()
        );
        assert!(body.validate().is_ok(), "{:?}", body.validate());
    }

    #[test]
    fn field_drop_flags_handle_conditional_field_move() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             type Pair = struct { first: Token, second: Token }
             def drop_token(t: Token) -> Int<32> { return 0; }
             def main() -> Int<32> {
                 let p = Pair { first = Token { id = 1 }, second = Token { id = 2 } };
                 if 1 == 1 {
                     drop_token(move p.first);
                 }
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let p = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("p")))
            .expect("aggregate local");
        let p = LocalId(p as u32);
        let field_drops: Vec<Symbol> = all_stmts(&body)
            .filter_map(|stmt| match stmt {
                Statement::Drop(Place::Field(base, field, _), _) => match base.as_ref() {
                    Place::Local(local) if *local == p => Some(*field),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert!(
            field_drops.contains(&Symbol::intern("first"))
                && field_drops.contains(&Symbol::intern("second")),
            "both fields need runtime-guarded drops after a conditional move: {}",
            body.pretty()
        );
        assert!(
            body.blocks
                .iter()
                .filter(|block| matches!(block.terminator, Terminator::Branch { .. }))
                .count()
                >= 3,
            "conditional field move must produce guarded drop branches: {}",
            body.pretty()
        );
        assert!(body.validate().is_ok(), "{:?}", body.validate());
    }

    #[test]
    fn drop_impl_elaborates_parameter_drops() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             def main(t: Token) -> Int<32> {
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let param = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("t")))
            .expect("parameter local must exist");
        let param = LocalId(param as u32);
        assert!(
            all_stmts(&body).any(|stmt| matches!(
                stmt,
                Statement::Drop(Place::Local(local), _) if *local == param
            )),
            "function parameter must drop on exit: {}",
            body.pretty()
        );
    }

    #[test]
    fn drop_impl_expands_field_drops_for_field_only_aggregates() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             type Pair = struct { first: Token, second: Token }
             def main() -> Int<32> {
                 let p = Pair { first = Token { id = 1 }, second = Token { id = 2 } };
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let p = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("p")))
            .expect("aggregate local must exist");
        let p = LocalId(p as u32);
        let fields: Vec<Symbol> = all_stmts(&body)
            .filter_map(|stmt| match stmt {
                Statement::Drop(Place::Field(base, field, _), _)
                    if matches!(base.as_ref(), Place::Local(local) if *local == p) =>
                {
                    Some(*field)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            fields,
            vec![Symbol::intern("first"), Symbol::intern("second")],
            "field-only aggregate drops its fields in declaration order: {}",
            body.pretty()
        );
    }

    #[test]
    fn drop_impl_moves_bound_pattern_fields_and_drops_remaining_fields() {
        let body = lower_main(
            "type Token = struct { id: Int<32> }
             impl Drop for Token { def drop(&mut self) { } }
             def main() -> Int<32> {
                 let (a, _) = (Token { id = 1 }, Token { id = 2 });
                 return 0;
             }",
        );
        assert!(!has_unsupported(&body), "{}", body.pretty());
        let a = body
            .locals
            .iter()
            .position(|decl| decl.name.is_some_and(|name| name.eq_str("a")))
            .expect("pattern binding local must exist");
        let a = LocalId(a as u32);
        let whole_drops: Vec<LocalId> = all_stmts(&body)
            .filter_map(|stmt| match stmt {
                Statement::Drop(Place::Local(local), _) => Some(*local),
                _ => None,
            })
            .collect();
        assert!(
            whole_drops.contains(&a),
            "bound pattern local must drop: {}",
            body.pretty()
        );
        let field_drops: Vec<(LocalId, Symbol)> = all_stmts(&body)
            .filter_map(|stmt| match stmt {
                Statement::Drop(Place::Field(base, field, _), _) => match base.as_ref() {
                    Place::Local(local) => Some((*local, *field)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            field_drops.len(),
            1,
            "only the wildcarded tuple field remains to drop: {}",
            body.pretty()
        );
        assert_eq!(field_drops[0].1, Symbol::intern("1"));
        assert!(
            !field_drops.iter().any(|(_, field)| *field == Symbol::intern("0")),
            "the moved bound field must not drop twice: {}",
            body.pretty()
        );
    }

    #[test]
    fn cleanup_error_precedence_honors_overrides() {
        let preserve = lower_main(
            "type E = enum { CleanupFail }
             def fail_cleanup() -> Result<(), E> { leave with E::CleanupFail; return Result::Ok(()); }
             def main() -> Result<Int<32>, E> {
                 scope_cleanup @c propagates {
                     let _ = fail_cleanup()?;
                 }
                 return Result::Ok(1);
             }",
        );
        assert!(!has_unsupported(&preserve), "{}", preserve.pretty());
        assert!(
            preserve.pretty().contains("cleanup error discarded"),
            "non-overrides cleanup failure must preserve the original error: {}",
            preserve.pretty()
        );
        assert!(preserve.blocks.iter().any(|block| matches!(
            block.terminator,
            Terminator::LeaveWith(Some(_))
        )));

        let override_body = lower_main(
            "type E = enum { CleanupFail }
             def fail_cleanup() -> Result<(), E> { leave with E::CleanupFail; return Result::Ok(()); }
             def main() -> Result<Int<32>, E> {
                 scope_cleanup @c propagates overrides {
                     let _ = fail_cleanup()?;
                 }
                 return Result::Ok(1);
             }",
        );
        assert!(!has_unsupported(&override_body), "{}", override_body.pretty());
        assert!(
            !override_body.pretty().contains("cleanup error discarded"),
            "overrides cleanup failure must replace the original error: {}",
            override_body.pretty()
        );
    }

    #[test]
    fn missing_from_error_conversion_is_rejected() {
        let result = crate::hir::checker::tests::check_source(
            "type Src = enum { Bad }
             type Dst = enum { Wrapped }
             def dangerous() -> Result<Int<32>, Src> {
                 if true { leave with Src::Bad; }
                 return Result::Ok(1);
             }
             def main() -> Result<Int<32>, Dst> {
                 let x = dangerous()?;
                 return Result::Ok(x);
             }",
        );
        assert!(
            result.is_err(),
            "propagation across unrelated error types must require a From impl"
        );
    }

    #[test]
    fn scope_cleanup_and_finally_execute_on_exit_paths() {
        let expression_return = lower_main(
            "def main() -> Int<32> {
                 set mut x = 5;
                 set y = match 0 {
                     1 => { return x; },
                     _ => { 0 }
                 };
                 return y;
             } finally { x = 6; }",
        );
        assert!(
            !has_unsupported(&expression_return),
            "{}",
            expression_return.pretty()
        );
        assert!(
            all_stmts(&expression_return).any(|stmt| matches!(
                stmt,
                Statement::Assign(
                    _,
                    Rvalue::Use(Operand::Const(MirConst::Int(6))),
                    _
                )
            )),
            "expression-position return must run finally cleanup: {}",
            expression_return.pretty()
        );

        let cleanup = lower_main(
            "def main() -> Int<32> {
                 set mut x = 0;
                 scope_cleanup @c { x = 1; }
                 trigger @c;
                 return x;
             }",
        );
        assert!(!has_unsupported(&cleanup), "{}", cleanup.pretty());
        assert!(all_stmts(&cleanup).any(|stmt| matches!(
            stmt,
            Statement::Assign(_, Rvalue::Use(Operand::Const(MirConst::Int(1))), _)
        )));

        let finally_body = lower_main(
            "def main() -> Int<32> {
                 set mut x = 5;
                 return x;
             } finally { x = 6; }",
        );
        assert!(!has_unsupported(&finally_body), "{}", finally_body.pretty());
        assert!(all_stmts(&finally_body).any(|stmt| matches!(
            stmt,
            Statement::Assign(
                _,
                Rvalue::Use(Operand::Const(MirConst::Int(6))),
                _
            )
        )));

        let finally_pattern = lower_main(
            "def main() -> Int<32> {
                 let (a, b) = (5, 6);
                 return a;
             } finally { let c = b; }",
        );
        assert!(
            !has_unsupported(&finally_pattern),
            "finally must resolve top-level pattern bindings: {}",
            finally_pattern.pretty()
        );
    }
}
