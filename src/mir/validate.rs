//! Structural validation for MIR bodies.
//!
//! Validation is intentionally independent from lowering: it checks the
//! invariants every consumer may rely on without knowing HIR.  The lowering
//! calls it in debug builds, and tests call it explicitly on synthesized bodies.

use super::{
    AggregateKind, BasicBlock, BlockId, LocalId, MirBody, Operand, Place, Rvalue, Statement,
    SwitchTarget, Terminator,
};
use std::fmt;

/// A structural MIR invariant violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirValidationError {
    pub block: Option<BlockId>,
    pub message: String,
}

impl MirValidationError {
    fn in_block(block: BlockId, message: impl Into<String>) -> Self {
        Self {
            block: Some(block),
            message: message.into(),
        }
    }

    fn body(message: impl Into<String>) -> Self {
        Self {
            block: None,
            message: message.into(),
        }
    }
}

impl fmt::Display for MirValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.block {
            Some(block) => write!(f, "bb{}: {}", block.0, self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for MirValidationError {}

impl MirBody {
    /// Check local/block references, rvalue shapes, terminator targets, and
    /// reachability from `entry`.
    pub fn validate(&self) -> Result<(), MirValidationError> {
        let mut worklist: Vec<&MirBody> = vec![self];
        while let Some(body) = worklist.pop() {
            body.validate_single()?;
            for deferred in &body.deferred {
                worklist.push(&deferred.body);
            }
        }
        Ok(())
    }

    fn validate_single(&self) -> Result<(), MirValidationError> {
        if self.blocks.is_empty() {
            return Err(MirValidationError::body("function body has no blocks"));
        }
        if self.entry.0 >= self.blocks.len() {
            return Err(MirValidationError::body(format!(
                "entry block bb{} is out of range ({} blocks)",
                self.entry.0,
                self.blocks.len()
            )));
        }
        if self.arg_count > self.locals.len() {
            return Err(MirValidationError::body(format!(
                "arg_count {} exceeds local count {}",
                self.arg_count,
                self.locals.len()
            )));
        }

        for (index, block) in self.blocks.iter().enumerate() {
            let id = BlockId(index);
            self.validate_block(id, block)?;
        }

        for (index, deferred) in self.deferred.iter().enumerate() {
            if deferred.kind == super::DeferredKind::Closure
                && deferred.body.arg_count != deferred.params.len()
            {
                return Err(MirValidationError::body(format!(
                    "deferred body {index} param count {} disagrees with arg_count {}",
                    deferred.params.len(),
                    deferred.body.arg_count
                )));
            }
            for capture in &deferred.captures {
                if capture.local.index() >= deferred.body.locals.len() {
                    return Err(MirValidationError::body(format!(
                        "deferred body {index} capture `{}` names out-of-range local _{}",
                        capture.name, capture.local.0
                    )));
                }
            }
        }

        self.validate_reachability()?;
        self.validate_storage_markers()
    }

    fn validate_storage_markers(&self) -> Result<(), MirValidationError> {
        let locals = self.locals.len();
        let mut live_in: Vec<Option<Vec<bool>>> = vec![None; self.blocks.len()];
        live_in[self.entry.0] = Some(vec![false; locals]);
        let mut worklist = vec![self.entry];
        let mut queued = vec![false; self.blocks.len()];
        queued[self.entry.0] = true;
        while let Some(block) = worklist.pop() {
            queued[block.0] = false;
            let mut state = live_in[block.0].clone().unwrap();
            for stmt in &self.blocks[block.0].stmts {
                match stmt {
                    Statement::StorageLive(local, _) => state[local.0 as usize] = true,
                    Statement::StorageDead(local, _) => state[local.0 as usize] = false,
                    _ => {}
                }
            }
            for target in self.successors(block) {
                if target.0 >= self.blocks.len() {
                    continue;
                }
                let changed = match &mut live_in[target.0] {
                    Some(existing) => {
                        let mut changed = false;
                        for (slot, value) in existing.iter_mut().zip(state.iter()) {
                            if *value && !*slot {
                                *slot = true;
                                changed = true;
                            }
                        }
                        changed
                    }
                    None => {
                        live_in[target.0] = Some(state.clone());
                        true
                    }
                };
                if changed && !queued[target.0] {
                    queued[target.0] = true;
                    worklist.push(target);
                }
            }
        }

        for (index, block) in self.blocks.iter().enumerate() {
            let Some(initial) = &live_in[index] else {
                continue;
            };
            let mut state = initial.clone();
            let id = BlockId(index);
            for stmt in &block.stmts {
                match stmt {
                    Statement::StorageLive(local, _) => {
                        let slot = &mut state[local.0 as usize];
                        if *slot {
                            return Err(MirValidationError::in_block(
                                id,
                                format!("double StorageLive for local _{ }", local.0),
                            ));
                        }
                        *slot = true;
                    }
                    Statement::StorageDead(local, _) => {
                        let slot = &mut state[local.0 as usize];
                        if !*slot {
                            return Err(MirValidationError::in_block(
                                id,
                                format!("StorageDead for non-live local _{ }", local.0),
                            ));
                        }
                        *slot = false;
                    }
                    _ => {
                        let mut uses = Vec::new();
                        collect_stmt_uses(stmt, &mut uses);
                        for local in uses {
                            if !state[local.0 as usize] {
                                return Err(MirValidationError::in_block(
                                    id,
                                    format!("use of local _{ } while not storage-live", local.0),
                                ));
                            }
                        }
                    }
                }
            }
            let mut uses = Vec::new();
            collect_terminator_uses(&block.terminator, &mut uses);
            for local in uses {
                if !state[local.0 as usize] {
                    return Err(MirValidationError::in_block(
                        id,
                        format!("use of local _{ } in terminator while not storage-live", local.0),
                    ));
                }
            }
        }

        Ok(())
    }

    fn validate_block(&self, id: BlockId, block: &BasicBlock) -> Result<(), MirValidationError> {
        for stmt in &block.stmts {
            self.validate_statement(id, stmt)?;
        }
        self.validate_terminator(id, &block.terminator)
    }

    fn validate_statement(
        &self,
        block: BlockId,
        stmt: &Statement,
    ) -> Result<(), MirValidationError> {
        match stmt {
            Statement::Assign(place, rvalue, _) => {
                self.validate_place(block, place)?;
                self.validate_rvalue(block, rvalue)
            }
            Statement::StorageLive(local, _) | Statement::StorageDead(local, _) => {
                self.validate_local(block, *local)
            }
            Statement::Drop(place, _) => self.validate_place(block, place),
            Statement::GhostDef(local, value, _) => {
                self.validate_local(block, *local)?;
                self.validate_operand(block, value)
            }
            Statement::ComptimeBlock(_, _)
            | Statement::Ghost(_, _)
            | Statement::Unsupported(_, _) => Ok(()),
        }
    }

    fn validate_rvalue(&self, block: BlockId, rvalue: &Rvalue) -> Result<(), MirValidationError> {
        match rvalue {
            Rvalue::Use(operand) | Rvalue::UnaryOp(_, operand) => {
                self.validate_operand(block, operand)
            }
            Rvalue::Ref(place, _) => self.validate_place(block, place),
            Rvalue::BinaryOp(_, left, right) => {
                self.validate_operand(block, left)?;
                self.validate_operand(block, right)
            }
            Rvalue::Cast { operand, .. } => self.validate_operand(block, operand),
            Rvalue::PolyBox(operand) | Rvalue::PolyUnbox(operand) => {
                self.validate_operand(block, operand)
            }
            Rvalue::AttrAccess { base, .. } => self.validate_place(block, base),
            Rvalue::ErrorConvert { operand, .. } => self.validate_operand(block, operand),
            Rvalue::Len(place) => self.validate_place(block, place),
            Rvalue::Slice { place, start, end, .. } => {
                self.validate_place(block, place)?;
                self.validate_operand(block, start)?;
                if let Some(end) = end {
                    self.validate_operand(block, end)?;
                }
                Ok(())
            }
            Rvalue::Closure { deferred, captures } => {
                self.validate_deferred_ref(block, *deferred, captures, super::DeferredKind::Closure)
            }
            Rvalue::Task { deferred, captures } => {
                self.validate_deferred_ref(block, *deferred, captures, super::DeferredKind::Task)
            }
            Rvalue::Aggregate(kind, operands) => {
                for operand in operands {
                    self.validate_operand(block, operand)?;
                }
                match kind {
                    AggregateKind::Struct(fields) if fields.len() != operands.len() => {
                        Err(MirValidationError::in_block(
                            block,
                            format!(
                                "struct aggregate has {} field names for {} operands",
                                fields.len(),
                                operands.len()
                            ),
                        ))
                    }
                    AggregateKind::Enum {
                        variant,
                        field_count,
                    } if *field_count != operands.len() => Err(MirValidationError::in_block(
                        block,
                        format!(
                            "enum aggregate `{variant}` declares {field_count} fields for {} operands",
                            operands.len()
                        ),
                    )),
                    _ => Ok(()),
                }
            }
        }
    }

    fn validate_deferred_ref(
        &self,
        block: BlockId,
        deferred: super::DeferredId,
        captures: &[Operand],
        expected_kind: super::DeferredKind,
    ) -> Result<(), MirValidationError> {
        let Some(target) = self.deferred.get(deferred.0 as usize) else {
            return Err(MirValidationError::in_block(
                block,
                format!(
                    "deferred body {} is out of range ({} deferred)",
                    deferred.0,
                    self.deferred.len()
                ),
            ));
        };
        if target.kind != expected_kind {
            return Err(MirValidationError::in_block(
                block,
                format!(
                    "deferred body {} kind {:?} does not match rvalue kind {:?}",
                    deferred.0, target.kind, expected_kind
                ),
            ));
        }
        if captures.len() != target.captures.len() {
            return Err(MirValidationError::in_block(
                block,
                format!(
                    "deferred body {} expects {} captures, rvalue supplies {}",
                    deferred.0,
                    target.captures.len(),
                    captures.len()
                ),
            ));
        }
        for capture in captures {
            self.validate_operand(block, capture)?;
        }
        Ok(())
    }

    fn validate_terminator(
        &self,
        block: BlockId,
        terminator: &Terminator,
    ) -> Result<(), MirValidationError> {
        match terminator {
            Terminator::Goto(target) => self.validate_target(block, *target),
            Terminator::Branch {
                cond,
                then_block,
                else_block,
            } => {
                self.validate_operand(block, cond)?;
                self.validate_target(block, *then_block)?;
                self.validate_target(block, *else_block)
            }
            Terminator::Switch { discr, targets } => {
                self.validate_operand(block, discr)?;
                let fallback = match targets {
                    SwitchTarget::Int(arms, fallback) => {
                        let mut previous: Option<i128> = None;
                        for (value, target) in arms {
                            if let Some(prev) = previous
                                && *value <= prev
                            {
                                return Err(MirValidationError::in_block(
                                    block,
                                    format!(
                                        "int switch arms must be strictly increasing and unique ({} after {})",
                                        value, prev
                                    ),
                                ));
                            }
                            previous = Some(*value);
                            self.validate_target(block, *target)?;
                        }
                        *fallback
                    }
                    SwitchTarget::Enum(arms, fallback) => {
                        for (index, (variant, target)) in arms.iter().enumerate() {
                            if arms[..index].iter().any(|(seen, _)| seen == variant) {
                                return Err(MirValidationError::in_block(
                                    block,
                                    format!("duplicate enum switch variant `{variant}`"),
                                ));
                            }
                            self.validate_target(block, *target)?;
                        }
                        *fallback
                    }
                };
                self.validate_target(block, fallback)
            }
            Terminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                if let super::Callee::Method { receiver, .. } = callee {
                    self.validate_operand(block, receiver)?;
                }
                if let super::Callee::Value(value) = callee {
                    self.validate_operand(block, value)?;
                }
                for arg in args {
                    self.validate_operand(block, arg)?;
                }
                if let Some(destination) = destination {
                    self.validate_place(block, destination)?;
                }
                self.validate_target(block, *target)
            }
            Terminator::Await {
                future,
                destination,
                target,
            } => {
                self.validate_operand(block, future)?;
                if let Some(destination) = destination {
                    self.validate_place(block, destination)?;
                }
                self.validate_target(block, *target)
            }
            Terminator::Return(value) | Terminator::LeaveWith(value) => {
                if let Some(value) = value {
                    self.validate_operand(block, value)?;
                }
                Ok(())
            }
            Terminator::Unreachable => Ok(()),
        }
    }

    fn validate_target(&self, block: BlockId, target: BlockId) -> Result<(), MirValidationError> {
        if target.0 >= self.blocks.len() {
            Err(MirValidationError::in_block(
                block,
                format!(
                    "terminator targets out-of-range block bb{} ({} blocks)",
                    target.0,
                    self.blocks.len()
                ),
            ))
        } else {
            Ok(())
        }
    }

    fn validate_local(&self, block: BlockId, local: LocalId) -> Result<(), MirValidationError> {
        if local.index() >= self.locals.len() {
            Err(MirValidationError::in_block(
                block,
                format!(
                    "local _{} is out of range ({} locals)",
                    local.0,
                    self.locals.len()
                ),
            ))
        } else {
            Ok(())
        }
    }

    fn validate_operand(&self, block: BlockId, operand: &Operand) -> Result<(), MirValidationError> {
        match operand {
            Operand::Copy(place) | Operand::Move(place) => self.validate_place(block, place),
            Operand::Const(_) => Ok(()),
        }
    }

    fn validate_place(&self, block: BlockId, place: &Place) -> Result<(), MirValidationError> {
        let mut current = place;
        loop {
            match current {
                Place::Local(local) => return self.validate_local(block, *local),
                Place::Global(_) => return Ok(()),
                Place::Field(base, _, _)
                | Place::ConstIndex(base, _, _)
                | Place::Deref(base, _)
                | Place::Downcast(base, _) => current = base,
                Place::Index(base, index, _) => {
                    self.validate_local(block, *index)?;
                    current = base;
                }
            }
        }
    }

    fn validate_reachability(&self) -> Result<(), MirValidationError> {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![self.entry];
        while let Some(block) = stack.pop() {
            let Some(slot) = seen.get_mut(block.0) else {
                continue;
            };
            if *slot {
                continue;
            }
            *slot = true;
            for target in self.successors(block) {
                if target.0 < self.blocks.len() && !seen[target.0] {
                    stack.push(target);
                }
            }
        }
        if let Some((index, _)) = seen.iter().enumerate().find(|(_, reachable)| !**reachable) {
            return Err(MirValidationError::in_block(
                BlockId(index),
                "block is not reachable from entry",
            ));
        }
        Ok(())
    }
}

fn collect_place_uses(place: &Place, out: &mut Vec<LocalId>) {
    match place {
        Place::Local(local) => out.push(*local),
        Place::Global(_) => {}
        Place::Field(base, _, _)
        | Place::ConstIndex(base, _, _)
        | Place::Deref(base, _)
        | Place::Downcast(base, _) => collect_place_uses(base, out),
        Place::Index(base, index, _) => {
            collect_place_uses(base, out);
            out.push(*index);
        }
    }
}

fn collect_operand_uses(operand: &Operand, out: &mut Vec<LocalId>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_uses(place, out);
    }
}

fn collect_rvalue_uses(rvalue: &Rvalue, out: &mut Vec<LocalId>) {
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::UnaryOp(_, operand)
        | Rvalue::PolyBox(operand)
        | Rvalue::PolyUnbox(operand)
        | Rvalue::Cast { operand, .. }
        | Rvalue::ErrorConvert { operand, .. } => collect_operand_uses(operand, out),
        Rvalue::Ref(place, _) | Rvalue::Len(place) | Rvalue::AttrAccess { base: place, .. } => {
            collect_place_uses(place, out)
        }
        Rvalue::BinaryOp(_, left, right) => {
            collect_operand_uses(left, out);
            collect_operand_uses(right, out);
        }
        Rvalue::Aggregate(_, operands) => {
            for operand in operands {
                collect_operand_uses(operand, out);
            }
        }
        Rvalue::Closure { captures, .. } | Rvalue::Task { captures, .. } => {
            for capture in captures {
                collect_operand_uses(capture, out);
            }
        }
        Rvalue::Slice { place, start, end, .. } => {
            collect_place_uses(place, out);
            collect_operand_uses(start, out);
            if let Some(end) = end {
                collect_operand_uses(end, out);
            }
        }
    }
}

fn collect_stmt_uses(stmt: &Statement, out: &mut Vec<LocalId>) {
    match stmt {
        Statement::Assign(place, rvalue, _) => {
            collect_place_uses(place, out);
            collect_rvalue_uses(rvalue, out);
        }
        Statement::Drop(place, _) => collect_place_uses(place, out),
        Statement::StorageLive(..)
        | Statement::StorageDead(..)
        | Statement::GhostDef(..)
        | Statement::ComptimeBlock(..)
        | Statement::Ghost(..)
        | Statement::Unsupported(..) => {}
    }
}

fn collect_terminator_uses(terminator: &Terminator, out: &mut Vec<LocalId>) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::Branch { cond, .. } => collect_operand_uses(cond, out),
        Terminator::Switch { discr, .. } => collect_operand_uses(discr, out),
        Terminator::Return(value) => {
            if let Some(value) = value {
                collect_operand_uses(value, out);
            }
        }
        Terminator::LeaveWith(value) => {
            if let Some(value) = value {
                collect_operand_uses(value, out);
            }
        }
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            match callee {
                super::Callee::Value(operand) => collect_operand_uses(operand, out),
                super::Callee::Method { receiver, .. } => collect_operand_uses(receiver, out),
                super::Callee::Fn(_) | super::Callee::Opaque(_) => {}
            }
            for arg in args {
                collect_operand_uses(arg, out);
            }
            if let Some(destination) = destination {
                collect_place_uses(destination, out);
            }
        }
        Terminator::Await {
            future,
            destination,
            ..
        } => {
            collect_operand_uses(future, out);
            if let Some(destination) = destination {
                collect_place_uses(destination, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Span;
    use crate::hir::types::TypeId;
    use crate::symbol::Symbol;

    fn body(blocks: Vec<BasicBlock>, locals: Vec<super::super::LocalDecl>) -> MirBody {
        MirBody {
            blocks,
            locals,
            arg_count: 0,
            entry: BlockId(0),
            return_ty: None,
            func_name: Symbol::from("test"),
            deferred: Vec::new(),
        }
    }

    fn block(terminator: Terminator) -> BasicBlock {
        BasicBlock {
            stmts: Vec::new(),
            terminator,
        }
    }

    fn local(ty: TypeId, span: Span) -> super::super::LocalDecl {
        super::super::LocalDecl {
            name: None,
            ty,
            mutable: false,
            is_temp: true,
            span,
        }
    }

    #[test]
    fn minimal_body_is_valid() {
        let body = body(vec![block(Terminator::Return(None))], Vec::new());
        assert_eq!(body.validate(), Ok(()));
    }

    #[test]
    fn out_of_range_terminator_target_is_rejected() {
        let body = body(vec![block(Terminator::Goto(BlockId(3)))], Vec::new());
        let error = body.validate().unwrap_err();
        assert_eq!(error.block, Some(BlockId(0)));
        assert!(error.message.contains("out-of-range block"));
    }

    #[test]
    fn out_of_range_local_operand_is_rejected() {
        let body = body(
            vec![block(Terminator::Return(Some(Operand::Copy(
                Place::Local(LocalId(5)),
            ))))],
            Vec::new(),
        );
        let error = body.validate().unwrap_err();
        assert!(error.message.contains("local"));
    }

    #[test]
    fn unreachable_block_is_rejected() {
        let body = body(
            vec![
                block(Terminator::Return(None)),
                block(Terminator::Return(None)),
            ],
            Vec::new(),
        );
        let error = body.validate().unwrap_err();
        assert_eq!(error.block, Some(BlockId(1)));
        assert!(error.message.contains("not reachable"));
    }

    #[test]
    fn call_without_valid_continuation_is_rejected() {
        let span = Span::new(crate::ast::FileId::DUMMY, 0, 0);
        let body = body(
            vec![block(Terminator::Call {
                callee: super::super::Callee::Fn(Symbol::from("f")),
                args: Vec::new(),
                destination: None,
                target: BlockId(2),
            })],
            vec![local(TypeId::NONE, span)],
        );
        let error = body.validate().unwrap_err();
        assert!(error.message.contains("out-of-range block"));
    }

    #[test]
    fn malformed_aggregate_arity_is_rejected() {
        let span = Span::new(crate::ast::FileId::DUMMY, 0, 0);
        let mut basic = block(Terminator::Return(None));
        basic.stmts.push(Statement::Assign(
            Place::Local(LocalId(0)),
            Rvalue::Aggregate(AggregateKind::Struct(Vec::new()), vec![Operand::Const(
                super::super::MirConst::Unit,
            )]),
            span,
        ));
        let body = body(vec![basic], vec![local(TypeId::NONE, span)]);
        let error = body.validate().unwrap_err();
        assert!(error.message.contains("field names"));
    }

    #[test]
    fn int_switch_arms_must_be_strictly_increasing() {
        let body = body(
            vec![block(Terminator::Switch {
                discr: Operand::Const(super::super::MirConst::Int(0)),
                targets: super::super::SwitchTarget::Int(
                    vec![(2, BlockId(0)), (1, BlockId(0))],
                    BlockId(0),
                ),
            })],
            Vec::new(),
        );
        let error = body.validate().unwrap_err();
        assert!(error.message.contains("strictly increasing"), "{error}");
    }

    #[test]
    fn duplicate_enum_switch_variants_are_rejected() {
        let body = body(
            vec![block(Terminator::Switch {
                discr: Operand::Const(super::super::MirConst::Unit),
                targets: super::super::SwitchTarget::Enum(
                    vec![
                        (Symbol::from("A"), BlockId(0)),
                        (Symbol::from("A"), BlockId(0)),
                    ],
                    BlockId(0),
                ),
            })],
            Vec::new(),
        );
        let error = body.validate().unwrap_err();
        assert!(error.message.contains("duplicate enum switch variant"), "{error}");
    }

    #[test]
    fn closure_rvalue_must_match_deferred_kind_and_capture_count() {
        let span = Span::new(crate::ast::FileId::DUMMY, 0, 0);
        let deferred_body = body(vec![block(Terminator::Return(None))], Vec::new());
        let mut basic = block(Terminator::Return(None));
        basic.stmts.push(Statement::Assign(
            Place::Local(LocalId(0)),
            Rvalue::Closure {
                deferred: super::super::DeferredId(0),
                captures: Vec::new(),
            },
            span,
        ));
        let mut body = body(vec![basic], vec![local(TypeId::NONE, span)]);
        body.deferred.push(super::super::MirDeferred {
            kind: super::super::DeferredKind::Task,
            name: None,
            params: Vec::new(),
            captures: Vec::new(),
            body: Box::new(deferred_body),
        });
        assert!(body.validate().unwrap_err().message.contains("does not match"));
    }
}
