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
            if deferred.kind == super::DeferredKind::Closure && deferred.body.arg_count != deferred.params.len() {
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
            deferred.body.validate()?;
        }

        self.validate_reachability()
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
            Rvalue::Closure { deferred, captures } | Rvalue::Task { deferred, captures } => {
                if deferred.0 as usize >= self.deferred.len() {
                    return Err(MirValidationError::in_block(
                        block,
                        format!(
                            "deferred body {} is out of range ({} deferred)",
                            deferred.0,
                            self.deferred.len()
                        ),
                    ));
                }
                for capture in captures {
                    self.validate_operand(block, capture)?;
                }
                Ok(())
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
                let (arms, fallback) = match targets {
                    SwitchTarget::Int(arms, fallback) => {
                        for (_, target) in arms {
                            self.validate_target(block, *target)?;
                        }
                        (arms.len(), *fallback)
                    }
                    SwitchTarget::Enum(arms, fallback) => {
                        for (_, target) in arms {
                            self.validate_target(block, *target)?;
                        }
                        (arms.len(), *fallback)
                    }
                };
                let _ = arms;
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
}
