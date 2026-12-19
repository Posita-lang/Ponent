//! Debug pretty-printing for MIR bodies (`ponent mir <file>` output).
//!
//! Shape mirrors rustc's `--emit=mir` dump: one function header, one block
//! per `bbN`, statements indented, terminator suffixed.

use super::{
    BorrowKind, Callee, MirBody, Operand, Place, Rvalue, Statement, SwitchTarget, Terminator,
};
use crate::symbol::Symbol;
use swrite::{SWrite, swriteln};

impl MirBody {
    pub fn pretty(&self) -> String {
        let mut out = String::new();
        swriteln!(out, "fn {}(", self.func_name);
        for (i, local) in self.locals.iter().enumerate() {
            if i < self.arg_count {
                let name = match local.name {
                    Some(n) => format!(" {}", n),
                    None => String::new(),
                };
                swriteln!(out, "    arg _{}: {:?}{}", i, local.ty, name);
            }
        }
        match self.return_ty {
            Some(ty) => swriteln!(out, ") -> {:?} {{", ty),
            None => swriteln!(out, ") -> {{"),
        }
        for (i, local) in self.locals.iter().enumerate() {
            if i >= self.arg_count {
                let kind = if local.is_temp {
                    "temp"
                } else {
                    match local.mutable {
                        true => "mut",
                        false => "let",
                    }
                };
                let name = match local.name {
                    Some(n) => format!(" {}", n),
                    None => String::new(),
                };
                swriteln!(out, "    {} _{}{}: {:?}", kind, i, name, local.ty);
            }
        }
        swriteln!(out, "}}");

        for (bi, block) in self.blocks.iter().enumerate() {
            swriteln!(out, "bb{}: {{", bi);
            for stmt in &block.stmts {
                swriteln!(out, "    {}", stmt.pretty());
            }
            swriteln!(out, "    {}", block.terminator.pretty());
            swriteln!(out, "}}");
        }
        for (di, deferred) in self.deferred.iter().enumerate() {
            swriteln!(out, "deferred#{} {:?} {{", di, deferred.kind);
            for capture in &deferred.captures {
                swriteln!(
                    out,
                    "    capture {} ({:?}) -> _{}",
                    capture.name, capture.mode, capture.local.0
                );
            }
            for param in &deferred.params {
                swriteln!(out, "    param {:?}: {:?}", param.name, param.ty);
            }
            swriteln!(out, "    entry bb{}", deferred.body.entry.0);
            swriteln!(out, "}}");
        }
        out
    }
}

impl Statement {
    pub fn pretty(&self) -> String {
        match self {
            Statement::Assign(place, rvalue, _) => format!("{} = {}", place, rvalue.pretty()),
            Statement::StorageLive(l, _) => format!("storage live _{}", l.0),
            Statement::StorageDead(l, _) => format!("storage dead _{}", l.0),
            Statement::Drop(place, _) => format!("drop {}", place),
            Statement::GhostDef(local, value, _) => {
                format!("ghost _{} = {}", local.0, value)
            }
            Statement::ComptimeBlock(ty, _) => format!("comptime {:?}", ty),
            Statement::Ghost(msg, _) => format!("ghost {}", msg),
            Statement::Unsupported(msg, _) => format!("unsupported {}", msg),
        }
    }
}

impl Place {
    pub fn pretty(&self) -> String {
        self.to_string()
    }
}

impl Rvalue {
    pub fn pretty(&self) -> String {
        match self {
            Rvalue::Use(op) => op.pretty(),
            Rvalue::Ref(place, kind) => {
                let k = match kind {
                    BorrowKind::Shared => "&",
                    BorrowKind::Mut => "&mut ",
                    BorrowKind::Ro => "&ro ",
                };
                format!("{}{}", k, place)
            }
            Rvalue::UnaryOp(op, operand) => {
                let s = match op {
                    crate::ast::UnaryOp::Neg => "-",
                    crate::ast::UnaryOp::Not => "!",
                    crate::ast::UnaryOp::BitNot => "~",
                    crate::ast::UnaryOp::Deref => "*",
                    crate::ast::UnaryOp::Ref => "&",
                    crate::ast::UnaryOp::RefMut => "&mut ",
                    crate::ast::UnaryOp::Ro => "&ro ",
                };
                format!("{}{}", s, operand.pretty())
            }
            Rvalue::BinaryOp(op, l, r) => format!("{} {} {}", l.pretty(), op_str(op), r.pretty()),
            Rvalue::Cast {
                kind,
                rounding,
                operand,
                ty,
            } => {
                let kind = match kind {
                    super::CastKind::Prim => "",
                    super::CastKind::Unsafe => "unsafe ",
                };
                match rounding {
                    Some(rounding) => format!(
                        "{}cast({:?}) {} as {:?}",
                        kind,
                        rounding,
                        operand.pretty(),
                        ty
                    ),
                    None => format!("{}cast {} as {:?}", kind, operand.pretty(), ty),
                }
            }
            Rvalue::Len(place) => format!("len({})", place),
            Rvalue::Slice {
                place, start, end, ..
            } => match end {
                Some(end) => format!(
                    "slice {}[{}..{}]",
                    place,
                    start.pretty(),
                    end.pretty()
                ),
                None => format!("slice {}[{}..]", place, start.pretty()),
            },
            Rvalue::Closure { deferred, captures } => format!(
                "closure deferred#{} captures=[{}]",
                deferred.0,
                captures
                    .iter()
                    .map(|c| c.pretty())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Rvalue::PolyBox(operand) => format!("poly_box({})", operand.pretty()),
            Rvalue::PolyUnbox(operand) => format!("poly_unbox({})", operand.pretty()),
            Rvalue::AttrAccess { base, attr } => format!("{}'{}", base, attr),
            Rvalue::ErrorConvert { operand, from, to } => format!(
                "error_convert({}): {:?} -> {:?}",
                operand.pretty(),
                from,
                to
            ),
            Rvalue::Task { deferred, captures } => format!(
                "task deferred#{} captures=[{}]",
                deferred.0,
                captures
                    .iter()
                    .map(|c| c.pretty())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Rvalue::Aggregate(kind, ops) => {
                let inner = ops
                    .iter()
                    .map(|o| o.pretty())
                    .collect::<Vec<_>>()
                    .join(", ");
                match kind {
                    super::AggregateKind::Tuple => format!("({})", inner),
                    super::AggregateKind::Array => format!("[{}]", inner),
                    super::AggregateKind::Struct(fields) => {
                        let parts: Vec<String> = fields
                            .iter()
                            .zip(ops.iter())
                            .map(|(f, o)| format!("{}: {}", f, o.pretty()))
                            .collect();
                        format!("struct {{{}}}", parts.join(", "))
                    }
                    super::AggregateKind::Enum { variant, .. } => {
                        format!("{}({})", variant, inner)
                    }
                }
            }
        }
    }
}

impl Operand {
    pub fn pretty(&self) -> String {
        self.to_string()
    }
}

impl Terminator {
    pub fn pretty(&self) -> String {
        match self {
            Terminator::Goto(b) => format!("goto bb{}", b.0),
            Terminator::Branch {
                cond,
                then_block,
                else_block,
            } => format!(
                "branch {} -> [true: bb{}, false: bb{}]",
                cond.pretty(),
                then_block.0,
                else_block.0
            ),
            Terminator::Switch { discr, targets } => {
                let arms = match targets {
                    SwitchTarget::Int(arms, _) => arms
                        .iter()
                        .map(|(v, b)| format!("{} => bb{}", v, b.0))
                        .collect::<Vec<_>>(),
                    SwitchTarget::Enum(arms, _) => arms
                        .iter()
                        .map(|(v, b)| format!("{} => bb{}", v, b.0))
                        .collect::<Vec<_>>(),
                };
                let fallback = match targets {
                    SwitchTarget::Int(_, f) | SwitchTarget::Enum(_, f) => f.0,
                };
                format!(
                    "switch {} -> [{}] otherwise bb{}",
                    discr.pretty(),
                    arms.join(", "),
                    fallback
                )
            }
            Terminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                let args_str = args
                    .iter()
                    .map(|a| a.pretty())
                    .collect::<Vec<_>>()
                    .join(", ");
                let callee_str = match callee {
                    Callee::Fn(s) => format!("{}", s),
                    Callee::Method { receiver, name } => {
                        format!("{}.{}", receiver.pretty(), name)
                    }
                    Callee::Value(value) => format!("callable({})", value.pretty()),
                    Callee::Opaque(s) => format!("opaque {}", s),
                };
                match destination {
                    Some(place) => {
                        format!("{} = {}({}) -> bb{}", place, callee_str, args_str, target.0)
                    }
                    None => format!("{}({}) -> bb{}", callee_str, args_str, target.0),
                }
            }
            Terminator::Await {
                future,
                destination,
                target,
            } => match destination {
                Some(place) => format!(
                    "{} = await {} -> bb{}",
                    place,
                    future.pretty(),
                    target.0
                ),
                None => format!("await {} -> bb{}", future.pretty(), target.0),
            },
            Terminator::Return(None) => "return".to_string(),
            Terminator::Return(Some(value)) => format!("return {}", value.pretty()),
            Terminator::LeaveWith(None) => "leave with".to_string(),
            Terminator::LeaveWith(Some(value)) => format!("leave with {}", value.pretty()),
            Terminator::Unreachable => "unreachable".to_string(),
        }
    }
}

fn op_str(op: &crate::ast::BinOp) -> &'static str {
    use crate::ast::BinOp::*;
    match op {
        Add => "+",
        Sub => "-",
        Mul => "*",
        Div => "/",
        Rem => "%",
        AddWrap => "+%",
        SubWrap => "-%",
        MulWrap => "*%",
        AddSaturate => "+?",
        SubSaturate => "-?",
        MulSaturate => "*?",
        AddTrap => "+!",
        SubTrap => "-!",
        MulTrap => "*!",
        BitAnd => "&",
        BitOr => "|",
        BitXor => "^",
        Shl => "<<",
        Shr => ">>",
        Eq => "==",
        Neq => "!=",
        Lt => "<",
        Gt => ">",
        Le => "<=",
        Ge => ">=",
        And => "&&",
        Or => "||",
    }
}

/// Convenience: render a `Symbol` (used by tests and the CLI dump).
pub fn sym_str(s: Symbol) -> String {
    format!("{}", s)
}
