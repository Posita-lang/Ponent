//! Borrow Calculus (arXiv:2612.35978v1) core state machine.
//!
//! Reference: Son Ho, Guillaume Boisseau, Aymeric Fromherz,
//! "Borrow Calculus: a Sound Type System for Fine-grained Borrow Checking",
//! arXiv:2612.35978v1, DOI 10.48550/arXiv.2612.35978.
//!
//! The executable core here models:
//! - current/promised dual types for mutable borrows (`&'a mut (τ_p | τ_c)`);
//! - first-class loan types (`⌊'a kind τ_p⌋`, shared, mutable, two-phase);
//! - variant narrowing and recursive ADT fields;
//! - the forgettable-assignment judgment (`in`/`out` modes, nested loan
//!   lifetime constraints `'loan: 'outer`);
//! - an MIR lowering of borrows/assignments/variants into BC operations.
//!
//! Lifetime graph convention: an edge `(a, b)` means `a` outlives `b`
//! (`'a: 'b`, rustc notation).  The paper writes the same relation as
//! `b ≤ a` (`'a` is at least as long as `'b`).

use crate::hir::types::{TypeContext, TypeData, TypeId};
use crate::mir::{BorrowKind, LocalId, MirBody, Place, Rvalue, Statement, Terminator};
use crate::symbol::Symbol;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use crate::hir::types::lifetime::is_inference_lifetime as is_lifetime_inference;
pub use crate::hir::types::lifetime::{Lifetime as BcLifetime, LifetimeConstraints};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BcBorrowKind {
    Shared,
    Mut,
    TwoPhase { activation: BcLifetime },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcType {
    Unit,
    Literal,
    Bottom,
    Param(usize),
    Tuple(Vec<BcType>),
    Array(Box<BcType>, usize),
    Boxed(Box<BcType>),
    /// `for<'a,...> fn(params) -> ret where ...` (lifetimes carried for
    /// subtyping/coercion; constraints are validated by the caller/state).
    FnPtr {
        lifetimes: Vec<BcLifetime>,
        params: Vec<BcType>,
        ret: Box<BcType>,
    },
    /// Existentially quantified lifetime: `exists 'a, body` (BC §3.7).
    Exists {
        lifetime: BcLifetime,
        body: Box<BcType>,
    },
    Adt {
        name: Symbol,
        args: Vec<BcType>,
        /// Lifetime generic arguments (BC invariant by default; `Invariant<'a>`
        /// must be matched with flow-sensitive constraints per §3.5).
        lifetimes: Vec<BcLifetime>,
        /// `None` before pattern refinement; `Some(v)` after downcast.
        variant: Option<Symbol>,
        /// Current field types when the variant is refined.  Empty for an
        /// unrefined sum; a single-variant struct/enum may populate lazily.
        fields: Vec<(Symbol, BcType)>,
    },
    /// `&'a mut (τ_p | τ_c)`; shared and two-phase borrows use the same shape
    /// with `promised == current` for shared.
    Borrow {
        lifetime: BcLifetime,
        kind: BcBorrowKind,
        promised: Box<BcType>,
        current: Box<BcType>,
    },
    /// First-class loan: `⌊'a kind τ_p⌋`.
    Loan {
        lifetime: BcLifetime,
        kind: BcBorrowKind,
        promised: Box<BcType>,
    },
}

impl BcType {
    pub fn shared_borrow(lifetime: BcLifetime, inner: BcType) -> Self {
        let inner = Box::new(inner);
        BcType::Borrow {
            lifetime,
            kind: BcBorrowKind::Shared,
            promised: inner.clone(),
            current: inner,
        }
    }

    pub fn mut_borrow(lifetime: BcLifetime, promised: BcType, current: BcType) -> Self {
        BcType::Borrow {
            lifetime,
            kind: BcBorrowKind::Mut,
            promised: Box::new(promised),
            current: Box::new(current),
        }
    }

    pub fn shared_loan(lifetime: BcLifetime, promised: BcType) -> Self {
        BcType::Loan {
            lifetime,
            kind: BcBorrowKind::Shared,
            promised: Box::new(promised),
        }
    }

    pub fn mut_loan(lifetime: BcLifetime, promised: BcType) -> Self {
        BcType::Loan {
            lifetime,
            kind: BcBorrowKind::Mut,
            promised: Box::new(promised),
        }
    }

    pub fn boxed(inner: BcType) -> Self {
        BcType::Boxed(Box::new(inner))
    }

    pub fn fn_ptr(
        lifetimes: Vec<BcLifetime>,
        params: Vec<BcType>,
        ret: BcType,
    ) -> Self {
        BcType::FnPtr {
            lifetimes,
            params,
            ret: Box::new(ret),
        }
    }

    pub fn exists(lifetime: BcLifetime, body: BcType) -> Self {
        BcType::Exists {
            lifetime,
            body: Box::new(body),
        }
    }

    pub fn substitutions_are_names(&self) -> bool {
        true
    }

    /// Replace one lifetime name throughout the type.  Used to open
    /// existential lifetimes with a fresh lifetime (BC §3.7).
    pub fn subst_lifetime(&self, from: BcLifetime, to: BcLifetime) -> BcType {
        match self {
            BcType::Borrow {
                lifetime,
                kind,
                promised,
                current,
            } => BcType::Borrow {
                lifetime: if *lifetime == from { to } else { *lifetime },
                kind: *kind,
                promised: Box::new(promised.subst_lifetime(from, to)),
                current: Box::new(current.subst_lifetime(from, to)),
            },
            BcType::Loan {
                lifetime,
                kind,
                promised,
            } => BcType::Loan {
                lifetime: if *lifetime == from { to } else { *lifetime },
                kind: *kind,
                promised: Box::new(promised.subst_lifetime(from, to)),
            },
            BcType::FnPtr {
                lifetimes,
                params,
                ret,
            } => BcType::FnPtr {
                lifetimes: lifetimes
                    .iter()
                    .map(|l| if *l == from { to } else { *l })
                    .collect(),
                params: params.iter().map(|p| p.subst_lifetime(from, to)).collect(),
                ret: Box::new(ret.subst_lifetime(from, to)),
            },
            BcType::Exists { lifetime, body } => BcType::Exists {
                lifetime: if *lifetime == from { to } else { *lifetime },
                body: Box::new(body.subst_lifetime(from, to)),
            },
            BcType::Tuple(es) => BcType::Tuple(
                es.iter().map(|e| e.subst_lifetime(from, to)).collect(),
            ),
            BcType::Array(e, n) => BcType::Array(Box::new(e.subst_lifetime(from, to)), *n),
            BcType::Boxed(e) => BcType::Boxed(Box::new(e.subst_lifetime(from, to))),
            BcType::Adt {
                name,
                args,
                lifetimes,
                variant,
                fields,
            } => BcType::Adt {
                name: *name,
                args: args.iter().map(|a| a.subst_lifetime(from, to)).collect(),
                lifetimes: lifetimes
                    .iter()
                    .map(|l| if *l == from { to } else { *l })
                    .collect(),
                variant: *variant,
                fields: fields
                    .iter()
                    .map(|(f, t)| (*f, t.subst_lifetime(from, to)))
                    .collect(),
            },
            other => other.clone(),
        }
    }

    /// Open an existential lifetime with a fresh lifetime (BC §3.7).
    pub fn open_exists(&self, fresh: BcLifetime) -> Option<BcType> {
        match self {
            BcType::Exists { lifetime, body } => {
                Some(body.subst_lifetime(*lifetime, fresh))
            }
            _ => None,
        }
    }

    pub fn adt(name: &str, args: Vec<BcType>) -> Self {
        BcType::Adt {
            name: Symbol::intern(name),
            args,
            lifetimes: Vec::new(),
            variant: None,
            fields: Vec::new(),
        }
    }

    pub fn substitute(&self, args: &[BcType]) -> BcType {
        match self {
            BcType::Param(i) => args.get(*i).cloned().unwrap_or_else(|| self.clone()),
            BcType::Tuple(elems) => {
                BcType::Tuple(elems.iter().map(|e| e.substitute(args)).collect())
            }
            BcType::Array(elem, n) => BcType::Array(Box::new(elem.substitute(args)), *n),
            BcType::Boxed(inner) => BcType::Boxed(Box::new(inner.substitute(args))),
            BcType::FnPtr {
                lifetimes,
                params,
                ret,
            } => BcType::FnPtr {
                lifetimes: lifetimes.clone(),
                params: params.iter().map(|p| p.substitute(args)).collect(),
                ret: Box::new(ret.substitute(args)),
            },
            BcType::Exists { lifetime, body } => BcType::Exists {
                lifetime: *lifetime,
                body: Box::new(body.substitute(args)),
            },
            BcType::Adt {
                name,
                args: inner_args,
                lifetimes,
                variant,
                fields,
            } => BcType::Adt {
                name: *name,
                args: inner_args.iter().map(|a| a.substitute(args)).collect(),
                lifetimes: lifetimes.clone(),
                variant: *variant,
                fields: fields
                    .iter()
                    .map(|(f, ty)| (*f, ty.substitute(args)))
                    .collect(),
            },
            BcType::Borrow {
                lifetime,
                kind,
                promised,
                current,
            } => BcType::Borrow {
                lifetime: *lifetime,
                kind: *kind,
                promised: Box::new(promised.substitute(args)),
                current: Box::new(current.substitute(args)),
            },
            BcType::Loan {
                lifetime,
                kind,
                promised,
            } => BcType::Loan {
                lifetime: *lifetime,
                kind: *kind,
                promised: Box::new(promised.substitute(args)),
            },
            BcType::Unit | BcType::Literal | BcType::Bottom => self.clone(),
        }
    }

    pub fn contains_loan(&self) -> bool {
        match self {
            BcType::Loan { .. } => true,
            BcType::Borrow {
                promised, current, ..
            } => promised.contains_loan() || current.contains_loan(),
            BcType::Tuple(es) => es.iter().any(BcType::contains_loan),
            BcType::Array(e, _) | BcType::Boxed(e) => e.contains_loan(),
            BcType::FnPtr { params, ret, .. } => {
                params.iter().any(BcType::contains_loan) || ret.contains_loan()
            }
            BcType::Exists { body, .. } => body.contains_loan(),
            BcType::Adt { args, fields, .. } => {
                args.iter().any(BcType::contains_loan)
                    || fields.iter().any(|(_, t)| t.contains_loan())
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BcVariantDef {
    pub name: Symbol,
    pub fields: Vec<(Symbol, BcType)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BcAdtDef {
    pub name: Symbol,
    pub variants: Vec<BcVariantDef>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BcProjection {
    Deref,
    Field(Symbol),
    Downcast(Symbol),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BcPlace {
    pub root: Symbol,
    pub projections: Vec<BcProjection>,
}

impl BcPlace {
    pub fn new(root: Symbol) -> Self {
        BcPlace {
            root,
            projections: Vec::new(),
        }
    }

    pub fn deref(mut self) -> Self {
        self.projections.push(BcProjection::Deref);
        self
    }

    pub fn field(mut self, field: Symbol) -> Self {
        self.projections.push(BcProjection::Field(field));
        self
    }

    pub fn downcast(mut self, variant: Symbol) -> Self {
        self.projections.push(BcProjection::Downcast(variant));
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcError {
    MissingLocal(Symbol),
    MissingAdt(Symbol),
    MissingVariant { adt: Symbol, variant: Symbol },
    MissingField { field: Symbol },
    TypeMismatch(String),
    CannotDeref(BcType),
    CannotAssignToLoan { place: BcPlace },
    NotForgettable { place: BcPlace, reason: String },
}

impl fmt::Display for BcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BcError::MissingLocal(v) => write!(f, "missing local {v}"),
            BcError::MissingAdt(a) => write!(f, "missing ADT {a}"),
            BcError::MissingVariant { adt, variant } => {
                write!(f, "missing variant {variant} in {adt}")
            }
            BcError::MissingField { field } => write!(f, "missing field {field}"),
            BcError::TypeMismatch(msg) => write!(f, "type mismatch: {msg}"),
            BcError::CannotDeref(ty) => write!(f, "cannot dereference {ty:?}"),
            BcError::CannotAssignToLoan { place } => {
                write!(f, "cannot assign to active loan place {place:?}")
            }
            BcError::NotForgettable { place, reason } => {
                write!(f, "place {place:?} is not forgettable: {reason}")
            }
        }
    }
}

impl std::error::Error for BcError {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BcState {
    pub locals: BTreeMap<Symbol, BcType>,
    pub constraints: LifetimeConstraints,
    pub adts: BTreeMap<Symbol, BcAdtDef>,
}

impl BcState {
    pub fn define_adt(&mut self, def: BcAdtDef) {
        self.adts.insert(def.name, def);
    }

    pub fn set_local(&mut self, name: Symbol, ty: BcType) {
        self.locals.insert(name, ty);
    }

    pub fn local(&self, name: Symbol) -> Option<&BcType> {
        self.locals.get(&name)
    }

    pub fn variant_fields(
        &self,
        name: Symbol,
        args: &[BcType],
        variant: Symbol,
    ) -> Result<Vec<(Symbol, BcType)>, BcError> {
        let def = self.adts.get(&name).ok_or(BcError::MissingAdt(name))?;
        let vdef = def
            .variants
            .iter()
            .find(|v| v.name == variant)
            .ok_or(BcError::MissingVariant { adt: name, variant })?;
        Ok(vdef
            .fields
            .iter()
            .map(|(f, ty)| (*f, ty.substitute(args)))
            .collect())
    }

    fn narrow_adt(
        &self,
        name: Symbol,
        args: &[BcType],
        lifetimes: &[BcLifetime],
        variant: Symbol,
    ) -> Result<BcType, BcError> {
        let fields = self.variant_fields(name, args, variant)?;
        Ok(BcType::Adt {
            name,
            args: args.to_vec(),
            lifetimes: lifetimes.to_vec(),
            variant: Some(variant),
            fields,
        })
    }

    /// Refine a place's ADT current type to the given variant, populating its
    /// substituted current field types.
    pub fn downcast_place(&mut self, place: &BcPlace, variant: Symbol) -> Result<(), BcError> {
        let narrowed = match self.place_type(place)? {
            BcType::Adt {
                name,
                args,
                lifetimes,
                variant: existing,
                ..
            } => {
                if let Some(old) = existing {
                    if old != variant {
                        return Err(BcError::MissingVariant { adt: name, variant });
                    }
                    self.place_type(place)?
                } else {
                    self.narrow_adt(name, &args, &lifetimes, variant)?
                }
            }
            other => {
                return Err(BcError::TypeMismatch(format!(
                    "downcast on non-ADT {other:?}"
                )))
            }
        };
        if place.projections.is_empty() {
            self.locals.insert(place.root, narrowed);
            return Ok(());
        }
        let proj_last = place.projections.last().cloned().unwrap_or(BcProjection::Deref);
        let _ = proj_last;
        let parent_place = BcPlace {
            root: place.root,
            projections: place.projections[..place.projections.len() - 1].to_vec(),
        };
        let _ = parent_place;
        self.replace_nested(&place.root.clone(), &place.projections, narrowed)
    }

    fn replace_nested(
        &mut self,
        root: &Symbol,
        projections: &[BcProjection],
        new_ty: BcType,
    ) -> Result<(), BcError> {
        let root_ty = self
            .locals
            .get(root)
            .cloned()
            .ok_or(BcError::MissingLocal(*root))?;
        let updated = self.rebuild_update(root_ty, projections, new_ty)?;
        self.locals.insert(*root, updated);
        Ok(())
    }

    fn rebuild_update(
        &self,
        ty: BcType,
        projections: &[BcProjection],
        new_ty: BcType,
    ) -> Result<BcType, BcError> {
        let Some((proj, rest)) = projections.split_first() else {
            return Ok(new_ty);
        };
        match proj {
            BcProjection::Deref => match ty {
                BcType::Borrow {
                    lifetime,
                    kind,
                    promised,
                    current,
                } => {
                    let current = self.rebuild_update(*current, rest, new_ty)?;
                    Ok(BcType::Borrow {
                        lifetime,
                        kind,
                        promised,
                        current: Box::new(current),
                    })
                }
                BcType::Boxed(inner) => {
                    let inner = self.rebuild_update(*inner, rest, new_ty)?;
                    Ok(BcType::Boxed(Box::new(inner)))
                }
                BcType::Loan { .. } if rest.is_empty() => {
                    Err(BcError::CannotAssignToLoan {
                        place: BcPlace {
                            root: Symbol::intern("<nested>"),
                            projections: projections.to_vec(),
                        },
                    })
                }
                other => Err(BcError::CannotDeref(other)),
            },
            BcProjection::Downcast(variant) => match ty {
                BcType::Adt {
                    name,
                    args,
                    lifetimes,
                    ..
                } => {
                    let narrowed =
                        self.narrow_adt(name, &args, &lifetimes, *variant)?;
                    if rest.is_empty() {
                        Ok(narrowed)
                    } else {
                        self.rebuild_update(narrowed, rest, new_ty)
                    }
                }
                other => Err(BcError::TypeMismatch(format!(
                    "downcast on non-ADT {other:?}"
                ))),
            },
            BcProjection::Field(field) => match ty {
                BcType::Tuple(mut elems) => {
                    let idx: usize = field
                        .as_str()
                        .parse()
                        .map_err(|_| BcError::MissingField { field: *field })?;
                    let elem = elems
                        .get_mut(idx)
                        .ok_or(BcError::MissingField { field: *field })?;
                    *elem = self.rebuild_update(elem.clone(), rest, new_ty)?;
                    Ok(BcType::Tuple(elems))
                }
                BcType::Adt {
                    name,
                    args,
                    lifetimes,
                    variant,
                    mut fields,
                } => {
                    if fields.is_empty() {
                        if let Some(v) = variant {
                            fields = self.variant_fields(name, &args, v)?;
                        } else {
                            return Err(BcError::TypeMismatch(format!(
                                "field update on unrefined ADT {name}"
                            )));
                        }
                    }
                    let Some((_, fty)) = fields.iter_mut().find(|(f, _)| f == field) else {
                        return Err(BcError::MissingField { field: *field });
                    };
                    *fty = self.rebuild_update(fty.clone(), rest, new_ty)?;
                    Ok(BcType::Adt {
                        name,
                        args,
                        lifetimes,
                        variant,
                        fields,
                    })
                }
                other => Err(BcError::TypeMismatch(format!(
                    "field update {field} on non-ADT {other:?}"
                ))),
            },
        }
    }

    pub fn place_type(&self, place: &BcPlace) -> Result<BcType, BcError> {
        let mut cur = self
            .locals
            .get(&place.root)
            .cloned()
            .ok_or(BcError::MissingLocal(place.root))?;
        for proj in &place.projections {
            cur = match proj {
                BcProjection::Deref => match &cur {
                    BcType::Borrow { current, .. } => (**current).clone(),
                    BcType::Boxed(inner) => (**inner).clone(),
                    other => return Err(BcError::CannotDeref(other.clone())),
                },
                BcProjection::Downcast(variant) => match &cur {
                    BcType::Adt {
                        name,
                        args,
                        lifetimes,
                        variant: existing,
                        ..
                    } => {
                        if existing.is_none() {
                            self.narrow_adt(*name, args, lifetimes, *variant)?
                        } else if existing == &Some(*variant) {
                            cur.clone()
                        } else {
                            return Err(BcError::MissingVariant {
                                adt: *name,
                                variant: *variant,
                            });
                        }
                    }
                    other => {
                        return Err(BcError::TypeMismatch(format!(
                            "downcast on non-ADT {other:?}"
                        )))
                    }
                },
                BcProjection::Field(field) => match &cur {
                    BcType::Tuple(elems) => {
                        let idx: usize = field
                            .as_str()
                            .parse()
                            .map_err(|_| BcError::MissingField { field: *field })?;
                        elems
                            .get(idx)
                            .cloned()
                            .ok_or(BcError::MissingField { field: *field })?
                    }
                    BcType::Adt {
                        name,
                        args,
                        variant,
                        fields,
                        ..
                    } => {
                        let fields = if fields.is_empty() {
                            match variant {
                                Some(v) => self.variant_fields(*name, args, *v)?,
                                None => {
                                    return Err(BcError::TypeMismatch(format!(
                                        "field {field} on unrefined ADT {name}"
                                    )))
                                }
                            }
                        } else {
                            fields.clone()
                        };
                        fields
                            .into_iter()
                            .find(|(f, _)| f == field)
                            .map(|(_, ty)| ty)
                            .ok_or(BcError::MissingField { field: *field })?
                    }
                    other => {
                        return Err(BcError::TypeMismatch(format!(
                            "field {field} on non-ADT {other:?}"
                        )))
                    }
                },
            };
        }
        Ok(cur)
    }

    /// Narrow a place to a variant using explicit field types (used by the
    /// HIR fallback, where match patterns carry resolved binder types even
    /// when the ADT registry does not record enum variant shapes).
    pub fn set_place_variant_fields(
        &mut self,
        place: &BcPlace,
        variant: Symbol,
        fields: Vec<(Symbol, BcType)>,
    ) -> Result<(), BcError> {
        let ty = self.place_type(place)?;
        match ty {
            BcType::Adt {
                name,
                args,
                lifetimes,
                ..
            } => {
                let refined = BcType::Adt {
                    name,
                    args,
                    lifetimes,
                    variant: Some(variant),
                    fields,
                };
                self.update_place(place, refined)
            }
            other => Err(BcError::TypeMismatch(format!(
                "variant narrow on non-ADT {other:?}"
            ))),
        }
    }

    pub fn update_place(&mut self, place: &BcPlace, new_ty: BcType) -> Result<(), BcError> {
        self.replace_nested(&place.root, &place.projections, new_ty)
    }

    /// Borrow a place, replacing its current type with the corresponding
    /// first-class loan and returning the borrow type.  `loan_lifetime` is
    /// the loan lifetime α; `borrow_lifetime` is the shorter borrow lifetime
    /// β (`α: β` is added when they differ, the paper's β ≤ α).
    pub fn borrow(
        &mut self,
        place: &BcPlace,
        borrow_lifetime: BcLifetime,
        loan_lifetime: BcLifetime,
        kind: BcBorrowKind,
        promised: Option<BcType>,
    ) -> Result<BcType, BcError> {
        let current = self.place_type(place)?;
        if matches!(current, BcType::Loan { .. }) {
            return Err(BcError::CannotAssignToLoan { place: place.clone() });
        }
        let promised = promised.unwrap_or_else(|| current.clone());
        let result = match kind {
            BcBorrowKind::Shared => BcType::shared_borrow(borrow_lifetime, promised.clone()),
            BcBorrowKind::Mut => {
                BcType::mut_borrow(borrow_lifetime, promised.clone(), current)
            }
            BcBorrowKind::TwoPhase { activation } => BcType::Borrow {
                lifetime: borrow_lifetime,
                kind: BcBorrowKind::TwoPhase { activation },
                promised: Box::new(promised.clone()),
                current: Box::new(current),
            },
        };
        let loan = BcType::Loan {
            lifetime: loan_lifetime,
            kind,
            promised: Box::new(promised),
        };
        self.update_place(place, loan)?;
        if loan_lifetime != borrow_lifetime {
            self.constraints.add(loan_lifetime, borrow_lifetime);
        }
        Ok(result)
    }

    /// Is a type forgettable in the given mode?  When `dead` is the lifetime
    /// of an enclosing borrow being terminated, nested loans must end before
    /// it: each such loan contributes `loan_lifetime: dead` to `new_edges`.
    pub fn check_forgettable(
        &self,
        ty: &BcType,
        mode: ForgettableMode,
        dead: Option<BcLifetime>,
        new_edges: &mut Vec<(BcLifetime, BcLifetime)>,
    ) -> Result<(), String> {
        match ty {
            BcType::Unit | BcType::Literal | BcType::Bottom => Ok(()),
            BcType::Param(_) => Ok(()),
            BcType::Tuple(es) => {
                for e in es {
                    self.check_forgettable(e, mode, dead, new_edges)?;
                }
                Ok(())
            }
            BcType::Array(e, _) | BcType::Boxed(e) => {
                self.check_forgettable(e, mode, dead, new_edges)
            }
            BcType::FnPtr { params, ret, .. } => {
                for p in params {
                    self.check_forgettable(p, mode, dead, new_edges)?;
                }
                self.check_forgettable(ret, mode, dead, new_edges)
            }
            BcType::Exists { body, .. } => {
                self.check_forgettable(body, mode, dead, new_edges)
            }
            BcType::Adt { fields, args, .. } => {
                for (_, f) in fields {
                    self.check_forgettable(f, mode, dead, new_edges)?;
                }
                for a in args {
                    self.check_forgettable(a, mode, dead, new_edges)?;
                }
                Ok(())
            }
            BcType::Loan { lifetime, kind, .. } => {
                if mode == ForgettableMode::In {
                    // Forget-MutLoan: a loan behind a borrow indirection can
                    // be forgotten, but must end before the enclosing borrow.
                    if matches!(kind, BcBorrowKind::Mut | BcBorrowKind::TwoPhase { .. })
                        && let Some(outer) = dead
                    {
                        new_edges.push((outer, *lifetime));
                    }
                    Ok(())
                } else {
                    Err("active loan cannot be forgotten in out mode".to_string())
                }
            }
            BcType::Borrow {
                lifetime,
                kind,
                promised,
                current,
            } => {
                // The current type must be compatible with the promise once
                // the borrow lifetime ends; recursively check current with
                // mode=in so nested loans can be forgotten with constraints.
                if matches!(kind, BcBorrowKind::Mut | BcBorrowKind::TwoPhase { .. }) {
                    let before = new_edges.len();
                    self.check_forgettable(current, ForgettableMode::In, Some(*lifetime), new_edges)?;
                    let _ = before;
                    // Structural compatibility: promised and current must have
                    // matching shape; exact subtype checking is approximated by
                    // a structural compatibility check here.
                    if !self.compatible(promised, current) {
                        return Err(format!(
                            "current type {current:?} does not match promised type {promised:?}"
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Check that assigning `new_ty` to `place` is legal (forgettable current
    /// type), commit the assignment, and return the newly added lifetime
    /// constraints.
    pub fn assign(
        &mut self,
        place: &BcPlace,
        new_ty: BcType,
    ) -> Result<Vec<(BcLifetime, BcLifetime)>, BcError> {
        let current = self.place_type(place)?;
        if matches!(
            current,
            BcType::Loan { .. }
        ) {
            return Err(BcError::CannotAssignToLoan {
                place: place.clone(),
            });
        }
        let mut new_edges = Vec::new();
        self.check_forgettable(&current, ForgettableMode::Out, None, &mut new_edges)
            .map_err(|reason| BcError::NotForgettable {
                place: place.clone(),
                reason,
            })?;
        // Verify promised/current subtype constraints generated by the check:
        // edges are added after the check succeeds.
        for &(a, b) in &new_edges {
            self.constraints.add(a, b);
        }
        self.update_place(place, new_ty)?;
        Ok(new_edges)
    }

    /// Compatibility (BC paper A.4) is looser than subtyping: loans are
    /// compatible with their promised type and lifetimes do not constrain
    /// compatibility.  Subtyping is checked as a fallback for ordered rules.
    pub fn compatible(&self, a: &BcType, b: &BcType) -> bool {
        types_compatible(a, b) || self.is_subtype(a, b) || self.is_subtype(b, a)
    }

    pub fn is_subtype(&self, sub: &BcType, sup: &BcType) -> bool {
        self.is_subtype_at(sub, sup, 0)
    }

    fn is_subtype_at(&self, sub: &BcType, sup: &BcType, depth: usize) -> bool {
        if depth > 64 {
            return sub == sup;
        }
        if sub == sup {
            return true;
        }
        match (sub, sup) {
            (BcType::Unit, BcType::Unit)
            | (BcType::Literal, BcType::Literal) => true,
            (BcType::Bottom, _) => true,
            (BcType::Param(_), _) | (_, BcType::Param(_)) => true,
            (BcType::Tuple(xs), BcType::Tuple(ys)) => {
                xs.len() == ys.len()
                    && xs
                        .iter()
                        .zip(ys)
                        .all(|(x, y)| self.is_subtype_at(x, y, depth + 1))
            }
            (BcType::Array(x, _), BcType::Array(y, _))
            | (BcType::Boxed(x), BcType::Boxed(y)) => {
                self.is_subtype_at(x, y, depth + 1)
            }
            (
                BcType::Adt {
                    name: n1,
                    args: a1,
                    lifetimes: l1,
                    ..
                },
                BcType::Adt {
                    name: n2,
                    args: a2,
                    lifetimes: l2,
                    ..
                },
            ) => {
                n1 == n2
                    && a1.len() == a2.len()
                    && l1.len() == l2.len()
                    && l1.iter().zip(l2).all(|(x, y)| {
                        self.constraints.reaches(*x, *y)
                            && self.constraints.reaches(*y, *x)
                    })
                    && a1
                        .iter()
                        .zip(a2)
                        .all(|(x, y)| self.is_subtype_at(x, y, depth + 1))
            }
            (
                BcType::Borrow {
                    lifetime: a,
                    kind: ka,
                    promised: pa,
                    current: ca,
                },
                BcType::Borrow {
                    lifetime: b,
                    kind: kb,
                    promised: pb,
                    current: cb,
                },
            ) => {
                // Subtype-MutBorrow: shorter/equal borrow lifetime, promised
                // contravariant, current covariant.  Shared borrow is
                // covariant in the inner type (paper A.5).
                if !self.constraints.reaches(*a, *b) {
                    return false;
                }
                match (ka, kb) {
                    (BcBorrowKind::Shared, BcBorrowKind::Shared) => {
                        self.is_subtype_at(ca, cb, depth + 1)
                    }
                    (
                        BcBorrowKind::Mut | BcBorrowKind::TwoPhase { .. },
                        BcBorrowKind::Mut | BcBorrowKind::TwoPhase { .. },
                    ) => {
                        self.is_subtype_at(pb, pa, depth + 1)
                            && self.is_subtype_at(ca, cb, depth + 1)
                    }
                    _ => false,
                }
            }
            (
                BcType::Loan {
                    promised: pa, ..
                },
                BcType::Loan {
                    promised: pb, ..
                },
            ) => self.is_subtype_at(pa, pb, depth + 1),
            (
                BcType::FnPtr {
                    lifetimes: l1,
                    params: p1,
                    ret: r1,
                },
                BcType::FnPtr {
                    lifetimes: l2,
                    params: p2,
                    ret: r2,
                },
            ) => {
                // FnPtr: contravariant parameters, covariant return, same
                // binder arity (full alpha-renaming is deferred).
                l1.len() == l2.len()
                    && p1.len() == p2.len()
                    && p1
                        .iter()
                        .zip(p2)
                        .all(|(x, y)| self.is_subtype_at(y, x, depth + 1))
                    && self.is_subtype_at(r1, r2, depth + 1)
            }
            (
                BcType::Exists { body: b1, .. },
                BcType::Exists { body: b2, .. },
            ) => self.is_subtype_at(b1, b2, depth + 1),
            // Compatibility extends subtyping to loans and forgettables.
            (BcType::Loan { promised, .. }, other)
            | (other, BcType::Loan { promised, .. }) => {
                self.is_subtype_at(promised, other, depth + 1)
                    || types_compatible(promised, other)
            }
            _ => false,
        }
    }

    /// Add equality constraints `'a = 'b` (used by lazy lifetime unification
    /// at control-flow branches, BC §3.5).
    pub fn unify_lifetimes(&mut self, a: BcLifetime, b: BcLifetime) {
        if a == b {
            return;
        }
        self.constraints.add(a, b);
        self.constraints.add(b, a);
    }

    /// Flow-sensitive subtype check used by BC inference: when an ADT lifetime
    /// parameter is invariant, missing equalities are emitted into the current
    /// flow-sensitive constraint graph rather than rejected outright.
    pub fn flow_subtype(&mut self, sub: &BcType, sup: &BcType) -> bool {
        let mut pending: Vec<(BcLifetime, BcLifetime)> = Vec::new();
        if !self.flow_subtype_collect(sub, sup, &mut pending, 0) {
            return false;
        }
        for (a, b) in pending {
            if !self.constraints.reaches(a, b) {
                self.constraints.add(a, b);
            }
        }
        true
    }

    fn flow_subtype_collect(
        &self,
        sub: &BcType,
        sup: &BcType,
        pending: &mut Vec<(BcLifetime, BcLifetime)>,
        depth: usize,
    ) -> bool {
        if depth > 32 {
            return sub == sup;
        }
        match (sub, sup) {
            (
                BcType::Adt {
                    name: n1,
                    args: a1,
                    lifetimes: l1,
                    ..
                },
                BcType::Adt {
                    name: n2,
                    args: a2,
                    lifetimes: l2,
                    ..
                },
            ) if n1 == n2 && a1.len() == a2.len() && l1.len() == l2.len() => {
                for (&x, &y) in l1.iter().zip(l2.iter()) {
                    if self.constraints.reaches(x, y) && self.constraints.reaches(y, x) {
                        continue;
                    }
                    let x_var = is_lifetime_inference(x);
                    let y_var = is_lifetime_inference(y);
                    if !x_var && !y_var {
                        return false;
                    }
                    if x_var && !y_var && self.constraints.has_conflicting_binding(x, y) {
                        return false;
                    }
                    if y_var && !x_var && self.constraints.has_conflicting_binding(y, x) {
                        return false;
                    }
                    if !self.constraints.reaches(x, y) {
                        pending.push((x, y));
                    }
                    if !self.constraints.reaches(y, x) {
                        pending.push((y, x));
                    }
                }
                a1.iter()
                    .zip(a2.iter())
                    .all(|(x, y)| self.flow_subtype_collect(x, y, pending, depth + 1))
            }
            (BcType::Adt { .. }, BcType::Adt { .. }) => false,
            (BcType::Tuple(xs), BcType::Tuple(ys)) if xs.len() == ys.len() => xs
                .iter()
                .zip(ys.iter())
                .all(|(x, y)| self.flow_subtype_collect(x, y, pending, depth + 1)),
            (BcType::Array(x, _), BcType::Array(y, _))
            | (BcType::Boxed(x), BcType::Boxed(y)) => {
                self.flow_subtype_collect(x, y, pending, depth + 1)
            }
            _ => self.is_subtype_at(sub, sup, depth),
        }
    }

    /// Join two branch states; locals must be compatible and lifetime
    /// constraints are unioned (branch-local substitutions stay as edges).
    pub fn join(&self, other: &Self) -> Result<Self, BcError> {
        let mut out = self.clone();
        for (name, oty) in &other.locals {
            match self.locals.get(name) {
                Some(lty) => {
                    if !self.compatible(lty, oty) {
                        return Err(BcError::TypeMismatch(format!(
                            "branch join mismatch at {name}: {lty:?} vs {oty:?}"
                        )));
                    }
                }
                None => {
                    out.locals.insert(*name, oty.clone());
                }
            }
        }
        out.constraints.join_paths(&other.constraints);
        Ok(out)
    }

    /// Drop the value at `place`: it must be forgettable in out mode; the
    /// place becomes `Bottom` afterwards (BC Drop rule / Rust destructor).
    pub fn drop_place(
        &mut self,
        place: &BcPlace,
    ) -> Result<Vec<(BcLifetime, BcLifetime)>, BcError> {
        let current = self.place_type(place)?;
        if matches!(current, BcType::Bottom) {
            return Ok(Vec::new());
        }
        if matches!(current, BcType::Loan { .. }) {
            return Err(BcError::CannotAssignToLoan {
                place: place.clone(),
            });
        }
        let mut edges = Vec::new();
        self.check_forgettable(&current, ForgettableMode::Out, None, &mut edges)
            .map_err(|reason| BcError::NotForgettable {
                place: place.clone(),
                reason,
            })?;
        for &(a, b) in &edges {
            self.constraints.add(a, b);
        }
        self.update_place(place, BcType::Bottom)?;
        Ok(edges)
    }

    /// Panic/unwind cleanup: every listed live place must be droppable
    /// (forgettable); active loans reject unwind because their lender would
    /// observe a dropped promise (BC Drop/panic encoding, §4.1).
    pub fn panic_unwind(&mut self, places: &[BcPlace]) -> Result<(), BcError> {
        for place in places {
            if matches!(self.place_type(place), Ok(BcType::Bottom)) {
                continue;
            }
            self.drop_place(place)?;
        }
        Ok(())
    }

    /// Check that the environment is forgettable at function exit under the
    /// signature constraints.
    pub fn check_exit_forgettable(&self) -> Result<(), BcError> {
        let mut edges = Vec::new();
        for (name, ty) in &self.locals {
            self.check_forgettable(ty, ForgettableMode::Out, None, &mut edges)
                .map_err(|reason| BcError::NotForgettable {
                    place: BcPlace::new(*name),
                    reason,
                })?;
        }
        for (a, b) in edges {
            if !self.constraints.reaches(a, b) {
                return Err(BcError::NotForgettable {
                    place: BcPlace::new(Symbol::intern("<exit>")),
                    reason: format!("required lifetime constraint '{}: '{} is not implied", a, b),
                });
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForgettableMode {
    In,
    Out,
}

fn types_compatible(a: &BcType, b: &BcType) -> bool {
    match (a, b) {
        (BcType::Unit, BcType::Unit)
        | (BcType::Literal, BcType::Literal)
        | (BcType::Bottom, _)
        | (_, BcType::Bottom) => true,
        (BcType::Param(_), _) | (_, BcType::Param(_)) => true,
        (BcType::Tuple(xs), BcType::Tuple(ys)) => {
            xs.len() == ys.len()
                && xs.iter().zip(ys).all(|(x, y)| types_compatible(x, y))
        }
        (BcType::Array(x, _), BcType::Array(y, _)) => types_compatible(x, y),
        (BcType::Boxed(x), BcType::Boxed(y)) => types_compatible(x, y),
        (
            BcType::Adt {
                name: n1,
                args: a1,
                ..
            },
            BcType::Adt {
                name: n2,
                args: a2,
                ..
            },
        ) => {
            n1 == n2
                && a1.len() == a2.len()
                && a1.iter().zip(a2).all(|(x, y)| types_compatible(x, y))
        }
        (
            BcType::Borrow {
                promised: p1,
                current: c1,
                ..
            },
            BcType::Borrow {
                promised: p2,
                current: c2,
                ..
            },
        ) => types_compatible(p1, p2) && types_compatible(c1, c2),
        (
            BcType::Loan { promised: p1, .. },
            BcType::Loan { promised: p2, .. },
        ) => types_compatible(p1, p2),
        (BcType::Loan { promised, .. }, other) | (other, BcType::Loan { promised, .. }) => {
            types_compatible(promised, other)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Tests: dual types, forgettable assignment, variants, recursive List
// ---------------------------------------------------------------------------
#[cfg(all(test, not(feature = "shuttle")))]
mod core_tests {
    use super::*;

    fn sym(s: &str) -> Symbol {
        Symbol::intern(s)
    }

    fn list_state() -> BcState {
        // List<T> = enum { Nil, Cons(T, Box<List<T>>) }
        let list = Symbol::intern("List");
        let cons_fields = vec![
            (sym("0"), BcType::Param(0)),
            (
                sym("1"),
                BcType::boxed(BcType::Adt {
                    name: list,
                    args: vec![BcType::Param(0)],
                    lifetimes: Vec::new(),
                    variant: None,
                    fields: Vec::new(),
                }),
            ),
        ];
        let def = BcAdtDef {
            name: list,
            variants: vec![
                BcVariantDef {
                    name: sym("Nil"),
                    fields: Vec::new(),
                },
                BcVariantDef {
                    name: sym("Cons"),
                    fields: cons_fields,
                },
            ],
        };
        let mut st = BcState::default();
        st.define_adt(def);
        st
    }

    #[test]
    fn dual_type_borrow_has_current_and_promised_components() {
        let mut st = BcState::default();
        let x = sym("x");
        st.set_local(x, BcType::Literal);
        let p = BcPlace::new(x);
        let la = BcLifetime::named("a");
        let lb = BcLifetime::named("b");
        let borrow = st
            .borrow(&p, la, lb, BcBorrowKind::Mut, None)
            .expect("borrow x");
        assert_eq!(
            borrow,
            BcType::mut_borrow(la, BcType::Literal, BcType::Literal)
        );
        assert_eq!(
            st.local(x),
            Some(&BcType::mut_loan(lb, BcType::Literal)),
            "the place now holds a first-class loan with the loan lifetime"
        );
        assert!(
            st.constraints.reaches(lb, la),
            "the loan lifetime outlives its shorter borrow lifetime"
        );
    }

    #[test]
    fn forgettable_rejects_assigning_to_an_active_loan_in_out_mode() {
        let mut st = BcState::default();
        let x = sym("x");
        st.set_local(x, BcType::mut_loan(BcLifetime::named("a"), BcType::Literal));
        let err = st
            .assign(&BcPlace::new(x), BcType::Literal)
            .expect_err("active loan must not be forgotten in out mode");
        assert!(matches!(err, BcError::CannotAssignToLoan { .. }));
    }

    #[test]
    fn forgettable_accepts_loan_behind_borrow_and_adds_lifetime_edge() {
        let mut st = BcState::default();
        let x = sym("x");
        let outer = BcLifetime::named("b");
        let inner = BcLifetime::named("b1");
        // current type of a borrow contains an active loan under an ADT
        st.set_local(
            x,
            BcType::mut_borrow(
                outer,
                BcType::Tuple(vec![BcType::Literal]),
                BcType::Tuple(vec![BcType::mut_loan(inner, BcType::Literal)]),
            ),
        );
        let p = BcPlace::new(x);
        let edges = st.assign(&p, BcType::Literal).expect("forgettable");
        assert_eq!(edges, vec![(outer, inner)]);
        assert!(st.constraints.reaches(outer, inner));
        assert_eq!(st.local(x), Some(&BcType::Literal));
    }

    #[test]
    fn variant_downcast_populates_substituted_fields_and_recursive_list() {
        let mut st = list_state();
        let it = sym("it");
        let a = BcLifetime::named("a");
        let b = BcLifetime::named("b");
        let list_ty = BcType::adt("List", vec![BcType::Literal]);
        let inner = BcType::mut_borrow(b, list_ty.clone(), list_ty);
        st.set_local(
            it,
            BcType::mut_borrow(a, inner.clone(), inner),
        );
        let list_place = BcPlace::new(it).deref().deref();
        st.downcast_place(&list_place, sym("Cons"))
            .expect("downcast List to Cons");
        let cons_ty = st.place_type(&list_place).unwrap();
        match cons_ty {
            BcType::Adt {
                variant: Some(v),
                fields,
                ..
            } => {
                assert_eq!(v, sym("Cons"));
                assert_eq!(fields[0], (sym("0"), BcType::Literal));
                assert_eq!(
                    fields.get(1).unwrap().1,
                    BcType::boxed(BcType::adt("List", vec![BcType::Literal]))
                );
            }
            other => panic!("expected refined Cons variant, got {other:?}"),
        }
    }

    #[test]
    fn mutable_iterator_overwrite_is_accepted_by_bc() {
        // Paper Figure 1 / Section 2:
        //   fn next<'a,'b,T>(it: &'a mut &'b mut List<T>) -> Option<&'b mut T>
        // with 'a <= 'b, let hd = &mut (**it as Cons).0,
        //      let tl = &mut (**it as Cons).1, *it = &mut *tl,
        //      return Some(move hd).
        let mut st = list_state();
        let a = BcLifetime::named("a");
        let b = BcLifetime::named("b");
        let b1 = BcLifetime::named("b1");
        let b2 = BcLifetime::named("b2");
        // Well-formed nested borrow: inner 'b outlives outer 'a.
        st.constraints.add(b, a);
        let it = sym("it");
        let list_ty = BcType::adt("List", vec![BcType::Literal]);
        let inner = BcType::mut_borrow(b, list_ty.clone(), list_ty);
        st.set_local(it, BcType::mut_borrow(a, inner.clone(), inner));
        // match **it as Cons
        let deref_it = BcPlace::new(it).deref();
        let list_place = deref_it.clone().deref();
        st.downcast_place(&list_place, sym("Cons")).unwrap();
        // hd = &mut (**it as Cons).0
        let hd_place = list_place.clone().field(sym("0"));
        let hd = st
            .borrow(&hd_place, b1, b1, BcBorrowKind::Mut, None)
            .expect("borrow head");
        let hd = sym("hd");
        st.set_local(hd, BcType::mut_borrow(b1, BcType::Literal, BcType::Literal));
        let _ = hd;
        // tl = &mut (**it as Cons).1 (borrow of Box<List>; deref Box to List)
        let tail_place = list_place.clone().field(sym("1"));
        let _tl_borrow = st
            .borrow(&tail_place, b2, b2, BcBorrowKind::Mut, None)
            .expect("borrow tail");
        let tl = sym("tl");
        st.set_local(tl, _tl_borrow);
        // *it = &mut *tl: reborrow the tail field through Box deref into the
        // outer reference slot; the current type of *it contains the loans
        // b1/b2, so forgettable must add 'b: 'b1 and 'b: 'b2.
        let tl_deref_place = BcPlace::new(tl).deref();
        let _deref_ty = st.place_type(&tl_deref_place).unwrap();
        // Build the replacement borrow with promised List (tail's Box inner).
        let box_place = tl_deref_place.clone();
        let box_ty = st.place_type(&box_place).unwrap();
        let box_inner = match &box_ty {
            BcType::Boxed(inner) => (**inner).clone(),
            other => panic!("expected Box<List> tail, got {other:?}"),
        };
        let new_borrow = BcType::mut_borrow(b, box_inner.clone(), box_inner);
        let assigned = st
            .assign(&deref_it, new_borrow)
            .expect("*it = &mut *tl must be accepted by forgettable");
        assert!(
            assigned.contains(&(b, b1)),
            "forgetting hd's loan must require 'b: 'b1; got {assigned:?}"
        );
        assert!(
            assigned.contains(&(b, b2)),
            "forgetting tl's loan must require 'b: 'b2; got {assigned:?}"
        );
        // Exit: all locals are forgettable and the output borrow lifetimes
        // can be unified into the signature's 'b.
        st.constraints.add(b2, b);
        st.constraints.add(b1, b);
        st.check_exit_forgettable()
            .expect("mutable iterator state must be forgettable at exit");
    }
}

// ---------------------------------------------------------------------------
// MIR lowering: HIR TypeId -> BC types (including first-class loan types)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcMirOp {
    Borrow {
        place: BcPlace,
        lifetime: BcLifetime,
        loan_lifetime: BcLifetime,
        kind: BcBorrowKind,
        promised: Option<BcType>,
        /// The first-class loan type installed at `place`.
        loan_ty: BcType,
    },
    Assign {
        place: BcPlace,
        ty: BcType,
    },
    Downcast {
        place: BcPlace,
        variant: Symbol,
    },
    Aggregate {
        place: BcPlace,
        ty: BcType,
    },
    Drop {
        place: BcPlace,
    },
    Unwind {
        places: Vec<BcPlace>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BcMirBody {
    pub op_list: Vec<BcMirOp>,
    pub locals: Vec<(LocalId, BcType)>,
    pub adts: Vec<BcAdtDef>,
    pub loan_types: Vec<BcType>,
    pub return_ty: Option<BcType>,
}

/// Execute lowered BC MIR operations in order, returning the resulting
/// flow-sensitive state.  This is the executable acceptance path used by
/// BC-aware MIR checks: borrows install first-class loans, downcasts narrow
/// variants, and assignments must pass the forgettable judgment.
pub fn execute_bc_mir(body: &BcMirBody) -> Result<BcState, BcError> {
    let mut st = BcState::default();
    for adt in &body.adts {
        st.define_adt(adt.clone());
    }
    for (id, ty) in &body.locals {
        st.set_local(local_symbol(id.0), ty.clone());
    }
    for op in &body.op_list {
        match op {
            BcMirOp::Borrow {
                place,
                lifetime,
                loan_lifetime,
                kind,
                promised,
                ..
            } => {
                st.borrow(place, *lifetime, *loan_lifetime, *kind, promised.clone())?;
            }
            BcMirOp::Assign { place, ty } => {
                st.assign(place, ty.clone())?;
            }
            BcMirOp::Downcast { place, variant } => {
                st.downcast_place(place, *variant)?;
            }
            BcMirOp::Aggregate { place, ty } => {
                st.update_place(place, ty.clone())?;
            }
            BcMirOp::Drop { place } => {
                st.drop_place(place)?;
            }
            BcMirOp::Unwind { places } => {
                st.panic_unwind(places)?;
            }
        }
    }
    Ok(st)
}

fn local_symbol(id: u32) -> Symbol {
    Symbol::intern(&format!("_local{id}"))
}

fn lower_place(place: &Place) -> Option<BcPlace> {
    match place {
        Place::Local(id) => Some(BcPlace::new(local_symbol(id.0))),
        Place::Global(name) => Some(BcPlace::new(*name)),
        Place::Deref(base, _) => lower_place(base).map(BcPlace::deref),
        Place::Field(base, field, _) => lower_place(base).map(|p| p.field(*field)),
        Place::Downcast(base, variant) => lower_place(base).map(|p| p.downcast(*variant)),
        Place::Index(base, _, _) | Place::ConstIndex(base, _, _) => lower_place(base),
    }
}

/// Lower a HIR type into a Borrow Calculus type.  Explicit reference
/// lifetimes become `BcLifetime::Named`; elided lifetimes use `'elided`.
pub fn lower_type(ctx: &TypeContext, ty: TypeId) -> BcType {
    lower_type_inner(ctx, ty, BcLifetime::named("elided"), 0)
}

fn lower_type_inner(
    ctx: &TypeContext,
    ty: TypeId,
    elided: BcLifetime,
    depth: usize,
) -> BcType {
    if depth > 64 {
        return BcType::Unit;
    }
    let resolved = ctx.resolve_binding(ty);
    match ctx.get(resolved) {
        TypeData::Int { .. }
        | TypeData::UInt { .. }
        | TypeData::Float { .. }
        | TypeData::Bool
        | TypeData::Char
        | TypeData::Byte
        | TypeData::USize => BcType::Literal,
        TypeData::Ref {
            ty: inner,
            mutable,
            lifetime,
        } => {
            let inner = lower_type_inner(ctx, *inner, elided, depth + 1);
            let lt = lifetime
                .map(|s| BcLifetime::Named(s))
                .unwrap_or(elided);
            if *mutable {
                BcType::mut_borrow(lt, inner.clone(), inner)
            } else {
                BcType::shared_borrow(lt, inner)
            }
        }
        TypeData::Tuple { elems } => {
            if elems.is_empty() {
                BcType::Unit
            } else {
                BcType::Tuple(
                    elems
                        .iter()
                        .map(|e| lower_type_inner(ctx, *e, elided, depth + 1))
                        .collect(),
                )
            }
        }
        TypeData::Array { elem, .. } => BcType::Array(
            Box::new(lower_type_inner(ctx, *elem, elided, depth + 1)),
            0,
        ),
        TypeData::Slice { elem } => BcType::Array(
            Box::new(lower_type_inner(ctx, *elem, elided, depth + 1)),
            0,
        ),
        TypeData::Adt { def_id, args, lifetimes, .. } => {
            let name = Symbol::intern(&format!("{def_id:?}"));
            let mut fields = Vec::new();
            if let Some(def) = ctx.adt_def(*def_id) {
                for (i, fty) in def.fields.iter().enumerate() {
                    let fname = def
                        .field_names
                        .get(i)
                        .copied()
                        .unwrap_or_else(|| Symbol::intern(&format!("{i}")));
                    fields.push((
                        fname,
                        lower_type_inner(ctx, *fty, elided, depth + 1),
                    ));
                }
            }
            BcType::Adt {
                name,
                args: args
                    .iter()
                    .map(|a| lower_type_inner(ctx, *a, elided, depth + 1))
                    .collect(),
                lifetimes: lifetimes
                    .iter()
                    .map(|lt| lt.map(BcLifetime::Named).unwrap_or(elided))
                    .collect(),
                variant: if fields.is_empty() { None } else { Some(Symbol::intern("struct")) },
                fields,
            }
        }
        TypeData::Pointer { ty, .. } => {
            BcType::Boxed(Box::new(lower_type_inner(ctx, *ty, elided, depth + 1)))
        }
        TypeData::Ptr { pointee, .. } => {
            BcType::Boxed(Box::new(lower_type_inner(ctx, *pointee, elided, depth + 1)))
        }
        TypeData::Fn { params, ret } => BcType::fn_ptr(
            Vec::new(),
            params
                .iter()
                .map(|p| lower_type_inner(ctx, *p, elided, depth + 1))
                .collect(),
            lower_type_inner(ctx, *ret, elided, depth + 1),
        ),
        TypeData::Exists { name, base, .. } => BcType::exists(
            BcLifetime::Named(*name),
            lower_type_inner(ctx, *base, elided, depth + 1),
        ),
        TypeData::GenericParam { .. } => BcType::Param(0),
        _ => BcType::Unit,
    }
}

fn borrow_kind_of(kind: BorrowKind) -> BcBorrowKind {
    match kind {
        BorrowKind::Shared | BorrowKind::Ro => BcBorrowKind::Shared,
        BorrowKind::Mut => BcBorrowKind::Mut,
    }
}

fn place_ty(place: &Place, body: &MirBody) -> Option<TypeId> {
    place.ty(&body.locals)
}

/// Lower a MIR body to a sequence of BC operations.  Borrow operations
/// produce explicit first-class loan types in `loan_types`; enum/pattern
/// downcasts produce variant-narrowing operations.
pub fn lower_mir_body(ctx: &TypeContext, body: &MirBody) -> BcMirBody {
    let mut ops = Vec::new();
    let locals: Vec<(LocalId, BcType)> = body
        .locals
        .iter()
        .enumerate()
        .map(|(i, decl)| (LocalId(i as u32), lower_type(ctx, decl.ty)))
        .collect();
    let mut loan_types = Vec::new();
    for block in &body.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign(dest, rvalue, _) = stmt {
                match rvalue {
                    Rvalue::Ref(place, kind) => {
                        if let Some(bc_place) = lower_place(place) {
                            let dest_ty_id = dest
                                .ty(&body.locals)
                                .unwrap_or(TypeId::NONE);
                            let dest_ty = lower_type(ctx, dest_ty_id);
                            let lifetime = match &dest_ty {
                                BcType::Borrow { lifetime, .. } => *lifetime,
                                _ => BcLifetime::named("elided"),
                            };
                            let inner_ty = place_ty(place, body)
                                .map(|t| lower_type(ctx, t))
                                .unwrap_or(BcType::Unit);
                            let bkind = borrow_kind_of(*kind);
                            let loan_ty = match bkind {
                                BcBorrowKind::Shared => {
                                    BcType::shared_loan(lifetime, inner_ty.clone())
                                }
                                BcBorrowKind::Mut | BcBorrowKind::TwoPhase { .. } => {
                                    BcType::mut_loan(lifetime, inner_ty.clone())
                                }
                            };
                            loan_types.push(loan_ty.clone());
                            ops.push(BcMirOp::Borrow {
                                place: bc_place,
                                lifetime,
                                loan_lifetime: lifetime,
                                kind: bkind,
                                promised: Some(inner_ty),
                                loan_ty,
                            });
                        }
                        // Also lower a variant downcast embedded in the place.
                        push_place_downcasts(place, &mut ops);
                    }
                    Rvalue::Aggregate(kind, _) => {
                        if let Some(bc_place) = lower_place(dest) {
                            let ty = dest
                                .ty(&body.locals)
                                .map(|t| lower_type(ctx, t))
                                .unwrap_or(BcType::Unit);
                            ops.push(BcMirOp::Aggregate { place: bc_place, ty });
                        }
                        if let crate::mir::AggregateKind::Enum { variant, .. } = kind {
                            if let Some(bc_place) = lower_place(dest) {
                                ops.push(BcMirOp::Downcast {
                                    place: bc_place,
                                    variant: *variant,
                                });
                            }
                        }
                    }
                    _ => {
                        if let Some(bc_place) = lower_place(dest) {
                            let ty = dest
                                .ty(&body.locals)
                                .map(|t| lower_type(ctx, t))
                                .unwrap_or(BcType::Unit);
                            ops.push(BcMirOp::Assign { place: bc_place, ty });
                        }
                        if let Rvalue::Use(op) = rvalue {
                            if let Some(place) = op.place() {
                                push_place_downcasts(place, &mut ops);
                            }
                        }
                    }
                }
            } else if let Statement::Drop(place, _) = stmt {
                if let Some(bc_place) = lower_place(place) {
                    ops.push(BcMirOp::Drop { place: bc_place });
                }
                push_place_downcasts(place, &mut ops);
            }
        }
        match &block.terminator {
            Terminator::Return(value) | Terminator::LeaveWith(value) => {
                if let Some(op) = value {
                    if let Some(place) = op.place() {
                        push_place_downcasts(place, &mut ops);
                    }
                }
            }
            Terminator::Call {
                destination: Some(place),
                args,
                ..
            } => {
                push_place_downcasts(place, &mut ops);
                for a in args {
                    if let Some(p) = a.place() {
                        push_place_downcasts(p, &mut ops);
                    }
                }
            }
            Terminator::Call { args, .. } => {
                for a in args {
                    if let Some(p) = a.place() {
                        push_place_downcasts(p, &mut ops);
                    }
                }
            }
            _ => {}
        }
    }
    let return_ty = body.return_ty.map(|t| lower_type(ctx, t));
    BcMirBody {
        op_list: ops,
        locals,
        adts: Vec::new(),
        loan_types,
        return_ty,
    }
}

fn push_place_downcasts(place: &Place, ops: &mut Vec<BcMirOp>) {
    match place {
        Place::Downcast(base, variant) => {
            if let Some(bc_place) = lower_place(base) {
                ops.push(BcMirOp::Downcast {
                    place: bc_place,
                    variant: *variant,
                });
            }
            push_place_downcasts(base, ops);
        }
        Place::Field(base, _, _)
        | Place::Deref(base, _)
        | Place::Index(base, _, _)
        | Place::ConstIndex(base, _, _) => push_place_downcasts(base, ops),
        Place::Local(_) | Place::Global(_) => {}
    }
}

// ---------------------------------------------------------------------------
// MIR lowering tests
// ---------------------------------------------------------------------------
#[cfg(all(test, not(feature = "shuttle")))]
mod mir_lowering_tests {
    use super::*;
    use crate::mir::{BasicBlock, BlockId, LocalDecl, MirBody, Operand};
    use crate::ast::Span;

    #[test]
    fn mir_borrow_lowers_to_first_class_loan_types() {
        let mut ctx = TypeContext::new();
        let int_ty = ctx.int(32, true);
        let lt = Symbol::intern("a");
        let ref_ty = ctx.reference_with_lifetime(int_ty, true, Some(lt));
        let body = MirBody {
            blocks: vec![BasicBlock {
                stmts: vec![Statement::Assign(
                    Place::Local(LocalId(1)),
                    Rvalue::Ref(Place::Local(LocalId(0)), BorrowKind::Mut),
                    Span::new(crate::ast::FileId::DUMMY, 0, 0),
                )],
                terminator: Terminator::Return(Some(Operand::Copy(Place::Local(LocalId(1))))),
            }],
            locals: vec![
                LocalDecl {
                    name: Some(Symbol::intern("x")),
                    ty: int_ty,
                    mutable: true,
                    is_temp: false,
                    span: Span::new(crate::ast::FileId::DUMMY, 0, 0),
                },
                LocalDecl {
                    name: Some(Symbol::intern("r")),
                    ty: ref_ty,
                    mutable: false,
                    is_temp: true,
                    span: Span::new(crate::ast::FileId::DUMMY, 0, 0),
                },
            ],
            arg_count: 0,
            entry: BlockId(0),
            return_ty: Some(ctx.unit()),
            func_name: Symbol::intern("f"),
            deferred: Vec::new(),
        };
        let lowered = lower_mir_body(&ctx, &body);
        assert!(
            lowered.op_list.iter().any(|op| matches!(op, BcMirOp::Borrow { kind: BcBorrowKind::Mut, .. })),
            "MIR &mut must lower to a BC mutable borrow/list: {:?}",
            lowered.op_list
        );
        assert!(
            lowered.loan_types.iter().any(|ty| matches!(ty, BcType::Loan { kind: BcBorrowKind::Mut, .. })),
            "lowering must materialize a first-class mutable loan type: {:?}",
            lowered.loan_types
        );
        assert!(
            lowered.locals.iter().any(|(_, ty)| matches!(ty, BcType::Borrow { kind: BcBorrowKind::Mut, .. })),
            "reference local must lower to a dual-type borrow"
        );
    }
}

// ---------------------------------------------------------------------------
// Lean soundness oracle integration test
// ---------------------------------------------------------------------------
#[cfg(all(test, not(feature = "shuttle")))]
mod lean_oracle_tests {
    use std::process::Command;

    #[test]
    fn lean_oracle_fragment_checks() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("research/borrow-calculus/BorrowCalculus.lean");
        match Command::new("lean").arg(&path).output() {
            Ok(out) => {
                assert!(
                    out.status.success(),
                    "Lean oracle fragment failed:\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                // Lean is optional for CI environments without the toolchain;
                // the file remains checked-in and was validated on the
                // development host (see full verification report).
                eprintln!("lean not installed; skipping executable oracle check");
            }
            Err(err) => panic!("failed to invoke lean: {err}"),
        }
    }
}


#[cfg(all(test, not(feature = "shuttle")))]
mod mir_execution_tests {
    use super::*;

    #[test]
    fn bc_mir_execution_applies_forgettable_assignment_and_borrow_ops() {
        let outer = BcLifetime::named("b");
        let inner = BcLifetime::named("b1");
        let x = local_symbol(0);
        let body = BcMirBody {
            op_list: vec![BcMirOp::Assign {
                place: BcPlace::new(x),
                ty: BcType::Literal,
            }],
            locals: vec![(
                LocalId(0),
                BcType::mut_borrow(
                    outer,
                    BcType::Tuple(vec![BcType::Literal]),
                    BcType::Tuple(vec![BcType::mut_loan(inner, BcType::Literal)]),
                ),
            )],
            adts: Vec::new(),
            loan_types: Vec::new(),
            return_ty: None,
        };
        let st = execute_bc_mir(&body).expect("BC MIR assignment must pass forgettable");
        assert_eq!(st.local(x), Some(&BcType::Literal));
        assert!(st.constraints.reaches(outer, inner));
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod extension_tests {
    use super::*;

    fn sym(s: &str) -> Symbol {
        Symbol::intern(s)
    }

    #[test]
    fn mut_borrow_subtype_respects_lifetime_ordering() {
        let mut st = BcState::default();
        let long = BcLifetime::named("long");
        let short = BcLifetime::named("short");
        st.constraints.add(long, short);
        let sub = BcType::mut_borrow(long, BcType::Literal, BcType::Literal);
        let sup = BcType::mut_borrow(short, BcType::Literal, BcType::Literal);
        assert!(st.is_subtype(&sub, &sup), "longer borrow is subtype of shorter");
        assert!(!st.is_subtype(&sup, &sub), "shorter borrow is not subtype of longer");
    }

    #[test]
    fn fn_ptr_subtype_is_contravariant_in_params_covariant_in_return() {
        let mut st = BcState::default();
        let long = BcLifetime::named("long");
        let short = BcLifetime::named("short");
        st.constraints.add(long, short);
        let sub = BcType::fn_ptr(
            Vec::new(),
            vec![BcType::shared_borrow(short, BcType::Literal)],
            BcType::shared_borrow(long, BcType::Literal),
        );
        let sup = BcType::fn_ptr(
            Vec::new(),
            vec![BcType::shared_borrow(long, BcType::Literal)],
            BcType::shared_borrow(short, BcType::Literal),
        );
        assert!(
            st.is_subtype(&sub, &sup),
            "fn pointer params are contravariant and return is covariant"
        );
    }

    #[test]
    fn exists_lifetime_opens_to_fresh_lifetime_for_self_referential_type() {
        let a = BcLifetime::named("a");
        let fresh = BcLifetime::named("fresh");
        let self_ref = BcType::exists(
            a,
            BcType::Tuple(vec![
                BcType::boxed(BcType::mut_loan(a, BcType::Literal)),
                BcType::mut_borrow(a, BcType::Literal, BcType::Literal),
            ]),
        );
        let opened = self_ref.open_exists(fresh).expect("exists opens");
        assert_eq!(
            opened,
            BcType::Tuple(vec![
                BcType::boxed(BcType::mut_loan(fresh, BcType::Literal)),
                BcType::mut_borrow(fresh, BcType::Literal, BcType::Literal),
            ])
        );
        assert!(self_ref.contains_loan());
        assert!(BcState::default().is_subtype(&self_ref, &self_ref));
    }

    #[test]
    fn invariant_branch_lazy_lifetime_unification_joins() {
        let alpha = BcLifetime::named("alpha");
        let beta = BcLifetime::named("beta");
        let gamma = BcLifetime::named("gamma");
        let out = sym("out");
        let mut base = BcState::default();
        base.set_local(out, BcType::adt("Sum", vec![BcType::Literal]));
        let mut left = base.clone();
        left.unify_lifetimes(gamma, alpha);
        let mut right = base.clone();
        right.unify_lifetimes(gamma, beta);
        let joined = left.join(&right).expect("branch states join");
        assert_eq!(joined.constraints.path_count(), 2);
        assert!(joined.constraints.path_reaches(0, gamma, alpha));
        assert!(joined.constraints.path_reaches(0, alpha, gamma));
        assert!(joined.constraints.path_reaches(1, gamma, beta));
        assert!(joined.constraints.path_reaches(1, beta, gamma));
        assert!(
            !joined.constraints.reaches(gamma, alpha),
            "then-branch constraint must not become a global proof on the else path"
        );
        assert_eq!(
            joined.local(out),
            Some(&BcType::adt("Sum", vec![BcType::Literal]))
        );
    }

    #[test]
    fn drop_and_panic_unwind_check_forgettable() {
        let mut st = BcState::default();
        let x = sym("x");
        st.set_local(x, BcType::Literal);
        st.panic_unwind(&[BcPlace::new(x)])
            .expect("literal is droppable during unwind");
        assert_eq!(st.local(x), Some(&BcType::Bottom));

        let outer = BcLifetime::named("outer");
        let inner = BcLifetime::named("inner");
        let mut borrow_state = BcState::default();
        let y = sym("y");
        borrow_state.set_local(
            y,
            BcType::mut_borrow(
                outer,
                BcType::Tuple(vec![BcType::Literal]),
                BcType::Tuple(vec![BcType::mut_loan(inner, BcType::Literal)]),
            ),
        );
        let edges = borrow_state
            .drop_place(&BcPlace::new(y))
            .expect("borrow with inner loan is forgettable/droppable");
        assert_eq!(edges, vec![(outer, inner)]);
        assert_eq!(borrow_state.local(y), Some(&BcType::Bottom));

        let mut loan_state = BcState::default();
        let active = sym("active");
        loan_state.set_local(
            active,
            BcType::mut_loan(BcLifetime::named("a"), BcType::Literal),
        );
        assert!(
            loan_state.panic_unwind(&[BcPlace::new(active)]).is_err(),
            "unwinding an active loan must be rejected"
        );
    }
}
