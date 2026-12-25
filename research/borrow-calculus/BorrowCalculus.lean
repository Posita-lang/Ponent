-- Lightweight executable soundness oracle fragment for Borrow Calculus
-- (arXiv:2612.35978v1).  This is NOT the paper's full Lean proof; it
-- mechanizes the core judgment used by Ponent's `mir::bc` state machine:
-- loan forgettability behind a borrow and the lifetime constraint it emits.

namespace BorrowCalculus

inductive Lifetime where
  | dead
  | static
  | named (n : Nat)
  deriving DecidableEq, Repr

abbrev Edge := Lifetime × Lifetime

structure ConstraintGraph where
  edges : List Edge := []
  deriving Repr

inductive Reaches (g : ConstraintGraph) : Lifetime → Lifetime → Prop where
  | refl (a : Lifetime) : Reaches g a a
  | static_left (b : Lifetime) : Reaches g Lifetime.static b
  | dead_right (a : Lifetime) : Reaches g a Lifetime.dead
  | step {a b c : Lifetime} : (a, b) ∈ g.edges → Reaches g b c → Reaches g a c

inductive Ty where
  | unit
  | literal
  | bottom
  | pair (a b : Ty)
  | borrow (lt : Lifetime) (promised current : Ty)
  | loan (lt : Lifetime) (promised : Ty)
  deriving DecidableEq, Repr

inductive Mode where
  | inside
  | outside
  deriving DecidableEq, Repr

-- Forgettable g mode ty edges: the current type can be overwritten or
-- forgotten, emitting the listed lifetime constraints.  This fragment
-- represents Forget-MutLoan (inside mode), recursive forgetting through
-- pairs, and the required enclosing-borrow/loan edge `(outer, loan)`.
inductive Forgettable (g : ConstraintGraph) :
    Mode → Ty → List Edge → Prop where
  | unit (m : Mode) : Forgettable g m .unit []
  | literal (m : Mode) : Forgettable g m .literal []
  | bottom (m : Mode) : Forgettable g m .bottom []
  | pair {m : Mode} {a b : Ty} {e1 e2 : List Edge} :
      Forgettable g m a e1 → Forgettable g m b e2 →
      Forgettable g m (.pair a b) (e1 ++ e2)
  | loan_inside {lt : Lifetime} {p : Ty} {outer : Lifetime} :
      Forgettable g .inside (.loan lt p) [(outer, lt)]

theorem loan_inside_is_forgettable (g : ConstraintGraph)
    (lt outer : Lifetime) (p : Ty) :
    Forgettable g .inside (.loan lt p) [(outer, lt)] :=
  Forgettable.loan_inside

theorem loan_outside_is_not_forgettable (g : ConstraintGraph)
    (lt : Lifetime) (p : Ty) :
    ¬ Forgettable g .outside (.loan lt p) [] := by
  intro h
  cases h

-- The emitted edge `(outer, lt)` is the reachability obligation checked by
-- Ponent's state machine before committing a forgettable assignment.
example (g : ConstraintGraph) (outer lt : Lifetime) (p : Ty) :
    (outer, lt) ∈ [(outer, lt)] := by
  simp

-- Subtype-MutBorrow fragment (paper A.5): shorter lifetime, contravariant
-- promise, covariant current type.
inductive Subtype (g : ConstraintGraph) : Ty → Ty → Prop where
  | refl (t : Ty) : Subtype g t t
  | mut_borrow {la lb : Lifetime} {pa ca pb cb : Ty} :
      Reaches g la lb →
      Subtype g pb pa →
      Subtype g ca cb →
      Subtype g (.borrow la pa ca) (.borrow lb pb cb)

theorem subtype_refl (g : ConstraintGraph) (t : Ty) : Subtype g t t :=
  Subtype.refl t

theorem mut_borrow_subtype (g : ConstraintGraph)
    {la lb : Lifetime} {pa ca pb cb : Ty}
    (hl : Reaches g la lb)
    (hp : Subtype g pb pa)
    (hc : Subtype g ca cb) :
    Subtype g (.borrow la pa ca) (.borrow lb pb cb) :=
  Subtype.mut_borrow hl hp hc

end BorrowCalculus
