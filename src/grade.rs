//! Usage grades for parameter binders — the value half of graded function types.
//!
//! Surface syntax (`SYNTAX.md` §Graded Function Types): `@consume(s)` requires the body to use the
//! parameter exactly `s` times, `@consume(≤ s)` requires at most `s`. `s` is a natural number or
//! `ω` (infinity).
//!
//! The algebra follows GrTT (the reference implementation in `~/gerty` represents grades as
//! `GEnc 0` / `GEnc 1` / `GEnc (-1)` for infinity, closed under `GPlus`, `GTimes` and `GLub`, and
//! tagged with a `GradeSpec` naming the semiring). This module implements the same shape for the
//! `usage` semiring only: an ordered semiring `(0, 1, +, *, ≤)` completed with a top element `ω`.
//! The quantitative axioms the spec requires hold by construction:
//!
//! - `1 ≠ 0`;
//! - `r + s = 0` implies `r = s = 0` (addition saturates at `ω`, never wraps to `0`);
//! - `r * s = 0` implies `r = 0` or `s = 0` (multiplication by zero is the only route to `0`).
//!
//! Grades are facts about a *binder*, not about its type: GrTT carries a pair `(s, r)` — subject
//! grade (uses in the body) and type grade (occurrences in the result type). Only `s` has surface
//! syntax here; `r` is derived from the signature and used by the substitution-elision
//! optimization.

use crate::symbol::Symbol;
use std::fmt;

/// An element of the `usage` semiring: a natural number or `ω` (the top element).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd)]
pub enum Grade {
    /// An exact use count.
    Nat(u32),
    /// "Any number of uses" — the top of the semiring, absorbing under both operations.
    Omega,
}

impl Grade {
    /// The additive and multiplicative identity: "used zero times".
    pub const ZERO: Grade = Grade::Nat(0);
    /// The multiplicative identity: "used once".
    pub const ONE: Grade = Grade::Nat(1);
    /// The top element.
    pub const TOP: Grade = Grade::Omega;

    /// Semiring addition: contraction — a value reached through two alternatives is used the sum of
    /// both. `ω` absorbs, and an overflowing sum saturates to `ω` rather than wrapping.
    #[must_use]
    pub fn add(self, other: Grade) -> Grade {
        match (self, other) {
            (Grade::Omega, _) | (_, Grade::Omega) => Grade::Omega,
            (Grade::Nat(a), Grade::Nat(b)) => match a.checked_add(b) {
                Some(sum) => Grade::Nat(sum),
                None => Grade::Omega,
            },
        }
    }

    /// Semiring multiplication: scaling — using a value `n` times inside a context that is itself
    /// entered `m` times costs `n · m`.
    ///
    /// Zero annihilates (this is the axiom that makes grade `0` mean "erasable"), `ω` absorbs
    /// everything but zero, and an overflowing product saturates.
    #[must_use]
    pub fn mul(self, other: Grade) -> Grade {
        match (self, other) {
            (Grade::Nat(0), _) | (_, Grade::Nat(0)) => Grade::ZERO,
            (Grade::Omega, _) | (_, Grade::Omega) => Grade::Omega,
            (Grade::Nat(a), Grade::Nat(b)) => match a.checked_mul(b) {
                Some(product) => Grade::Nat(product),
                None => Grade::Omega,
            },
        }
    }

    /// The pre-order: `Nat(_) ≤ Omega`, and naturals compare numerically.
    #[must_use]
    pub fn le(self, other: Grade) -> bool {
        match (self, other) {
            (_, Grade::Omega) => true,
            (Grade::Omega, Grade::Nat(_)) => false,
            (Grade::Nat(a), Grade::Nat(b)) => a <= b,
        }
    }

    /// Parse a grade literal: a decimal natural number, or `ω` / `∞` / `inf`.
    ///
    /// Returns `None` for anything else (a negative number, an identifier, an expression) — those
    /// forms are future syntax (`SYNTAX.md` allows a `const` generic parameter or a `comptime`
    /// result), and the parser reports them rather than silently reading them as `ω`. Over-large
    /// literals saturate to `ω`, which is the semiring's own behaviour for an unrepresentable count.
    #[must_use]
    pub fn parse(text: &str) -> Option<Grade> {
        let t = text.trim();
        if t == "ω" || t == "∞" || t == "inf" {
            return Some(Grade::Omega);
        }
        if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(match t.parse::<u32>() {
            Ok(n) => Grade::Nat(n),
            Err(_) => Grade::Omega,
        })
    }
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Grade::Nat(n) => write!(f, "{n}"),
            Grade::Omega => f.write_str("ω"),
        }
    }
}

/// How a declared grade constrains the body: exactly `value` uses, or at most `value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradeBound {
    /// `@consume(s)` — the body must use the parameter exactly `s` times.
    Exact,
    /// `@consume(≤ s)` — the body may use the parameter at most `s` times.
    AtMost,
}

/// A declared parameter grade: `@consume(s)` or `@consume(≤ s)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageGrade {
    pub bound: GradeBound,
    pub value: Grade,
}

impl UsageGrade {
    /// `@consume(s)`.
    #[must_use]
    pub const fn exact(value: Grade) -> Self {
        Self {
            bound: GradeBound::Exact,
            value,
        }
    }

    /// `@consume(≤ s)`.
    #[must_use]
    pub const fn at_most(value: Grade) -> Self {
        Self {
            bound: GradeBound::AtMost,
            value,
        }
    }

    /// Whether a body that uses the parameter `actual` times satisfies this declaration.
    ///
    /// `Exact` demands equality — over-use and under-use are both violations, because the declared
    /// grade is a claim about the body. `AtMost` is the bound form; the caller is still charged the
    /// declared grade (conservative), so under-use never breaks a caller.
    #[must_use]
    pub fn permits(self, actual: Grade) -> bool {
        match self.bound {
            GradeBound::Exact => actual == self.value,
            GradeBound::AtMost => actual.le(self.value),
        }
    }

    /// The requirement in words, for diagnostics: "exactly 1" / "at most 2".
    #[must_use]
    pub fn describe(self) -> String {
        let qualifier = match self.bound {
            GradeBound::Exact => "exactly",
            GradeBound::AtMost => "at most",
        };
        format!("{qualifier} {}", self.value)
    }

    /// The surface spec this requirement came from: `1`, `<= 2`, `ω`.
    ///
    /// This is the round-trip form the parser hands to the AST (the parameter list carries no grade
    /// slot, so an item-level `@consume` attribute carries the spec text) and
    /// [`Self::parse_spec`] reads back. Keeping both directions here means the syntax has exactly one
    /// definition.
    #[must_use]
    pub fn spec(self) -> String {
        match self.bound {
            GradeBound::Exact => self.value.to_string(),
            GradeBound::AtMost => format!("<= {}", self.value),
        }
    }

    /// Read back what [`Self::spec`] wrote.
    ///
    /// Accepts `<=` as well as `≤`, because a hand-written attribute may use either spelling.
    #[must_use]
    pub fn parse_spec(text: &str) -> Option<Self> {
        let t = text.trim();
        match t.strip_prefix("<=").or_else(|| t.strip_prefix('≤')) {
            Some(rest) => Some(Self::at_most(Grade::parse(rest)?)),
            None => Some(Self::exact(Grade::parse(t)?)),
        }
    }
}

/// Evaluate a constant expression over the AST to a grade.
///
/// This is the evaluator an *instantiation* needs: a const generic argument
/// (`GenericArg::Const(AnonConst)`) carries an `Expr`, not a number, and the same evaluator covers
/// array sizes and grade operands once they are carried as expressions. It folds exactly the
/// name-free arithmetic of the semiring — integer literals, `+ - * / %`, parentheses (through the AST
/// shape) and explicit annotations — and returns `None` for anything that mentions a name, a call, or
/// a value that is not a grade (a negative result, division by zero, a non-integer literal).
///
/// Saturation matches [`Grade::add`]/[`Grade::mul`]: an unrepresentable count becomes `ω`, never a
/// smaller number.
#[must_use]
pub fn eval_const_expr(expr: &crate::ast::Expr<'_>) -> Option<Grade> {
    use crate::ast::{BinOp, Expr, Literal};
    match expr {
        Expr::Literal(Literal::Int(lit), _) => match lit {
            crate::ast::IntLit::Small(v) if *v >= 0 && *v <= u32::MAX as i128 => {
                Some(Grade::Nat(*v as u32))
            }
            crate::ast::IntLit::Small(v) if *v > u32::MAX as i128 => Some(Grade::Omega),
            // A negative literal is not an element of the usage semiring.
            _ => None,
        },
        Expr::TypeAnnotated { expr, .. } => eval_const_expr(expr),
        // A braced const argument (`Bucket<{ 2 + 3 }>`) is a block holding one expression statement.
        Expr::Block(body, _) => match body {
            [crate::ast::Stmt::Expression(inner)] => eval_const_expr(inner),
            _ => None,
        },
        Expr::UnaryOp {
            op: crate::ast::UnaryOp::Neg,
            ..
        } => None,
        Expr::BinaryOp {
            left, op, right, ..
        } => {
            let lhs = eval_const_expr(left)?;
            let rhs = eval_const_expr(right)?;
            match op {
                BinOp::Add => Some(lhs.add(rhs)),
                BinOp::Mul => Some(lhs.mul(rhs)),
                BinOp::Sub => match (lhs, rhs) {
                    (Grade::Nat(a), Grade::Nat(b)) if a >= b => Some(Grade::Nat(a - b)),
                    _ => None,
                },
                BinOp::Div => match (lhs, rhs) {
                    (_, Grade::Nat(0)) => None,
                    (Grade::Nat(a), Grade::Nat(b)) => Some(Grade::Nat(a / b)),
                    _ => None,
                },
                BinOp::Rem => match (lhs, rhs) {
                    (_, Grade::Nat(0)) => None,
                    (Grade::Nat(a), Grade::Nat(b)) => Some(Grade::Nat(a % b)),
                    _ => None,
                },
                _ => None,
            }
        }
        // Names, calls and everything else need an environment or the comptime evaluator.
        _ => None,
    }
}

/// The grade a const generic argument denotes, when it is a pure constant.
///
/// This is the reading side an instantiation needs: the argument is recorded as an `AnonConst`, and
/// only its *value* answers "which grade did this instantiation choose?".
#[must_use]
pub fn grade_of_const_arg(arg: &crate::ast::AnonConst<'_>) -> Option<Grade> {
    eval_const_expr(arg.value)
}

/// Fold a *pure constant* grade expression to a grade: `2 + 3` → 5, `2 * 3` → 6, `(1 + 1) * 2` → 4.
///
/// This is the decidable slice of the spec's "`s` may be a `comptime` function result": an operand that
/// mentions no name is a compile-time constant whatever notation it uses, so it is decided here instead
/// of being deferred as if it were symbolic. Identifiers and calls are *not* folded (return `None`) —
/// their value needs an instantiation or the comptime evaluator, which are separate stages
/// (`research/graded-types/DESIGN.md` §6).
///
/// Grammar: `expr := term (('+'|'-') term)*`, `term := factor (('*'|'/'|'%') factor)*`,
/// `factor := digits | '(' expr ')'`. Arithmetic saturates at `ω` on overflow, matching
/// [`Grade::add`]/[`Grade::mul`], so a folded grade can never look *smaller* than the true count.
#[must_use]
pub fn fold_const(text: &str) -> Option<Grade> {
    struct Fold<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl Fold<'_> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn eat(&mut self, byte: u8) -> bool {
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == byte {
                self.pos += 1;
                true
            } else {
                false
            }
        }
        fn expr(&mut self) -> Option<Grade> {
            let mut acc = self.term()?;
            loop {
                if self.eat(b'+') {
                    acc = acc.add(self.term()?);
                } else if self.eat(b'-') {
                    let rhs = self.term()?;
                    acc = match (acc, rhs) {
                        (Grade::Nat(a), Grade::Nat(b)) if a >= b => Grade::Nat(a - b),
                        // A negative grade is not an element of the semiring.
                        _ => return None,
                    };
                } else {
                    return Some(acc);
                }
            }
        }
        fn term(&mut self) -> Option<Grade> {
            let mut acc = self.factor()?;
            loop {
                if self.eat(b'*') {
                    acc = acc.mul(self.factor()?);
                } else if self.eat(b'/') {
                    let rhs = self.factor()?;
                    acc = match (acc, rhs) {
                        (_, Grade::Nat(0)) => return None,
                        (Grade::Nat(a), Grade::Nat(b)) => Grade::Nat(a / b),
                        _ => return None,
                    };
                } else if self.eat(b'%') {
                    let rhs = self.factor()?;
                    acc = match (acc, rhs) {
                        (_, Grade::Nat(0)) => return None,
                        (Grade::Nat(a), Grade::Nat(b)) => Grade::Nat(a % b),
                        _ => return None,
                    };
                } else {
                    return Some(acc);
                }
            }
        }
        fn factor(&mut self) -> Option<Grade> {
            self.skip_ws();
            if self.eat(b'(') {
                let inner = self.expr()?;
                return if self.eat(b')') { Some(inner) } else { None };
            }
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if start == self.pos {
                return None;
            }
            let digits = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
            match digits.parse::<u32>() {
                Ok(n) => Some(Grade::Nat(n)),
                // Beyond `u32` the count is unrepresentable, which is exactly what `ω` means.
                Err(_) => Some(Grade::Omega),
            }
        }
    }

    let mut fold = Fold {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = fold.expr()?;
    fold.skip_ws();
    if fold.pos == fold.bytes.len() {
        Some(value)
    } else {
        None
    }
}

/// `Some(name)` when `is_ident`, else `None` — keeps `const_symbol` allocation-free.
fn is_none_or_ident(is_ident: bool, text: &str) -> Option<&str> {
    if is_ident { Some(text) } else { None }
}

/// What a declared grade's value is.
///
/// `SYNTAX.md` allows three forms: a literal, a `const` generic parameter, or a `comptime` result. The
/// first is decided at definition time; the other two are *symbolic* — their value is a rigid constant
/// expression whose instantiation is not known where the body is checked (see
/// `research/graded-types/DESIGN.md` for the evidence and for the discharge design).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GradeOperand {
    /// A grade literal (`0`, `1`, `ω`).
    Literal(Grade),
    /// A `const` parameter name or a `comptime` call, carried as surface text.
    Symbolic(String),
}

/// The outcome of comparing a declared grade with the body's actual use count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The declaration holds for the body as written — and, for a symbolic grade, for *every*
    /// instantiation. This is the only acceptance worth making at definition time.
    Provable,
    /// The declaration is violated for a reason that does not depend on any instantiation.
    Refuted,
    /// The declaration could hold for some instantiations and not others: the obligation belongs to the
    /// instantiation, which this compiler does not perform (`CheckFnBody` is keyed by `FnId`).
    Deferred,
}

impl Decision {
    /// Whether the checker may accept the declaration without further evidence.
    #[must_use]
    pub fn is_provable(self) -> bool {
        matches!(self, Decision::Provable)
    }

    /// Whether the declaration is violated independently of any instantiation.
    #[must_use]
    pub fn is_refuted(self) -> bool {
        matches!(self, Decision::Refuted)
    }
}

/// A declared parameter grade whose value may be symbolic: `@consume(s)` / `@consume(<= s)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredGrade {
    pub bound: GradeBound,
    pub operand: GradeOperand,
}

/// Render an operand expression for diagnostics: the forms a grade may take, verbatim.
#[must_use]
pub fn expr_text(expr: &crate::ast::Expr<'_>) -> String {
    match expr {
        crate::ast::Expr::Ident(sym, _) => sym.as_str().to_string(),
        crate::ast::Expr::Literal(crate::ast::Literal::Int(lit), _) => lit.to_string(),
        crate::ast::Expr::Call { callee, args, .. } => {
            let rendered: Vec<String> = args.iter().map(expr_text).collect();
            format!("{}({})", expr_text(callee), rendered.join(", "))
        }
        // Only the three grade shapes are rendered; anything else is rejected by `from_expr`.
        _ => "<expression>".to_string(),
    }
}

impl DeclaredGrade {
    /// Classify a carried operand expression into a declaration.
    ///
    /// The three admissible shapes are the spec's: a **constant** (a literal, or a `comptime`
    /// expression that folds — `2 + 3`, `{ 2 + 3 }`), a **`const` parameter** (a bare identifier), and
    /// a **call** (`capacity()`), which is symbolic here because its value needs the comptime
    /// evaluator. Anything else is not a grade, and the parser reports it.
    #[must_use]
    pub fn from_expr(bound: GradeBound, expr: &crate::ast::Expr<'_>) -> Option<Self> {
        if let Some(value) = eval_const_expr(expr) {
            return Some(Self {
                bound,
                operand: GradeOperand::Literal(value),
            });
        }
        match expr {
            crate::ast::Expr::Ident(sym, _) => Some(Self {
                bound,
                operand: GradeOperand::Symbolic(sym.as_str().to_string()),
            }),
            crate::ast::Expr::Call { .. } => Some(Self {
                bound,
                operand: GradeOperand::Symbolic(expr_text(expr)),
            }),
            _ => None,
        }
    }
}

impl From<UsageGrade> for DeclaredGrade {
    fn from(grade: UsageGrade) -> Self {
        Self {
            bound: grade.bound,
            operand: GradeOperand::Literal(grade.value),
        }
    }
}

/// What a signature's `requires` clauses prove about a `const` parameter's value.
///
/// This is the cheap, decidable half of the "symbolic arithmetic" option in
/// `research/graded-types/DESIGN.md` §6: a clause such as `requires N >= 2` is a *precondition* the
/// caller must establish, so `N >= 2` holds for every legal instantiation and a bound of two is
/// therefore provable at definition time — no const value, no solver, no instantiation-keyed check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstRange {
    /// The exact value, when a clause pins it (`requires N == 2`).
    pub exact: Option<Grade>,
    /// A proven lower bound (`requires N >= 2`, `requires 1 <= N`, `requires N > 1`).
    pub lo: Grade,
}

impl ConstRange {
    /// No clause constrains the parameter: the only provable bound is zero.
    pub const UNBOUNDED: ConstRange = ConstRange {
        exact: None,
        lo: Grade::ZERO,
    };

    /// Tighten the lower bound.
    #[must_use]
    pub fn at_least(self, bound: Grade) -> Self {
        Self {
            exact: self.exact,
            lo: if bound.le(self.lo) { self.lo } else { bound },
        }
    }

    /// Pin the exact value (the first clause wins; a contradictory second one is a contract problem,
    /// not a grade problem).
    #[must_use]
    pub fn pin(self, value: Grade) -> Self {
        Self {
            exact: self.exact.or(Some(value)),
            lo: self.lo,
        }
    }
}

/// Read one side of a comparison as an integer literal.
fn literal_grade(expr: &crate::ast::Expr<'_>) -> Option<Grade> {
    match expr {
        crate::ast::Expr::Literal(crate::ast::Literal::Int(lit), _) => match lit {
            crate::ast::IntLit::Small(v) if *v >= 0 && *v <= u32::MAX as i128 => {
                Some(Grade::Nat(*v as u32))
            }
            crate::ast::IntLit::Small(v) if *v > u32::MAX as i128 => Some(Grade::Omega),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `expr` is the bare `const` parameter `name`.
fn is_param(expr: &crate::ast::Expr<'_>, name: Symbol) -> bool {
    matches!(expr, crate::ast::Expr::Ident(sym, _) if *sym == name)
}

/// Derive the bounds a signature's `requires` clauses prove on the `const` parameter `name`.
///
/// Recognised shapes (all of them are comparisons between the parameter and an integer literal):
/// `N >= k`, `N > k`, `k <= N`, `k < N`, and `N == k` (either orientation). Anything else — a
/// compound expression, a call, a different parameter — leaves the range unbounded rather than being
/// guessed at, which keeps the discharge sound: an unrecognised clause simply fails to prove the
/// obligation, and the obligation stays deferred.
#[must_use]
pub fn const_bounds(contracts: &[crate::ast::Contract<'_>], name: Symbol) -> ConstRange {
    use crate::ast::BinOp;

    let mut range = ConstRange::UNBOUNDED;
    for contract in contracts {
        let crate::ast::Contract::Requires(
            crate::ast::Expr::BinaryOp {
                left, op, right, ..
            },
            _,
        ) = contract
        else {
            continue;
        };
        // `N <op> k` — the parameter on the left.
        if is_param(left, name)
            && let Some(k) = literal_grade(right)
        {
            match op {
                BinOp::Ge => range = range.at_least(k),
                BinOp::Gt => range = range.at_least(k.add(Grade::ONE)),
                BinOp::Eq => range = range.pin(k),
                _ => {}
            }
            continue;
        }
        // `k <op> N` — the parameter on the right, mirrored.
        if is_param(right, name)
            && let Some(k) = literal_grade(left)
        {
            match op {
                BinOp::Le => range = range.at_least(k),
                BinOp::Lt => range = range.at_least(k.add(Grade::ONE)),
                BinOp::Eq => range = range.pin(k),
                _ => {}
            }
        }
    }
    range
}

impl DeclaredGrade {
    /// Compare the declaration with the number of uses the body actually contains.
    ///
    /// The symbolic case has exactly one universally provable shape: an **upper bound** on a parameter
    /// the body never uses. Every grade value is a natural number or `ω`, so `0 ≤ s` holds for every
    /// admissible `s` — the declaration is discharged at definition time with no instantiation needed.
    /// Every other symbolic shape (`s`-exact, or an upper bound on a non-zero count) is a claim that
    /// depends on the value of `s`, i.e. on the instantiation, so it is *deferred* rather than guessed
    /// in either direction: accepting it would be unsound (the use count may exceed the bound), and
    /// rejecting it would be a false error (the instantiation may satisfy it).
    #[must_use]
    pub fn decide(&self, actual: Grade) -> Decision {
        match &self.operand {
            GradeOperand::Literal(value) => {
                let holds = UsageGrade {
                    bound: self.bound,
                    value: *value,
                }
                .permits(actual);
                if holds {
                    Decision::Provable
                } else {
                    Decision::Refuted
                }
            }
            GradeOperand::Symbolic(_) => match (self.bound, actual) {
                // `≤ s` with zero uses holds for every grade value.
                (GradeBound::AtMost, Grade::Nat(0)) => Decision::Provable,
                _ => Decision::Deferred,
            },
        }
    }

    /// Decide the declaration using the bounds the signature proves about the constant expression.
    ///
    /// A clause that pins the value (`requires N == 2`) turns the obligation into an ordinary literal
    /// comparison. Otherwise a proven **lower bound** discharges an upper bound: if the body uses the
    /// parameter `actual` times and the signature guarantees `N >= lo >= actual`, then `actual <= N`
    /// holds for every instantiation the caller may legally create — a universal proof, obtained
    /// without a const evaluator because the clause is a *precondition*, not a fact about one
    /// instantiation.
    #[must_use]
    pub fn decide_in(&self, actual: Grade, range: ConstRange) -> Decision {
        if !self.is_symbolic() {
            return self.decide(actual);
        }
        if let Some(exact) = range.exact {
            let pinned = DeclaredGrade {
                bound: self.bound,
                operand: GradeOperand::Literal(exact),
            };
            return pinned.decide(actual);
        }
        match self.bound {
            // `≤ s` with zero uses holds for every grade value.
            GradeBound::AtMost if actual.le(range.lo) => Decision::Provable,
            _ => Decision::Deferred,
        }
    }

    /// The declaration in words, for diagnostics: "exactly N" / "at most 2".
    #[must_use]
    pub fn describe(&self) -> String {
        let qualifier = match self.bound {
            GradeBound::Exact => "exactly",
            GradeBound::AtMost => "at most",
        };
        match &self.operand {
            GradeOperand::Literal(value) => format!("{qualifier} {value}"),
            GradeOperand::Symbolic(text) => format!("{qualifier} {text}"),
        }
    }

    /// The literal declaration a pinned bound makes this equivalent to: `N == 3` with `@consume(N)`
    /// is `exactly 3`, and a diagnostic should say so rather than quoting the symbol.
    #[must_use]
    pub fn pinned(&self, range: ConstRange) -> Option<Self> {
        range.exact.map(|value| Self {
            bound: self.bound,
            operand: GradeOperand::Literal(value),
        })
    }

    /// The bare constant name a symbolic operand refers to, when it is one (`N` in `<= N`).
    ///
    /// A `comptime` call (`capacity()`) is deliberately *not* a name: no clause can bound it, so the
    /// caller treats it as unconstrained instead of matching it against something by accident.
    #[must_use]
    pub fn const_symbol(&self) -> Option<&str> {
        match &self.operand {
            GradeOperand::Symbolic(text) => {
                let t = text.trim();
                let is_ident = !t.is_empty()
                    && t.chars()
                        .next()
                        .is_some_and(|c| c.is_alphabetic() || c == '_')
                    && t.chars().all(|c| c.is_alphanumeric() || c == '_');
                is_none_or_ident(is_ident, t)
            }
            GradeOperand::Literal(_) => None,
        }
    }

    /// Whether the declaration needs an instantiation to decide.
    #[must_use]
    pub fn is_symbolic(&self) -> bool {
        matches!(self.operand, GradeOperand::Symbolic(_))
    }

    /// The surface spec this declaration came from: `1`, `<= 2`, `N`, `<= capacity()`.
    ///
    /// This is the round-trip form the parser hands to the AST (the parameter list carries no grade
    /// slot, so an item-level `@consume` attribute carries the spec text) and [`Self::parse_spec`]
    /// reads back, so the syntax has exactly one definition.
    #[must_use]
    pub fn spec(&self) -> String {
        let text = match &self.operand {
            GradeOperand::Literal(value) => value.to_string(),
            GradeOperand::Symbolic(text) => text.clone(),
        };
        match self.bound {
            GradeBound::Exact => text,
            GradeBound::AtMost => format!("<= {text}"),
        }
    }

    /// Parse the surface spec: `1`, `<= 2`, `ω`, `N`, `g(1)`, `<= capacity()`.
    ///
    /// A symbolic operand keeps its surface text, because the two consumers disagree about what they
    /// need from it: the diagnostic quotes it back verbatim, and the (future) instantiation hook
    /// evaluates it against a const environment.
    #[must_use]
    pub fn parse_spec(text: &str) -> Option<Self> {
        let t = text.trim();
        let (bound, rest) = match t.strip_prefix("<=").or_else(|| t.strip_prefix('≤')) {
            Some(rest) => (GradeBound::AtMost, rest.trim()),
            None => (GradeBound::Exact, t),
        };
        // A pure constant expression (`2 + 3`) is a grade literal in disguise — the spec's
        // "comptime result" form for operands that mention no name.
        if let Some(value) = fold_const(rest) {
            return Some(Self {
                bound,
                operand: GradeOperand::Literal(value),
            });
        }
        if let Some(value) = Grade::parse(rest) {
            return Some(Self {
                bound,
                operand: GradeOperand::Literal(value),
            });
        }
        // A symbolic operand must be a plausible constant expression, not arbitrary junk: an
        // identifier, a qualified path, or a call of one. Anything else is a syntax error, which the
        // parser reports; accepting garbage here would turn it into a silent `ω`-like grade.
        let looks_symbolic = !rest.is_empty()
            && rest.chars().all(|c| {
                c.is_alphanumeric() || matches!(c, '_' | ':' | '(' | ')' | ',' | ' ' | '.' | '-')
            })
            && rest
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_');
        if looks_symbolic {
            return Some(Self {
                bound,
                operand: GradeOperand::Symbolic(rest.to_string()),
            });
        }
        None
    }
}

/// The graded binders an item declares, decoded from its synthesized `@consume` annotation.
///
/// The parser writes one named argument per binder (`name = "1"` / `name = "<= 2"`) because the
/// parameter list carries no grade slot; this is the single reader of that encoding.
#[must_use]
pub fn declared_grades<'a>(
    attributes: &'a [crate::ast::Attribute<'a>],
) -> Vec<(Symbol, DeclaredGrade, &'a crate::ast::Expr<'a>)> {
    let mut out = Vec::new();
    for attr in attributes {
        // The declaration form is carried in the synthesized annotation's *name*: `consume` for
        // `@consume(s)` and `consume_le` for `@consume(<= s)`. The operand is a real expression node,
        // so its shape survives into the checker (which can evaluate a `comptime` call and fold a
        // constant) instead of being flattened into text here.
        let bound = if attr.name.eq_str("consume") {
            GradeBound::Exact
        } else if attr.name.eq_str("consume_le") {
            GradeBound::AtMost
        } else {
            continue;
        };
        for (param, expr) in &attr.named_args {
            if let Some(grade) = DeclaredGrade::from_expr(bound, expr) {
                out.push((*param, grade, expr));
            }
        }
    }
    // The two declaration forms live on two synthesized annotations, so collecting them groups by form
    // rather than by parameter. Source order is derivable (each operand carries its own span) and it is
    // what callers expect — diagnostics appear in the order the author wrote the parameters.
    out.sort_by_key(|(_, _, expr)| expr.span().start);
    out
}

/// How many times `name` occurs in `body`.
///
/// Occurrence counting, which is what the spec's *subject grade* means ("how many times `x` is used
/// in the function body"). A path segment counts once, and a shadowing binder inside the body is
/// counted as a use of the outer name — a conservative over-count, which can only make a declared
/// grade violation louder, never hide one.
#[must_use]
pub fn count_uses(body: &[crate::ast::Stmt<'_>], name: Symbol) -> Grade {
    struct Counter {
        name: Symbol,
        count: u32,
    }
    impl<'ast, 'input> crate::ast::visit::Visitor<'ast, 'input> for Counter {
        type Result = ();
        fn visit_ident(&mut self, ident: Symbol, _span: &'ast crate::ast::Span) {
            if ident == self.name {
                self.count = self.count.saturating_add(1);
            }
        }
    }
    use crate::ast::visit::Visitor as _;
    let mut counter = Counter { name, count: 0 };
    for stmt in body {
        counter.visit_stmt(stmt);
    }
    Grade::Nat(counter.count)
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// The quantitative axioms the spec requires of every built-in semiring.
    #[test]
    fn the_usage_semiring_satisfies_the_quantitative_axioms() {
        let grades = [
            Grade::Nat(0),
            Grade::Nat(1),
            Grade::Nat(2),
            Grade::Nat(u32::MAX),
            Grade::Omega,
        ];
        assert_ne!(Grade::ONE, Grade::ZERO, "1 != 0");
        for r in grades {
            for s in grades {
                // `r + s = 0` implies `r = s = 0`.
                if r.add(s) == Grade::ZERO {
                    assert_eq!(r, Grade::ZERO, "{r} + {s} wrapped to zero");
                    assert_eq!(s, Grade::ZERO);
                }
                // `r * s = 0` implies `r = 0` or `s = 0`.
                if r.mul(s) == Grade::ZERO {
                    assert!(
                        r == Grade::ZERO || s == Grade::ZERO,
                        "{r} * {s} collapsed to zero"
                    );
                }
                // Monotonicity of multiplication over the pre-order, the property propagation needs.
                if r.le(s) {
                    assert!(r.mul(Grade::Nat(2)).le(s.mul(Grade::Nat(2))));
                }
            }
        }
    }

    /// Addition and multiplication are commutative, associative, and distribute as a semiring.
    #[test]
    fn plus_and_times_are_a_commutative_semiring() {
        let grades = [Grade::Nat(0), Grade::Nat(1), Grade::Nat(3), Grade::Omega];
        for a in grades {
            for b in grades {
                assert_eq!(a.add(b), b.add(a));
                assert_eq!(a.mul(b), b.mul(a));
                for c in grades {
                    assert_eq!(a.add(b).add(c), a.add(b.add(c)));
                    assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
                    assert_eq!(
                        a.mul(b.add(c)),
                        a.mul(b).add(a.mul(c)),
                        "distributivity broke for {a}, {b}, {c}"
                    );
                }
            }
        }
        // Identities and absorption.
        for a in grades {
            assert_eq!(a.add(Grade::ZERO), a);
            assert_eq!(a.mul(Grade::ONE), a);
            assert_eq!(a.mul(Grade::ZERO), Grade::ZERO);
            assert_eq!(a.add(Grade::Omega), Grade::Omega);
        }
    }

    /// Overflow saturates at the top instead of wrapping to a small count (which would claim a
    /// parameter is used less than it is).
    #[test]
    fn overflow_saturates_at_omega() {
        assert_eq!(Grade::Nat(u32::MAX).add(Grade::Nat(1)), Grade::Omega);
        assert_eq!(Grade::Nat(u32::MAX).mul(Grade::Nat(2)), Grade::Omega);
    }

    /// `Exact` rejects both over- and under-use; `AtMost` accepts under-use and rejects over-use.
    #[test]
    fn declarations_check_the_inferred_count() {
        let exact_one = UsageGrade::exact(Grade::Nat(1));
        assert!(exact_one.permits(Grade::Nat(1)));
        assert!(!exact_one.permits(Grade::ZERO), "under-use violates exact");
        assert!(!exact_one.permits(Grade::Nat(2)), "over-use violates exact");

        let at_most_two = UsageGrade::at_most(Grade::Nat(2));
        assert!(at_most_two.permits(Grade::ZERO));
        assert!(at_most_two.permits(Grade::Nat(2)));
        assert!(!at_most_two.permits(Grade::Nat(3)));

        // `ω` as a bound accepts every finite count; `ω` as an actual count exceeds any finite bound.
        let at_most_omega = UsageGrade::at_most(Grade::Omega);
        assert!(at_most_omega.permits(Grade::Nat(u32::MAX)));
        assert!(!UsageGrade::at_most(Grade::Nat(1)).permits(Grade::Omega));
        assert!(UsageGrade::exact(Grade::Omega).permits(Grade::Omega));
    }

    /// Only the documented literal forms parse; anything else is reported rather than read as `ω`.
    #[test]
    fn literal_forms_parse_exactly_as_documented() {
        assert_eq!(Grade::parse("0"), Some(Grade::Nat(0)));
        assert_eq!(Grade::parse("2"), Some(Grade::Nat(2)));
        assert_eq!(Grade::parse(" 3 "), Some(Grade::Nat(3)));
        assert_eq!(Grade::parse("ω"), Some(Grade::Omega));
        assert_eq!(Grade::parse("∞"), Some(Grade::Omega));
        assert_eq!(Grade::parse("inf"), Some(Grade::Omega));
        assert_eq!(Grade::parse(""), None);
        assert_eq!(Grade::parse("-1"), None);
        assert_eq!(
            Grade::parse("n"),
            None,
            "a const parameter is future syntax"
        );
        assert_eq!(Grade::parse("1 + 1"), None);
        // Larger than u32 saturates to the top rather than failing.
        assert_eq!(Grade::parse("99999999999999999999"), Some(Grade::Omega));
    }

    /// `spec()` and `parse_spec()` are inverses — the parser writes the spec, the checker reads it
    /// back, and a drift between the two would silently change what is enforced.
    #[test]
    fn the_surface_spec_round_trips() {
        for grade in [
            UsageGrade::exact(Grade::Nat(0)),
            UsageGrade::exact(Grade::Nat(1)),
            UsageGrade::exact(Grade::Omega),
            UsageGrade::at_most(Grade::Nat(2)),
            UsageGrade::at_most(Grade::Omega),
        ] {
            let spec = grade.spec();
            assert_eq!(
                UsageGrade::parse_spec(&spec),
                Some(grade),
                "spec `{spec}` did not round-trip"
            );
        }
        // A hand-written attribute may spell the bound with `≤`.
        assert_eq!(
            UsageGrade::parse_spec("≤ 3"),
            Some(UsageGrade::at_most(Grade::Nat(3)))
        );
        assert_eq!(UsageGrade::parse_spec("n"), None);
    }

    /// The scope for a grade the parser cannot express yet is reported, not guessed.
    #[test]
    fn a_plain_word_is_not_a_grade() {
        for text in ["exactly", "one", "--1", "1.0"] {
            assert_eq!(Grade::parse(text), None, "`{text}` parsed as a grade");
        }
    }

    /// A symbolic operand is decided by exactly one universally valid rule: `≤ s` on a parameter the
    /// body never uses holds for every grade value (they are all at least zero). Every other symbolic
    /// shape depends on the instantiation, so it is *deferred* — neither accepted (unsound: the bound
    /// may be exceeded) nor refuted (false error: the instantiation may satisfy it).
    #[test]
    fn symbolic_grades_are_decided_by_their_own_rule() {
        let at_most_n = DeclaredGrade::parse_spec("<= N").expect("symbolic spec");
        assert!(at_most_n.is_symbolic());
        assert_eq!(at_most_n.decide(Grade::ZERO), Decision::Provable);
        assert_eq!(at_most_n.decide(Grade::Nat(1)), Decision::Deferred);
        assert_eq!(at_most_n.decide(Grade::Omega), Decision::Deferred);

        // `Exact` over a rigid parameter is never a property of the body alone.
        let exact_n = DeclaredGrade::parse_spec("N").expect("symbolic spec");
        assert_eq!(exact_n.decide(Grade::ZERO), Decision::Deferred);
        assert_eq!(exact_n.decide(Grade::Nat(3)), Decision::Deferred);

        // A `comptime` call is symbolic for the same reason: its value is not evaluated here.
        let comptime = DeclaredGrade::parse_spec("<= capacity()").expect("symbolic spec");
        assert_eq!(comptime.decide(Grade::Nat(2)), Decision::Deferred);
        assert_eq!(comptime.decide(Grade::ZERO), Decision::Provable);
    }

    /// Literal declarations keep the fully decidable behaviour.
    #[test]
    fn literal_declarations_are_decided_exactly() {
        let exact_one: DeclaredGrade = UsageGrade::exact(Grade::Nat(1)).into();
        assert_eq!(exact_one.decide(Grade::Nat(1)), Decision::Provable);
        assert_eq!(exact_one.decide(Grade::Nat(2)), Decision::Refuted);
        assert_eq!(exact_one.decide(Grade::ZERO), Decision::Refuted);

        let at_most_two: DeclaredGrade = UsageGrade::at_most(Grade::Nat(2)).into();
        assert_eq!(at_most_two.decide(Grade::ZERO), Decision::Provable);
        assert_eq!(at_most_two.decide(Grade::Nat(3)), Decision::Refuted);
        assert_eq!(at_most_two.decide(Grade::Omega), Decision::Refuted);
    }

    /// Symbolic specs round-trip too — the AST carrier writes `spec()` and the grader reads it back.
    #[test]
    fn symbolic_specs_round_trip() {
        for text in ["N", "<= N", "capacity()", "<= capacity()"] {
            let parsed = DeclaredGrade::parse_spec(text).expect(text);
            assert_eq!(parsed.spec(), text, "spec `{text}` did not round-trip");
        }
        // A pure constant expression is folded, not stored as a symbol (see
        // `constant_operands_fold_to_grades`); genuine junk is still reported.
        for bad in ["+", "<= ", "42abc!!", "--1"] {
            assert_eq!(
                DeclaredGrade::parse_spec(bad),
                None,
                "`{bad}` parsed as a grade"
            );
        }
    }

    /// A `requires` clause that bounds the constant turns an instantiation-dependent obligation into a
    /// universal one, because the clause is a precondition on every legal caller.
    #[test]
    fn contract_bounds_discharge_a_symbolic_upper_bound() {
        let at_most_n = DeclaredGrade::parse_spec("<= N").expect("symbolic spec");
        let bounded = ConstRange::UNBOUNDED.at_least(Grade::Nat(2));
        assert_eq!(
            at_most_n.decide_in(Grade::Nat(2), bounded),
            Decision::Provable
        );
        assert_eq!(
            at_most_n.decide_in(Grade::Nat(3), bounded),
            Decision::Deferred,
            "three uses exceed the proven lower bound of two"
        );
        assert_eq!(
            at_most_n.decide_in(Grade::ZERO, ConstRange::UNBOUNDED),
            Decision::Provable
        );

        // A pinned value behaves exactly like a literal, in both directions.
        let exact_n = DeclaredGrade::parse_spec("N").expect("symbolic spec");
        let pinned = ConstRange::UNBOUNDED.pin(Grade::Nat(3));
        assert_eq!(exact_n.decide_in(Grade::Nat(3), pinned), Decision::Provable);
        assert_eq!(exact_n.decide_in(Grade::Nat(2), pinned), Decision::Refuted);

        // A literal declaration ignores the bounds entirely.
        let exact_one: DeclaredGrade = UsageGrade::exact(Grade::Nat(1)).into();
        assert_eq!(
            exact_one.decide_in(Grade::Nat(2), bounded),
            Decision::Refuted
        );
    }

    /// A later clause can only tighten the range, never widen it.
    #[test]
    fn bounds_only_tighten() {
        let tight = ConstRange::UNBOUNDED.at_least(Grade::Nat(3));
        assert_eq!(tight.at_least(Grade::Nat(1)).lo, Grade::Nat(3));
        assert_eq!(tight.at_least(Grade::Nat(5)).lo, Grade::Nat(5));
        let pinned = tight.pin(Grade::Nat(4));
        assert_eq!(pinned.exact, Some(Grade::Nat(4)));
        assert_eq!(
            pinned.pin(Grade::Nat(9)).exact,
            Some(Grade::Nat(4)),
            "the first pin wins; a contradictory second clause is a contract problem"
        );
    }

    /// A pure constant operand is a literal in disguise, so it is decided rather than deferred.
    #[test]
    fn constant_operands_fold_to_grades() {
        assert_eq!(fold_const("2 + 3"), Some(Grade::Nat(5)));
        assert_eq!(fold_const("(1 + 1) * 2"), Some(Grade::Nat(4)));
        assert_eq!(fold_const("7 / 2"), Some(Grade::Nat(3)));
        assert_eq!(fold_const("7 % 4"), Some(Grade::Nat(3)));
        assert_eq!(fold_const(" 3 - 1 "), Some(Grade::Nat(1 + 1)));
        // Anything that mentions a name is not folded: its value needs an instantiation or the
        // comptime evaluator.
        assert_eq!(fold_const("N"), None);
        assert_eq!(fold_const("N + 1"), None);
        assert_eq!(fold_const("capacity()"), None);
        // Ill-formed or out-of-semiring arithmetic is reported, not guessed.
        assert_eq!(fold_const("1 - 2"), None, "no negative grades");
        assert_eq!(fold_const("1 / 0"), None);
        assert_eq!(fold_const("(1 + 2"), None);
        assert_eq!(fold_const("1 +"), None);

        // The folder is wired into the spec parser, so `@consume(2 + 3)` is `exactly 5`.
        let folded = DeclaredGrade::parse_spec("<= 1 + 1").expect("constant operand");
        assert_eq!(folded.bound, GradeBound::AtMost);
        assert_eq!(folded.operand, GradeOperand::Literal(Grade::Nat(2)));
        assert_eq!(folded.decide(Grade::Nat(2)), Decision::Provable);
        assert_eq!(folded.decide(Grade::Nat(3)), Decision::Refuted);
    }

    /// The rendered requirement is what the diagnostic quotes back to the user.
    #[test]
    fn the_documented_requirement_report_reads_naturally() {
        assert_eq!(UsageGrade::exact(Grade::Nat(1)).describe(), "exactly 1");
        assert_eq!(
            UsageGrade::at_most(Grade::Omega).describe(),
            "at most ω",
            "the bound form quotes the top element back verbatim"
        );
        assert_eq!(format!("{}", Grade::Omega), "ω");
        assert_eq!(format!("{}", Grade::Nat(7)), "7");
    }
}
