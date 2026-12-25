//! Control-flow graph (CFG) infrastructure for Ponent.
//!
//! NOTE: this module is named `cfg_graph` because `src/hir/cfg.rs` is
//! already taken by the `@cfg` CONDITIONAL-COMPILATION evaluator (a
//! different "cfg").
//!
//! The graph is the standard block-and-terminator design (rustc MIR:
//! straight-line statements per block, a terminator deciding the
//! successors; ante: index-based block ids; GHC Cmm: open/close blocks).
//! It is built per function body from the HIR and is the shared
//! infrastructure for any flow-sensitive pass (borrow-check liveness,
//! reachability, dead-code, comptime analysis).

use crate::ast::FileId;
use crate::ast::UnaryOp;
use crate::diagnostics::Diagnostic;
use crate::diagnostics::ErrCode;
use crate::hir::hir::{HirExpr, HirStmt};
use crate::hir::place::place_is_prefix_of;
use crate::hir::types::{FrozenPlace, LoanKind, ViewStep};
use crate::symbol::Symbol;
use std::collections::{HashMap, HashSet};

/// Index-based block identifier (ante-style: cheap, stable).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct BlockId(pub usize);

/// Span-aware non-Copy binding set: falls back to name sets for callers
/// without binding facts, and uses BindingId identity at identifier spans
/// when available (shadowing-safe).
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct NonCopySet {
    names: HashSet<Symbol>,
    bindings: HashSet<crate::hir::types::BindingId>,
    uses_by_span: HashMap<(crate::ast::FileId, u32, u32), crate::hir::types::BindingId>,
    defs_by_span: HashMap<(crate::ast::FileId, u32, u32), crate::hir::types::BindingId>,
}
impl NonCopySet {
    fn span_key(span: crate::ast::Span) -> (crate::ast::FileId, u32, u32) {
        (span.file, span.start, span.end)
    }
    fn from_names(names: &[Symbol]) -> Self {
        Self {
            names: names.iter().copied().collect(),
            ..Self::default()
        }
    }
    fn from_facts(names: &[Symbol], facts: &crate::hir::polonius::BindingFacts) -> Self {
        Self {
            names: names.iter().copied().collect(),
            bindings: facts.non_copy_bindings.iter().copied().collect(),
            uses_by_span: facts
                .uses
                .iter()
                .map(|(span, _, id)| (Self::span_key(*span), *id))
                .collect(),
            defs_by_span: facts
                .defs
                .iter()
                .map(|(span, _, id)| (Self::span_key(*span), *id))
                .collect(),
        }
    }
    fn contains(&self, name: &Symbol) -> bool {
        self.names.contains(name)
    }
    fn contains_at(&self, name: &Symbol, span: crate::ast::Span) -> bool {
        if !self.bindings.is_empty()
            && let Some(id) = self.uses_by_span.get(&Self::span_key(span))
        {
            return self.bindings.contains(id);
        }
        self.names.contains(name)
    }
    fn insert(&mut self, name: Symbol) {
        self.names.insert(name);
    }
    fn insert_def(&mut self, name: Symbol, span: crate::ast::Span) {
        self.names.insert(name);
        if let Some(id) = self.defs_by_span.get(&Self::span_key(span)) {
            self.bindings.insert(*id);
        }
    }
    fn merge(&mut self, other: &Self) {
        self.names.extend(other.names.iter().copied());
        self.bindings.extend(other.bindings.iter().copied());
        self.uses_by_span.extend(other.uses_by_span.iter().map(|(k, v)| (*k, *v)));
        self.defs_by_span.extend(other.defs_by_span.iter().map(|(k, v)| (*k, *v)));
    }
}

/// Terminator<'input> of a basic block: decides the successors.
#[derive(Clone, Debug)]
pub enum Terminator<'input> {
    /// Unconditional jump.
    Goto(BlockId),
    /// Conditional branch (`if` / `if let`): cond true → `then_`, false → `else_`.
    Branch {
        cond: Box<HirExpr<'input>>,
        then_: BlockId,
        else_: BlockId,
    },
    /// Conservative dual-edge branch for a `match` arm whose pattern is
    /// REFUTABLE but cannot be synthesized into a boolean `HirExpr`
    /// condition (Enum / Struct / Tuple / Or / Slice).  Both successors
    /// are possible — the pattern may match OR fail — so both the arm
    /// body (`then_`) and the fall-through (`else_` = the next arm's test
    /// block / the match exit) stay reachable.  A `Goto(then_)` here
    /// would sever the edge to later arms, making them unreachable for
    /// the flow-sensitive analyses (borrow / move) — an under-
    /// approximation that hides use-after-move and freeze conflicts.
    Switch { then_: BlockId, else_: BlockId },
    /// Function exit (`return`).
    Return,
    /// `leave with` exit.
    Leave,
    /// No valid successor (statement-list end without return).
    Unreachable,
}

/// A basic block: a maximal straight-line sequence of statements plus a
/// terminator.
#[derive(Clone, Debug)]
pub struct BasicBlock<'input> {
    pub stmts: Vec<HirStmt<'input>>,
    pub terminator: Option<Terminator<'input>>,
}

impl<'input> BasicBlock<'input> {
    fn new() -> Self {
        BasicBlock {
            stmts: Vec::new(),
            terminator: None,
        }
    }
}

/// The control-flow graph of one function body.
#[derive(Clone, Debug)]
pub struct CfgGraph<'input> {
    blocks: Vec<BasicBlock<'input>>,
    entry: BlockId,
    successors: Vec<Vec<BlockId>>,
    predecessors: Vec<Vec<BlockId>>,
    /// Back edges: `(from, to)` where `to` is an ancestor of `from` in a
    /// DFS from the entry — these form the loop edges.
    back_edges: Vec<(BlockId, BlockId)>,
}

impl<'input> CfgGraph<'input> {
    pub fn build_function(
        body: &[HirStmt<'input>],
        finally: &[HirStmt<'input>],
    ) -> CfgGraph<'input> {
        let mut b = CfgBuilder::new();
        // The entry is the FIRST block (build_seq always starts a new block
        // for the sequence).  The return value of build_seq is `(entry, exit)`:
        // the entry is block 0 and the exit is the fallthrough block (`None`
        // when the sequence ends in return/leave).
        let (entry, exit) = b.build_seq(body, None);
        b.attach_finally(finally, exit);
        b.finish(entry)
    }

    pub fn entry(&self) -> BlockId {
        self.entry
    }

    /// Validate the graph's structural invariants: every edge target exists,
    /// the stored successor/predecessor tables mirror the terminators exactly,
    /// and back edges name real forward edges.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.blocks.len();
        if self.entry.0 >= n {
            return Err(format!("entry {:?} is out of range for {} blocks", self.entry, n));
        }
        if self.successors.len() != n || self.predecessors.len() != n {
            return Err(format!(
                "edge tables ({}, {}) do not match block count {}",
                self.successors.len(),
                self.predecessors.len(),
                n
            ));
        }
        let mut reverse: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(term) = &block.terminator else {
                return Err(format!("block {i} has no terminator"));
            };
            let expected: Vec<BlockId> = match term {
                Terminator::Goto(t) => vec![*t],
                Terminator::Branch { then_, else_, .. } | Terminator::Switch { then_, else_ } => {
                    vec![*then_, *else_]
                }
                Terminator::Return | Terminator::Leave | Terminator::Unreachable => Vec::new(),
            };
            if expected != self.successors[i] {
                return Err(format!(
                    "block {i} successors {:?} do not match terminator {:?}",
                    self.successors[i], expected
                ));
            }
            for &s in &expected {
                if s.0 >= n {
                    return Err(format!("block {i} has out-of-range edge target {s:?}"));
                }
                reverse[s.0].push(BlockId(i));
            }
        }
        if reverse != self.predecessors {
            return Err("predecessor table does not mirror successor edges".to_string());
        }
        for &(from, to) in &self.back_edges {
            if from.0 >= n || to.0 >= n || !self.successors[from.0].contains(&to) {
                return Err(format!("back edge {:?} -> {:?} is not a real edge", from, to));
            }
        }
        Ok(())
    }

    pub fn blocks(&self) -> &[BasicBlock<'input>] {
        &self.blocks
    }

    pub fn block(&self, id: BlockId) -> &BasicBlock<'input> {
        &self.blocks[id.0]
    }

    pub fn successors(&self, id: BlockId) -> &[BlockId] {
        &self.successors[id.0]
    }

    pub fn predecessors(&self, id: BlockId) -> &[BlockId] {
        &self.predecessors[id.0]
    }

    /// Whether `to` is reachable from `from` via the FORWARD edges only
    /// (back-edges excluded) — the path-order birth bound.  A back-edge
    /// conflates a PRE-issuance execution in an earlier iteration with a
    /// same-iteration path after the issuance (Case B: the
    /// mutual reachability wrongly hid a mutation of a frozen variable in
    /// a different block of the same loop iteration).
    pub fn forward_reaches(&self, from: BlockId, to: BlockId) -> bool {
        let mut visited = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if b == to {
                return true;
            }
            if visited[b.0] {
                continue;
            }
            visited[b.0] = true;
            for &s in self.successors(b) {
                if self.back_edges.contains(&(b, s)) {
                    continue; // skip the back-edge (the loop conflation)
                }
                stack.push(s);
            }
        }
        false
    }

    /// Whether `to` is reachable from `from` via the forward edges (the
    /// CFG forward reachability — for the loan issuance-bound check).
    pub fn reaches(&self, from: BlockId, to: BlockId) -> bool {
        let mut visited = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if b == to {
                return true;
            }
            if visited[b.0] {
                continue;
            }
            visited[b.0] = true;
            for &s in self.successors(b) {
                stack.push(s);
            }
        }
        false
    }

    /// Whether `from` dominates `to` — every path from the ENTRY block to
    /// `to` passes through `from`.  The loan birth bound needs this
    /// Back edges (loop edges) of the graph.
    pub fn back_edges(&self) -> &[(BlockId, BlockId)] {
        &self.back_edges
    }

    /// Compute the per-block variable liveness (backward dataflow): a
    /// variable is live at a block's entry if it is used in the block or
    /// live at the entry of a successor.  This is the "live until last
    /// use" machinery (rustc NLL: sparse interval sets; here: block-level
    /// fixpoint over the CFG).
    ///
    /// The liveness is an over-approximation (defs are not subtracted —
    /// a variable counts as live from the entry of any block that uses it
    /// or a successor), which is the conservative direction for the
    /// borrow-check consumer: a loan (source S, borrow variable B) is
    /// live at block Q iff B is live at Q.
    pub fn compute_var_liveness(&self) -> VarLiveness {
        let n = self.blocks.len();
        // uses(b): variables appearing in block b's statements/terminator.
        let mut uses: Vec<HashSet<Symbol>> = (0..n).map(|_| HashSet::new()).collect();
        for (i, blk) in self.blocks.iter().enumerate() {
            for stmt in &blk.stmts {
                for v in used_vars_in_stmt(stmt) {
                    uses[i].insert(v);
                }
            }
            if let Some(Terminator::Branch { cond, .. }) = &blk.terminator {
                for v in used_vars_in_expr(cond) {
                    uses[i].insert(v);
                }
            }
        }
        // Backward fixpoint: live_in(b) = uses(b) ∪ ⋃ live_in(succ(b)).
        let mut live_in: Vec<HashSet<Symbol>> = (0..n).map(|_| HashSet::new()).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..n {
                let mut cur: HashSet<Symbol> = uses[i].clone();
                for &s in &self.successors[i] {
                    cur.extend(live_in[s.0].iter().cloned());
                }
                if cur != live_in[i] {
                    live_in[i] = cur;
                    changed = true;
                }
            }
        }
        VarLiveness { live_in }
    }

    /// Point-level variable liveness (backward dataflow at statement
    /// granularity): a variable is live at a statement point if it is used
    /// at that statement, at a later statement in the same block, or at
    /// the entry of a successor block.  This delivers the point-level
    /// "last use"
    /// precision even WITHIN a block (the borrow variable's last use ends
    /// the loan at the exact statement, not the block).
    pub fn compute_point_liveness(&self) -> PointLiveness {
        let n = self.blocks.len();
        // uses(b)[i]: variables used by block b's i-th statement, with the
        // terminator's uses at index stmts.len().
        let mut uses: Vec<Vec<HashSet<Symbol>>> = Vec::new();
        for blk in &self.blocks {
            let mut b: Vec<HashSet<Symbol>> = blk
                .stmts
                .iter()
                .map(|s| used_vars_in_stmt(s).into_iter().collect())
                .collect();
            let mut t = HashSet::new();
            if let Some(Terminator::Branch { cond, .. }) = &blk.terminator {
                for v in used_vars_in_expr(cond) {
                    t.insert(v);
                }
            }
            b.push(t);
            uses.push(b);
        }
        // Backward fixpoint over points: live(b,i) = uses(b,i) ∪ live(b,i+1)
        // within the block; the terminator point joins the successors.
        let mut live_at: Vec<Vec<HashSet<Symbol>>> = uses.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                let len = live_at[b].len();
                let mut cur: HashSet<Symbol> = uses[b][len - 1].clone();
                for &s in &self.successors[b] {
                    cur.extend(live_at[s.0][0].iter().cloned());
                }
                if cur != live_at[b][len - 1] {
                    live_at[b][len - 1] = cur;
                    changed = true;
                }
                for i in (0..len - 1).rev() {
                    let mut cur: HashSet<Symbol> = uses[b][i].clone();
                    cur.extend(live_at[b][i + 1].iter().cloned());
                    if cur != live_at[b][i] {
                        live_at[b][i] = cur;
                        changed = true;
                    }
                }
            }
        }
        // Compress the live sets into per-variable sparse intervals
        // (rustc's SparseIntervalMatrix concept — a variable is typically
        // live over a contiguous range, from its definition to its last
        // use).
        let mut intervals: Vec<HashMap<Symbol, Vec<(usize, usize)>>> = Vec::new();
        for blk_live in &live_at {
            let mut by_var: HashMap<Symbol, Vec<usize>> = HashMap::new();
            for (i, vars) in blk_live.iter().enumerate() {
                for v in vars {
                    by_var.entry(*v).or_default().push(i);
                }
            }
            let mut runs_map = HashMap::new();
            for (v, mut pts) in by_var {
                pts.sort_unstable();
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for p in pts {
                    match runs.last_mut() {
                        Some((_, end)) if *end + 1 == p => *end = p,
                        _ => runs.push((p, p)),
                    }
                }
                runs_map.insert(v, runs);
            }
            intervals.push(runs_map);
        }
        PointLiveness { uses, intervals }
    }
}

/// Per-block variable liveness (live at block entry).
#[derive(Clone, Debug)]
pub struct VarLiveness {
    live_in: Vec<HashSet<Symbol>>,
}

/// A point in the CFG: a statement position within a block.  Point-level
/// liveness (rustc's point granularity) delivers the point-level
/// "last use"
/// precision even WITHIN a block — the block-level approximation could
/// not distinguish the borrow's last use from a later statement in the
/// same block.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Point {
    pub block: BlockId,
    pub stmt: usize,
    /// The expression index WITHIN the statement — expression-level
    /// points (aligned with rustc's CFG points): a statement's write,
    /// read, and borrow operations each get their own point, so their
    /// relative ORDER is decidable (a same-statement write-then-reborrow
    /// no longer needs the R8 same-point exemption).  `0` for
    /// statement-level uses (kills, drops, etc.).
    pub expr: usize,
}

/// Point-level variable liveness: `live_at[block][stmt]` holds the
/// variables live at that statement point; `uses` holds the per-point
/// variable uses (exposed for the Polonius fact extractor).
#[derive(Clone, Debug)]
pub struct PointLiveness {
    uses: Vec<Vec<HashSet<Symbol>>>,
    /// Sparse-interval compression of the point liveness (rustc's
    /// `SparseIntervalMatrix` concept): per block, per variable, the
    /// contiguous runs of live statement points.  A variable is typically
    /// live over a range (from its definition to its last use), so this
    /// compresses the dense per-point sets.  `is_live_at` queries this.
    intervals: Vec<HashMap<Symbol, Vec<(usize, usize)>>>,
}

impl PointLiveness {
    /// Whether `var` is live at `point` (a use of `var` is reachable from
    /// this statement — the "live until last use" notion, point-precise).
    pub fn is_live_at(&self, var: Symbol, point: Point) -> bool {
        self.intervals
            .get(point.block.0)
            .and_then(|blk| blk.get(&var))
            .is_some_and(|runs| {
                runs.iter()
                    .any(|&(s, e)| point.stmt >= s && point.stmt <= e)
            })
    }

    /// The per-point variable USES (`uses[block][stmt]` = the variables
    /// used at that statement; the last index per block is the terminator).
    pub fn var_uses(&self) -> &Vec<Vec<HashSet<Symbol>>> {
        &self.uses
    }

    /// The per-variable live intervals (per block, the contiguous runs of
    /// live statement points) — the sparse-interval liveness, exposed for
    /// the anya troubleshooting output.
    pub(crate) fn live_intervals(&self) -> &Vec<HashMap<Symbol, Vec<(usize, usize)>>> {
        &self.intervals
    }
}

impl VarLiveness {
    /// Whether `var` is live at the entry of `block` (a use of `var` is
    /// reachable from `block` — the "live until last use" notion).
    pub fn is_live_at(&self, var: Symbol, block: BlockId) -> bool {
        self.live_in.get(block.0).is_some_and(|s| s.contains(&var))
    }
}

/// Collect the variables USED (read) in a statement.
/// The static move check (the CFG-level affine use-after-move).
/// String-literal-bound variables are non-Copy (the `String`); the RHS
/// `Ident` of a non-Copy source MOVES it, and a later use of a moved
/// variable is a use-after-move error.  The CFG-level version runs a
/// forward dataflow over the function's basic blocks (each block's
/// moved-set merges its predecessors' — path-sensitive across branches
/// and loops).
pub(crate) fn check_function_moves<'input>(
    body: &[HirStmt<'input>],
    finally: &[HirStmt<'input>],
    non_copy_roots: &[Symbol],
    facts: &crate::hir::polonius::BindingFacts,
) -> Vec<String> {
    // The CFG-level path-sensitive analysis (the flow-sensitive move
    // check): build the function's
    // CFG and run a forward dataflow over basic blocks, merging (union)
    // predecessor moved-sets at joins.  This subsumes the old straight-
    // line pass (which only handled a single statement list).
    // The `finally` block participates in the move check (SYNTAX.md
    // §finally — it runs on every function-exit edge, so a moved value
    // used inside it is a use-after-move).
    let cfg = CfgGraph::build_function(body, finally);
    check_cfg_moves(&cfg, non_copy_roots, facts)
}

/// CFG-level forward move analysis: each basic block carries a moved-set
/// that is the UNION of its predecessors' moved-sets (conservative meet),
/// then the block's statements are checked against it (path-sensitive —
/// a value moved on one path is possibly-moved after the join; a branch
/// whose arms isolate moved-sets gets the precise per-arm treatment from
/// `check_stmt_moves`).
pub(crate) fn check_cfg_moves(
    cfg: &CfgGraph,
    non_copy_roots: &[Symbol],
    facts: &crate::hir::polonius::BindingFacts,
) -> Vec<String> {
    let n = cfg.blocks.len();
    let consts = collect_const_index_env(cfg, facts);
    let mut block_moved: Vec<HashSet<FrozenPlace>> = vec![HashSet::new(); n];
    // First pass: forward-propagate the "is non-Copy" predicate so each
    // block's entry snapshot contains the non-Copy variables introduced in
    // ANY reaching block — NOT whatever the fixpoint order happened to have
    // processed so far.  (The previous global `&mut non_copy` let a later
    // block's introduction leak into earlier predecessors — an over-
    // approximation that flagged false use-after-moves on those paths.)
    let initial_non_copy = NonCopySet::from_facts(non_copy_roots, facts);
    let mut block_non_copy: Vec<NonCopySet> = vec![NonCopySet::default(); n];
    block_non_copy[0].merge(&initial_non_copy);
    loop {
        let mut changed = false;
        for b in 0..n {
            let mut entry = NonCopySet::default();
            for &p in cfg.predecessors(BlockId(b)) {
                entry.merge(&block_non_copy[p.0]);
            }
            let mut out = entry;
            out.merge(&initial_non_copy);
            propagate_block_non_copy(&cfg.blocks[b].stmts, &mut out);
            if out != block_non_copy[b] {
                block_non_copy[b] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Second pass: the moved-set fixpoint.  Each block uses its OWN entry
    // non-Copy snapshot (block-local growth never leaks into predecessors —
    // the propagation was already settled by the first pass).
    // Iterate to a fixpoint (loop back-edges can grow the moved-sets).
    // the errors are NOT collected inside the loop — collecting
    // them there re-issued each use-after-move once per iteration
    // (duplicate E114s on loop back-edges).  The final pass below
    // issues each error exactly once.
    loop {
        let mut changed = false;
        for b in 0..n {
            let mut in_set: HashSet<FrozenPlace> = HashSet::new();
            for &p in cfg.predecessors(BlockId(b)) {
                in_set.extend(block_moved[p.0].iter().cloned());
            }
            let mut out = in_set.clone();
            check_block_moves(
                &cfg.blocks[b].stmts,
                &mut out,
                &mut block_non_copy[b].clone(),
                &mut Vec::new(),
                &consts,
            );
            check_terminator_moves(
                cfg.blocks[b].terminator.as_ref(),
                &mut out,
                &mut block_non_copy[b].clone(),
                &mut Vec::new(),
                &consts,
            );
            if out != block_moved[b] {
                block_moved[b] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // The FINAL single pass — each error is issued exactly once.
    let mut errs = Vec::new();
    for b in 0..n {
        let mut in_set: HashSet<FrozenPlace> = HashSet::new();
        for &p in cfg.predecessors(BlockId(b)) {
            in_set.extend(block_moved[p.0].iter().cloned());
        }
        let mut out = in_set.clone();
        check_block_moves(
            &cfg.blocks[b].stmts,
            &mut out,
            &mut block_non_copy[b].clone(),
            &mut errs,
            &consts,
        );
        check_terminator_moves(
            cfg.blocks[b].terminator.as_ref(),
            &mut out,
            &mut block_non_copy[b].clone(),
            &mut errs,
            &consts,
        );
    }
    errs
}

/// The recursive block walk: the moved-state's propagation through the
/// nested statements.
/// Forward-propagate the "is non-Copy" predicate within a block: a
/// VariableDef whose source is non-Copy (a known non-Copy variable or an
/// explicit `move`) introduces a non-Copy binding.  Extracted from the
/// moved-set pass so the fixpoint iteration does not conflate the global
/// non-Copy set with the per-block entry snapshot.
fn propagate_block_non_copy<'input>(stmts: &[HirStmt<'input>], non_copy: &mut NonCopySet) {
    for stmt in stmts {
        if let HirStmt::VariableDef {
            name: Some(n),
            value: Some(v),
            span,
            ..
        } = stmt
        {
            let src_is_non_copy = match v.as_ref() {
                HirExpr::Ident(src, _, src_span) => non_copy.contains_at(src, *src_span),
                // `move` of a Copy value is a copy — it does not make the
                // binding non-Copy.  (This pass has no const environment;
                // the root symbol is all the Copy test needs.)
                HirExpr::Move(inner, _, _) => hir_expr_place(inner)
                    .and_then(|p| place_root_symbol(&p))
                    .is_some_and(|r| non_copy.contains_at(&r, inner.span())),
                _ => false,
            };
            if src_is_non_copy {
                non_copy.insert_def(*n, *span);
            }
        }
    }
}

/// Index resolution is LITERAL-ONLY: this returns no symbolic bindings.
///
/// Symbols are interned by TEXT, so a function-wide `Symbol -> literal` map
/// cannot distinguish binding identities: `if let`/`for`/`match` binders,
/// closure and function parameters, and non-CFG-flattened block bindings all
/// share the name but not the binding.  A resolve through the text therefore
/// turns a genuinely dynamic (or differently bound) `arr[i]` into an exact
/// `ConstIndex` and can hide a real double move (round-3 finding).  Until a
/// binding-id-keyed resolution exists, only a syntactic literal index is
/// exact; everything else stays `Index` and therefore conservative.
/// The symbolic index environment, resolved by BINDING IDENTITY: each key is
/// the use SPAN of an index variable that resolves — through the checker's
/// binding-fact table — to a binding whose initializer is an integer literal
/// and which is never assigned.  Text-keyed resolution was unsound under
/// shadowing; identity is exact, and an assigned binding is excluded (its
/// value at the use is not the initializer).
type ConstIndexEnv = std::collections::HashMap<(u32, u32), u64>;

fn collect_const_index_env(cfg: &CfgGraph, facts: &crate::hir::polonius::BindingFacts) -> ConstIndexEnv {
    let mut out = ConstIndexEnv::new();
    if facts.defs.is_empty() {
        return out;
    }
    // Poison every ASSIGNED binding: an assignment changes the value the
    // initializer established, so its uses must fall back to a dynamic index.
    let mut assigned: HashSet<crate::hir::types::BindingId> = HashSet::new();
    for blk in cfg.blocks() {
        for stmt in &blk.stmts {
            if let HirStmt::Assign { target, .. } = stmt
                && let HirExpr::Ident(_, _, span) = target.as_ref()
                && let Some((_, _, id)) = facts
                    .uses
                    .iter()
                    .find(|(us, _, _)| us.start == span.start && us.end == span.end)
            {
                assigned.insert(*id);
            }
        }
    }
    for blk in cfg.blocks() {
        for stmt in &blk.stmts {
            let HirStmt::VariableDef {
                span,
                name: Some(n),
                value: Some(v),
                ..
            } = stmt
            else {
                continue;
            };
            let HirExpr::Literal(crate::ast::Literal::Int(k), _, _) = v.as_ref() else {
                continue;
            };
            let Some(k) = k.to_u64() else { continue };
            let Some(def) = facts
                .defs
                .iter()
                .find(|(ds, dsym, _)| dsym == n && ds.start == span.start && ds.end == span.end)
            else {
                continue;
            };
            if assigned.contains(&def.2) {
                continue;
            }
            for (us, _, id) in &facts.uses {
                if *id == def.2 {
                    out.insert((us.start, us.end), k);
                }
            }
        }
    }
    out
}

fn check_expr_moves<'input>(
    expr: &HirExpr<'input>,
    moved: &mut HashSet<FrozenPlace>,
    non_copy: &mut NonCopySet,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    // Consuming aggregates are checked left-to-right so a second move of
    // the same place inside one expression (`f(a, a)`, `(a, a)`,
    // `S { x: a, y: a }`, nested calls) sees the mark inserted by the
    // earlier sibling.  Non-consuming reads in the callee/receiver are
    // checked before the arguments, matching evaluation order.
    match expr {
        HirExpr::Call { callee, args, .. } => {
            let mut callee_reads = Vec::new();
            collect_read_places_into(callee, &mut callee_reads, consts);
            check_read_places(&callee_reads, moved, errs, None);
            for arg in args {
                check_expr_moves(arg, moved, non_copy, errs, consts);
            }
        }
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for elem in elems {
                check_expr_moves(elem, moved, non_copy, errs, consts);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, value) in fields {
                check_expr_moves(value, moved, non_copy, errs, consts);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(payload) = payload {
                check_expr_moves(payload, moved, non_copy, errs, consts);
            }
        }
        _ => {
            let mut read_places = Vec::new();
            collect_read_places_into(expr, &mut read_places, consts);
            check_read_places(&read_places, moved, errs, None);
            mark_value_consumed(expr, non_copy, moved, consts);
        }
    }
}

fn check_consuming_expr<'input>(
    expr: &HirExpr<'input>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
    local_consumed: &mut HashSet<FrozenPlace>,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    match expr {
        HirExpr::Call { args, .. } => {
            for arg in args {
                check_consuming_expr(arg, non_copy, moved, local_consumed, errs, consts);
            }
        }
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for elem in elems {
                check_consuming_expr(elem, non_copy, moved, local_consumed, errs, consts);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, value) in fields {
                check_consuming_expr(value, non_copy, moved, local_consumed, errs, consts);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(payload) = payload {
                check_consuming_expr(payload, non_copy, moved, local_consumed, errs, consts);
            }
        }
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            let mut cond_reads = Vec::new();
            collect_read_places_into(cond, &mut cond_reads, consts);
            check_read_places(&cond_reads, local_consumed, errs, None);
            let pre: HashSet<FrozenPlace> = moved.clone();
            let mut merged: HashSet<FrozenPlace> = HashSet::new();
            for branch in std::iter::once(then_branch.as_slice()).chain(
                else_branch
                    .as_deref()
                    .into_iter(),
            ) {
                let mut branch_moved = moved.clone();
                let mut branch_non_copy: NonCopySet = non_copy.clone();
                check_block_moves(
                    branch,
                    &mut branch_moved,
                    &mut branch_non_copy,
                    errs,
                    consts,
                );
                for p in branch_moved {
                    if !pre.contains(&p) {
                        merged.insert(p);
                    }
                }
            }
            for p in merged {
                local_consumed.insert(p.clone());
                moved.insert(p);
            }
        }
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            let mut scrut_reads = Vec::new();
            collect_read_places_into(scrutinee, &mut scrut_reads, consts);
            check_read_places(&scrut_reads, local_consumed, errs, None);
            let pre: HashSet<FrozenPlace> = moved.clone();
            let mut merged: HashSet<FrozenPlace> = HashSet::new();
            for arm in arms {
                let mut arm_moved = moved.clone();
                let mut arm_local = local_consumed.clone();
                if let Some(guard) = &arm.guard {
                    check_consuming_expr(
                        guard,
                        non_copy,
                        &mut arm_moved,
                        &mut arm_local,
                        errs,
                        consts,
                    );
                }
                check_consuming_expr(
                    &arm.body,
                    non_copy,
                    &mut arm_moved,
                    &mut arm_local,
                    errs,
                    consts,
                );
                for p in arm_moved {
                    if !pre.contains(&p) {
                        merged.insert(p);
                    }
                }
            }
            for p in merged {
                local_consumed.insert(p.clone());
                moved.insert(p);
            }
        }
        _ => {
            let mut reads = Vec::new();
            collect_read_places_into(expr, &mut reads, consts);
            check_read_places(&reads, local_consumed, errs, None);
            let before: HashSet<FrozenPlace> = moved.clone();
            mark_value_consumed(expr, non_copy, moved, consts);
            for p in moved.iter() {
                if !before.contains(p) {
                    local_consumed.insert(p.clone());
                }
            }
        }
    }
}

fn mark_consumed_checked<'input>(
    expr: &HirExpr<'input>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    let mut local_consumed = HashSet::new();
    check_consuming_expr(expr, non_copy, moved, &mut local_consumed, errs, consts);
}

fn check_read_places(
    read_places: &[FrozenPlace],
    moved: &HashSet<FrozenPlace>,
    errs: &mut Vec<String>,
    hole_travels_place: Option<&FrozenPlace>,
) {
    for read_place in read_places {
        let hole_travels = hole_travels_place == Some(read_place);
        if moved
            .iter()
            .any(|mp| move_conflicts(mp, read_place, hole_travels))
        {
            let mut place_str = String::new();
            format_frozen_place(read_place, &mut place_str);
            errs.push(format!("use of moved value: `{}`", place_str));
        }
    }
}

fn check_terminator_moves<'input>(
    terminator: Option<&Terminator<'input>>,
    moved: &mut HashSet<FrozenPlace>,
    non_copy: &mut NonCopySet,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    if let Some(Terminator::Branch { cond, .. }) = terminator {
        check_expr_moves(cond, moved, non_copy, errs, consts);
    }
}

fn check_block_moves<'input>(
    stmts: &[HirStmt<'input>],
    moved: &mut HashSet<FrozenPlace>,
    non_copy: &mut NonCopySet,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    for stmt in stmts {
        check_stmt_moves(stmt, moved, non_copy, errs, consts);
    }
}

/// The RHS consumption of a non-Copy value (shared by VariableDef /
/// Assign / Return / expression statements): an Ident of a non-Copy
/// source moves it, an explicit `move place` moves the place, and any
/// other expression is scanned for consumed places.  Previously only
/// the VariableDef arm recorded consumption — Assign/Return/expression
/// statements let a moved value be used again (a double move).
fn mark_value_consumed<'input>(
    v: &HirExpr<'input>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
    consts: &ConstIndexEnv,
) {
    match v {
        HirExpr::Ident(src, _, span) => {
            if non_copy.contains_at(src, *span) {
                moved.insert(FrozenPlace::Root(*src));
            }
        }
        HirExpr::Move(inner, _, _) => {
            // `move x` on a COPY value is still a copy (SYNTAX.md §Copy).
            // `non_copy` is resolved in phase B on the typed body (the
            // worker's binding map is merged into the driver context after
            // the solve), so a Copy value is not consumed.
            if let Some(p) = hir_expr_place_with(inner, consts)
                && place_root_symbol(&p)
                    .is_some_and(|r| non_copy.contains_at(&r, inner.span()))
            {
                moved.insert(p);
            }
        }
        _ => mark_consumed_places(v, non_copy, moved),
    }
}

/// Format a `FrozenPlace` into a human-readable string for error messages.
fn format_frozen_place(place: &FrozenPlace, out: &mut String) {
    match place {
        FrozenPlace::Root(v) => {
            out.push_str(&v.as_str());
        }
        FrozenPlace::Field(base, field) => {
            format_frozen_place(base, out);
            out.push('.');
            out.push_str(&field.as_str());
        }
        FrozenPlace::Index(base) => {
            format_frozen_place(base, out);
            out.push_str("[..]");
        }
        FrozenPlace::ConstIndex(base, idx) => {
            format_frozen_place(base, out);
            out.push('[');
            out.push_str(&idx.to_string());
            out.push(']');
        }
        FrozenPlace::Deref(base) => {
            out.push('*');
            format_frozen_place(base, out);
        }
    }
}

/// Whether a use of `read_place` conflicts with a previously moved
/// `moved_place`.
///
/// The RFC unified place rule: a moved ELEMENT leaves a hole in its
/// aggregate — the hole travels as an uninitialized slot, so the whole
/// aggregate and its sibling elements remain usable; only the moved
/// element itself is dead.  Element identity is exact for `ConstIndex`,
/// which the const environment produces for `a[0]` and for `a[i]` when
/// `i` is a single immutable literal binding.  An UNRESOLVED dynamic
/// index stays `Index` and is conservative: it overlaps every element
/// and the aggregate in both directions (rustc's
/// `ProjectionElem::Index`).
///
/// `hole_travels` marks the read as the operand of a whole-value `move`
/// (`let t = move a` after `move a[0]`): the hole travels into the new
/// owner, so the whole-aggregate read is permitted.  A PLAIN whole read
/// (`let t = a`) still conflicts — reading the aggregate would read the
/// hole.
fn move_conflicts(
    moved_place: &FrozenPlace,
    read_place: &FrozenPlace,
    hole_travels: bool,
) -> bool {
    use FrozenPlace::{ConstIndex, Root};
    match (moved_place, read_place) {
        // A KNOWN element: a different known element is a sibling.
        (ConstIndex(mb, i), ConstIndex(rb, j)) if mb == rb && i != j => return false,
        // The hole travels through a whole-value MOVE, not through a read.
        // Any projected hole (ConstIndex/Field/Deref/Index) is carried by a
        // move of its root aggregate; `hole_travels_place` is already
        // restricted to Root reads by the caller.
        (_, Root(_)) if hole_travels => return false,
        _ => {}
    }
    place_is_prefix_of(moved_place, read_place) || place_is_prefix_of(read_place, moved_place)
}

fn check_stmt_moves<'input>(
    stmt: &HirStmt<'input>,
    moved: &mut HashSet<FrozenPlace>,
    non_copy: &mut NonCopySet,
    errs: &mut Vec<String>,
    consts: &ConstIndexEnv,
) {
    // The statement's reads — a use of a moved place is the error.
    // Collect precise read places (FrozenPlace) rather than bare symbols,
    // so partial move checking can distinguish arr[0] (hollow) from arr[1]
    // (available).
    let read_places: Vec<FrozenPlace> = match stmt {
        HirStmt::Assign {
            value, target, op, ..
        } => {
            let mut out = Vec::new();
            collect_read_places_into(value, &mut out, consts);
            if op.is_some() {
                // Compound assignment reads the whole target's old value.
                collect_read_places_into(target, &mut out, consts);
            } else {
                // Plain write: only reads the target's index/base (not the
                // target itself — the written place is not read).
                collect_read_places_in_write_target(target, &mut out, consts);
            }
            out
        }
        _ => {
            let mut out = Vec::new();
            collect_read_places_in_stmt(stmt, &mut out, consts);
            out
        }
    };
    // A whole-value `move` read (`let t = move a`) may carry the aggregate's
    // holes into the new binding; a plain whole read (`let t = a`) may not.
    let hole_travels_place: Option<FrozenPlace> = match stmt {
        HirStmt::VariableDef {
            value: Some(v), ..
        }
        | HirStmt::Assign { value: v, .. } => match v.as_ref() {
            HirExpr::Move(inner, _, _) => hir_expr_place_with(inner, consts)
                .filter(|p| matches!(p, FrozenPlace::Root(_))),
            _ => None,
        },
        _ => None,
    };
    for read_place in &read_places {
        // Bidirectional prefix check:
        // - moved place is prefix of read → read touches moved sub-place
        // - read is prefix of moved → read touches whole containing a moved part
        // For ConstIndex: arr[0] and arr[1] are NOT prefixes of each other,
        // so moving arr[0] does not block reading arr[1].
        let hole_travels = hole_travels_place.as_ref() == Some(read_place);
        if moved
            .iter()
            .any(|mp| move_conflicts(mp, read_place, hole_travels))
        {
            let mut place_str = String::new();
            format_frozen_place(read_place, &mut place_str);
            errs.push(format!("use of moved value: `{}`", place_str));
        }
    }
    match stmt {
        // A destructuring binding (`let (x, y) = move pair`) has no single name,
        // but its RHS still CONSUMES the value — without this arm the source
        // stayed reusable (`let z = pair;` was accepted).  The binders are not
        // tracked individually (no binding identity at this layer).
        HirStmt::VariableDef {
            name: None,
            value: Some(v),
            ..
        } => {
            mark_consumed_checked(v.as_ref(), non_copy, moved, errs, consts);
        }
        HirStmt::VariableDef {
            name: Some(n),
            value: Some(v),
            span,
            ..
        } => {
            let src_is_non_copy = match v.as_ref() {
                HirExpr::Ident(src, _, src_span) => {
                    non_copy.contains_at(src, *src_span)
                }
                // `move` of a Copy value is a copy — it does not make the
                // binding non-Copy.
                HirExpr::Move(inner, _, _) => hir_expr_place_with(inner, consts)
                    .and_then(|p| place_root_symbol(&p))
                    .is_some_and(|r| non_copy.contains_at(&r, inner.span())),
                _ => false,
            };
            mark_consumed_checked(v.as_ref(), non_copy, moved, errs, consts);
            if src_is_non_copy {
                non_copy.insert_def(*n, *span);
            }
            // Collect the aggregate's element holes BEFORE the retain below:
            // `let arr = move arr` shadows and moves the SAME name, so the
            // retain would delete exactly the holes that must travel.
            let moved_holes: Option<(FrozenPlace, Vec<FrozenPlace>)> = match v.as_ref() {
                HirExpr::Move(inner, _, _) => hir_expr_place_with(inner, consts).map(|from| {
                    let holes: Vec<FrozenPlace> = moved
                        .iter()
                        .filter(|mp| **mp != from && place_is_prefix_of(&from, mp))
                        .cloned()
                        .collect();
                    (from, holes)
                }),
                _ => None,
            };
            // Re-initialization: clear ALL moved marks for this variable
            // (including sub-places like ConstIndex, Field, etc.).
            moved.retain(|mp| place_root_symbol(mp) != Some(*n));
            // A whole-value move RE-BINDS the aggregate: its element holes
            // travel with it (`let t = move arr` after `move arr[0]` leaves
            // `t[0]` uninitialized).
            if let Some((from, holes)) = moved_holes {
                let to = FrozenPlace::Root(*n);
                for hole in holes {
                    if let Some(rekeyed) = rekey_prefix(&hole, &from, &to) {
                        moved.insert(rekeyed);
                    }
                }
            }
        }
        // The branch path propagation — the branches' moved states
        // merge (the union) at the join: a variable moved on ANY branch
        // is possibly-moved after the join.  This is CONSERVATIVE (the
        // Control-flow statements (`If`/`While`/`Loop`/`For`) NEVER appear
        // in a `BasicBlock`'s `stmts` — `CfgBuilder::build_seq` flattens
        // them into separate blocks with `Terminator::Branch` / loop
        // edges.  (Dead arms for them were removed; the move analysis is
        // path-sensitive over the CFG via `check_cfg_moves`.)
        // A MATCH expression: each arm is a separate path — a value
        // moved in ONE arm is only possibly-moved after the match
        // (path-sensitive; the move check: the previous folding
        // conflated arm paths, causing false positives on re-borrows
        // inside arms).
        HirStmt::Expression(e) if matches!(e.as_ref(), HirExpr::Match { .. }) => {
            let HirExpr::Match {
                scrutinee, arms, ..
            } = e.as_ref()
            else {
                unreachable!()
            };
            // The scrutinee CONSUMES before any arm runs (`match move x
            // { ... }`) — it was previously ignored (use-after-move false
            // negative).
            let mut pre = moved.clone();
            mark_consumed_checked(scrutinee, non_copy, &mut pre, errs, consts);
            let mut merged: HashSet<FrozenPlace> = pre.clone();
            for arm in arms {
                let mut am = pre.clone();
                let mut nc_arm = non_copy.clone();
                let tmp_stmt = HirStmt::Expression(arm.body.clone());
                let tmp_arr = [tmp_stmt];
                check_block_moves(&tmp_arr, &mut am, &mut nc_arm, errs, consts);
                merged.extend(am);
            }
            *moved = merged;
        }
        // The re-initialization — an assignment to a moved variable
        // re-initializes it. Use precise place-based removal:
        // - arr[0] = value → removes ConstIndex(Root(arr), 0) exactly
        // - arr = [1,2,3]  → removes Root(arr) + all sub-places (whole overwrite)
        // - *r = value     → removes Deref(Root(r)) exactly
        // - p.f = value    → removes Field(Root(p), f) exactly
        HirStmt::Assign { target, value, .. } => {
            // The source aggregate's holes are collected BEFORE the target's
            // marks are cleared: a self-assign (`arr = move arr`) must keep
            // them, and the destination may be a non-root place.
            let moved_holes: Option<(FrozenPlace, Vec<FrozenPlace>)> = match value.as_ref() {
                HirExpr::Move(inner, _, _) => hir_expr_place_with(inner, consts).map(|from| {
                    let holes: Vec<FrozenPlace> = moved
                        .iter()
                        .filter(|mp| **mp != from && place_is_prefix_of(&from, mp))
                        .cloned()
                        .collect();
                    (from, holes)
                }),
                _ => None,
            };
            // The RHS of an assignment CONSUMES the value — `b = a`
            // moves `a` (previously unrecorded → double moves passed).
            // Consume BEFORE clearing the target: for a self-assignment
            // (`arr = move arr`) the target's reinitialization must clear
            // the mark that the RHS consumption just inserted.
            mark_consumed_checked(value, non_copy, moved, errs, consts);
            if let Some(target_place) = hir_expr_place_with(target, consts) {
                pack_reinitialized_place(moved, &target_place);
            }
            // A whole-value move into an ASSIGNMENT target re-binds the
            // aggregate too (`t = move arr`, `t[0] = move arr`): carry arr's
            // element holes onto the destination sub-place.
            if let Some((from, holes)) = moved_holes
                && let Some(to) = hir_expr_place_with(target.as_ref(), consts)
            {
                for hole in holes {
                    if let Some(rekeyed) = rekey_prefix(&hole, &from, &to) {
                        moved.insert(rekeyed);
                    }
                }
            }
        }
        // A `return` / bare expression statement also CONSUMES its
        // value (previously `_ => {}` — double moves passed).
        HirStmt::Return { value: Some(v), .. } => {
            mark_consumed_checked(v, non_copy, moved, errs, consts);
        }
        HirStmt::Expression(e) if !matches!(e.as_ref(), HirExpr::Match { .. }) => {
            mark_consumed_checked(e, non_copy, moved, errs, consts);
        }
        _ => {}
    }
}

/// PCG `pack` capability operation for a reinitialized place: assigning a
/// DEFINITE place (root, field, or constant index) restores the whole
/// sub-aggregate's capability, clearing every hole at or below it.  A
/// dynamic-index target may alias an unknown element, so only its exact
/// dynamic mark is cleared and constant-slot holes remain conservative.
fn pack_reinitialized_place(
    moved: &mut HashSet<FrozenPlace>,
    target_place: &FrozenPlace,
) {
    let dynamic_target = matches!(target_place, FrozenPlace::Index(_));
    moved.retain(|mp| {
        if mp == target_place {
            return false;
        }
        !(!dynamic_target && place_is_prefix_of(target_place, mp))
    });
}

fn is_control_flow_expr(expr: &HirExpr<'_>) -> bool {
    let mut expr = expr;
    while let HirExpr::TypeAnnotated { expr: inner, .. } = expr {
        expr = inner.as_ref();
    }
    matches!(
        expr,
        HirExpr::If { .. }
            | HirExpr::IfLet { .. }
            | HirExpr::Match { .. }
            | HirExpr::Block(..)
            | HirExpr::UnsafeBlock { .. }
    )
}

/// Replace a branch's tail expression statement with the enclosing
/// VariableDef/Assign template so borrows in the value stay bound to the
/// destination name.
fn wrap_tail_stmt<'input>(
    template: &HirStmt<'input>,
    tail: HirExpr<'input>,
) -> HirStmt<'input> {
    match template {
        HirStmt::VariableDef {
            kind,
            mutable,
            name,
            pattern,
            ty,
            else_branch,
            span,
            type_captures,
            ..
        } => HirStmt::VariableDef {
            kind: *kind,
            mutable: *mutable,
            name: *name,
            pattern: pattern.clone(),
            ty: *ty,
            value: Some(Box::new(tail)),
            else_branch: else_branch.clone(),
            span: *span,
            type_captures: type_captures.clone(),
        },
        HirStmt::Assign {
            target, op, span, ..
        } => HirStmt::Assign {
            target: target.clone(),
            op: *op,
            value: Box::new(tail),
            span: *span,
        },
        _ => unreachable!("tail template must be VariableDef or Assign"),
    }
}

fn rewrite_branch_tail<'input>(
    branch: &[HirStmt<'input>],
    template: Option<&HirStmt<'input>>,
) -> Vec<HirStmt<'input>> {
    let mut out = branch.to_vec();
    if let Some(template) = template
        && let Some(HirStmt::Expression(tail)) = out.last()
    {
        let tail = tail.as_ref().clone();
        *out.last_mut().expect("branch is non-empty") = wrap_tail_stmt(template, tail);
    }
    out
}

pub(crate) fn used_vars_in_stmt<'input>(stmt: &HirStmt<'input>) -> Vec<Symbol> {
    let mut out = Vec::new();
    match stmt {
        HirStmt::VariableDef { value, else_branch, .. } => {
            if let Some(v) = value {
                used_vars_in_expr_into(v, &mut out);
            }
            if let Some(else_branch) = else_branch {
                for s in else_branch {
                    out.extend(used_vars_in_stmt(s));
                }
            }
        }
        HirStmt::Assign {
            target,
            op,
            value,
            ..
        } => {
            if op.is_some() {
                used_vars_in_expr_into(target, &mut out);
            } else {
                used_vars_in_write_target(target, &mut out);
            }
            used_vars_in_expr_into(value, &mut out);
        }
        HirStmt::Return { value, .. } => {
            if let Some(v) = value {
                used_vars_in_expr_into(v, &mut out);
            }
        }
        // Expression statements (bare `expr;` — including the `leave with
        // e;` error exit) USE their expression's variables.
        HirStmt::Expression(expr) => used_vars_in_expr_into(expr, &mut out),
        HirStmt::If { .. } | HirStmt::IfLet { .. } => {
            let (cond, then_branch, else_branch) = match stmt {
                HirStmt::If {
                    cond,
                    then_branch,
                    else_branch,
                    ..
                } => (cond, then_branch, else_branch),
                HirStmt::IfLet {
                    scrutinee,
                    then_branch,
                    else_branch,
                    ..
                } => (scrutinee, then_branch, else_branch),
                _ => unreachable!(),
            };
            used_vars_in_expr_into(cond, &mut out);
            for s in then_branch {
                out.extend(used_vars_in_stmt(s));
            }
            if let Some(e) = else_branch {
                for s in e {
                    out.extend(used_vars_in_stmt(s));
                }
            }
        }
        HirStmt::While { .. } | HirStmt::WhileLet { .. } => {
            let (cond, body) = match stmt {
                HirStmt::While { cond, body, .. } => (cond, body),
                HirStmt::WhileLet {
                    scrutinee, body, ..
                } => (scrutinee, body),
                _ => unreachable!(),
            };
            used_vars_in_expr_into(cond, &mut out);
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        HirStmt::For { iterable, body, .. } => {
            // The iterable's variables are USED (`for x in a` reads `a` —
            // the iterable was previously discarded).
            used_vars_in_expr_into(iterable, &mut out);
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        HirStmt::Loop { body, .. } => {
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        HirStmt::ComptimeBlock { body, .. }
        | HirStmt::Unsafe { body, .. }
        | HirStmt::Isolate { body, .. } => {
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                used_vars_in_expr_into(cond, &mut out);
            }
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        HirStmt::GhostVariableDef { inner, .. } => {
            out.extend(used_vars_in_stmt(inner));
        }
        HirStmt::Const { value, .. } => used_vars_in_expr_into(value, &mut out),
        HirStmt::Static { value, .. } => {
            if let Some(value) = value {
                used_vars_in_expr_into(value, &mut out);
            }
        }
        _ => {}
    }
    out
}

/// Collect the variables used (read) in an expression.
fn used_vars_in_expr<'input>(expr: &HirExpr<'input>) -> Vec<Symbol> {
    let mut out = Vec::new();
    used_vars_in_expr_into(expr, &mut out);
    out
}

fn used_vars_in_expr_into<'input>(expr: &HirExpr<'input>, out: &mut Vec<Symbol>) {
    match expr {
        HirExpr::Ident(name, _, _) => out.push(*name),
        // Closures/tasks — their bodies' variables participate
        // in the liveness analysis.
        HirExpr::Closure { body, .. } => {
            for stmt in body {
                out.extend(used_vars_in_stmt(stmt));
            }
        }
        HirExpr::Task { block, .. } => {
            for stmt in block {
                out.extend(used_vars_in_stmt(stmt));
            }
        }
        HirExpr::BinaryOp { left, right, .. } => {
            used_vars_in_expr_into(left, out);
            used_vars_in_expr_into(right, out);
        }
        HirExpr::UnaryOp { expr, .. } => used_vars_in_expr_into(expr, out),
        HirExpr::FieldAccess { base, .. } => used_vars_in_expr_into(base, out),
        HirExpr::Index { base, index, .. } => {
            used_vars_in_expr_into(base, out);
            used_vars_in_expr_into(index, out);
        }
        HirExpr::Call { callee, args, .. } => {
            used_vars_in_expr_into(callee, out);
            for a in args {
                used_vars_in_expr_into(a, out);
            }
        }
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            used_vars_in_expr_into(scrutinee, out);
            // The match arms' guards and bodies USE their variables
            // — the arms were previously discarded by `..`).
            for a in arms {
                if let Some(g) = &a.guard {
                    used_vars_in_expr_into(g, out);
                }
                used_vars_in_expr_into(&a.body, out);
            }
        }
        // The EXPRESSION-form if/if-let branches USE their variables
        //   — they were previously invisible to the liveness).
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            used_vars_in_expr_into(cond, out);
            for s in then_branch {
                out.extend(used_vars_in_stmt(s));
            }
            if let Some(e) = else_branch {
                for s in e {
                    out.extend(used_vars_in_stmt(s));
                }
            }
        }
        HirExpr::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            used_vars_in_expr_into(scrutinee, out);
            for s in then_branch {
                out.extend(used_vars_in_stmt(s));
            }
            if let Some(e) = else_branch {
                for s in e {
                    out.extend(used_vars_in_stmt(s));
                }
            }
        }
        // The error-exit value (`leave with e`) is a USE of its expression
        // (the value must stay visible to the liveness).
        HirExpr::LeaveWith { expr, .. } => used_vars_in_expr_into(expr, out),
        // The `catch` branches (the error handlers) USE their bodies'
        // variables — the branch bodies are part of the function body.
        HirExpr::Catch { expr, branches, .. } => {
            used_vars_in_expr_into(expr, out);
            for b in branches {
                for s in &b.body {
                    out.extend(used_vars_in_stmt(s));
                }
            }
        }
        HirExpr::Block(stmts, _, _) => {
            for s in stmts {
                out.extend(used_vars_in_stmt(s));
            }
        }
        // Aggregates and other expression forms: the liveness must see
        // uses INSIDE tuple/struct/array/cast/range literals — a borrow's
        // last use hidden in an aggregate would otherwise be invisible,
        // killing the loan at issuance (a false negative on the freeze).
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                used_vars_in_expr_into(el, out);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, val) in fields {
                used_vars_in_expr_into(val, out);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                used_vars_in_expr_into(p, out);
            }
        }
        HirExpr::Move(inner, _, _) => used_vars_in_expr_into(inner, out),
        HirExpr::Cast { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Try { expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::Old { expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. }
        | HirExpr::Return { value: expr, .. } => used_vars_in_expr_into(expr, out),
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                used_vars_in_expr_into(s, out);
            }
            if let Some(e) = end {
                used_vars_in_expr_into(e, out);
            }
        }
        HirExpr::AttrAccess { base, .. } => used_vars_in_expr_into(base, out),
        HirExpr::Quantified { range, body, .. } => {
            used_vars_in_expr_into(range, out);
            used_vars_in_expr_into(body, out);
        }
        HirExpr::UnsafeBlock { body, .. } => {
            for s in body {
                out.extend(used_vars_in_stmt(s));
            }
        }
        _ => {}
    }
}

/// The USES inside a plain ASSIGNMENT TARGET (`*r = 7`, `arr[i] = x`,
/// `p.f = x`): the DEREF/INDEX/FIELD BASES must be read to reach the
/// write location (a loan on `r` stays live through its deref-write),
/// but the final leaf `Ident` — the written place itself — is NOT read
/// (`a = 5` must not keep a loan on `a` alive).  Mirrors the
/// `mark_consumed_places` write-target discipline for the liveness side.
fn used_vars_in_write_target<'input>(expr: &HirExpr<'input>, out: &mut Vec<Symbol>) {
    match expr {
        HirExpr::Ident(..) => {}
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr: inner,
            ..
        } => used_vars_in_expr_into(inner, out),
        HirExpr::Index { base, index, .. } => {
            used_vars_in_expr_into(base, out);
            used_vars_in_expr_into(index, out);
        }
        HirExpr::FieldAccess { base, .. } => used_vars_in_expr_into(base, out),
        _ => used_vars_in_expr_into(expr, out),
    }
}

/// Collect all precise read places (`FrozenPlace`) from an expression.
/// Top-level places (e.g. `arr[0]`) are collected as their full
/// `ConstIndex`/`Index` form, not as `Root(arr)` — enabling the partial
/// move check to distinguish `arr[0]` from `arr[1]`.
fn collect_read_places_into<'input>(
    expr: &HirExpr<'input>,
    out: &mut Vec<FrozenPlace>,
    consts: &ConstIndexEnv,
) {
    collect_read_places_into_inner(expr, false, out, consts);
}

fn collect_read_places_into_inner<'input>(
    expr: &HirExpr<'input>,
    in_place_base: bool,
    out: &mut Vec<FrozenPlace>,
    consts: &ConstIndexEnv,
) {
    match expr {
        HirExpr::Ident(name, _, _) => {
            if !in_place_base {
                out.push(FrozenPlace::Root(*name));
            }
        }
        HirExpr::FieldAccess { base, .. } => {
            if !in_place_base {
                if let Some(p) = hir_expr_place_with(expr, consts) {
                    out.push(p);
                }
            }
            collect_read_places_into_inner(base, true, out, consts);
        }
        HirExpr::Index { base, index, .. } => {
            if !in_place_base {
                if let Some(p) = hir_expr_place_with(expr, consts) {
                    out.push(p);
                }
            }
            collect_read_places_into_inner(base, true, out, consts);
            collect_read_places_into_inner(index, false, out, consts);
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr: inner,
            ..
        } => {
            if !in_place_base {
                if let Some(p) = hir_expr_place_with(expr, consts) {
                    out.push(p);
                }
            }
            collect_read_places_into_inner(inner, true, out, consts);
        }
        HirExpr::UnaryOp {
            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
            expr: inner,
            ..
        } => {
            collect_read_places_into_inner(inner, false, out, consts);
        }
        HirExpr::UnaryOp { expr: inner, .. } => {
            collect_read_places_into_inner(inner, false, out, consts);
        }
        HirExpr::BinaryOp { left, right, .. } => {
            collect_read_places_into_inner(left, false, out, consts);
            collect_read_places_into_inner(right, false, out, consts);
        }
        HirExpr::Move(inner, _, _) => {
            collect_read_places_into_inner(inner, in_place_base, out, consts);
        }
        HirExpr::Call { callee, args, .. } => {
            collect_read_places_into_inner(callee, false, out, consts);
            for a in args {
                collect_read_places_into_inner(a, false, out, consts);
            }
        }
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            collect_read_places_into_inner(scrutinee, false, out, consts);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_read_places_into_inner(g, false, out, consts);
                }
                collect_read_places_in_stmt(&HirStmt::Expression(a.body.clone()), out, consts);
            }
        }
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_read_places_into_inner(cond, false, out, consts);
            for s in then_branch {
                collect_read_places_in_stmt(s, out, consts);
            }
            if let Some(e) = else_branch {
                for s in e {
                    collect_read_places_in_stmt(s, out, consts);
                }
            }
        }
        HirExpr::LeaveWith { expr: inner, .. } => {
            collect_read_places_into_inner(inner, false, out, consts);
        }
        HirExpr::Catch { expr, branches, .. } => {
            collect_read_places_into_inner(expr, false, out, consts);
            for b in branches {
                for s in &b.body {
                    collect_read_places_in_stmt(s, out, consts);
                }
            }
        }
        HirExpr::Block(stmts, _, _) => {
            for s in stmts {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                collect_read_places_into_inner(el, false, out, consts);
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, val) in fields {
                collect_read_places_into_inner(val, false, out, consts);
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                collect_read_places_into_inner(p, false, out, consts);
            }
        }
        HirExpr::Cast { expr: inner, .. }
        | HirExpr::TypeAnnotated { expr: inner, .. }
        | HirExpr::Try { expr: inner, .. }
        | HirExpr::Await { expr: inner, .. }
        | HirExpr::Old { expr: inner, .. }
        | HirExpr::PolyBox { expr: inner, .. }
        | HirExpr::PolyUnbox { expr: inner, .. }
        | HirExpr::Return { value: inner, .. } => {
            collect_read_places_into_inner(inner, false, out, consts);
        }
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_read_places_into_inner(s, false, out, consts);
            }
            if let Some(e) = end {
                collect_read_places_into_inner(e, false, out, consts);
            }
        }
        HirExpr::AttrAccess { base, .. } => {
            collect_read_places_into_inner(base, false, out, consts);
        }
        HirExpr::Quantified { range, body, .. } => {
            collect_read_places_into_inner(range, false, out, consts);
            collect_read_places_into_inner(body, false, out, consts);
        }
        HirExpr::UnsafeBlock { body, .. } => {
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirExpr::Closure { body, .. } => {
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirExpr::Task { block, .. } => {
            for s in block {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        _ => {}
    }
}

/// Statement-level precise read place collection.
fn collect_read_places_in_stmt<'input>(
    stmt: &HirStmt<'input>,
    out: &mut Vec<FrozenPlace>,
    consts: &ConstIndexEnv,
) {
    match stmt {
        HirStmt::VariableDef { value: Some(v), .. } => {
            collect_read_places_into(v, out, consts);
        }
        HirStmt::Assign {
            target, value, op, ..
        } => {
            collect_read_places_into(value, out, consts);
            if op.is_some() {
                collect_read_places_into(target, out, consts);
            } else {
                collect_read_places_in_write_target(target, out, consts);
            }
        }
        HirStmt::Return { value: Some(v), .. } => {
            collect_read_places_into(v, out, consts);
        }
        HirStmt::Expression(expr) => {
            collect_read_places_into(expr, out, consts);
        }
        HirStmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirStmt::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_read_places_into(cond, out, consts);
            for s in then_branch {
                collect_read_places_in_stmt(s, out, consts);
            }
            if let Some(e) = else_branch {
                for s in e {
                    collect_read_places_in_stmt(s, out, consts);
                }
            }
        }
        HirStmt::While { cond, body, .. }
        | HirStmt::WhileLet {
            scrutinee: cond,
            body,
            ..
        } => {
            collect_read_places_into(cond, out, consts);
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirStmt::For { iterable, body, .. } => {
            collect_read_places_into(iterable, out, consts);
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirStmt::Loop { body, .. } => {
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirStmt::ComptimeBlock { body, .. }
        | HirStmt::Isolate { body, .. }
        | HirStmt::Unsafe { body, .. } => {
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                collect_read_places_into(cond, out, consts);
            }
            for s in body {
                collect_read_places_in_stmt(s, out, consts);
            }
        }
        HirStmt::GhostVariableDef { inner, .. } => {
            collect_read_places_in_stmt(inner, out, consts);
        }
        _ => {}
    }
}

/// Read-place collection for plain assignment targets.
/// Only collects index expressions (not the target itself or its base),
/// matching the semantics of `used_vars_in_write_target`.
fn collect_read_places_in_write_target<'input>(
    expr: &HirExpr<'input>,
    out: &mut Vec<FrozenPlace>,
    consts: &ConstIndexEnv,
) {
    match expr {
        HirExpr::Ident(..) => {}
        HirExpr::Index { base, index, .. } => {
            collect_read_places_into(index, out, consts);
            collect_read_places_in_write_target(base, out, consts);
        }
        HirExpr::FieldAccess { base, .. } => {
            collect_read_places_in_write_target(base, out, consts);
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr: inner,
            ..
        } => {
            collect_read_places_in_write_target(inner, out, consts);
        }
        _ => {
            collect_read_places_into(expr, out, consts);
        }
    }
}

// ────────────────────────────────────────────────────────────────────────
// Flow-sensitive borrow-check post-pass (the CFG consumer).
//
// Loans die at their borrow variable's LAST USE: a loan (source place S,
// borrow variable B) is live at a
// block iff B is live there (a use of B is reachable).  Temporary
// borrows (in-expression, not bound) are live only in their own block.
// This replaces the block-scoped interleaved approximation.
// ────────────────────────────────────────────────────────────────────────

/// A borrow-check error from the post-pass: reading or mutating a place
/// that is frozen by a live loan.
#[derive(Clone, Debug)]
pub struct BorrowError {
    pub place: FrozenPlace,
    pub is_read: bool,
    /// The exclusive-borrow conflict (two live loans on an overlapping
    /// place) — a distinct diagnostic category from the freeze
    /// mutation/read errors (E112 vs E109/E110).
    pub is_exclusive: bool,
    /// The drop-while-borrowed error (E116): a dropped value whose loan
    /// is still live at the drop point — the borrow outlives the value.
    /// Distinct from the freeze/exclusivity categories (the drop is not
    /// a read or mutation event).
    pub is_drop: bool,
    /// The kind of the loan that FREEZES the place (E109/E110): `None`
    /// for the exclusivity errors (two loans, no single kind).  Lets the
    /// diagnostic name the mechanism — `&ro`/`.freeze!()` (ReadOnly)
    /// vs `&mut` (Exclusive) — instead of a generic "active borrow".
    pub loan_kind: Option<LoanKind>,
    /// The FIRST loan's issuance span (the dual-position diagnostics —
    /// the exclusivity errors report BOTH borrow sites); `None` for the
    /// freeze errors.
    pub span1: Option<crate::ast::Span>,
    pub span: crate::ast::Span,
}

/// Shared `BorrowError → Diagnostic` mapping: both
/// borrow-check call-sites (free functions and method bodies) must emit
/// IDENTICAL diagnostics — the three discriminable states (read /
/// exclusive / mutation) with the correct codes (E109 / E112 / E110) and
/// the dual-position label for exclusivity conflicts.  Inlining this at
/// each call-site previously let `check_method_body` drift.
pub(crate) fn borrow_error_diagnostic<'src>(err: &BorrowError) -> Diagnostic<'src> {
    // The fail-closed sentinel: the borrow check could not be performed
    // (the function exceeded the analysis capacity) — a distinct,
    // explicit diagnostic instead of a generic freeze message.
    if let FrozenPlace::Root(n) = &err.place
        && n.eq_str("<internal>")
    {
        return Diagnostic::error(
            "borrow check could not be performed: the function exceeds the analysis capacity",
        )
        // E113 (registered — "the function's CFG exceeds the
        // point-encoding capacity") is the sentinel's semantics.
        .with_code_str(ErrCode::E113)
        .with_help(
            "the point encoding is bounded at 65536 expressions per statement, \
         1M statements per block, and 1M blocks per function — split an \
         oversized statement (e.g. a very large literal or match) into \
         several statements",
        )
        .with_span(err.span);
    }
    // R9: the placeholder subset error — a region subset derived
    // inside the body but NOT declared in the signature is rejected
    // (E115 — registered; the signature must carry every cross-region
    // relationship).
    if let FrozenPlace::Root(n) = &err.place
        && n.eq_str("<region>")
    {
        return Diagnostic::error("region subset not declared in signature")
            .with_code_str(ErrCode::E115)
            .with_span(err.span);
    }
    // The drop-while-borrowed error (E116 — registered): a dropped value
    // whose loan is still live at the drop point — the borrow outlives
    // the value (rustc E0505).
    if err.is_drop {
        return Diagnostic::error("cannot drop a value while its borrow is still live")
            .with_code_str(ErrCode::E116)
            .with_span(err.span);
    }
    let mut diag = Diagnostic::error(if err.is_read {
        "cannot read a variable frozen by an active `&mut` borrow"
    } else if err.is_exclusive {
        "cannot borrow this place as mutable more than once while an exclusive borrow is live"
    } else {
        // Name the freeze mechanism: `&ro`/`.freeze!()` (ReadOnly) vs
        // `&mut` (Exclusive) — the mutation may be frozen by either.
        match err.loan_kind {
            Some(LoanKind::ReadOnly) => "cannot mutate a variable frozen by an active `&ro` borrow",
            Some(LoanKind::Exclusive) => {
                "cannot mutate a variable frozen by an active `&mut` borrow"
            }
            None => "cannot mutate a variable frozen by an active borrow",
        }
    })
    .with_code_str(if err.is_read {
        "E109"
    } else if err.is_exclusive {
        "E112"
    } else {
        "E110"
    })
    .with_span(err.span);
    // The dual-position diagnostics: the exclusivity errors annotate the
    // FIRST borrow's site as well.
    if let Some(s1) = err.span1 {
        diag = diag.with_label(s1, "the first exclusive borrow is here");
    }
    diag
}

/// Whether the issuance point `lpt` is AT-OR-BEFORE the event point `pt`
/// in the CFG — the loan's birth bound (the loan is live only AFTER its
/// issuance; the backward liveness alone would over-freeze pre-issuance
/// mutations ).
/// Collect the borrow loans and the access events of a function body
/// (shared by the borrow-check post-pass and the Polonius fact extractor).
///
/// NOTE: the HANDWRITTEN birth-bound check (`issued_at_or_before` —
/// forward-reachability + loop-cycle detection + sibling-branch
/// dominance) was REMOVED after the Polonius engine switch: the engine
/// derives the birth bounds from the `cfg_edge` + `loan_issued_at`
/// facts (R4-R6 contains propagation), so the orphaned hand-written
/// logic was dead code and a maintenance hazard.
pub(crate) fn collect_borrow_data<'input>(
    cfg: &CfgGraph<'input>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &[Symbol],
) -> (
    Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    Vec<(FrozenPlace, Option<Symbol>, Point)>,
    HashMap<(usize, usize), usize>,
) {
    let set = NonCopySet::from_names(non_copy);
    collect_borrow_data_with_set(cfg, registry, ctx, &set)
}

pub(crate) fn collect_borrow_data_with_facts<'input>(
    cfg: &CfgGraph<'input>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &[Symbol],
    facts: &crate::hir::polonius::BindingFacts,
) -> (
    Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    Vec<(FrozenPlace, Option<Symbol>, Point)>,
    HashMap<(usize, usize), usize>,
) {
    let set = NonCopySet::from_facts(non_copy, facts);
    collect_borrow_data_with_set(cfg, registry, ctx, &set)
}

fn collect_borrow_data_with_set<'input>(
    cfg: &CfgGraph<'input>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &NonCopySet,
) -> (
    Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    Vec<(FrozenPlace, Option<Symbol>, Point)>,
    // The per-statement EXPRESSION counts (block, stmt) → the number of
    // expression points — the polonius cfg_edge extraction builds the
    // intra-statement chains from these (the low 16 bits of a point id
    // are the expression index — see `point_id`).
    HashMap<(usize, usize), usize>,
) {
    let mut loans: Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )> = Vec::new();
    let mut events: Vec<(FrozenPlace, Point, bool, crate::ast::Span)> = Vec::new();
    // The KILL events (the reborrow-kill + the borrow-variable
    // reassignment): the loans are NOT removed from the vector — a
    // path-insensitive removal would let a sibling branch's assignment
    // kill a loan issued on another path  ).
    let mut kills: Vec<(FrozenPlace, Option<Symbol>, Point)> = Vec::new();
    let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
    for (bi, blk) in cfg.blocks().iter().enumerate() {
        let b = BlockId(bi);
        for (si, stmt) in blk.stmts.iter().enumerate() {
            // The expression index counter: a statement's HEAD is
            // expression 0 (the chain landing pad); the value
            // expressions start at 1, in evaluation order (rustc's
            // CFG: callee/receiver first, then the arguments
            // left-to-right; an assignment's target-index reads, then
            // the value, then the synthetic WRITE point).
            let mut next = 1usize;
            collect_stmt(
                stmt,
                Point {
                    block: b,
                    stmt: si,
                    expr: 0,
                },
                &mut next,
                &mut loans,
                &mut events,
                &mut kills,
                registry,
                ctx,
                non_copy,
            );
            counts.insert((bi, si), next);
        }
        // The terminator's condition reads (if / while) are reads too.
        if let Some(Terminator::Branch { cond, .. }) = &blk.terminator {
            let mut next = 1usize;
            collect_expr(
                cond,
                Point {
                    block: b,
                    stmt: blk.stmts.len(),
                    expr: 0,
                },
                &mut next,
                false,
                None,
                &mut loans,
                &mut events,
                &mut kills,
                registry,
                ctx,
                non_copy,
            );
            counts.insert((bi, blk.stmts.len()), next);
        }
    }
    // PCG-style composite argument projections: record the borrow source
    // stored in each field of a composite local, then bind a callee's
    // projected output borrow to the real caller source place.
    let mut field_borrows: HashMap<(Symbol, Vec<Symbol>), (FrozenPlace, LoanKind)> =
        HashMap::new();
    for blk in cfg.blocks() {
        for stmt in &blk.stmts {
            match stmt {
                HirStmt::VariableDef {
                    name: Some(n),
                    value: Some(v),
                    ..
                } => {
                    record_composite_field_borrows(*n, &[], v, &mut field_borrows);
                }
                HirStmt::Assign {
                    target, value, ..
                } => {
                    if let Some(FrozenPlace::Root(n)) = hir_expr_place(target) {
                        record_composite_field_borrows(n, &[], value, &mut field_borrows);
                    }
                }
                _ => {}
            }
        }
    }
    for (bi, blk) in cfg.blocks().iter().enumerate() {
        for (si, stmt) in blk.stmts.iter().enumerate() {
            let (bind, expr) = match stmt {
                HirStmt::VariableDef {
                    name: Some(n),
                    value: Some(v),
                    ..
                } => (Some(*n), v.as_ref()),
                HirStmt::Assign {
                    target, value, ..
                } => match hir_expr_place(target) {
                    Some(FrozenPlace::Root(n)) => (Some(n), value.as_ref()),
                    _ => (None, value.as_ref()),
                },
                _ => continue,
            };
            if let Some(bind) = bind {
                let end_expr = counts
                    .get(&(bi, si))
                    .copied()
                    .unwrap_or(2)
                    .saturating_sub(1);
                let pt = Point {
                    block: BlockId(bi),
                    stmt: si,
                    expr: end_expr,
                };
                collect_projected_call_borrows(
                    expr,
                    bind,
                    pt,
                    &field_borrows,
                    registry,
                    ctx,
                    &mut loans,
                );
            }
        }
    }
    (loans, events, kills, counts)
}

/// Partial Borrows / view-types call-site projection: when the callee method's
/// summary names the receiver fields it accesses, issue the receiver loan on
/// those field places instead of the whole referent. A reference-typed
/// receiver is reborrowed through its deref, matching the method autoref.
fn apply_view_steps(mut place: FrozenPlace, path: &[ViewStep]) -> FrozenPlace {
    for step in path {
        place = match step {
            ViewStep::Field(field) => FrozenPlace::Field(Box::new(place), *field),
            ViewStep::Deref => FrozenPlace::Deref(Box::new(place)),
        };
    }
    place
}

fn perm_loan_kind(perm: crate::hir::types::ViewPerm) -> LoanKind {
    if perm.is_mut() {
        LoanKind::Exclusive
    } else {
        LoanKind::ReadOnly
    }
}

fn merge_loan_entries(
    dst: &mut Vec<(FrozenPlace, LoanKind)>,
    src: Vec<(FrozenPlace, LoanKind)>,
) {
    for (place, kind) in src {
        if let Some((_, existing)) = dst.iter_mut().find(|(p, _)| *p == place) {
            if kind == LoanKind::Exclusive {
                *existing = LoanKind::Exclusive;
            }
        } else {
            dst.push((place, kind));
        }
    }
}

fn receiver_loan_places(
    rcv: &HirExpr,
    base: FrozenPlace,
    sig: &crate::hir::types::SignatureFacts,
    ctx: &crate::hir::types::TypeContext,
) -> Vec<(FrozenPlace, LoanKind)> {
    let fallback = if sig.input_borrow_mutable.first().copied().unwrap_or(false) {
        LoanKind::Exclusive
    } else {
        LoanKind::ReadOnly
    };
    let Some(view) = sig.receiver_partial_paths.as_ref() else {
        return vec![(base, fallback)];
    };
    if view.is_empty() {
        return vec![(base, fallback)];
    }
    let fallback_base = base.clone();
    let resolved = ctx.get(ctx.resolve_binding(rcv.ty()));
    let bases: Vec<FrozenPlace> = match resolved {
        crate::hir::types::TypeData::Ref { .. } => vec![FrozenPlace::Deref(Box::new(base))],
        crate::hir::types::TypeData::InferVar { .. } => {
            vec![base.clone(), FrozenPlace::Deref(Box::new(base))]
        }
        _ => vec![base],
    };
    let mut out = Vec::new();
    for base in bases {
        for (path, perm) in view.entries() {
            let place = apply_view_steps(base.clone(), &path);
            merge_loan_entries(&mut out, vec![(place, perm_loan_kind(perm))]);
        }
    }
    if out.is_empty() {
        vec![(fallback_base, fallback)]
    } else {
        out
    }
}

/// Partial Borrows call-site projection for ordinary reference arguments:
/// when a callee's accessible field paths are known, replace the whole-place
/// argument borrow with per-field loans for an explicit `&mut expr`/`&expr`
/// argument.  Method receivers are handled separately; their `positions`
/// include the self slot at index 0, so explicit arguments shift by one.
fn call_input_index(
    sig: &crate::hir::types::SignatureFacts,
    input_origin: u32,
) -> usize {
    let n = sig.input_borrow_mutable.len();
    sig.universal_region
        .iter()
        .take(n)
        .position(|&o| o == input_origin)
        .unwrap_or(input_origin as usize)
}

pub(crate) fn refine_pb_places(
    base: FrozenPlace,
    view: Option<&crate::hir::types::ViewType>,
    fallback_kind: LoanKind,
) -> Vec<(FrozenPlace, LoanKind)> {
    if let Some(view) = view {
        if !view.is_empty() {
            let mut out = Vec::new();
            for (path, perm) in view.entries() {
                let place = apply_view_steps(base.clone(), &path);
                merge_loan_entries(&mut out, vec![(place, perm_loan_kind(perm))]);
            }
            if !out.is_empty() {
                return out;
            }
        }
    }
    vec![(base, fallback_kind)]
}

fn partial_arg_loans(
    args: &[HirExpr],
    positions: &[usize],
    sig: &crate::hir::types::SignatureFacts,
    ctx: &crate::hir::types::TypeContext,
    is_method: bool,
) -> HashMap<usize, Vec<(FrozenPlace, LoanKind)>> {
    let mut out: HashMap<usize, Vec<(FrozenPlace, LoanKind)>> = HashMap::new();
    for (input_idx, entry) in sig.input_partial_paths.iter().enumerate() {
        let Some(view) = entry else { continue };
        if view.is_empty() {
            continue;
        }
        let Some(&param_pos) = positions.get(input_idx) else {
            continue;
        };
        let arg_idx = if is_method {
            let Some(idx) = param_pos.checked_sub(1) else {
                continue;
            };
            idx
        } else {
            param_pos
        };
        let Some(arg) = args.get(arg_idx) else {
            continue;
        };
        let HirExpr::UnaryOp { op, expr, .. } = arg else {
            continue;
        };
        if !matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref) {
            continue;
        }
        let Some(base) = hir_expr_place(expr) else {
            continue;
        };
        let base = match (op, expr.as_ref()) {
            (UnaryOp::Ro, HirExpr::Ident(name, _, _)) => {
                FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
            }
            (UnaryOp::Ro, _) => FrozenPlace::Deref(Box::new(base)),
            _ => base,
        };
        let mut places = Vec::new();
        for (path, perm) in view.entries() {
            let place = apply_view_steps(base.clone(), &path);
            merge_loan_entries(&mut places, vec![(place, perm_loan_kind(perm))]);
        }
        if !places.is_empty() {
            out.insert(arg_idx, places);
        }
    }
    let _ = ctx;
    out
}

fn record_composite_field_borrows(
    name: Symbol,
    path: &[Symbol],
    value: &HirExpr,
    out: &mut HashMap<(Symbol, Vec<Symbol>), (FrozenPlace, LoanKind)>,
) {
    match value {
        HirExpr::StructLit { fields, .. } => {
            for (field, val) in fields {
                let mut next = path.to_vec();
                next.push(*field);
                record_composite_field_borrows(name, &next, val, out);
            }
        }
        HirExpr::UnaryOp { op, expr, .. }
            if matches!(op, UnaryOp::RefMut | UnaryOp::Ref | UnaryOp::Ro) =>
        {
            if let Some(place) = hir_expr_place(expr) {
                let place = match (op, expr.as_ref()) {
                    (UnaryOp::Ro, HirExpr::Ident(v, _, _)) => {
                        FrozenPlace::Deref(Box::new(FrozenPlace::Root(*v)))
                    }
                    (UnaryOp::Ro, _) => FrozenPlace::Deref(Box::new(place)),
                    _ => place,
                };
                out.insert((name, path.to_vec()), (place, borrow_kind(op)));
            }
        }
        HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Move(expr, _, _)
        | HirExpr::Cast { expr, .. } => {
            record_composite_field_borrows(name, path, expr, out)
        }
        _ => {}
    }
}

fn collect_projected_call_borrows<'input>(
    expr: &HirExpr<'input>,
    bind: Symbol,
    pt: Point,
    field_borrows: &HashMap<(Symbol, Vec<Symbol>), (FrozenPlace, LoanKind)>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    loans: &mut Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
) {
    match expr {
        HirExpr::Call {
            callee, args, ty, ..
        } => {
            if let Some((is_method, _receiver, positions, sig)) =
                resolve_call(callee, args.len(), Some(*ty), registry, ctx)
            {
                let n_inputs = sig.input_borrow_mutable.len();
                for &(input_origin, _out_origin) in &sig.known_placeholder_subset {
                    let Some(input_idx) = sig
                        .universal_region
                        .iter()
                        .take(n_inputs)
                        .position(|&o| o == input_origin)
                    else {
                        continue;
                    };
                    let Some(path) = sig.input_paths.get(input_idx) else {
                        continue;
                    };
                    if path.is_empty() {
                        continue;
                    }
                    let Some(&pos) = positions.get(input_idx) else {
                        continue;
                    };
                    let arg_idx = if is_method {
                        let Some(idx) = pos.checked_sub(1) else {
                            continue;
                        };
                        idx
                    } else {
                        pos
                    };
                    let Some(arg) = args.get(arg_idx) else {
                        continue;
                    };
                    let inner = match arg {
                        HirExpr::Move(inner, _, _) => inner.as_ref(),
                        HirExpr::TypeAnnotated { expr, .. } => expr.as_ref(),
                        other => other,
                    };
                    let Some(FrozenPlace::Root(var)) = hir_expr_place(inner) else {
                        continue;
                    };
                    let Some((place, _map_kind)) =
                        field_borrows.get(&(var, path.clone())).cloned()
                    else {
                        continue;
                    };
                    let kind = if sig
                        .input_borrow_mutable
                        .get(input_idx)
                        .copied()
                        .unwrap_or(false)
                    {
                        LoanKind::Exclusive
                    } else {
                        LoanKind::ReadOnly
                    };
                    loans.push((
                        place,
                        Some(bind),
                        kind,
                        pt,
                        arg.span(),
                        true,
                        false,
                    ));
                }
            }
            for arg in args {
                collect_projected_call_borrows(
                    arg,
                    bind,
                    pt,
                    field_borrows,
                    registry,
                    ctx,
                    loans,
                );
            }
            collect_projected_call_borrows(
                callee,
                bind,
                pt,
                field_borrows,
                registry,
                ctx,
                loans,
            );
        }
        HirExpr::Move(inner, _, _)
        | HirExpr::TypeAnnotated { expr: inner, .. }
        | HirExpr::Cast { expr: inner, .. }
        | HirExpr::UnaryOp { expr: inner, .. } => {
            collect_projected_call_borrows(
                inner,
                bind,
                pt,
                field_borrows,
                registry,
                ctx,
                loans,
            );
        }
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for e in elems {
                collect_projected_call_borrows(
                    e,
                    bind,
                    pt,
                    field_borrows,
                    registry,
                    ctx,
                    loans,
                );
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_projected_call_borrows(
                    v,
                    bind,
                    pt,
                    field_borrows,
                    registry,
                    ctx,
                    loans,
                );
            }
        }
        _ => {}
    }
}

/// Extract the PLACE from a HIR expression (the storage path being read,
/// borrowed or mutated).
pub(crate) fn hir_expr_place<'input>(e: &HirExpr<'input>) -> Option<FrozenPlace> {
    hir_expr_place_with(e, &ConstIndexEnv::new())
}

/// As `hir_expr_place`, but resolving an `arr[i]` index through `consts`
/// (the function-wide `let n = <integer literal>` environment): a
/// statically known index becomes a `ConstIndex` (an exact element place),
/// while an unresolved dynamic index stays `Index` and is conservative.
pub(crate) fn hir_expr_place_with<'input>(
    e: &HirExpr<'input>,
    consts: &ConstIndexEnv,
) -> Option<FrozenPlace> {
    match e {
        HirExpr::Ident(name, _, _) => Some(FrozenPlace::Root(*name)),
        HirExpr::FieldAccess { base, field, .. } => {
            hir_expr_place_with(base, consts).map(|p| FrozenPlace::Field(Box::new(p), *field))
        }
        HirExpr::Index { base, index, .. } => {
            // A CONSTANT index (`a[0]`, `a[i]` with `let i = 0`) is
            // statically known, so the element is an exact place (`a[0]` vs
            // `a[1]` are distinct — freezing one does NOT freeze the other,
            // mirroring rustc's `ProjectionElem::ConstantIndex`).  A DYNAMIC
            // index is conservatively treated as touching every element.
            let idx = match index.as_ref() {
                HirExpr::Literal(crate::ast::Literal::Int(n), _, _) => n.to_u64(),
                HirExpr::Ident(_, _, span) => consts.get(&(span.start, span.end)).copied(),
                _ => None,
            };
            let base = hir_expr_place_with(base, consts)?;
            Some(match idx {
                Some(i) => FrozenPlace::ConstIndex(Box::new(base), i),
                None => FrozenPlace::Index(Box::new(base)),
            })
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr,
            ..
        } => hir_expr_place_with(expr, consts).map(|p| FrozenPlace::Deref(Box::new(p))),
        // The borrow operators strip the operator — the `&mut a` argument
        // (and `&a` / `&ro r`) refers to the operand's place (the
        // cross-function call-site loan detection needs this).
        HirExpr::UnaryOp {
            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
            expr,
            ..
        } => hir_expr_place_with(expr, consts),
        // `move expr` refers to the same place as `expr` — strip the
        // wrapper so `move arr[0]` yields `ConstIndex(Root(arr), 0)`.
        HirExpr::Move(inner, _, _) => hir_expr_place_with(inner, consts),
        _ => None,
    }
}

/// Rebuild `place` with its root variable replaced by `to` (the hole-travel
/// rekey on a whole-value move).  Returns `None` when `place` is not rooted
/// at `from`.
/// Rebuild `place` with its `from` prefix replaced by `to` (the hole-travel
/// rekey on a whole-value move).  Returns `None` when `place` is not rooted
/// at `from`.  `to` may be a NON-root place (`p.arr = move arr`), so a hole
/// under a struct field or element is re-keyed to the corresponding
/// sub-place of the destination.
fn rekey_prefix(
    place: &FrozenPlace,
    from: &FrozenPlace,
    to: &FrozenPlace,
) -> Option<FrozenPlace> {
    if place == from {
        return Some(to.clone());
    }
    match place {
        FrozenPlace::Root(_) => None,
        FrozenPlace::Field(base, field) => rekey_prefix(base, from, to)
            .map(|b| FrozenPlace::Field(Box::new(b), *field)),
        FrozenPlace::Index(base) => {
            rekey_prefix(base, from, to).map(|b| FrozenPlace::Index(Box::new(b)))
        }
        FrozenPlace::ConstIndex(base, idx) => {
            rekey_prefix(base, from, to).map(|b| FrozenPlace::ConstIndex(Box::new(b), *idx))
        }
        FrozenPlace::Deref(base) => {
            rekey_prefix(base, from, to).map(|b| FrozenPlace::Deref(Box::new(b)))
        }
    }
}

/// Extract the root `Symbol` from a `FrozenPlace`.
/// `Root(a)` → `Some(a)`; `Field`/`Index`/`ConstIndex`/`Deref` recurse to base.
fn place_root_symbol(place: &FrozenPlace) -> Option<Symbol> {
    match place {
        FrozenPlace::Root(v) => Some(*v),
        FrozenPlace::Field(base, _)
        | FrozenPlace::Index(base)
        | FrozenPlace::ConstIndex(base, _)
        | FrozenPlace::Deref(base) => place_root_symbol(base),
    }
}

fn borrow_kind(op: &UnaryOp) -> LoanKind {
    if matches!(op, UnaryOp::RefMut) {
        LoanKind::Exclusive
    } else {
        LoanKind::ReadOnly
    }
}

fn collect_stmt<'input>(
    stmt: &HirStmt<'input>,
    pt: Point,
    next: &mut usize,
    loans: &mut Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    events: &mut Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    kills: &mut Vec<(FrozenPlace, Option<Symbol>, Point)>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &NonCopySet,
) {
    match stmt {
        HirStmt::VariableDef {
            name,
            value: Some(v),
            ..
        } => {
            // A top-level borrow binding: the loan's borrow variable is
            // the binding name — its last use ends the loan.  Peel a
            // `TypeAnnotated` wrapper (`set r: &mut Int<32> = &mut x`
            // wraps the borrow in an annotation) so the loan still binds
            // to `Some(r)` — otherwise it degrades to a temporary loan
            // with no borrow variable, and the liveness/freeze chain
            // loses the connection (the Polonius ancestor-clobber
            // shape).
            let annotated = match v.as_ref() {
                HirExpr::TypeAnnotated { expr, .. } => expr.as_ref(),
                other => other,
            };
            let vpt = Point { expr: *next, ..pt };
            if let Some(n) = name
                && let HirExpr::UnaryOp { op, expr, span, .. } = annotated
                && matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref)
                && let Some(p) = hir_expr_place(expr)
            {
                // A `&ro r` operand (`r` a REFERENCE VARIABLE — `&ro`
                // requires a reference operand, E111) freezes the
                // referent, not the variable cell: wrap the place in a
                // deref so the referent resolution (polonius.rs) lands
                // the loan on the ultimate object (`a` for `r: &mut a` —
                // the `a = 5` mutation-freeze after `&ro r` parity,
                // rustc E0506).  Without the wrap the loan stays on
                // `Root(r)` and the write to the referent is never seen.
                // `&mut a` / `&a` (a possibly an ORDINARY variable) keep
                // the plain place — wrapping THOSE would turn an
                // ordinary-variable loan into `Deref(Root(a))`, which the
                // AncestorClobber exclusion (a write to the root is then a
                // strict prefix of the deref'd loan) mis-kills instead of
                // invalidating — the E110 regression.
                //
                // The `&ro` wrap applies to ANY operand — a
                // non-Ident operand (`&ro (a.b)`, `&ro (arr[0])`) is
                // still a REFERENCE-TYPED place (fn_ctxt E111 requires
                // the `&ro` operand to be a reference type), so its loan
                // must land on the REFERENT: `&ro X` → `Deref(place(X))`.
                // Without this, `&ro (a.b)` registered a loan on the CELL
                // `Field(a,b)` and a write through the reference
                // (`*(a.b) = 5`) was never seen (rustc E0506).
                let place = match (op, expr.as_ref()) {
                    (UnaryOp::Ro, HirExpr::Ident(name, _, _)) => {
                        FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                    }
                    (UnaryOp::Ro, _) => FrozenPlace::Deref(Box::new(p)),
                    _ => p,
                };
                loans.push((
                    place,
                    Some(*n),
                    borrow_kind(op),
                    vpt,
                    *span,
                    false,
                    matches!(op, UnaryOp::Ro),
                ));
                *next += 1;
            } else if let Some(n) = name
                // `set r = &mut self.x` — the HIR is
                // `FieldAccess(base: UnaryOp(RefMut, self), x)`: the borrow
                // is on the BASE (`&mut self`), the field projects after.
                // Bind the loan to `Some(r)` with the projected place (the
                // Polonius ancestor-clobber shape) — otherwise the loan
                // degrades to a temporary `Root(self)` loan that dies at
                // the next statement, losing the freeze chain.
                && let HirExpr::FieldAccess { base, field, .. } = annotated
                && let HirExpr::UnaryOp { op, expr, span, .. } = base.as_ref()
                && matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref)
                && let Some(p) = hir_expr_place(expr)
            {
                loans.push((
                    FrozenPlace::Field(Box::new(p), *field),
                    Some(*n),
                    borrow_kind(op),
                    vpt,
                    *span,
                    false,
                    matches!(op, UnaryOp::Ro),
                ));
                *next += 1;
            } else if let Some(n) = name
                // `set r: &mut T = &mut arr[1]` — the HIR is
                // `Index(base: UnaryOp(RefMut, arr), 1)`: the borrow is on
                // the BASE (`&mut arr`), the index applies after.  Bind the
                // loan to `Some(r)` with the indexed place so the liveness/
                // freeze chain keeps the connection (the Polonius
                // ancestor-clobber shape).
                && let HirExpr::Index {
                    base,
                    index,
                    ..
                } = annotated
                && let HirExpr::UnaryOp { op, expr, span, .. } = base.as_ref()
                && matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref)
                && let Some(p) = hir_expr_place(expr)
            {
                loans.push((
                    FrozenPlace::Index(Box::new(p)),
                    Some(*n),
                    borrow_kind(op),
                    vpt,
                    *span,
                    false,
                    matches!(op, UnaryOp::Ro),
                ));
                *next += 1;
                // Traverse the index expression — reads/temporary loans there must
                // be observed (the top-level borrow operand itself is not re-walked).
                collect_expr(
                    index,
                    pt,
                    next,
                    false,
                    Some(*n),
                    loans,
                    events,
                    kills,
                    registry,
                    ctx,
                    non_copy,
                );
            } else if let Some(n) = name
                && let HirExpr::Call {
                    callee,
                    args,
                    ty,
                    // The comptime calls (`compute_size!()`) are
                    // compile-time — they never produce a runtime loan,
                    // so the cross-function A(ρ) freeze does not apply.
                    comptime: false,
                    ..
                } = v.as_ref()
                && let Some((is_method, receiver, positions, sig)) =
                    resolve_call(callee, args.len(), Some(*ty), registry, ctx)
            {
                // The METHOD-CALL RECEIVER borrow (`v.push(...)` — the
                // implicit `&mut v` / `&v`, rustc's receiver autoref):
                // the mutability comes from the method signature's `self`
                // parameter (`&mut self` → Exclusive, `&self` →
                // ReadOnly).  The loan makes the receiver freeze while
                // the method runs.  Issued at the CALLEE's expression
                // point (the `obj.put` FieldAccess node): the same-point
                // callee read is the TPB reservation (exempt), and the
                // argument reads at LATER points of the same statement
                // are exempt too — the two-phase exemption is ordered by
                // the expression index.
                if let Some(rcv) = receiver {
                    if let Some(p) = hir_expr_place(rcv) {
                        // `self` is the FIRST input borrow of the method
                        // signature (`&mut self` → Exclusive, `&self` →
                        // ReadOnly) — its mutability is
                        // `input_borrow_mutable[0]`.
                        for (place, kind) in receiver_loan_places(rcv, p, &sig, ctx) {
                            loans.push((
                                place,
                                None,
                                kind,
                                vpt,
                                callee.span(),
                                false,
                                false,
                            ));
                        }
                    }
                }
                // The cross-function returned borrow — the callee's
                // output derives from an input borrow (the A(ρ) — the
                // known_placeholder_subset); the binding (the returned
                // borrow) freezes the input's source.
                // The `out_origin == universal_region.len()` filter was
                // ALWAYS FALSE — the output origins are the LAST entries of
                // `universal_region`, so `len()` is one past the last
                // `out_origin` (the block never fired: the returned-borrow
                // loan was never bound to the binding variable, degrading
                // to a temporary loan with no liveness connection).
                // Iterate the subset directly — it already encodes the
                // (input, output) origin pairs.
                // The returned-borrow-covered argument positions: their top-level
                // borrow IS the returned-borrow loan (registered at the
                // argument's expression point below) — a second,
                // temporary loan for the same argument would
                // SELF-OVERLAP at the issuance point (the E112 exclusivity
                // check fires on two same-place loans — `set r =
                // get(&mut a); let x = *r; a = 5;` spuriously rejected the
                // trailing mutation).  Their sub-expressions (index
                // expressions, deref operands) are still reads and are
                // traversed below.
                let mut pb_loans: HashMap<Option<usize>, Vec<(FrozenPlace, LoanKind)>> =
                    HashMap::new();
                for &(input_origin, out_origin) in &sig.known_placeholder_subset {
                    let input_idx = call_input_index(&sig, input_origin);
                    if let Some(&pos) = positions.get(input_idx) {
                        let is_self_recv = is_method && pos == 0;
                        let arg_idx = if is_method { pos.checked_sub(1) } else { Some(pos) };
                        let arg = if is_self_recv {
                            receiver
                        } else {
                            arg_idx.and_then(|idx| args.get(idx))
                        };
                        let Some(arg) = arg else { continue };
                        let Some(base_place) = hir_expr_place(arg) else { continue };
                        let places = if is_self_recv {
                            receiver_loan_places(arg, base_place, &sig, ctx)
                        } else {
                            let fallback_kind = if sig
                                .input_borrow_mutable
                                .get(input_idx)
                                .copied()
                                .unwrap_or(false)
                            {
                                LoanKind::Exclusive
                            } else {
                                LoanKind::ReadOnly
                            };
                            let place = match arg {
                                HirExpr::Ident(name, _, _) => {
                                    FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                                }
                                HirExpr::UnaryOp {
                                    op: crate::ast::UnaryOp::Ro,
                                    expr,
                                    ..
                                } => match expr.as_ref() {
                                    HirExpr::Ident(name, _, _) => {
                                        FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                                    }
                                    _ => FrozenPlace::Deref(Box::new(base_place)),
                                },
                                _ => base_place,
                            };
                            let output_view = sig
                                .output_partial_paths
                                .iter()
                                .find(|(origin, _)| *origin == out_origin)
                                .and_then(|(_, view)| view.as_ref());
                            refine_pb_places(
                                place,
                                output_view.or_else(|| {
                                    sig.input_partial_paths
                                        .get(input_idx)
                                        .and_then(|v| v.as_ref())
                                }),
                                fallback_kind,
                            )
                        };
                        let key = if is_self_recv { None } else { arg_idx };
                        match pb_loans.get_mut(&key) {
                            Some(existing) => merge_loan_entries(existing, places),
                            None => {
                                pb_loans.insert(key, places);
                            }
                        }
                    }
                }
                let partial_args = partial_arg_loans(args, &positions, &sig, ctx, is_method);
                // Traverse the call's sub-expressions (callee + args) so
                // reads and temporary loans in arguments are observed —
                // the top-level borrow registration above is not a
                // substitute for sub-expression coverage.  A returned-borrow-covered
                // argument is NOT re-registered as a temporary loan (the
                // same underlying borrow); only its operand's
                // sub-expressions (reads) are traversed.
                collect_expr(
                    callee, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                );
                if let Some(places) = pb_loans.get(&None) {
                    let apt = Point { expr: *next, ..pt };
                    *next += 1;
                    let span = callee.span();
                    for (place, kind) in places {
                        loans.push((place.clone(), Some(*n), *kind, apt, span, true, false));
                    }
                }
                for (idx, arg) in args.iter().enumerate() {
                    if let Some(places) = pb_loans.get(&Some(idx)) {
                        // The returned-borrow loan is issued at the ARGUMENT's
                        // expression point (its root index, consumed
                        // here); the operand's sub-expressions are still
                        // walked (reads).
                        let apt = Point { expr: *next, ..pt };
                        *next += 1;
                        for (place, kind) in places {
                            loans.push((
                                place.clone(),
                                Some(*n),
                                *kind,
                                apt,
                                arg.span(),
                                true,
                                false,
                            ));
                        }
                        if let HirExpr::UnaryOp {
                            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
                            expr,
                            ..
                        } = arg
                        {
                            collect_target_reads(
                                expr, pt, next, None, loans, events, kills, registry, ctx, non_copy,
                            );
                        } else {
                            collect_expr(
                                arg, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                            );
                        }
                    } else if let Some(places) = partial_args.get(&idx)
                        && let HirExpr::UnaryOp { op, expr, .. } = arg
                    {
                        let is_ro = matches!(op, UnaryOp::Ro);
                        let apt = Point { expr: *next, ..pt };
                        *next += 1;
                        for (place, perm_kind) in places {
                            let kind = if matches!(op, UnaryOp::RefMut)
                                || *perm_kind == LoanKind::Exclusive
                            {
                                LoanKind::Exclusive
                            } else {
                                LoanKind::ReadOnly
                            };
                            loans.push((
                                place.clone(),
                                None,
                                kind,
                                apt,
                                arg.span(),
                                false,
                                is_ro,
                            ));
                        }
                        collect_target_reads(
                            expr, pt, next, None, loans, events, kills, registry, ctx, non_copy,
                        );
                    } else {
                        collect_expr(
                            arg, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                        );
                    }
                }
            } else if let Some(n) = name {
                collect_expr(
                    v,
                    pt,
                    next,
                    false,
                    Some(*n),
                    loans,
                    events,
                    kills,
                    registry,
                    ctx,
                    non_copy,
                );
            } else {
                collect_expr(
                    v, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirStmt::Assign {
            target,
            value,
            span,
            ..
        } => {
            // The target's INDEX expressions are reads (`arr[idx] = 5`
            // reads `idx`) — reading a frozen index must be rejected.
            // They evaluate BEFORE the value (rustc's order), so the
            // target reads come first.
            collect_target_reads(target, pt, next, None, loans, events, kills, registry, ctx, non_copy);
            // If the value is a NEW borrow — bind it to the target.
            let mut bound_borrow = false;
            if let HirExpr::UnaryOp {
                op,
                expr,
                span: vspan,
                ..
            } = value.as_ref()
                && matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref)
                && let Some(place) = hir_expr_place(expr)
                && let Some(name) = match hir_expr_place(target) {
                    Some(FrozenPlace::Root(n)) => Some(n),
                    _ => None,
                }
            {
                let bpt = Point { expr: *next, ..pt };
                *next += 1;
                loans.push((
                    place,
                    Some(name),
                    borrow_kind(op),
                    bpt,
                    *vspan,
                    false,
                    matches!(op, UnaryOp::Ro),
                ));
                // The borrow operand itself is not an ordinary read; still
                // walk its place sub-expressions (e.g. an index read).
                collect_target_reads(expr, pt, next, None, loans, events, kills, registry, ctx, non_copy);
                bound_borrow = true;
            }
            if !bound_borrow {
                collect_expr(
                    value, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                );
            }
            // The WRITE event + the kills at the statement's FINAL
            // expression point (the synthetic write node — after the
            // value's evaluation): the expression-level ordering makes a
            // same-statement write-then-reborrow decidable.
            let wpt = Point { expr: *next, ..pt };
            *next += 1;
            // Mutation event on the target.
            if let Some(p) = hir_expr_place(target) {
                events.push((p.clone(), wpt, false, *span));
                // The reborrow-kill : an assignment to a STRICT PREFIX
                // of a loan's place KILLS the loan (e.g. `ls = tl`
                // reassigns `ls`, killing the `&mut *ls` loan — the
                // reborrow loop; the liveness alone cannot distinguish
                // the loop iterations).  The reborrow-kill recorded as a
                // KILL EVENT — the loans are NOT removed (the
                // path-insensitive removal would let a sibling branch's
                // assignment kill a loan issued on another path).
                kills.push((p, None, wpt));
            }
            // (the general kill — the Minor fix): ANY reassignment
            // of a borrow variable kills its old loans — regardless of the
            // value's kind (`r = r2` overwrites the borrow; the old source
            // is no longer borrowed through it — the old loan would
            // otherwise stay live until the variable's last use).
            let target_name = match hir_expr_place(target) {
                Some(FrozenPlace::Root(n)) => Some(n),
                _ => None,
            };
            if let Some(name) = target_name {
                // The borrow-variable reassignment recorded as a KILL
                // EVENT (the same path-sensitivity as the reborrow-kill).
                kills.push((FrozenPlace::Root(name), Some(name), wpt));
            }
        }
        HirStmt::Return { value: Some(v), .. } => {
            collect_expr(
                v, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
            );
        }
        // Expression statements (bare `expr;` — including `leave with e;`)
        // READ their expression — the borrow-check must see the value's
        // reads/loans.
        HirStmt::Expression(expr) => collect_expr(
            expr, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
        ),
        // Nested statement containers: recurse into their bodies so that
        // loans/events INSIDE comptime/isolate/unsafe blocks and nested
        // statement lists are collected.  The checker-global `frozen_vars`
        // previously covered these via check_stmt; the flow-sensitive
        // post-pass must preserve that coverage (a `_ => {}` fallback would
        // silently narrow freeze enforcement to top-level statements only).
        HirStmt::ComptimeBlock { body, .. }
        | HirStmt::Isolate { body, .. }
        | HirStmt::Unsafe { body, .. } => {
            for stmt in body {
                collect_stmt(stmt, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                collect_expr(
                    cond, pt, next, false, None, loans, events, kills, registry, ctx, non_copy,
                );
            }
            for stmt in body {
                collect_stmt(stmt, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        HirStmt::GhostVariableDef { inner, .. } => {
            collect_stmt(inner, pt, next, loans, events, kills, registry, ctx, non_copy);
        }
        _ => {}
    }
}

fn collect_expr<'input>(
    e: &HirExpr<'input>,
    pt: Point,
    next: &mut usize,
    in_place_base: bool,
    bind: Option<Symbol>,
    loans: &mut Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    events: &mut Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    kills: &mut Vec<(FrozenPlace, Option<Symbol>, Point)>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &NonCopySet,
) {
    // Every expression node consumes its own point (the pre-order
    // evaluation order — rustc's CFG points).
    let ept = Point { expr: *next, ..pt };
    *next += 1;
    match e {
        // Closures/tasks are nested borrowing domains — their
        // bodies' loans/events must be collected.  Previously the `_ => {}`
        // fallback skipped them, weakening the freeze guarantee inside
        // closures (the old interleaved `frozen_vars` mechanism did cover
        // them via check_stmt).
        HirExpr::Closure { body, .. } => {
            for stmt in body {
                collect_stmt(stmt, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        HirExpr::Task { block, .. } => {
            for stmt in block {
                collect_stmt(stmt, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        HirExpr::Ident(name, _, span) => {
            // A plain variable read — UNLESS it is the base of a larger
            // place (`a` in `a.b`), where the FULL place is reported at
            // the top node (so `&mut a.b` frozen does not over-reject
            // reading a sibling `a.c`).
            if !in_place_base {
                let is_move = non_copy.contains_at(name, *span);
                events.push((FrozenPlace::Root(*name), ept, !is_move, *span));
            }
        }
        HirExpr::UnaryOp { op, expr, span, .. }
            if matches!(op, UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref) =>
        {
            // A borrow site: register a temporary loan (live only in this
            // block — the borrow operand is not a read).
            if let Some(p) = hir_expr_place(expr) {
                // Mirror the VariableDef borrow wrap above: an EXPRESSION-
                // level `&ro r` (`takes_shared(&ro r)` — `r` a reference
                // variable, `&ro` requires a reference operand, E111)
                // freezes the REFERENT, so wrap the place in a deref for
                // the polonius referent resolution — otherwise the
                // temporary loan stays on `Root(r)` and a later write to
                // the referent (`a = 5` after `&ro r` in an argument) is
                // accepted (the expression-level reborrow hole).  Any
                // `&ro X` operand (not just Ident) wraps to the referent.
                let place = match (op, expr.as_ref()) {
                    (UnaryOp::Ro, HirExpr::Ident(name, _, _)) => {
                        FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                    }
                    (UnaryOp::Ro, _) => FrozenPlace::Deref(Box::new(p)),
                    _ => p,
                };
                loans.push((place, None, borrow_kind(op), ept, *span, false, false));
            }
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr,
            span,
            ..
        } => {
            // The top of a deref-place read: report the FULL place.
            if !in_place_base {
                if let Some(p) = hir_expr_place(e) {
                    events.push((p, ept, true, *span));
                }
            }
            collect_expr(
                expr, pt, next, true, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::FieldAccess { base, span, .. } => {
            if !in_place_base {
                if let Some(p) = hir_expr_place(e) {
                    events.push((p, ept, true, *span));
                }
            }
            collect_expr(
                base, pt, next, true, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::Index {
            base, index, span, ..
        } => {
            if !in_place_base {
                if let Some(p) = hir_expr_place(e) {
                    events.push((p, ept, true, *span));
                }
            }
            collect_expr(
                base, pt, next, true, bind, loans, events, kills, registry, ctx, non_copy,
            );
            collect_expr(
                index, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::UnaryOp { expr, .. } => collect_expr(
            expr, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
        ),
        HirExpr::BinaryOp { left, right, .. } => {
            collect_expr(
                left, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            collect_expr(
                right, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::Call {
            callee, args, ty, ..
        } => {
            // The METHOD-CALL RECEIVER loan (`obj.put(x)` — the implicit
            // `&mut obj` / `&obj` receiver autoref): issued at the
            // CALLEE's expression point (the FieldAccess node) — the
            // same-point `obj.put` place read is the TPB reservation
            // (exempt), and the argument reads at LATER points of the
            // same statement are exempt too (the two-phase exemption is
            // ordered by the expression index).  The VariableDef arm
            // handles the CALL-AS-VALUE case itself (it does not recurse
            // here), so there is no duplicate registration.
            if let Some((is_method, receiver, positions, sig)) =
                resolve_call(callee, args.len(), Some(*ty), registry, ctx)
            {
                if is_method
                    && let Some(rcv) = receiver
                    && let Some(p) = hir_expr_place(rcv)
                {
                    for (place, kind) in receiver_loan_places(rcv, p, &sig, ctx) {
                        loans.push((place, None, kind, ept, callee.span(), false, false));
                    }
                }
                // The returned-borrow-covered argument positions (a call NESTED inside
                // an aggregate/argument — `set t = (get(&mut a), 1)`): the
                // argument borrow IS the returned borrow of the enclosing
                // binding — register it VAR-BOUND to the binding name
                // (same semantics as the VariableDef CALL-AS-VALUE arm), so
                // the returned borrow freezes the source while the binding
                // lives.  Without the binding, a `&mut a` inside a tuple
                // would degrade to a temporary loan that dies at the
                // statement's end — a mutation in the NEXT statement would
                // be silently accepted (the temporary-borrow collapse).
                let mut pb_loans: HashMap<Option<usize>, Vec<(FrozenPlace, LoanKind)>> =
                    HashMap::new();
                for &(input_origin, out_origin) in &sig.known_placeholder_subset {
                    let input_idx = call_input_index(&sig, input_origin);
                    if let Some(&pos) = positions.get(input_idx) {
                        let is_self_recv = is_method && pos == 0;
                        let arg_idx = if is_method { pos.checked_sub(1) } else { Some(pos) };
                        let arg = if is_self_recv {
                            receiver
                        } else {
                            arg_idx.and_then(|idx| args.get(idx))
                        };
                        let Some(arg) = arg else { continue };
                        let Some(base_place) = hir_expr_place(arg) else { continue };
                        let places = if is_self_recv {
                            receiver_loan_places(arg, base_place, &sig, ctx)
                        } else {
                            let fallback_kind = if sig
                                .input_borrow_mutable
                                .get(input_idx)
                                .copied()
                                .unwrap_or(false)
                            {
                                LoanKind::Exclusive
                            } else {
                                LoanKind::ReadOnly
                            };
                            let place = match arg {
                                HirExpr::Ident(name, _, _) => {
                                    FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                                }
                                HirExpr::UnaryOp {
                                    op: crate::ast::UnaryOp::Ro,
                                    expr,
                                    ..
                                } => match expr.as_ref() {
                                    HirExpr::Ident(name, _, _) => {
                                        FrozenPlace::Deref(Box::new(FrozenPlace::Root(*name)))
                                    }
                                    _ => FrozenPlace::Deref(Box::new(base_place)),
                                },
                                _ => base_place,
                            };
                            let output_view = sig
                                .output_partial_paths
                                .iter()
                                .find(|(origin, _)| *origin == out_origin)
                                .and_then(|(_, view)| view.as_ref());
                            refine_pb_places(
                                place,
                                output_view.or_else(|| {
                                    sig.input_partial_paths
                                        .get(input_idx)
                                        .and_then(|v| v.as_ref())
                                }),
                                fallback_kind,
                            )
                        };
                        let key = if is_self_recv { None } else { arg_idx };
                        match pb_loans.get_mut(&key) {
                            Some(existing) => merge_loan_entries(existing, places),
                            None => {
                                pb_loans.insert(key, places);
                            }
                        }
                    }
                }
                let partial_args = partial_arg_loans(args, &positions, &sig, ctx, is_method);
                collect_expr(
                    callee, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
                if let Some(places) = pb_loans.get(&None) {
                    let apt = Point { expr: *next, ..pt };
                    *next += 1;
                    let span = callee.span();
                    for (place, kind) in places {
                        loans.push((place.clone(), bind, *kind, apt, span, true, false));
                    }
                }
                for (idx, arg) in args.iter().enumerate() {
                    if let Some(places) = pb_loans.get(&Some(idx)) {
                        let apt = Point { expr: *next, ..pt };
                        *next += 1;
                        for (place, kind) in places {
                            loans.push((
                                place.clone(),
                                bind,
                                *kind,
                                apt,
                                arg.span(),
                                true,
                                false,
                            ));
                        }
                        if let HirExpr::UnaryOp {
                            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
                            expr,
                            ..
                        } = arg
                        {
                            collect_target_reads(
                                expr, pt, next, bind, loans, events, kills, registry, ctx, non_copy,
                            );
                        } else {
                            collect_expr(
                                arg, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                            );
                        }
                    } else if let Some(places) = partial_args.get(&idx)
                        && let HirExpr::UnaryOp { op, expr, .. } = arg
                    {
                        let is_ro = matches!(op, UnaryOp::Ro);
                        let apt = Point { expr: *next, ..pt };
                        *next += 1;
                        for (place, perm_kind) in places {
                            let kind = if matches!(op, UnaryOp::RefMut)
                                || *perm_kind == LoanKind::Exclusive
                            {
                                LoanKind::Exclusive
                            } else {
                                LoanKind::ReadOnly
                            };
                            loans.push((
                                place.clone(),
                                None,
                                kind,
                                apt,
                                arg.span(),
                                false,
                                is_ro,
                            ));
                        }
                        collect_target_reads(
                            expr, pt, next, bind, loans, events, kills, registry, ctx, non_copy,
                        );
                    } else {
                        collect_expr(
                            arg, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                        );
                    }
                }
            } else {
                collect_expr(
                    callee, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
                for a in args {
                    collect_expr(
                        a, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                    );
                }
            }
        }
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            collect_expr(
                scrutinee, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            // The match arms' guards and bodies READ their expressions —
            // the borrow-check must see the arms' reads/loans  .
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_expr(
                        g, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                    );
                }
                collect_expr(
                    &a.body, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        // The EXPRESSION-form if/if-let branches READ their statements —
        // the borrow-check must see the branches' reads/loans  .
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            collect_expr(
                cond, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            for s in then_branch {
                collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
            if let Some(e) = else_branch {
                for s in e {
                    collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
                }
            }
        }
        HirExpr::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            collect_expr(
                scrutinee, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            for s in then_branch {
                collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
            if let Some(e) = else_branch {
                for s in e {
                    collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
                }
            }
        }
        // The error-exit value (`leave with e`) is a READ of its expression
        // — the borrow-check must see the value's reads/loans.
        HirExpr::LeaveWith { expr, .. } => collect_expr(
            expr, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
        ),
        // The `catch` branches (the error handlers) READ their bodies —
        // the borrow-check must see the branch bodies' reads/loans.
        HirExpr::Catch { expr, branches, .. } => {
            collect_expr(
                expr, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            for b in branches {
                for s in &b.body {
                    collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
                }
            }
        }
        HirExpr::Block(stmts, _, _) => {
            for s in stmts {
                collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        // Aggregates and other expression forms: recurse so loans/events
        // INSIDE tuple/struct/array/cast/range literals are collected — a
        // borrow's last use hidden in an aggregate must keep the loan
        // live (a `_ => {}` fallback would silently narrow the freeze).
        HirExpr::Tuple(elems, _, _) | HirExpr::Array(elems, _, _) => {
            for el in elems {
                collect_expr(
                    el, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirExpr::StructLit { fields, .. } => {
            for (_, val) in fields {
                collect_expr(
                    val, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                collect_expr(
                    p, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirExpr::Move(inner, ty, span) => {
            // Phase B's TypeContext has already undone the body's inference
            // variables, so `ty` can still be an InferVar here. The checker
            // captured the resolved Copy verdict as `non_copy_roots` instead.
            let non_copy_move = hir_expr_place(e)
                .and_then(|p| place_root_symbol(&p))
                .is_some_and(|root| non_copy.contains_at(&root, *span));
            let _ = ty;
            if !non_copy_move {
                // `move` of a Copy value is a copy (SYNTAX.md §Copy): no
                // destructive access, so it must not invalidate loans.
                collect_expr(
                    inner, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            } else {
                // A `move` of a non-Copy place is a destructive access: it
                // invalidates every overlapping loan (shared or exclusive),
                // matching Polonius loan semantics (read/write/move all
                // conflict while a loan is live) and Rust's E0505. Treating
                // it as an ordinary read only checked exclusive loans,
                // letting `let r = &a; let b = move a;` through.
                if !in_place_base
                    && let Some(p) = hir_expr_place(e)
                {
                    events.push((p, ept, false, *span));
                }
                collect_expr(
                    inner, pt, next, true, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirExpr::Cast { expr, .. }
        | HirExpr::TypeAnnotated { expr, .. }
        | HirExpr::Try { expr, .. }
        | HirExpr::Await { expr, .. }
        | HirExpr::Old { expr, .. }
        | HirExpr::PolyBox { expr, .. }
        | HirExpr::PolyUnbox { expr, .. }
        | HirExpr::Return { value: expr, .. } => collect_expr(
            expr, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
        ),
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                collect_expr(
                    s, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
            if let Some(e) = end {
                collect_expr(
                    e, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
                );
            }
        }
        HirExpr::AttrAccess { base, .. } => collect_expr(
            base, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
        ),
        HirExpr::Quantified { range, body, .. } => {
            collect_expr(
                range, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
            collect_expr(
                body, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::UnsafeBlock { body, .. } => {
            for s in body {
                collect_stmt(s, pt, next, loans, events, kills, registry, ctx, non_copy);
            }
        }
        _ => {}
    }
}

/// Collect the READ events inside an assign target: the INDEX expressions
/// (`arr[idx] = 5` reads `idx`) — the place base chain is the write
/// target, not a read (reading a frozen index must be rejected — E109).
fn collect_target_reads<'input>(
    e: &HirExpr<'input>,
    pt: Point,
    next: &mut usize,
    bind: Option<Symbol>,
    loans: &mut Vec<(
        FrozenPlace,
        Option<Symbol>,
        LoanKind,
        Point,
        crate::ast::Span,
        bool,
        bool,
    )>,
    events: &mut Vec<(FrozenPlace, Point, bool, crate::ast::Span)>,
    kills: &mut Vec<(FrozenPlace, Option<Symbol>, Point)>,
    registry: &[(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
    non_copy: &NonCopySet,
) {
    match e {
        HirExpr::Index { base, index, .. } => {
            collect_target_reads(base, pt, next, bind, loans, events, kills, registry, ctx, non_copy);
            collect_expr(
                index, pt, next, false, bind, loans, events, kills, registry, ctx, non_copy,
            );
        }
        HirExpr::FieldAccess { base, .. } => {
            collect_target_reads(base, pt, next, bind, loans, events, kills, registry, ctx, non_copy)
        }
        HirExpr::UnaryOp {
            op: UnaryOp::Deref,
            expr,
            ..
        } => collect_target_reads(expr, pt, next, bind, loans, events, kills, registry, ctx, non_copy),
        _ => {}
    }
}

/// Resolve the callee against the signature registry with a STRUCTURAL
/// receiver-type match: the registry key includes the RECEIVER type
/// (methods only — `None` for free functions), so same-name methods on
/// DIFFERENT receivers (`impl A { def get }` / `impl B { def get }`)
/// match exactly instead of find-first-match.  The receiver match is
/// structural because `TypeId` is an arena index (not hash-consed) —
/// two separately-resolved copies of the same nominal type have
/// different ids, so they must be compared via the resolved `TypeData`.
fn structural_deref_type(
    ctx: &crate::hir::types::TypeContext,
    mut ty: crate::hir::types::TypeId,
) -> crate::hir::types::TypeId {
    ty = ctx.resolve_binding(ty);
    loop {
        match ctx.get(ty) {
            crate::hir::types::TypeData::Ref { ty: inner, .. } => {
                ty = ctx.resolve_binding(*inner)
            }
            _ => return ty,
        }
    }
}

fn call_arity_matches(
    sig: &crate::hir::types::SignatureFacts,
    is_method: bool,
    args_len: usize,
) -> bool {
    if sig.param_count == 0 {
        return true; // AST/manual facts may not carry the count
    }
    let expected = if is_method {
        sig.param_count.saturating_sub(1)
    } else {
        sig.param_count
    };
    expected == args_len
}

fn call_return_matches(
    ctx: &crate::hir::types::TypeContext,
    call_ty: Option<crate::hir::types::TypeId>,
    sig: &crate::hir::types::SignatureFacts,
) -> bool {
    let Some(call_ty) = call_ty else { return true };
    let Some(ret) = sig.return_type else {
        return true;
    };
    let call_resolved = ctx.resolve_binding(call_ty);
    if matches!(
        ctx.get(call_resolved),
        crate::hir::types::TypeData::InferVar { .. } | crate::hir::types::TypeData::Error
    ) {
        return true;
    }
    let ret_resolved = ctx.resolve_binding(ret);
    ctx.get(call_resolved) == ctx.get(ret_resolved)
}

fn merge_call_candidates(
    candidates: &[&(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
) -> Option<(Vec<usize>, crate::hir::types::SignatureFacts)> {
    let first = candidates.first()?;
    let positions = first.3.clone();
    let mut merged = first.4.clone();
    for entry in candidates.iter().skip(1) {
        if entry.3 != positions {
            return None;
        }
        if entry.4.param_count != merged.param_count
            || entry.4.return_type != merged.return_type
            || entry.4.universal_region != merged.universal_region
            || entry.4.known_placeholder_subset != merged.known_placeholder_subset
            || entry.4.input_paths != merged.input_paths
            || entry.4.input_borrow_mutable != merged.input_borrow_mutable
            || entry.4.input_partial_paths.len() != merged.input_partial_paths.len()
        {
            return None;
        }
        let merge_opt_view = |slot: &mut Option<crate::hir::types::ViewType>,
                              other: &Option<crate::hir::types::ViewType>| {
            match (slot.as_mut(), other) {
                (Some(cur), Some(other_view)) => {
                    cur.merge_from(other_view);
                }
                (_, None) => *slot = None,
                (None, Some(_)) => {}
            }
        };
        merge_opt_view(
            &mut merged.receiver_partial_paths,
            &entry.4.receiver_partial_paths,
        );
        for (slot, other) in merged
            .input_partial_paths
            .iter_mut()
            .zip(entry.4.input_partial_paths.iter())
        {
            merge_opt_view(slot, other);
        }
        if entry.4.output_partial_paths.len() == merged.output_partial_paths.len() {
            for ((_, a), (_, b)) in merged
                .output_partial_paths
                .iter_mut()
                .zip(entry.4.output_partial_paths.iter())
            {
                merge_opt_view(a, b);
            }
        }
    }
    Some((positions, merged))
}

fn resolve_call<'a, 'input>(
    callee: &'a HirExpr<'input>,
    args_len: usize,
    call_ty: Option<crate::hir::types::TypeId>,
    registry: &'a [(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )],
    ctx: &crate::hir::types::TypeContext<'input>,
) -> Option<(
    bool,
    Option<&'a HirExpr<'input>>,
    Vec<usize>,
    crate::hir::types::SignatureFacts,
)> {
    let (fname, is_method, receiver) = match callee {
        HirExpr::Ident(fn_name, _, _) => (fn_name, false, None),
        HirExpr::FieldAccess { base, field, .. } => (field, true, Some(base.as_ref())),
        _ => return None,
    };
    let receiver_resolved = receiver.map(|r| structural_deref_type(ctx, r.ty()));
    let receiver_unresolved = receiver_resolved.is_some_and(|ty| {
        matches!(
            ctx.get(ty),
            crate::hir::types::TypeData::InferVar { .. } | crate::hir::types::TypeData::Error
        )
    });
    let disambiguate = |entry: &'a (
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )| {
        call_arity_matches(&entry.4, is_method, args_len)
            && call_return_matches(ctx, call_ty, &entry.4)
    };
    let by_receiver = |entry: &(
        Symbol,
        bool,
        Option<crate::hir::types::TypeId>,
        Vec<usize>,
        crate::hir::types::SignatureFacts,
    )| {
        entry.0 == *fname
            && entry.1 == is_method
            && match (is_method, entry.2) {
                (true, Some(rty)) => receiver_resolved.is_some_and(|rty2| {
                    ctx.get(structural_deref_type(ctx, rty))
                        == ctx.get(rty2)
                }),
                (false, None) => true,
                _ => false,
            }
    };
    // 1. Exact receiver-type match, disambiguated by arity/return.
    // Single-pass counting avoids allocating candidate vectors on every
    // call resolution (this runs once per call expression in Phase B).
    let mut exact_found = None;
    let mut exact_count = 0usize;
    let mut any_receiver_found = None;
    let mut any_receiver_count = 0usize;
    for entry in registry {
        if by_receiver(entry) {
            any_receiver_count += 1;
            if any_receiver_count == 1 {
                any_receiver_found = Some(entry);
            }
            if disambiguate(entry) {
                exact_count += 1;
                if exact_count == 1 {
                    exact_found = Some(entry);
                }
            }
        }
    }
    if exact_count == 1
        && let Some((_, _, _, positions, sig)) = exact_found
    {
        return Some((is_method, receiver, positions.clone(), sig.clone()));
    }
    if exact_count == 0
        && any_receiver_count == 1
        && let Some(entry) = any_receiver_found
        && disambiguate(entry)
    {
        let (_, _, _, positions, sig) = entry;
        return Some((is_method, receiver, positions.clone(), sig.clone()));
    }
    // 2. Unresolved receiver: consider all same-name same-kind candidates,
    // filtering by explicit arity and return type, and merge their partial
    // views when the receiver type is still unknown.
    if is_method && receiver_unresolved {
        let candidates: Vec<_> = registry
            .iter()
            .filter(|entry| entry.0 == *fname && entry.1 && disambiguate(entry))
            .collect();
        if candidates.len() == 1 {
            let (_, _, _, positions, sig) = candidates[0];
            return Some((is_method, receiver, positions.clone(), sig.clone()));
        }
        if candidates.len() > 1
            && let Some((positions, sig)) = merge_call_candidates(&candidates)
        {
            return Some((is_method, receiver, positions, sig));
        }
    }
    None
}

struct CfgBuilder<'input> {
    blocks: Vec<BasicBlock<'input>>,
    /// Enclosing loop-head stack, for `continue` targets.
    loop_stack: Vec<(BlockId, Option<Symbol>)>,
    /// Enclosing loop-EXIT stack, for `leave;` targets (SYNTAX.md:
    /// `leave;` exits the enclosing loop — the exit block).  Carries the
    /// loop's label so `leave 'label;` can target an OUTER loop, mirroring
    /// `loop_stack`'s labeled entries for `continue`.
    loop_exits: Vec<(BlockId, Option<Symbol>)>,
}

impl<'input> CfgBuilder<'input> {
    fn new() -> Self {
        CfgBuilder {
            blocks: Vec::new(),
            loop_stack: Vec::new(),
            loop_exits: Vec::new(),
        }
    }

    /// Wire a `finally` block onto every function-exit edge: each explicit
    /// `Return`/`Leave` block and the normal fallthrough exit block jump into
    /// a freshly built finally sequence FIRST, which then resumes with the
    /// original exit kind (SYNTAX.md §finally — "at scope exit on all paths").
    fn attach_finally(
        &mut self,
        finally: &[HirStmt<'input>],
        normal_exit: Option<BlockId>,
    ) {
        if finally.is_empty() {
            return;
        }
        // Each exit path gets its OWN finally sequence, terminated with
        // the ORIGINAL exit kind — a single shared sequence cannot
        // preserve `leave with` (error) vs `return` (success) distinctions
        // (a shared tail hardcoded to `Return` would swallow error exits).
        let mut exits: Vec<(BlockId, Terminator<'input>)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, blk)| match &blk.terminator {
                Some(t @ (Terminator::Return | Terminator::Leave)) => Some((BlockId(i), t.clone())),
                _ => None,
            })
            .collect();
        // The normal fallthrough exit has no explicit terminator yet (finish
        // would turn it into Unreachable).  It is still a function return
        // path, so `finally` must run before leaving the function.
        if let Some(exit) = normal_exit {
            if self.blocks[exit.0].terminator.is_none()
                && !exits.iter().any(|(blk, _)| *blk == exit)
            {
                exits.push((exit, Terminator::Unreachable));
            }
        }
        for (blk, original_term) in exits {
            // A FRESH finally sequence per exit path, so each path can
            // resume with its own exit kind afterwards.
            let (fentry, fexit) = self.build_seq(finally, None);
            // INTENTIONAL replacement: the exit edge is re-routed through
            // the finally block — the block is ALREADY terminated
            // (Return/Leave), so `set_terminator`'s `debug_assert!` (which
            // requires an unterminated block) must be bypassed with a
            // direct assignment.
            self.blocks[blk.0].terminator = Some(Terminator::Goto(fentry));
            // The finally sequence's tail terminates the function with the
            // ORIGINAL exit kind (`leave with` stays an error exit — it
            // must NOT be silently converted into a successful `return`).
            if let Some(fexit) = fexit
                && self.blocks[fexit.0].terminator.is_none()
            {
                self.set_terminator(fexit, original_term);
            }
        }
    }

    fn new_block(&mut self) -> BlockId {
        self.blocks.push(BasicBlock::new());
        BlockId(self.blocks.len() - 1)
    }

    fn set_terminator(&mut self, blk: BlockId, term: Terminator<'input>) {
        debug_assert!(
            self.blocks[blk.0].terminator.is_none(),
            "block {blk:?} already terminated"
        );
        self.blocks[blk.0].terminator = Some(term);
    }

    fn build_if_join(
        &mut self,
        cur: BlockId,
        cond: &HirExpr<'input>,
        then_branch: &[HirStmt<'input>],
        else_branch: Option<&[HirStmt<'input>]>,
        loop_head: Option<BlockId>,
        bind_template: Option<&HirStmt<'input>>,
    ) -> Option<BlockId> {
        let then_stmts = rewrite_branch_tail(then_branch, bind_template);
        let else_stmts = else_branch.map(|branch| rewrite_branch_tail(branch, bind_template));
        let (then_, then_exit) = self.build_seq(&then_stmts, loop_head);
        let (else_, else_exit) = match else_stmts.as_deref() {
            Some(branch) => self.build_seq(branch, loop_head),
            None => {
                let b = self.new_block();
                (b, Some(b))
            }
        };
        self.set_terminator(
            cur,
            Terminator::Branch {
                cond: Box::new(cond.clone()),
                then_,
                else_,
            },
        );
        if then_exit.is_none() && else_exit.is_none() {
            return None;
        }
        let join = self.new_block();
        for exit in [then_exit, else_exit].into_iter().flatten() {
            if self.blocks[exit.0].terminator.is_none() {
                self.blocks[exit.0].terminator = Some(Terminator::Goto(join));
            }
        }
        Some(join)
    }

    fn build_match_join(
        &mut self,
        scrutinee_block: BlockId,
        arms: &[crate::hir::hir::HirMatchArm<'input>],
        loop_head: Option<BlockId>,
        bind_template: Option<&HirStmt<'input>>,
    ) -> Option<BlockId> {
        let mut arm_entries = Vec::with_capacity(arms.len());
        let mut arm_exits = Vec::with_capacity(arms.len());
        for arm in arms {
            let arm_stmt = match bind_template {
                Some(template) => wrap_tail_stmt(template, arm.body.as_ref().clone()),
                None => HirStmt::Expression(arm.body.clone()),
            };
            let (arm_entry, arm_exit) = self.build_seq(&[arm_stmt], loop_head);
            arm_entries.push(arm_entry);
            arm_exits.push(arm_exit);
        }
        let mut else_target: Option<BlockId> = None;
        for (idx, arm) in arms.iter().enumerate().rev() {
            let then_ = arm_entries[idx];
            let else_ = else_target.unwrap_or_else(|| self.new_block());
            let test_block = if idx == 0 {
                scrutinee_block
            } else {
                self.new_block()
            };
            if let Some(guard) = &arm.guard {
                // A guard is evaluated after the pattern matches; if it is
                // false the arm fails and later arms still execute.  Treat
                // the guard branch as refutable regardless of the pattern.
                self.set_terminator(
                    test_block,
                    Terminator::Branch {
                        cond: guard.clone(),
                        then_,
                        else_,
                    },
                );
            } else {
                match arm.pattern {
                    crate::hir::hir::HirPattern::Ident(..)
                    | crate::hir::hir::HirPattern::Wildcard(_) => {
                        self.set_terminator(test_block, Terminator::Goto(then_));
                    }
                    _ => {
                        self.set_terminator(test_block, Terminator::Switch { then_, else_ });
                    }
                }
            }
            else_target = Some(test_block);
        }
        let mut join: Option<BlockId> = None;
        for exit in arm_exits.into_iter().flatten() {
            let j = match join {
                Some(j) => j,
                None => {
                    let j = self.new_block();
                    join = Some(j);
                    j
                }
            };
            if self.blocks[exit.0].terminator.is_none() {
                self.blocks[exit.0].terminator = Some(Terminator::Goto(j));
            }
        }
        join
    }

    fn build_control_flow_expr(
        &mut self,
        cur: BlockId,
        expr: &HirExpr<'input>,
        loop_head: Option<BlockId>,
        bind_template: Option<&HirStmt<'input>>,
    ) -> Option<BlockId> {
        let mut expr = expr;
        while let HirExpr::TypeAnnotated { expr: inner, .. } = expr {
            expr = inner.as_ref();
        }
        match expr {
            HirExpr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => self.build_if_join(
                cur,
                cond.as_ref(),
                then_branch,
                else_branch.as_deref(),
                loop_head,
                bind_template,
            ),
            HirExpr::IfLet {
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => self.build_if_join(
                cur,
                scrutinee.as_ref(),
                then_branch,
                else_branch.as_deref(),
                loop_head,
                bind_template,
            ),
            HirExpr::Match { scrutinee, arms, .. } => {
                self.blocks[cur.0]
                    .stmts
                    .push(HirStmt::Expression(scrutinee.clone()));
                self.build_match_join(cur, arms, loop_head, bind_template)
            }
            HirExpr::Block(stmts, _, _) => {
                let rewritten = rewrite_branch_tail(stmts, bind_template);
                let (entry, exit) = self.build_seq(&rewritten, loop_head);
                self.set_terminator(cur, Terminator::Goto(entry));
                exit
            }
            HirExpr::UnsafeBlock { body, .. } => {
                let rewritten = rewrite_branch_tail(body, bind_template);
                let (entry, exit) = self.build_seq(&rewritten, loop_head);
                self.set_terminator(cur, Terminator::Goto(entry));
                exit
            }
            _ => unreachable!("build_control_flow_expr called on non-control-flow expression"),
        }
    }

    /// Build the CFG for a statement sequence.  Returns the block after the
    /// sequence (the join point), or `None` if the sequence ends in a
    /// terminator (`return`/`leave`).
    /// Returns `(entry, exit)`: the sequence's FIRST block (the entry —
    /// what predecessors must target) and its LAST block (the exit — where
    /// back edges attach; `None` when the sequence ended in return/leave).
    /// The previous single-block return conflated the entry with the join,
    /// making the loop/if bodies with control flow have UNREACHABLE entries
    ///   — false accepts + the `unwrap()` ICE on leave/return bodies).
    fn build_seq(
        &mut self,
        stmts: &[HirStmt<'input>],
        loop_head: Option<BlockId>,
    ) -> (BlockId, Option<BlockId>) {
        let entry = self.new_block();
        let mut cur = entry;
        for stmt in stmts {
            match stmt {
                // ── Control-flow statements ──
                HirStmt::If { .. } | HirStmt::IfLet { .. } => {
                    let (cond, then_branch, else_branch) = match stmt {
                        HirStmt::If {
                            cond,
                            then_branch,
                            else_branch,
                            ..
                        } => (cond, then_branch, else_branch),
                        HirStmt::IfLet {
                            scrutinee,
                            then_branch,
                            else_branch,
                            ..
                        } => (scrutinee, then_branch, else_branch),
                        _ => unreachable!(),
                    };
                    match self.build_if_join(
                        cur,
                        cond.as_ref(),
                        then_branch,
                        else_branch.as_deref(),
                        loop_head,
                        None,
                    ) {
                        Some(join) => cur = join,
                        None => return (entry, None),
                    }
                }
                HirStmt::While { label, body, .. }
                | HirStmt::WhileLet { label, body, .. }
                | HirStmt::For { label, body, .. }
                | HirStmt::Loop { label, body, .. } => {
                    // Loop: a head block (condition for while/while-let,
                    // plain goto-head for for/loop), a body, a back edge
                    // from the body's end back to the head, and an exit
                    // block (the cond-fail + the `leave;` target) that
                    // flows into the after-loop code.
                    let head = self.new_block();
                    let exit = self.new_block();
                    let after_loop = self.new_block();
                    self.loop_stack.push((head, *label));
                    self.loop_exits.push((exit, *label));
                    let (body_entry, body_exit) = self.build_seq(body, Some(head));
                    self.loop_stack.pop();
                    self.loop_exits.pop();
                    // The body's LAST block (the exit) jumps back to the
                    // head (back edge); the head's branch targets the
                    // body's ENTRY.
                    if let Some(last_body) = body_exit {
                        self.set_terminator(last_body, Terminator::Goto(head));
                    }
                    // Head terminates with a conditional branch (or, for
                    // for/loop with no cond, a plain goto into the body).
                    match stmt {
                        HirStmt::While { .. } | HirStmt::WhileLet { .. } => {
                            let cond: Box<HirExpr<'input>> = match stmt {
                                HirStmt::While { cond, .. } => Box::new(cond.as_ref().clone()),
                                // WhileLet: the scrutinee is used as the
                                // BRANCH CONDITION (a boolean branch on
                                // the scrutinee's truthiness).  The
                                // pattern-MATCHING semantics are handled
                                // by the type checker; the CFG only
                                // models the control-flow structure
                                // (loop head branches to body or exit).
                                HirStmt::WhileLet { scrutinee, .. } => {
                                    Box::new(scrutinee.as_ref().clone())
                                }
                                _ => unreachable!(),
                            };
                            self.set_terminator(
                                head,
                                Terminator::Branch {
                                    cond,
                                    then_: body_entry,
                                    else_: exit,
                                },
                            );
                        }
                        _ => {
                            // for / loop: unconditional entry into the body
                            // (the entry always exists — no unwrap needed).
                            self.set_terminator(head, Terminator::Goto(body_entry));
                        }
                    }
                    // The For's ITERABLE is evaluated ONCE in a PRE-HEADER
                    // block — re-evaluating it in the head on every
                    // iteration would over-approximate the liveness and
                    // re-issue the iterable's loans per iteration.  The
                    // back edge still targets the head.
                    if let HirStmt::For { iterable, .. } = stmt {
                        let pre_header = self.new_block();
                        self.blocks[pre_header.0]
                            .stmts
                            .push(HirStmt::Expression(iterable.clone()));
                        self.set_terminator(pre_header, Terminator::Goto(head));
                        self.set_terminator(cur, Terminator::Goto(pre_header));
                    } else {
                        // The pre-loop block jumps to the head; the exit
                        // (the cond-fail / `leave;`) flows into the
                        // after-loop code.
                        self.set_terminator(cur, Terminator::Goto(head));
                    }
                    self.set_terminator(exit, Terminator::Goto(after_loop));
                    cur = after_loop;
                }
                HirStmt::VariableDef {
                    value: Some(value), ..
                } if is_control_flow_expr(value.as_ref()) => {
                    match self.build_control_flow_expr(cur, value.as_ref(), loop_head, Some(stmt)) {
                        Some(join) => cur = join,
                        None => return (entry, None),
                    }
                }
                HirStmt::Assign { value, .. } if is_control_flow_expr(value.as_ref()) => {
                    match self.build_control_flow_expr(cur, value.as_ref(), loop_head, Some(stmt)) {
                        Some(join) => cur = join,
                        None => return (entry, None),
                    }
                }
                HirStmt::Return {
                    value: Some(value),
                    labels,
                    span,
                } if is_control_flow_expr(value.as_ref()) => {
                    match self.build_control_flow_expr(cur, value.as_ref(), loop_head, None) {
                        Some(join) => {
                            cur = join;
                            self.blocks[cur.0].stmts.push(HirStmt::Return {
                                value: Some(Box::new(HirExpr::Error(*span))),
                                labels: labels.clone(),
                                span: *span,
                            });
                            self.set_terminator(cur, Terminator::Return);
                            return (entry, None);
                        }
                        None => return (entry, None),
                    }
                }
                HirStmt::Unsafe { body, .. }
                | HirStmt::Isolate { body, .. }
                | HirStmt::ComptimeBlock { body, .. } => {
                    let (inner_entry, inner_exit) = self.build_seq(body, loop_head);
                    self.set_terminator(cur, Terminator::Goto(inner_entry));
                    match inner_exit {
                        Some(exit) => cur = exit,
                        None => return (entry, None),
                    }
                }
                HirStmt::Return { .. } => {
                    // Keep the Return STATEMENT (with its value expression)
                    // in the block's statements — the return value's
                    // variable uses must be visible to the liveness and
                    // the borrow-check pass.  The terminator is set to
                    // Return (no successors).
                    self.blocks[cur.0].stmts.push(stmt.clone());
                    self.set_terminator(cur, Terminator::Return);
                    return (entry, None);
                }
                HirStmt::Leave { label, .. } => {
                    // The leave STATEMENT stays in the block's statements
                    // (consistent with the Return/LeaveWith value-fidelity
                    // pattern); the control flow is the terminator.
                    self.blocks[cur.0].stmts.push(stmt.clone());
                    // `leave;` exits the ENCLOSING LOOP (SYNTAX.md §Loops:
                    // "leave; (exits for, while, or loop)") — jump to the
                    // loop's exit block; `leave 'label;` targets the
                    // labeled outer loop's exit.  Outside a loop it is a
                    // function error exit.
                    let target = match label {
                        Some(l) => self
                            .loop_exits
                            .iter()
                            .rev()
                            .find(|(_, lbl)| *lbl == Some(*l))
                            .map(|(e, _)| *e),
                        None => self.loop_exits.last().map(|(e, _)| *e),
                    };
                    if let Some(exit) = target {
                        self.set_terminator(cur, Terminator::Goto(exit));
                    } else {
                        self.set_terminator(cur, Terminator::Leave);
                    }
                    return (entry, None);
                }
                HirStmt::Continue { label, .. } => {
                    self.blocks[cur.0].stmts.push(stmt.clone());
                    // Resolve the continue target: a labeled
                    // `continue 'l;` jumps to the enclosing loop whose
                    // label matches `l` (SYNTAX.md §Loops — "continue to
                    // outer labels"); an unlabeled `continue;` jumps to
                    // the nearest enclosing loop.
                    let target = match label {
                        Some(l) => self
                            .loop_stack
                            .iter()
                            .rev()
                            .find(|(_, lbl)| *lbl == Some(*l))
                            .map(|(h, _)| *h),
                        None => self.loop_stack.last().map(|(h, _)| *h),
                    };
                    match target {
                        Some(target) => {
                            self.set_terminator(cur, Terminator::Goto(target));
                            cur = self.new_block();
                        }
                        None => {
                            // `continue` outside a loop is already
                            // diagnosed by the type checker (which
                            // returns `Ok` for recovery) — the CFG must
                            // degrade gracefully instead of panicking
                            // (the ICE).  The terminator is Unreachable
                            // and no successor block is allocated — the
                            // unreachable tail is dropped rather than
                            // building a dead block.
                            self.set_terminator(cur, Terminator::Unreachable);
                            return (entry, None);
                        }
                    }
                }
                // ── Straight-line statements ──
                // Item declarations are not executed; skip them.
                HirStmt::FunctionDef { .. }
                | HirStmt::TypeDef { .. }
                | HirStmt::TraitDef { .. }
                | HirStmt::Import { .. }
                | HirStmt::ExternFunction { .. } => {}
                // Everything else is straight-line.
                // `leave with e;` DIVERGES (the function error exit — the
                // Leave terminator) — no subsequent statement in the block
                // is reachable  .
                HirStmt::Expression(e) if matches!(e.as_ref(), HirExpr::LeaveWith { .. }) => {
                    self.blocks[cur.0].stmts.push(stmt.clone());
                    self.set_terminator(cur, Terminator::Leave);
                    return (entry, None);
                }
                HirStmt::Expression(e) if is_control_flow_expr(e.as_ref()) => {
                    match self.build_control_flow_expr(cur, e.as_ref(), loop_head, None) {
                        Some(join) => cur = join,
                        None => return (entry, None),
                    }
                }
                _ => self.blocks[cur.0].stmts.push(stmt.clone()),
            }
        }
        (entry, Some(cur))
    }

    fn finish(mut self, entry: BlockId) -> CfgGraph<'input> {
        let n = self.blocks.len();
        let mut successors = vec![Vec::new(); n];
        let mut predecessors = vec![Vec::new(); n];
        // Terminalize blocks without a terminator.
        for i in 0..n {
            if self.blocks[i].terminator.is_none() {
                self.blocks[i].terminator = Some(Terminator::Unreachable);
            }
        }
        // Collect edges.
        for i in 0..n {
            let succs: Vec<BlockId> = match self.blocks[i].terminator.as_ref().unwrap() {
                Terminator::Goto(t) => vec![*t],
                Terminator::Branch { then_, else_, .. } => vec![*then_, *else_],
                // Conservative dual-edge: both the arm body and the
                // fall-through stay reachable (refutable pattern).
                Terminator::Switch { then_, else_ } => vec![*then_, *else_],
                Terminator::Return | Terminator::Leave | Terminator::Unreachable => vec![],
            };
            for s in &succs {
                successors[i].push(*s);
                predecessors[s.0].push(BlockId(i));
            }
        }
        // Back edges: an edge (u, v) where v is an ancestor of u in a DFS
        // from the entry (standard loop-edge detection).
        let mut back_edges = Vec::new();
        {
            let mut visited = vec![false; n];
            let mut on_stack = vec![false; n];
            let mut stack: Vec<(BlockId, usize)> = Vec::new();
            visited[entry.0] = true;
            on_stack[entry.0] = true;
            stack.push((entry, 0));
            while let Some(&mut (u, ref mut next_index)) = stack.last_mut() {
                let succs = &successors[u.0];
                if *next_index < succs.len() {
                    let v = succs[*next_index];
                    *next_index += 1;
                    if !visited[v.0] {
                        visited[v.0] = true;
                        on_stack[v.0] = true;
                        stack.push((v, 0));
                    } else if on_stack[v.0] {
                        back_edges.push((u, v));
                    }
                } else {
                    on_stack[u.0] = false;
                    stack.pop();
                }
            }
        }
        let graph = CfgGraph {
            blocks: self.blocks,
            entry,
            successors,
            predecessors,
            back_edges,
        };
        debug_assert!(
            graph.validate().is_ok(),
            "CFG construction produced an invalid graph: {:?}",
            graph.validate().err()
        );
        graph
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::hir::checker::tests::check_source;

    /// Extract the body of the FIRST function in the program.
    fn first_body(src: &'static str) -> Vec<HirStmt<'static>> {
        let prog = check_source(src).expect("program must check");
        let item = &prog.items[0];
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        body.clone().unwrap_or_default()
    }

    /// Regression: `attach_finally` must preserve the ORIGINAL exit kind
    /// — a `leave with` (error) exit routed through the `finally`
    /// sequence must still terminate with `Leave`, NOT be silently
    /// converted into a successful `Return` (which would swallow the
    /// error).
    #[test]
    fn test_attach_finally_preserves_leave_kind() {
        // A minimal `finally` body (any statement — the sequence must be
        // non-empty for `attach_finally` to engage).
        let fin_body = vec![HirStmt::Edition(
            "finally".to_string(),
            crate::ast::Span::new(FileId::DUMMY, 0, 0),
        )];
        let mut builder = CfgBuilder::new();
        let ret_blk = builder.new_block();
        let leave_blk = builder.new_block();
        builder.set_terminator(ret_blk, Terminator::Return);
        builder.set_terminator(leave_blk, Terminator::Leave);
        builder.attach_finally(&fin_body, None);
        // Follow each exit's Goto chain: the finally sequence's tail must
        // terminate with the ORIGINAL exit kind.
        for (start, expected) in [
            (ret_blk, Terminator::Return),
            (leave_blk, Terminator::Leave),
        ] {
            let mut cur = start;
            let mut hops = 0;
            loop {
                hops += 1;
                assert!(hops < 100, "unexpected cycle in finally routing");
                match builder.blocks[cur.0].terminator.as_ref().unwrap().clone() {
                    Terminator::Goto(next) => cur = next,
                    t => {
                        let is_expected = match expected {
                            Terminator::Return => matches!(t, Terminator::Return),
                            Terminator::Leave => matches!(t, Terminator::Leave),
                            _ => unreachable!(),
                        };
                        assert!(
                            is_expected,
                            "finally tail must resume with the original exit kind"
                        );
                        break;
                    }
                }
            }
        }
    }

    /// Straight-line body: one entry block, no back edges.
    #[test]
    fn test_cfg_straight_line() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 a = a + 1;
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        assert_eq!(cfg.blocks().len(), 1, "straight-line body is one block");
        assert!(cfg.back_edges().is_empty(), "no loops");
        // Entry block terminates with Return.
        assert!(matches!(
            cfg.block(cfg.entry()).terminator,
            Some(Terminator::Return)
        ));
    }

    /// `if` produces a branch: entry → then / else, joined after.
    #[test]
    fn test_cfg_if_branch() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 if a > 0 {
                     a = 1;
                 } else {
                     a = 2;
                 }
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let succ = cfg.successors(cfg.entry());
        assert_eq!(succ.len(), 2, "if produces two successors");
        assert!(cfg.back_edges().is_empty(), "no loops");
    }

    /// `while` produces a loop: a back edge from the body back to the head.
    #[test]
    fn test_cfg_while_back_edge() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 while a > 0 {
                     a = a - 1;
                 }
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        assert_eq!(cfg.back_edges().len(), 1, "one loop back edge");
        let (from, to) = cfg.back_edges()[0];
        assert!(
            matches!(cfg.block(to).terminator, Some(Terminator::Branch { .. })),
            "back edge targets the loop head (a branch); got {from:?} -> {to:?}"
        );
    }

    /// `leave;` exits the ENCLOSING LOOP (SYNTAX.md §Loops: "leave; (exits
    /// for, while, or loop)"): the leave block's terminator must be a Goto
    /// to the loop's exit block (NOT the function-exit Leave), so the
    /// after-loop code stays reachable.
    #[test]
    fn test_cfg_leave_loop_exit() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 while a > 0 {
                     if a == 1 { leave; }
                     a = a - 1;
                 }
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        // The block containing the `leave;` statement.
        let leave_block = cfg
            .blocks()
            .iter()
            .position(|b| b.stmts.iter().any(|s| matches!(s, HirStmt::Leave { .. })))
            .expect("a block with the `leave;` statement");
        // The leave block must Goto the loop's exit (not terminate the
        // function with Leave) — the after-loop code is reachable.
        assert!(
            matches!(
                cfg.block(BlockId(leave_block)).terminator,
                Some(Terminator::Goto(_))
            ),
            "`leave;` must jump to the loop's exit block"
        );
    }

    /// Find the block containing the first `Assign` statement.
    fn assign_block(cfg: &CfgGraph) -> BlockId {
        let i = cfg
            .blocks()
            .iter()
            .position(|b| b.stmts.iter().any(|s| matches!(s, HirStmt::Assign { .. })))
            .expect("an Assign block");
        BlockId(i)
    }

    /// Set of blocks reachable from `start` via forward CFG edges.
    fn reachable_from(cfg: &CfgGraph, start: BlockId) -> HashSet<BlockId> {
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        while let Some(b) = stack.pop() {
            if seen.insert(b) {
                stack.extend(cfg.successors(b).iter().copied());
            }
        }
        seen
    }

    /// Regression: a match arm with a REFUTABLE (non-Literal) pattern —
    /// Enum, Struct, Tuple, Slice, Or — must keep the fall-through edge
    /// alive.  The dispatch block must be a `Switch` (dual edge, both the
    /// arm body AND the next arm reachable), NOT a `Goto(then_)` which
    /// severed the path to every later arm and hid their moves/borrows
    /// from the flow-sensitive analyses.
    #[test]
    fn cfg_graph_validate_accepts_built_graphs_and_rejects_broken_edges() {
        let body = first_body(
            "def f(c: Bool) -> Int<32> {
                 if c { return 1; }
                 return 0;
             }",
        );
        let mut cfg = CfgGraph::build_function(&body, &[]);
        assert!(cfg.validate().is_ok(), "built CFG must satisfy invariants: {:?}", cfg.validate());
        cfg.successors[0].push(BlockId(99));
        assert!(cfg.validate().is_err(), "out-of-range edge must be rejected");
    }

    #[test]
    fn test_cfg_match_refutable_arm_keeps_fallthrough() {
        // NOTE: the match must be a BARE expression statement
        // (`match x { ... };`) — build_seq's match branch only fires for
        // `HirStmt::Expression(HirExpr::Match)`.  `set a = match ...`
        // (VariableDef form) stays a straight-line statement and never
        // reaches the dispatch-chain code.
        let prog = check_source(
            "type Maybe = enum { Nothing, Just(Int<32>) }
             def f(x: Maybe) -> Int<32> {
                 match x {
                     Maybe::Just(v) => { set a = v; },
                     Maybe::Nothing => { set a = 0; },
                 };
                 return 0;
             }",
        )
        .expect("program must check");
        let item = &prog.items[1];
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        // Every refutable arm's dispatch must be a Switch.
        let switch_blocks: Vec<BlockId> = cfg
            .blocks()
            .iter()
            .enumerate()
            .filter(|(_, b)| matches!(b.terminator, Some(Terminator::Switch { .. })))
            .map(|(i, _)| BlockId(i))
            .collect();
        assert!(
            !switch_blocks.is_empty(),
            "refutable match arms must emit Switch dispatch (found: none)"
        );
        for s in &switch_blocks {
            assert_eq!(
                cfg.successors(*s).len(),
                2,
                "each Switch keeps both the arm body and the fall-through reachable"
            );
        }
        // The whole dispatch chain must be reachable from the entry — no
        // severed arms.  (A Goto-only chain left the later arms' dispatch
        // blocks with no predecessors.)
        let reachable = reachable_from(&cfg, cfg.entry());
        for s in switch_blocks {
            assert!(
                reachable.contains(&s),
                "Switch dispatch block {s:?} must be reachable from the entry"
            );
        }
        // Every non-entry block that carries statements is reachable (no
        // orphaned arm body).
        let reachable = reachable_from(&cfg, cfg.entry());
        for (i, b) in cfg.blocks().iter().enumerate() {
            if i != cfg.entry().0 && !b.stmts.is_empty() {
                assert!(
                    reachable.contains(&BlockId(i)),
                    "block {i} (with statements) must be reachable from the entry"
                );
            }
        }
    }

    /// Control: an IRREFUTABLE arm (Ident / Wildcard) still gets an
    /// unconditional Goto — always matches, so no fall-through edge.
    #[test]
    fn test_cfg_match_irrefutable_arm_goto() {
        let prog = check_source(
            "def f(x: Int<32>) -> Int<32> {
                 set a = match x { _ => 7 };
                 return a;
             }",
        )
        .expect("program must check");
        let item = &prog.items[0];
        let HirStmt::FunctionDef { body, .. } = item else {
            panic!("expected a function def");
        };
        let body = body.clone().unwrap_or_default();
        let cfg = CfgGraph::build_function(&body, &[]);
        // No Switch dispatch anywhere: wildcard always matches.
        for b in cfg.blocks() {
            assert!(
                !matches!(b.terminator, Some(Terminator::Switch { .. })),
                "irrefutable wildcard arm must not emit Switch"
            );
        }
    }

    /// Regression: a function's normal fallthrough exit (no explicit
    /// `return`) must still execute the `finally` block.
    #[test]
    fn test_attach_finally_runs_on_fallthrough() {
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let body = vec![HirStmt::Edition("body".to_string(), span)];
        let fin = vec![HirStmt::Edition("finally".to_string(), span)];
        let cfg = CfgGraph::build_function(&body, &fin);
        let entry = cfg.entry();
        let Some(Terminator::Goto(fentry)) = cfg.block(entry).terminator else {
            panic!("normal fallthrough must route through finally");
        };
        assert!(
            cfg.block(fentry)
                .stmts
                .iter()
                .any(|s| matches!(s, HirStmt::Edition(text, _) if text == "finally")),
            "finally block must contain the finally statements"
        );
        assert!(matches!(
            cfg.block(fentry).terminator,
            Some(Terminator::Unreachable)
        ));
        assert!(reachable_from(&cfg, entry).contains(&fentry));
    }

    /// Regression: a guarded match arm must keep the fall-through edge and
    /// the guard expression must be visible to liveness.
    #[test]
    fn test_match_guard_keeps_fallthrough_and_guard_use() {
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let ty = crate::hir::types::TypeId::NONE;
        let scrutinee = Symbol::intern("scrutinee");
        let guard = Symbol::intern("guard");
        let arm_body_0 = Symbol::intern("body0");
        let arm_body_1 = Symbol::intern("body1");
        let arms = vec![
            crate::hir::hir::HirMatchArm {
                pattern: crate::hir::hir::HirPattern::Wildcard(span),
                guard: Some(Box::new(HirExpr::Ident(guard, ty, span))),
                body: Box::new(HirExpr::Ident(arm_body_0, ty, span)),
                span,
            },
            crate::hir::hir::HirMatchArm {
                pattern: crate::hir::hir::HirPattern::Wildcard(span),
                guard: None,
                body: Box::new(HirExpr::Ident(arm_body_1, ty, span)),
                span,
            },
        ];
        let body = vec![HirStmt::Expression(Box::new(HirExpr::Match {
            scrutinee: Box::new(HirExpr::Ident(scrutinee, ty, span)),
            arms,
            ty,
            span,
        }))];
        let cfg = CfgGraph::build_function(&body, &[]);
        let entry = cfg.entry();
        let (then_, else_) = match cfg.block(entry).terminator.as_ref() {
            Some(Terminator::Branch { cond, then_, else_ }) => {
                assert!(
                    matches!(cond.as_ref(), HirExpr::Ident(name, _, _) if *name == guard),
                    "guard expression must be the branch condition"
                );
                (*then_, *else_)
            }
            other => panic!("guarded match arm must branch, got {other:?}"),
        };
        assert!(
            matches!(cfg.block(else_).terminator, Some(Terminator::Goto(_))),
            "guard-false edge must reach the next arm test"
        );
        let reachable = reachable_from(&cfg, entry);
        assert!(reachable.contains(&then_));
        assert!(reachable.contains(&else_));
        let live = cfg.compute_var_liveness();
        assert!(live.is_live_at(guard, entry));
    }

    /// Regression: expression-position `if`/`match` under a binding/lvalue
    /// must become real CFG branches, not remain straight-line statements.
    #[test]
    fn test_nested_if_in_variable_def_builds_branches() {
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let ty = crate::hir::types::TypeId::NONE;
        let c = Symbol::intern("c");
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        let x = Symbol::intern("x");
        let value = Box::new(HirExpr::If {
            cond: Box::new(HirExpr::Ident(c, ty, span)),
            then_branch: vec![HirStmt::Expression(Box::new(HirExpr::Ident(a, ty, span)))],
            else_branch: Some(vec![HirStmt::Expression(Box::new(HirExpr::Ident(
                b, ty, span,
            )))]),
            is_expression: true,
            ty,
            span,
        });
        let body = vec![HirStmt::VariableDef {
            kind: crate::ast::VariableKind::Set,
            mutable: false,
            name: Some(x),
            pattern: None,
            ty,
            value: Some(value),
            else_branch: None,
            span,
            type_captures: Vec::new(),
        }];
        let cfg = CfgGraph::build_function(&body, &[]);
        let succ = cfg.successors(cfg.entry());
        assert_eq!(succ.len(), 2, "nested if value must branch");
        for branch in succ {
            assert!(
                cfg.block(*branch).stmts.iter().any(|s| matches!(
                    s,
                    HirStmt::VariableDef { name: Some(n), .. } if *n == x
                )),
                "branch must retain the outer binding target"
            );
        }
    }

    /// Regression: a borrow inside an expression-position `if` assigned to
    /// a variable stays bound to that variable, so a later mutation while
    /// the reference is still used is rejected.
    #[test]
    fn test_borrow_in_if_value_keeps_binding() {
        let result = check_source(
            "def main() -> Int<32> {
                 set mut a = 0;
                 set c = true;
                 set r: &mut Int<32> = if c { &mut a } else { &mut a };
                 a = 5;
                 let x = *r;
                 return x;
             }",
        );
        assert!(
            result.is_err(),
            "mutation of `a` while `r` (borrow bound through if value) is used later must be rejected: {:?}",
            result
        );
    }

    /// Regression: a plain assignment target is a write, not a read of the
    /// target root, so it does not extend the target's liveness.
    #[test]
    fn test_assign_target_is_not_a_read() {
        let span = crate::ast::Span::new(FileId::DUMMY, 0, 0);
        let ty = crate::hir::types::TypeId::NONE;
        let a = Symbol::intern("a");
        let b = Symbol::intern("b");
        let stmt = HirStmt::Assign {
            target: Box::new(HirExpr::Ident(a, ty, span)),
            op: None,
            value: Box::new(HirExpr::Ident(b, ty, span)),
            span,
        };
        let used = used_vars_in_stmt(&stmt);
        assert!(!used.contains(&a), "write target must not be a read");
        assert!(used.contains(&b), "rhs is a read");
    }

    /// Variable liveness (the mechanism behind loan liveness): after the
    /// variable's LAST USE in a DIFFERENT block (the if-arm), it is dead
    /// at the later `a = 5` join block.  Plain variables — no borrows, so
    /// the checker accepts the program.
    #[test]
    fn test_liveness_var_dies_after_last_use() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r = 7;
                 if a > 0 { let x = r; }
                 a = 5;
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let live = cfg.compute_var_liveness();
        let r = Symbol::intern("r");
        let blk = assign_block(&cfg);
        assert!(
            !live.is_live_at(r, blk),
            "r must be dead (no use reachable) at the `a = 5` join block"
        );
    }

    /// Variable liveness: `r` IS live at the `a = 5` block when it is
    /// used later (the if-arm is a successor) — the mutation must be
    /// rejected there.
    #[test]
    fn test_liveness_var_live_until_last_use() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r = 7;
                 a = 5;
                 if a > 0 { let x = r; }
                 return a;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let live = cfg.compute_var_liveness();
        let r = Symbol::intern("r");
        let blk = assign_block(&cfg);
        assert!(
            live.is_live_at(r, blk),
            "r is used later (in the if-arm) — must be live at the `a = 5` block"
        );
    }

    /// The sparse-interval liveness query: the borrow variable is live at
    /// its use point and dead at the later statement (the same-block last
    /// use — the point-level precision, via the compressed intervals).
    #[test]
    fn test_liveness_intervals_point_precision() {
        let body = first_body(
            "def main() -> Int<32> {
                 set mut a = 42;
                 set r: &mut Int<32> = &mut a;
                 let x = *r;
                 a = 5;
                 return x;
             }",
        );
        let cfg = CfgGraph::build_function(&body, &[]);
        let live = cfg.compute_point_liveness();
        let r = Symbol::intern("r");
        // The block: [set a(0), set r(1), let x=*r(2), a=5(3), return x(4)].
        assert!(
            live.is_live_at(
                r,
                Point {
                    block: BlockId(0),
                    stmt: 2,
                    expr: 0,
                }
            ),
            "r is live at its use (`*r`)"
        );
        assert!(
            !live.is_live_at(
                r,
                Point {
                    block: BlockId(0),
                    stmt: 3,
                    expr: 0,
                }
            ),
            "r is dead at the later `a = 5` (last use passed)"
        );
    }

    // ── Partial move (hollow) tests ──────────────────────────────────
    // NOTE: We use `[&mut Int<32>; N]` as the element type because
    // `&mut T` is non-Copy (mutable references are affine).  Struct types
    // like `String` are NOT registered as type names in the resolver.

    /// Explicit move of arr[0] then read arr[0] — must be rejected.
    #[test]
    fn test_partial_move_element_rejected() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut target = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut target, &mut target, &mut target];
                let s = move arr[0];
                let t = move arr[0];
                return 0;
            }",
        );
        assert!(
            result.is_err(),
            "reading a moved element must be rejected: {:?}",
            result
        );
    }

    /// Explicit move of arr[0] then read arr[1] — must be accepted.
    #[test]
    fn test_partial_move_sibling_ok() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut a = 0;
                set mut b = 0;
                set mut c = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut a, &mut b, &mut c];
                let s = move arr[0];
                let t = move arr[1];
                return 0;
            }",
        );
        assert!(
            result.is_ok(),
            "sibling element must still be accessible: {:?}",
            result
        );
    }

    /// Move arr[0], re-fill via whole-array assignment of a fresh array, then read arr[0] — must be accepted.
    #[test]
    fn test_partial_move_refill() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut a = 0;
                set mut b = 0;
                set mut c = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut a, &mut b, &mut c];
                let s = move arr[0];
                set mut d = 0;
                set mut e = 0;
                set mut f = 0;
                arr = [&mut d, &mut e, &mut f];
                let t = move arr[0];
                return 0;
            }",
        );
        assert!(
            result.is_ok(),
            "re-filled element must be accessible again: {:?}",
            result
        );
    }

    /// Move arr[0], whole-array overwrite, then read arr[0] — accepted.
    #[test]
    fn test_partial_move_whole_overwrite() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let s = move arr[0];
                arr = [&mut t1, &mut t2, &mut t3];
                let t = move arr[0];
                return 0;
            }",
        );
        assert!(
            result.is_ok(),
            "whole-array overwrite must clear hollow marks: {:?}",
            result
        );
    }

    /// Move arr[0], then read whole arr — must be rejected (a plain whole
    /// read sees the hole; only a whole-value MOVE carries it).
    #[test]
    fn test_partial_move_read_whole_array() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let s = move arr[0];
                let t = arr;
                return 0;
            }",
        );
        assert!(
            result.is_err(),
            "reading whole array with hollow element must be rejected: {:?}",
            result
        );
    }

    /// A dynamic index moved twice — must be rejected conservatively (without a
    /// binding-id keyed resolution the index is `Index`, which overlaps every
    /// element).
    #[test]
    fn test_partial_move_dynamic_index() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let i: Int<32> = 0;
                let s = move arr[i];
                let t = move arr[i];
                return 0;
            }",
        );
        let errs = result.expect_err("a dynamic index must stay conservative");
        assert!(
            errs.iter().any(|e| e.contains("use of moved value")),
            "the double move must be the reported error, not a bounds error: {errs:?}"
        );
    }

    /// A dynamic index and a literal index overlap conservatively; two different
    /// literal indices are siblings and allowed (the RFC unified place rule).
    #[test]
    fn test_partial_move_dynamic_then_literal() {
        let same = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let i: Int<32> = 1;
                let s = move arr[i];
                let t = move arr[1];
                return 0;
            }",
        );
        let errs = same.expect_err("a dynamic index must overlap a literal element");
        assert!(
            errs.iter().any(|e| e.contains("use of moved value")),
            "the move error must be reported: {errs:?}"
        );
        let siblings = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let s = move arr[0];
                let t = move arr[1];
                return 0;
            }",
        );
        assert!(
            siblings.is_ok(),
            "sibling literal slots must be independent: {:?}",
            siblings
        );
    }

    /// A whole-value move carries the holes: after `move arr[0]`, moving the
    /// whole array into `t` leaves `t[0]` uninitialized, so moving it out
    /// again must be rejected.
    #[test]
    fn test_partial_move_hole_travels_through_whole_move() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let s = move arr[0];
                let t = move arr;
                let u = move t[0];
                return 0;
            }",
        );
        assert!(
            result.is_err(),
            "the hole must travel with the whole-value move: {:?}",
            result
        );
    }

    /// Whole-array reassignment clears all moved marks for that variable.
    #[test]
    fn test_partial_move_whole_reassign() {
        let result = check_source(
            "def main() -> Int<32> {
                set mut t1 = 0;
                set mut t2 = 0;
                set mut t3 = 0;
                set mut arr: [&mut Int<32>; 3] = [&mut t1, &mut t2, &mut t3];
                let s = move arr[0];
                arr = [&mut t1, &mut t2, &mut t3];
                let t = move arr[0];
                return 0;
            }",
        );
        assert!(
            result.is_ok(),
            "whole-array reassignment must clear all moved marks: {:?}",
            result
        );
    }
}

/// The affine consumption walk: a non-Copy leaf packed into the RHS
/// (tuple, struct literal, array, enum variant, call argument) is
/// CONSUMED — its ownership transfers into the value.  The borrow
/// operators (`&mut`/`&`/`&ro`) do NOT consume the operand.
fn mark_consumed_places<'input>(
    e: &HirExpr<'input>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
) {
    match e {
        HirExpr::Ident(name, _, span) => {
            if non_copy.contains_at(name, *span) {
                moved.insert(FrozenPlace::Root(*name));
            }
        }
        // The borrow operators do NOT consume the operand.
        HirExpr::UnaryOp {
            op: UnaryOp::RefMut | UnaryOp::Ro | UnaryOp::Ref,
            ..
        } => {}
        HirExpr::UnaryOp { op, expr, .. } => {
            if matches!(op, UnaryOp::Deref) && hir_expr_place(expr).is_some() {
                // `*r` reads through the reference/place; it does not move
                // the reference binding `r` itself.  Only non-place operands
                // (temporary expressions) need their own consumption checked.
            } else {
                mark_consumed_places(expr, non_copy, moved)
            }
        }

        // Aggregate values: each child is consumed.
        HirExpr::BinaryOp { left, right, .. } => {
            mark_consumed_places(left, non_copy, moved);
            mark_consumed_places(right, non_copy, moved);
        }
        HirExpr::Tuple(elems, _, _) => mark_all(elems, non_copy, moved),
        HirExpr::Call { args, .. } => mark_all(args, non_copy, moved),
        HirExpr::Array(elems, _, _) => mark_all(elems, non_copy, moved),
        HirExpr::StructLit { fields, .. } => {
            mark_all(fields.iter().map(|(_, v)| v.as_ref()), non_copy, moved);
        }
        HirExpr::EnumLit { payload, .. } => {
            if let Some(p) = payload {
                mark_consumed_places(p, non_copy, moved);
            }
        }
        // `match` arms yield their tail value by value: if ANY arm
        // consumes `a`, the whole match possibly-moves `a` — mark it
        // (conservative/rejecting direction, CC #3).
        HirExpr::Match {
            scrutinee, arms, ..
        } => {
            // The scrutinee may CONSUME (`match move x { ... }`); it was
            // previously discarded by `..` — a use-after-move false
            // negative.
            mark_consumed_places(scrutinee, non_copy, moved);
            for arm in arms {
                if let Some(guard) = &arm.guard {
                    mark_consumed_places(guard, non_copy, moved);
                }
                mark_consumed_places(&arm.body, non_copy, moved);
            }
        }

        // An explicit `move a` CONSUMES `a` exactly like a plain `a`
        // (the plain-Ident arm above already handles the implicit form —
        // the explicit form must not slip through `_ => {}`).
        HirExpr::Move(inner, _, _) => {
            mark_consumed_places(inner, non_copy, moved);
        }
        // The error-propagation / conversion forms consume their inner
        // value (`return expr` / `leave with expr` / casts / `?` /
        // `await`) — previously `_ => {}` (a moved value inside them
        // passed).
        HirExpr::Return { value: e, .. } | HirExpr::LeaveWith { expr: e, .. } => {
            mark_consumed_places(e, non_copy, moved);
        }
        HirExpr::Cast { expr: e, .. }
        | HirExpr::TypeAnnotated { expr: e, .. }
        | HirExpr::Try { expr: e, .. }
        | HirExpr::Await { expr: e, .. }
        | HirExpr::Old { expr: e, .. }
        | HirExpr::PolyBox { expr: e, .. }
        | HirExpr::PolyUnbox { expr: e, .. }
        | HirExpr::AttrAccess { base: e, .. } => {
            mark_consumed_places(e, non_copy, moved);
        }
        HirExpr::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirExpr::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            mark_consumed_places(cond, non_copy, moved);
            for branch in [Some(then_branch.as_slice()), else_branch.as_deref()]
                .into_iter()
                .flatten()
            {
                for s in branch {
                    mark_consumed_stmt(s, non_copy, moved);
                }
            }
        }
        HirExpr::Range { start, end, .. } => {
            if let Some(s) = start {
                mark_consumed_places(s, non_copy, moved);
            }
            if let Some(e) = end {
                mark_consumed_places(e, non_copy, moved);
            }
        }
        HirExpr::Quantified { range, body, .. } => {
            mark_consumed_places(range, non_copy, moved);
            mark_consumed_places(body, non_copy, moved);
        }
        // A block expression: ALL statements may consume (a `move` or a
        // `VariableDef` whose value moves) — not just the tail expression,
        // which is what the previous version inspected (a non-tail move
        // was invisible → use-after-move false negative).
        HirExpr::Block(stmts, _, _) => {
            for s in stmts {
                mark_consumed_stmt(s, non_copy, moved);
            }
        }
        // Catch/Closure/Task/UnsafeBlock bodies are NOT flattened into CFG
        // blocks either — visit their statements so a `move` inside a
        // catch branch or closure body is recorded.
        HirExpr::Catch { expr, branches, .. } => {
            mark_consumed_places(expr.as_ref(), non_copy, moved);
            for b in branches {
                for s in &b.body {
                    mark_consumed_stmt(s, non_copy, moved);
                }
            }
        }
        HirExpr::Closure { body, .. } | HirExpr::UnsafeBlock { body, .. } => {
            for s in body {
                mark_consumed_stmt(s, non_copy, moved);
            }
        }
        HirExpr::Task { block, .. } => {
            for s in block {
                mark_consumed_stmt(s, non_copy, moved);
            }
        }

        // Array element move: `let x = arr[0]` or `let x = move arr[0]`.
        // Mark the exact element place (ConstIndex/Index) as moved when the
        // root is non-Copy. The `move` keyword on a Copy value is still a
        // copy (ownership is not transferred), so we check non_copy in both
        // cases. Do NOT recurse to base — `arr` itself is not consumed.
        HirExpr::Index { index, .. } => {
            if let Some(place) = hir_expr_place(e) {
                if let Some(root) = place_root_symbol(&place) {
                    if non_copy.contains_at(&root, e.span()) {
                        moved.insert(place);
                    }
                }
            }
            // The index expression may contain consumable sub-expressions.
            mark_consumed_places(index, non_copy, moved);
        }
        // Struct field implicit move: `let x = obj.field` (when obj is non-Copy).
        // Mark the exact field place as moved. Recurse into base because the
        // base may itself be a consumed expression (e.g. function call result).
        HirExpr::FieldAccess { base, .. } => {
            if let Some(place) = hir_expr_place(e) {
                if let Some(root) = place_root_symbol(&place) {
                    if non_copy.contains_at(&root, e.span()) {
                        moved.insert(place);
                    }
                }
            }
            mark_consumed_places(base, non_copy, moved);
        }

        _ => {}
    }
}

/// A statement inside a nested expression container (`Block`/`Catch`/
/// `Closure`/`Task`/`UnsafeBlock`) is NOT flattened into a CFG block —
/// the move checker must visit its consuming sub-expressions directly: an
/// `Expression`'s value and a `VariableDef`'s initializer may both
/// `move` a non-Copy variable.
fn mark_consumed_stmt<'a>(
    s: &HirStmt<'a>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
) {
    match s {
        HirStmt::Expression(expr) => mark_consumed_places(expr.as_ref(), non_copy, moved),
        HirStmt::VariableDef {
            value: Some(v),
            else_branch,
            ..
        } => {
            mark_consumed_places(v.as_ref(), non_copy, moved);
            if let Some(else_branch) = else_branch {
                for stmt in else_branch {
                    mark_consumed_stmt(stmt, non_copy, moved);
                }
            }
        }
        HirStmt::Assign { value, .. } => {
            mark_consumed_places(value.as_ref(), non_copy, moved)
        }
        HirStmt::Return { value: Some(v), .. } => {
            mark_consumed_places(v.as_ref(), non_copy, moved)
        }
        HirStmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        }
        | HirStmt::IfLet {
            scrutinee: cond,
            then_branch,
            else_branch,
            ..
        } => {
            mark_consumed_places(cond.as_ref(), non_copy, moved);
            for stmt in then_branch {
                mark_consumed_stmt(stmt, non_copy, moved);
            }
            if let Some(else_branch) = else_branch {
                for stmt in else_branch {
                    mark_consumed_stmt(stmt, non_copy, moved);
                }
            }
        }
        HirStmt::While { cond, body, .. }
        | HirStmt::WhileLet {
            scrutinee: cond,
            body,
            ..
        } => {
            mark_consumed_places(cond.as_ref(), non_copy, moved);
            for stmt in body {
                mark_consumed_stmt(stmt, non_copy, moved);
            }
        }
        HirStmt::For { iterable, body, .. } => {
            mark_consumed_places(iterable.as_ref(), non_copy, moved);
            for stmt in body {
                mark_consumed_stmt(stmt, non_copy, moved);
            }
        }
        HirStmt::Loop { body, .. }
        | HirStmt::Unsafe { body, .. }
        | HirStmt::Isolate { body, .. }
        | HirStmt::ComptimeBlock { body, .. } => {
            for stmt in body {
                mark_consumed_stmt(stmt, non_copy, moved);
            }
        }
        HirStmt::ScopeCleanup {
            when_condition,
            body,
            ..
        } => {
            if let Some(cond) = when_condition {
                mark_consumed_places(cond.as_ref(), non_copy, moved);
            }
            for stmt in body {
                mark_consumed_stmt(stmt, non_copy, moved);
            }
        }
        HirStmt::GhostVariableDef { inner, .. } => {
            mark_consumed_stmt(inner, non_copy, moved);
        }
        HirStmt::Const { value, .. } => mark_consumed_places(value, non_copy, moved),
        HirStmt::Static { value, .. } => {
            if let Some(value) = value {
                mark_consumed_places(value, non_copy, moved);
            }
        }
        _ => {}
    }
}

fn mark_all<'a, 'b: 'a>(
    exprs: impl IntoIterator<Item = &'a HirExpr<'b>>,
    non_copy: &NonCopySet,
    moved: &mut HashSet<FrozenPlace>,
) {
    for e in exprs {
        mark_consumed_places(e, non_copy, moved);
    }
}
