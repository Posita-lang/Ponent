use crate::ast::FileId;
use crate::diagnostics::ErrCode;
use std::mem;

use super::region::RegionTree;
use super::{CtxFrame, CtxKind, TypeChecker, VarScopeGuard};
use crate::ast::Span;
use crate::diagnostics::{ComptimeReason, DiagCtxt, Diagnostic};
use crate::hir::infer::InferenceContext;
use crate::hir::types::{DefId, TypeId};
///
/// Responsibilities:
/// - Pops the infer stack on `commit` (before fallible work).
/// - Holds the saved `RegionTree` snapshot so `Drop` can restore it
///   if a panic occurs during solving.
/// - Restores saved fields (`current_function`, …) on drop.
pub(crate) struct ScopeGuard<'a, 'tcx, 'src, 'input> {
    pub(crate) checker: &'tcx mut TypeChecker<'a, 'src, 'input>,
    pub(crate) old_function: Option<DefId>,
    pub(crate) old_return: Option<TypeId>,
    pub(crate) old_trusted: bool,
    /// `@pure` is per-function state too: without it a nested `def` returns and leaves the *inner*
    /// function's purity in place, so the outer function's remaining calls are checked under the wrong
    /// effect permissions.
    pub(crate) old_pure: bool,
    pub(crate) should_restore: bool,
    /// True after `exit_inference_scope` has been called (infer stack already popped).
    inference_popped: bool,
    /// Saved region tree snapshot — used on panic to discard frames pushed
    /// inside this scope.  Taken from `infer_stack` during `commit` and
    /// stored here before any fallible work runs.
    saved_tree: Option<RegionTree>,
    /// Length of the generic-parameter method-bound stack at entry; restored
    /// on commit and on abort/drop so bound methods never leak across bodies.
    old_generic_bounds_len: usize,
    /// Length of the generic-projection assumption stack at entry.
    old_generic_projection_bounds_len: usize,
}

impl<'a, 'tcx, 'src, 'input> ScopeGuard<'a, 'tcx, 'src, 'input> {
    pub(crate) fn new(checker: &'tcx mut TypeChecker<'a, 'src, 'input>) -> Self {
        let old_function = checker.current_function;
        let old_return = checker.current_return_type;
        let old_trusted = checker.current_function_trusted;
        let old_pure = checker.current_function_pure;
        let old_generic_bounds_len = checker.generic_method_bounds.len();
        let old_generic_projection_bounds_len = checker.generic_projection_bounds.len();
        ScopeGuard {
            checker,
            old_function,
            old_return,
            old_trusted,
            old_pure,
            should_restore: true,
            inference_popped: false,
            saved_tree: None,
            old_generic_bounds_len,
            old_generic_projection_bounds_len,
        }
    }

    /// Override the restoration point for projection assumptions installed
    /// before the guard was created (needed when parameter types depend on
    /// where-clause associated-type equalities).
    pub(crate) fn set_generic_projection_bounds_len(&mut self, len: usize) {
        self.old_generic_projection_bounds_len = len;
    }

    /// Commit the inference scope.
    ///
    /// # Panic safety
    /// 1. Pop the infer stack + save the region-tree snapshot *before*
    ///    any fallible work.  `inference_popped` is set immediately after
    ///    the pop so `Drop` never double-pops.
    /// 2. Store the snapshot in `self.saved_tree` so `Drop` can restore
    ///    the region tree if solving panics.
    /// 3. On success discard the snapshot; on error restore it.
    pub(crate) fn commit(mut self) -> Result<(), DiagCtxt<'src>> {
        if !self.should_restore {
            return Ok(());
        }
        // ── Pop the infer stack ────────────────────────────────
        // SAFETY: enter_inference_scope pushes a pair; we are that pair.
        let (prev, saved_tree) = self.checker.infer_stack.pop().expect(
            "commit: infer_stack is empty — \
             enter_inference_scope was never called",
        );
        let mut current = mem::replace(&mut self.checker.infer, prev);
        self.inference_popped = true;
        // Store the tree snapshot so Drop can restore it on panic.
        self.saved_tree = Some(saved_tree);

        // ── Solve the popped context ───────────────────────────
        // This is the same logic that `exit_inference_scope` used to
        // contain, but without the stack-pop (which is now above).
        let result = self.checker.solve_current_ctx(&mut current);
        // Handle the result *inside* the guard so that saved_tree
        // and should_restore are still accessible.
        match &result {
            Ok(()) => {
                // Success — keep the bindings.
                self.checker.ctx.commit_transaction();
                // Discard the snapshot (region tree is consistent).
                self.saved_tree = None;
            }
            Err(_) => {
                // Inference failed — undo everything.
                self.checker.ctx.rollback_transaction();
                // Restore the region tree to its state at scope entry.
                if let Some(tree) = self.saved_tree.take() {
                    self.checker.region_tree = tree;
                }
            }
        }
        // Restore saved fields regardless of success/failure.
        self.checker.current_function = self.old_function;
        self.checker.current_return_type = self.old_return;
        self.checker.current_function_trusted = self.old_trusted;
        self.checker.current_function_pure = self.old_pure;
        self.checker
            .generic_method_bounds
            .truncate(self.old_generic_bounds_len);
        self.checker
            .generic_projection_bounds
            .truncate(self.old_generic_projection_bounds_len);
        self.should_restore = false;
        result
    }

    pub(crate) fn defuse(mut self) {
        self.should_restore = false;
    }
}

impl<'a, 'tcx, 'src, 'input> Drop for ScopeGuard<'a, 'tcx, 'src, 'input> {
    fn drop(&mut self) {
        if self.should_restore {
            // Always roll back the transaction.
            self.checker.ctx.rollback_transaction();
            // Restore the inference context and region tree.
            if self.inference_popped {
                // commit() popped the stack but panicked during solving.
                // Restore the region tree from the saved snapshot.
                if let Some(tree) = self.saved_tree.take() {
                    self.checker.region_tree = tree;
                }
            } else {
                // commit() was never called — normal abort path.
                self.checker.abort_inference_scope();
            }
            self.checker.current_function = self.old_function;
            self.checker.current_return_type = self.old_return;
            self.checker.current_function_trusted = self.old_trusted;
            self.checker.current_function_pure = self.old_pure;
            self.checker
                .generic_method_bounds
                .truncate(self.old_generic_bounds_len);
            self.checker
                .generic_projection_bounds
                .truncate(self.old_generic_projection_bounds_len);
        }
    }
}

impl<'a, 'src, 'input> TypeChecker<'a, 'src, 'input> {
    /// Save the current inference context and push a fresh one.
    pub(crate) fn enter_inference_scope(&mut self) {
        self.ctx.begin_transaction();
        let old = mem::replace(&mut self.infer, InferenceContext::new());
        self.infer_stack.push((old, self.region_tree.clone()));
    }

    /// Solve and finalise `ctx` (the inference context that was popped
    /// from the stack by the caller).  Does **not** touch the infer stack
    /// or the region tree — those are the caller's responsibility.
    ///
    /// Returns `Ok(())` on success.  On error the caller must roll back
    /// the transaction and restore the region tree.
    pub(crate) fn solve_current_ctx(
        &mut self,
        current: &mut InferenceContext,
    ) -> Result<(), DiagCtxt<'src>> {
        // ── Dirty region propagation ─────────────────────────────
        current.region_tree.mark_current_dirty();

        // ── Solve ───────────────────────────────────────────────────
        if let Err(err) = current.solve(self.ctx, self.trait_env, self.symbols) {
            let diag = Diagnostic::error(format!("type inference error: {:?}", err))
                .with_span(Span::new(FileId::DUMMY, 0, 0));
            self.diagnostics.push(diag);
            return Err(self.take_diagnostics());
        }
        let _solution = current.finalize(self.ctx);

        // ── Check for unresolved constraints ─────────────────────────
        let unresolved = current.check_unresolved(self.ctx);
        let has_errors = !unresolved.is_empty();
        if has_errors {
            for msg in unresolved {
                self.diagnostics.push(
                    Diagnostic::error(msg)
                        .with_code_str(ErrCode::E030)
                        .with_span(Span::new(FileId::DUMMY, 0, 0)), // no span available from check_unresolved
                );
            }
            return Err(self.take_diagnostics());
        }

        Ok(())
    }

    /// Abort the current inference scope without solving constraints.
    /// Pops the inference stack and restores the previous inference context
    /// **and** region tree (via the saved snapshot), discarding any work
    /// done in the aborted scope.
    pub(crate) fn abort_inference_scope(&mut self) {
        let (prev, saved_tree) = self.infer_stack.pop().expect(
            "abort_inference_scope: infer_stack is empty — \
             enter_inference_scope was never called or was called twice",
        );
        self.infer = prev;
        self.region_tree = saved_tree;
    }

    /// Push a new context frame (e.g., entering a function body, loop, closure).
    pub(crate) fn push_ctx(&mut self, kind: CtxKind, span: Span, label: Option<String>) {
        self.region_tree.push_frame(CtxFrame {
            kind,
            span,
            label,
            comptime_reason: None,
        });
    }

    /// Push a context frame with a comptime reason (for error backtracking).
    pub(crate) fn push_comptime_ctx(&mut self, reason: ComptimeReason, span: Span) {
        self.region_tree.push_frame(CtxFrame {
            kind: CtxKind::Comptime,
            span,
            label: None,
            comptime_reason: Some(reason),
        });
    }

    /// Pop the innermost context frame.
    pub(crate) fn pop_ctx(&mut self) {
        self.region_tree.pop_frame();
    }

    /// Push a new scope frame for local variable bindings.
    /// Returns a guard that pops the frame on drop — safe even under `?`.
    pub(crate) fn enter_var_scope(&self) -> VarScopeGuard {
        let (frames, rigidity_frames) = self.local_variable_types.rc_clone();
        VarScopeGuard::new(
            frames,
            rigidity_frames,
            self.local_variable_spans.clone(),
            self.ghost_var_scopes.clone(),
            self.runtime_var_scopes.clone(),
        )
    }

    /// Find the innermost break target.
    pub(crate) fn find_break_target<'b>(
        &self,
        label: Option<&'b str>,
    ) -> Option<(Span, Option<&'b str>)> {
        for frame in self.region_tree.iter_frames_rev() {
            match &frame.kind {
                CtxKind::Loop | CtxKind::While | CtxKind::For => {
                    if let Some(lbl) = label {
                        if frame.label.as_deref() == Some(lbl) {
                            return Some((frame.span, Some(lbl)));
                        }
                        continue;
                    }
                    return Some((frame.span, None));
                }
                CtxKind::LabeledBlock => {
                    if let Some(lbl) = label
                        && frame.label.as_deref() == Some(lbl)
                    {
                        return Some((frame.span, Some(lbl)));
                    }
                }
                CtxKind::Closure | CtxKind::AsyncBlock => {
                    return None;
                }
                _ => {}
            }
        }
        None
    }

    /// Find the continue target (Loop, While, For).
    ///
    /// With no label, returns the innermost loop.  With a label, returns
    /// the innermost loop whose own label matches — `continue 'label;`
    /// (SYNTAX.md §Loops) jumps to the continue point of that loop even
    /// when a nested unlabeled loop sits between.
    pub(crate) fn find_continue_target(&self, label: Option<&str>) -> Option<(Span, &str)> {
        for frame in self.region_tree.iter_frames_rev() {
            match &frame.kind {
                CtxKind::Loop | CtxKind::While | CtxKind::For => {
                    if let Some(lbl) = label {
                        if frame.label.as_deref() != Some(lbl) {
                            continue;
                        }
                    }
                    let kind_str = match frame.kind {
                        CtxKind::Loop => "loop",
                        CtxKind::While => "while",
                        CtxKind::For => "for",
                        _ => unreachable!(),
                    };
                    return Some((frame.span, kind_str));
                }
                CtxKind::LabeledBlock => {
                    continue;
                }
                CtxKind::Closure | CtxKind::AsyncBlock => {
                    return None;
                }
                _ => {}
            }
        }
        None
    }
}
