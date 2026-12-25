//! Shared explicit lifetime constraint model for HIR/AST type checking and BC.
//!
//! Constraints are stored as a disjunction of reachable symbolic paths.  Each
//! path is a graph of `(a, b)` edges meaning `'a: 'b`.  An obligation must hold
//! on every reachable path; a branch join keeps alternative path environments
//! instead of merging their equalities into one global graph.

use crate::symbol::Symbol;
use std::collections::BTreeSet;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lifetime {
    Dead,
    Static,
    Named(Symbol),
}

impl Lifetime {
    pub fn named(name: &str) -> Self {
        Lifetime::Named(Symbol::intern(name))
    }
}

impl fmt::Display for Lifetime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Lifetime::Dead => write!(f, "∅"),
            Lifetime::Static => write!(f, "'static"),
            Lifetime::Named(s) => write!(f, "'{}", s.as_str()),
        }
    }
}

/// Canonical inference-placeholder names produced by the type checker and BC.
pub fn is_inference_lifetime(l: Lifetime) -> bool {
    matches!(
        l,
        Lifetime::Named(s)
            if s.as_str().starts_with("$bc_fresh_")
                || s.as_str().starts_with("$lt_")
                || s.as_str() == "elided"
    )
}

fn reaches_in(edges: &BTreeSet<(Lifetime, Lifetime)>, a: Lifetime, b: Lifetime) -> bool {
    if a == b || a == Lifetime::Static || b == Lifetime::Dead {
        return true;
    }
    if a == Lifetime::Dead {
        return b == Lifetime::Dead;
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![a];
    while let Some(cur) = stack.pop() {
        if cur == b {
            return true;
        }
        if !seen.insert(cur) {
            continue;
        }
        for &(x, y) in edges {
            if x == cur {
                stack.push(y);
            }
        }
    }
    false
}

/// Reachability for conflict detection: explicit lifetimes must not become
/// "compatible" merely by routing a path through the inference variable being
/// bound.  Homogeneous declared constraints between explicit lifetimes remain
/// visible.
fn reaches_explicit_in(
    edges: &BTreeSet<(Lifetime, Lifetime)>,
    a: Lifetime,
    b: Lifetime,
) -> bool {
    if a == b || a == Lifetime::Static || b == Lifetime::Dead {
        return true;
    }
    if a == Lifetime::Dead {
        return b == Lifetime::Dead;
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![a];
    while let Some(cur) = stack.pop() {
        if cur == b {
            return true;
        }
        if !seen.insert(cur) {
            continue;
        }
        for &(x, y) in edges {
            if x == cur && !is_inference_lifetime(y) {
                stack.push(y);
            }
        }
    }
    false
}

/// Lifetime graph over reachable symbolic paths: each path holds its own
/// edges `(a, b)` meaning `'a: 'b`.  Branch joins keep alternatives as
/// separate path environments (no global equality merging); an obligation
/// must hold on every reachable path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LifetimeConstraints {
    paths: Vec<BTreeSet<(Lifetime, Lifetime)>>,
}

impl Default for LifetimeConstraints {
    fn default() -> Self {
        Self {
            paths: vec![BTreeSet::new()],
        }
    }
}

impl LifetimeConstraints {
    pub fn add(&mut self, a: Lifetime, b: Lifetime) -> bool {
        if a == b {
            return false;
        }
        let mut changed = false;
        for path in &mut self.paths {
            changed |= path.insert((a, b));
        }
        changed
    }

    /// An obligation is proved only when it holds on every reachable path.
    pub fn reaches(&self, a: Lifetime, b: Lifetime) -> bool {
        self.paths.iter().all(|p| reaches_in(p, a, b))
    }

    pub fn reaches_on_path(&self, index: usize, a: Lifetime, b: Lifetime) -> bool {
        self.paths
            .get(index)
            .is_some_and(|p| reaches_in(p, a, b))
    }

    pub fn path_count(&self) -> usize {
        self.paths.len()
    }

    pub fn path_reaches(&self, index: usize, a: Lifetime, b: Lifetime) -> bool {
        self.reaches_on_path(index, a, b)
    }

    /// Join branch alternatives: path environments are unioned as a
    /// disjunction, not intersected into a single global equality graph.
    pub fn join_paths(&mut self, other: &Self) {
        for path in &other.paths {
            if !self.paths.contains(path) {
                self.paths.push(path.clone());
            }
        }
    }

    /// True if `var` is already equated on some reachable path to an explicit
    /// lifetime different from `target` (a binding conflict, not a new
    /// inference obligation).
    pub fn has_conflicting_binding(&self, var: Lifetime, target: Lifetime) -> bool {
        self.paths.iter().any(|p| {
            let mut nodes = BTreeSet::new();
            for &(x, y) in p {
                nodes.insert(x);
                nodes.insert(y);
            }
            nodes.into_iter().any(|z| {
                z != var
                    && z != target
                    && !is_inference_lifetime(z)
                    && reaches_in(p, var, z)
                    && reaches_in(p, z, var)
                    && !(reaches_explicit_in(p, target, z)
                        && reaches_explicit_in(p, z, target))
            })
        })
    }

    /// True when any reachable path equates one inference variable with two
    /// distinct explicit lifetimes (a multi-iteration loop conflict).
    pub fn has_path_conflict(&self) -> bool {
        self.paths.iter().any(|p| {
            let mut nodes = BTreeSet::new();
            for &(x, y) in p {
                nodes.insert(x);
                nodes.insert(y);
            }
            let vars: Vec<Lifetime> = nodes
                .iter()
                .copied()
                .filter(|l| is_inference_lifetime(*l))
                .collect();
            let explicits: Vec<Lifetime> = nodes
                .iter()
                .copied()
                .filter(|l| !is_inference_lifetime(*l))
                .collect();
            vars.iter().any(|v| {
                let mut bound = explicits.iter().filter(|e| {
                    reaches_in(p, *v, **e) && reaches_in(p, **e, *v)
                });
                let Some(first) = bound.next() else {
                    return false;
                };
                bound.any(|other| {
                    other != first
                        && !(reaches_explicit_in(p, *first, *other)
                            && reaches_explicit_in(p, *other, *first))
                })
            })
        })
    }

    /// Loop-head fixpoint: paths reachable after zero or more executions of
    /// `body`, where each body path acts as a transition unioning its edges
    /// onto any existing head path.  Branch alternatives stay disjunctive;
    /// repeated iterations are composed when their union yields a new path.
    pub fn loop_fixpoint(entry: &Self, body: &Self) -> Self {
        const MAX_LOOP_PATHS: usize = 256;
        const MAX_ITERS: usize = 32;
        let mut head = entry.clone();
        head.join_paths(body);
        for _ in 0..MAX_ITERS {
            let snapshot = head.paths.clone();
            let mut changed = false;
            for p in &snapshot {
                for b in &body.paths {
                    let mut merged = p.clone();
                    merged.extend(b.iter().copied());
                    if !head.paths.contains(&merged) && head.paths.len() < MAX_LOOP_PATHS {
                        head.paths.push(merged);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        head
    }
}
