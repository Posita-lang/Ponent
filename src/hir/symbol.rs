use crate::ast::*;
use crate::diagnostics::Diagnostic;
use crate::hir::types::*;
use crate::symbol::Symbol;
use crate::sync::Mutex;
use indexmap::IndexMap;
use rustc_hash::FxBuildHasher;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct FieldBinding<'input> {
    pub name: Symbol,
    pub ty: TypeId,
    pub default: Option<Expr<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeKind {
    Struct,
    Enum,
    Alias,
    Opaque,
    Trait,
    Impl,
    Constraint,
}

#[derive(Debug, Clone)]
pub struct VariableBinding {
    pub ty: TypeId,
    pub mutable: bool,
    pub span: Span,
    pub def_id: DefId,
    pub is_pub: bool,
}

#[derive(Debug, Clone)]
pub struct Parameter<'input> {
    pub name: Symbol,
    pub ty: TypeId,
    pub span: Span,
    pub default: Option<Expr<'input>>,
}

/// A shared, thread-safe slot holding a function's return type.
///
/// The return type is *late bound*: a recursive function's signature is
/// registered before its body is checked, so several places hold a handle
/// to the same slot and observe the update when
/// `update_function_return_type` (below) patches it.  That is why this is
/// a shared handle rather than a plain `TypeId`.
///
/// Was `Rc<Cell<TypeId>>`.  It cannot be: `Cell`/`Rc` are `!Send + !Sync`,
/// and the query provider must be `Sync` to drive `par_get`
/// (`hir::query::QueryProvider`, src/hir/query/mod.rs:1511), so every
/// piece of compiler state it borrows has to be shareable.  `Arc<Mutex<..>>`
/// is the drop-in `Send + Sync` equivalent; `get`/`set` keep their old
/// signatures so call sites are unchanged.
///
/// Do not hold the lock across a call that could re-enter `get`/`set` —
/// `Mutex` is not reentrant, where `Cell` was unaffected.
#[derive(Debug, Clone)]
pub struct ReturnTypeSlot(Arc<Mutex<TypeId>>);

impl ReturnTypeSlot {
    pub fn new(ty: TypeId) -> Self {
        ReturnTypeSlot(Arc::new(Mutex::new(ty)))
    }

    #[inline]
    pub fn get(&self) -> TypeId {
        *self.0.lock()
    }

    #[inline]
    pub fn set(&self, ty: TypeId) {
        *self.0.lock() = ty;
    }
}

#[derive(Debug, Clone)]
pub struct FunctionSignature<'input> {
    pub params: Vec<Parameter<'input>>,
    pub return_type: ReturnTypeSlot,
    pub type_params: Vec<TypeParam<'input>>,
    pub where_clause: Option<WhereClause<'input>>,
    /// The declared `requires` / `ensures` clauses.
    ///
    /// Carried with the signature because a *trait* method's contract is what every implementation
    /// inherits: the impl may repeat it, but the declaration alone already binds the caller.
    pub contracts: Vec<crate::ast::Contract<'input>>,
}

#[derive(Debug, Clone)]
pub struct FunctionBinding<'input> {
    pub def_id: DefId,
    pub signature: FunctionSignature<'input>,
    pub is_pub: bool,
    pub is_comptime: bool,
    pub is_async: bool,
    pub is_pure: bool,
    pub is_ieee_contracts: bool,
    pub is_extern: bool,
    pub contracts: Vec<Contract<'input>>,
    pub hints: Vec<Expr<'input>>,
    pub attributes: Vec<Attribute<'input>>,
}

#[derive(Debug, Clone)]
pub struct TypeBinding<'input> {
    pub def_id: DefId,
    pub is_pub: bool,
    pub params: Vec<TypeParam<'input>>,
    pub kind: TypeKind,
    pub span: Span,
    pub alias_ast: Option<Type<'input>>,
    pub attributes: Vec<Attribute<'input>>,
    pub fields: Vec<FieldBinding<'input>>,
    pub variants: Vec<EnumVariant<'input>>,
    pub invariant: Option<Expr<'input>>,
    pub default_value: Option<Expr<'input>>,
    pub no_default: bool,
    pub crate_id: CrateId,
    /// Custom error message for non-exhaustive match on this type.
    /// Set by `with missing_match = "..."` on enum definitions.
    pub missing_match: Option<String>,
    /// If true, all `match`, `if let`, and `while let` on this type
    /// must be exhaustive — `_` wildcards are forbidden.
    /// Set by `@exhaustive` attribute on the type.
    pub exhaustive: bool,
    /// Layout representation hints (from `@repr` attributes).
    pub c_layout: bool,
    /// If true, this single-field type has the same layout as its sole field.
    /// Set by `@transparent` attribute.
    pub transparent: bool,
    /// Expanded layout attributes from `@layout(AliasName)` resolution.
    /// Contains the full set of built-in attributes (packed, endian, etc.)
    /// after alias expansion, for use by codegen / layout_of!.
    pub expanded_layout_attrs: Vec<crate::ast::Attribute<'input>>,
    /// Whether `@packed` is set on this type (remove padding between fields).
    pub packed: bool,
    /// Endianness from `@endian(little)` or `@endian(big)`.
    pub endian: Option<crate::ast::Endianness>,
    /// Bit field fill order from `@bit_order(lsb_to_msb)` or `@bit_order(msb_to_lsb)`.
    pub bit_order: Option<crate::ast::BitOrder>,
    /// Alignment override from `@align(N)`.
    pub align: Option<u64>,
    /// Padding from `@pad(N)`.
    pub pad: Option<u64>,
}

/// A trait reference resolved to its declaration and generic arguments.
///
/// `args` contains only the trait's declared generic parameters (indices
/// `1..` in the method-signature GenericParam namespace, where index 0 is
/// the implicit `Self`). This mirrors rustc's `TraitRef { def_id, args }`.
#[derive(Debug, Clone)]
pub struct ResolvedTraitRef {
    pub trait_id: DefId,
    pub args: Vec<TypeId>,
}

#[derive(Debug, Clone)]
pub struct TraitBinding<'input> {
    pub def_id: DefId,
    pub is_pub: bool,
    /// Declared generic parameters (`trait Foo<T, U>`). Their signature
    /// GenericParam indices start at 1, after the implicit `Self` at index 0.
    pub type_params: Vec<TypeParam<'input>>,
    /// Resolved bounds declared on trait parameters (inline or `where`),
    /// stored as `(subject, trait_id, args)`. Implementations substitute
    /// these and become sub-obligations of every trait-ref match.
    pub where_bounds: Vec<(TypeId, DefId, Vec<TypeId>)>,
    pub methods: Vec<(Symbol, FunctionSignature<'input>)>,
    /// Methods that declare a default body. An implementation may omit these — the declaration supplies
    /// the behaviour — so the impl-completeness check must not demand a `def` for them, and the impl block
    /// materialises them so lowering has real code to run.
    pub default_methods: Vec<DefaultMethod<'input>>,
    pub associated_types: Vec<(Symbol, Option<Type<'input>>)>,
    /// Direct supertraits this trait extends, e.g. `trait Copy: Clone { }`
    /// stores `Clone`'s DefId (and any resolved generic arguments).
    pub super_traits: Vec<ResolvedTraitRef>,
    pub span: Span,
    pub attributes: Vec<Attribute<'input>>,
    pub crate_id: CrateId,
}

/// A trait method's default implementation, carried with the declaration.
///
/// The *declaration* is what binds callers; the body here is what a conforming impl inherits, so it must
/// travel from the trait item to every impl that omits the method — otherwise the call resolves to a
/// signature with no code behind it.
#[derive(Debug, Clone)]
pub struct DefaultMethod<'input> {
    pub name: Symbol,
    pub type_params: Vec<TypeParam<'input>>,
    pub params: &'input [Param<'input>],
    pub return_type: Type<'input>,
    pub contracts: Vec<Contract<'input>>,
    pub body: &'input [&'input Stmt<'input>],
}

#[derive(Debug, Clone)]
pub struct ImplBinding<'input> {
    pub def_id: DefId,
    pub methods: Vec<ImplMethod<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstraintPredicate {
    pub subject: TypeId,
    pub bounds: Vec<TypeId>,
}

#[derive(Debug, Clone)]
pub struct ConstraintBinding<'input> {
    pub is_pub: bool,
    /// Each predicate is a subject type with its trait bounds,
    /// matching the syntax `Subject: Bound1 + Bound2`.
    pub predicates: Vec<ConstraintPredicate>,
    /// The type parameters declared on the constraint (e.g. `<T>` in
    /// `constraint Foo<T> { T: Display }`).  Stored so the checker can build
    /// a substitution map when the constraint is instantiated at a use site.
    pub params: Vec<crate::ast::TypeParam<'input>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Scope<'input> {
    pub parent: Option<usize>,
    pub variables: IndexMap<Symbol, VariableBinding, FxBuildHasher>,
    pub functions: HashMap<Symbol, FunctionBinding<'input>>,
    pub types: HashMap<Symbol, TypeBinding<'input>>,
    pub traits: HashMap<Symbol, TraitBinding<'input>>,
    pub impls: Vec<ImplBinding<'input>>,
    pub constraints: HashMap<Symbol, ConstraintBinding<'input>>,
    /// If true, duplicate names in this scope are allowed (shadowing).
    /// Block scopes are ordered; module/function scopes are not.
    pub ordered: bool,
}

impl<'input> Scope<'input> {
    pub fn new(parent: Option<usize>, ordered: bool) -> Self {
        Scope {
            parent,
            variables: IndexMap::with_hasher(FxBuildHasher::default()),
            functions: HashMap::default(),
            types: HashMap::default(),
            traits: HashMap::default(),
            impls: Vec::new(),
            constraints: HashMap::default(),
            ordered,
        }
    }
}

#[derive(Clone)]
pub struct SymbolTable<'input> {
    scopes: Vec<Scope<'input>>,
    current_scope: usize,
    type_defs: HashMap<DefId, TypeBinding<'input>>,
    trait_defs: HashMap<DefId, TraitBinding<'input>>,
    next_def_id: usize,
    pub local_crate_id: CrateId,
    /// Maps fully-qualified type path (e.g. "std::collections::HashMap") to DefId.
    /// Used to resolve multi-segment paths when no module hierarchy exists yet.
    full_path_to_def_id: HashMap<Symbol, DefId>,
    /// Reverse mapping: DefId → Symbol for O(1) name lookup.
    /// Populated in `insert_type` alongside `type_defs`.
    def_id_to_name: HashMap<DefId, Symbol>,
    /// Reverse mapping: full-path → DefId → full-path Symbol.
    /// Populated by `register_full_path` alongside `full_path_to_def_id`.
    /// Avoids O(n) scans of `full_path_to_def_id` for name lookups.
    def_id_to_full_path: HashMap<DefId, Symbol>,
    /// Method identity map: (receiver type DefId, method name) → the
    /// method's OWN DefId (the "assoc item" identity, mirroring rustc's
    /// `AssocItem.def_id`).  Allocated ONCE in the resolver so that the
    /// AST pre-scan (`collect_function_effects`) and the checker agree on
    /// a method's identity — `MethodInfo.def_id` is filled from this map.
    method_def_ids: HashMap<(DefId, Symbol), DefId>,
}

impl<'input> SymbolTable<'input> {
    pub fn new(local_crate_id: CrateId) -> Self {
        let root = Scope::new(None, false);
        SymbolTable {
            scopes: vec![root],
            current_scope: 0,
            type_defs: HashMap::default(),
            trait_defs: HashMap::default(),
            next_def_id: 0,
            local_crate_id,
            full_path_to_def_id: HashMap::default(),
            def_id_to_name: HashMap::default(),
            def_id_to_full_path: HashMap::default(),
            method_def_ids: HashMap::default(),
        }
    }

    pub fn push_scope(&mut self) -> usize {
        let parent = Some(self.current_scope);
        let scope = Scope::new(parent, true); // block scopes are ordered (allow shadowing)
        self.scopes.push(scope);
        self.current_scope = self.scopes.len() - 1;
        self.current_scope
    }

    pub fn pop_scope(&mut self) {
        if let Some(parent) = self.scopes[self.current_scope].parent {
            self.current_scope = parent;
        }
    }

    pub fn current_scope(&self) -> usize {
        self.current_scope
    }

    pub fn insert_variable<'src>(
        &mut self,
        name: Symbol,
        binding: VariableBinding,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[self.current_scope];
        if !scope.ordered && scope.variables.contains_key(&name) {
            return Err(
                Diagnostic::error(format!("variable '{}' already defined", name.as_str()))
                    .with_span(span),
            );
        }
        scope.variables.insert(name, binding);
        Ok(())
    }

    pub fn insert_function<'src>(
        &mut self,
        name: Symbol,
        binding: FunctionBinding<'input>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[self.current_scope];
        if scope.functions.contains_key(&name) {
            return Err(
                Diagnostic::error(format!("function '{}' already defined", name.as_str()))
                    .with_span(span),
            );
        }
        scope.functions.insert(name, binding);
        Ok(())
    }

    /// Insert a function binding into the ROOT scope — used for nested
    /// function definitions: the checker's `update_function_return_type`
    /// patches return types starting from the root scope, so nested defs
    /// must be visible there (rustc-style item collection).
    pub fn insert_function_at_root<'src>(
        &mut self,
        name: Symbol,
        binding: FunctionBinding<'input>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[0];
        if scope.functions.contains_key(&name) {
            return Err(
                Diagnostic::error(format!("function '{}' already defined", name.as_str()))
                    .with_span(span),
            );
        }
        scope.functions.insert(name, binding);
        Ok(())
    }

    /// Check if a function with the given name exists in the root scope.
    /// Used to verify entry-point functions like `main`.
    pub fn has_function(&self, name: &str) -> bool {
        let sym = Symbol::from(name);
        self.scopes[0].functions.contains_key(&sym)
    }

    /// Update the return type of a previously registered function binding.
    /// Used by the type checker to patch the resolver's placeholder type
    /// (e.g. `unit()`) with the actual inferred return type after inference
    /// completes.  This is critical for cross‑function call sites: without it,
    /// a call to an inferred‑return‑type function would see the placeholder
    /// instead of the real type, causing spurious type mismatches.
    pub fn update_function_return_type(&self, name: Symbol, return_type: TypeId) {
        let mut idx = self.current_scope;
        let mut found = false;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.functions.get(&name) {
                binding.signature.return_type.set(return_type);
                found = true;
                break;
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        debug_assert!(
            found,
            "update_function_return_type: function '{}' not found in any scope",
            name.as_str()
        );
    }

    pub fn insert_type<'src>(
        &mut self,
        name: Symbol,
        binding: TypeBinding<'input>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[self.current_scope];
        if scope.types.contains_key(&name) {
            return Err(
                Diagnostic::error(format!("type '{}' already defined", name.as_str()))
                    .with_span(span),
            );
        }
        let def_id = binding.def_id;
        self.type_defs.insert(def_id, binding.clone());
        self.def_id_to_name.insert(def_id, name);
        scope.types.insert(name, binding);
        // Note: intentionally NOT inserting the simple name into
        // full_path_to_def_id here.  The full-path map is reserved for
        // fully-qualified paths (e.g. "std::collections::HashMap")
        // registered via register_full_path.  Inserting simple names
        // would cause lookup_type_by_path to bypass lexical scoping.
        Ok(())
    }

    /// Register a fully-qualified type path (e.g. "std::collections::HashMap")
    /// mapping to an already-inserted DefId.  Used by the resolver when it
    /// encounters type definitions inside modules or when processing imports.
    pub fn register_full_path(&mut self, full_path: Symbol, def_id: DefId) {
        self.full_path_to_def_id.entry(full_path).or_insert(def_id);
        self.def_id_to_full_path.entry(def_id).or_insert(full_path);
    }

    pub fn insert_trait<'src>(
        &mut self,
        name: Symbol,
        binding: TraitBinding<'input>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[self.current_scope];
        if scope.traits.contains_key(&name) {
            return Err(
                Diagnostic::error(format!("trait '{}' already defined", name.as_str()))
                    .with_span(span),
            );
        }
        let def_id = binding.def_id;
        self.trait_defs.insert(def_id, binding.clone());
        scope.traits.insert(name, binding);
        Ok(())
    }

    pub fn insert_impl(&mut self, binding: ImplBinding<'input>, span: Span) {
        let scope = &mut self.scopes[self.current_scope];
        scope.impls.push(binding);
    }

    pub fn insert_constraint<'src>(
        &mut self,
        name: Symbol,
        binding: ConstraintBinding<'input>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let scope = &mut self.scopes[self.current_scope];
        if scope.constraints.contains_key(&name) {
            return Err(Diagnostic::error(format!(
                "constraint '{}' already defined",
                name.as_str()
            ))
            .with_span(span));
        }
        scope.constraints.insert(name, binding);
        Ok(())
    }

    pub fn lookup_variable(&self, name: Symbol, span: Span) -> Option<&VariableBinding> {
        let mut idx = self.current_scope;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.variables.get(&name) {
                return Some(binding);
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        None
    }

    pub fn lookup_function(&self, name: Symbol) -> Option<&FunctionBinding<'input>> {
        let mut idx = self.current_scope;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.functions.get(&name) {
                return Some(binding);
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        None
    }

    pub fn lookup_type(&self, name: Symbol) -> Option<&TypeBinding<'input>> {
        let mut idx = self.current_scope;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.types.get(&name) {
                return Some(binding);
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        None
    }

    pub fn lookup_type_by_def_id(&self, def_id: DefId) -> Option<&TypeBinding<'input>> {
        self.type_defs.get(&def_id)
    }

    /// Look up the name of a type by its `DefId`.
    /// Uses the O(1) reverse map populated by `insert_type`,
    /// falling back to `def_id_to_full_path` for path-registered types.
    pub fn type_name_by_def_id(&self, def_id: DefId) -> Option<Symbol> {
        // Fast path: reverse map populated by insert_type.
        if let Some(&name) = self.def_id_to_name.get(&def_id) {
            return Some(name);
        }
        // Fallback: O(1) reverse map populated by register_full_path.
        if let Some(&full_path) = self.def_id_to_full_path.get(&def_id) {
            // Extract the last segment as the simple name.
            let name_str = full_path.as_str();
            if let Some(last) = name_str.rsplit("::").next() {
                return Some(Symbol::intern(last));
            }
            return Some(full_path);
        }
        None
    }

    pub fn lookup_trait(&self, name: Symbol) -> Option<&TraitBinding<'input>> {
        let mut idx = self.current_scope;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.traits.get(&name) {
                return Some(binding);
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        None
    }

    pub fn lookup_trait_by_def_id(&self, def_id: DefId) -> Option<&TraitBinding<'input>> {
        self.trait_defs.get(&def_id)
    }

    /// Look up the name (Symbol) of a trait by its DefId.
    /// Performs a reverse lookup through all scopes' `traits` maps.
    pub fn trait_name_by_def_id(&self, def_id: DefId) -> Option<Symbol> {
        for scope in self.scopes.iter().rev() {
            if let Some((name, _)) = scope
                .traits
                .iter()
                .find(|(_, binding)| binding.def_id == def_id)
            {
                return Some(*name);
            }
        }
        None
    }

    /// Expose the full-path-to-DefId table for multi-segment lookups.
    pub fn full_path_to_def_id(&self) -> &HashMap<Symbol, DefId> {
        &self.full_path_to_def_id
    }

    pub fn lookup_constraint(&self, name: Symbol) -> Option<&ConstraintBinding<'input>> {
        let mut idx = self.current_scope;
        while let Some(scope) = self.scopes.get(idx) {
            if let Some(binding) = scope.constraints.get(&name) {
                return Some(binding);
            }
            if let Some(parent) = scope.parent {
                idx = parent;
            } else {
                break;
            }
        }
        None
    }

    pub fn lookup_type_by_path(&self, path: &[Symbol]) -> Option<DefId> {
        if path.is_empty() {
            return None;
        }
        // For single-segment paths, use scoped lookup directly — the
        // full-path map is reserved for multi-segment qualified paths.
        if path.len() == 1 {
            let binding = self.lookup_type(path[0])?;
            return Some(binding.def_id);
        }
        // Multi-segment path: try the full-path cache first.
        let full = path
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        let full_sym = Symbol::intern(&full);
        if let Some(&id) = self.full_path_to_def_id.get(&full_sym) {
            return Some(id);
        }
        None
    }

    pub fn lookup_trait_by_path(&self, path: &[Symbol]) -> Option<DefId> {
        // Try the full-path lookup first.
        let full = path
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("::");
        let full_sym = Symbol::intern(&full);
        if let Some(&id) = self.full_path_to_def_id.get(&full_sym) {
            // Check if this DefId is actually a trait (by looking it up in trait_defs)
            if self.trait_defs.contains_key(&id) {
                return Some(id);
            }
        }
        if path.len() != 1 {
            return None;
        }
        let binding = self.lookup_trait(path[0])?;
        Some(binding.def_id)
    }

    /// Find all traits that define an associated type with the given name.
    pub fn lookup_traits_by_assoc_type_name(&self, name: Symbol) -> Vec<DefId> {
        self.trait_defs
            .iter()
            .filter(|(_, b)| b.associated_types.iter().any(|(n, _)| *n == name))
            .map(|(id, _)| *id)
            .collect()
    }

    pub fn lookup_field(&self, def_id: DefId, name: Symbol) -> Option<TypeId> {
        let binding = self.type_defs.get(&def_id)?;
        if let TypeKind::Struct = binding.kind {
            binding.fields.iter().find(|f| f.name == name).map(|f| f.ty)
        } else {
            None
        }
    }

    pub fn allocate_def_id(&mut self) -> DefId {
        crate::hir::types::alloc_def_id()
    }

    /// Register a method's OWN DefId under (receiver type DefId, name).
    /// Called once per method by the resolver; the checker and the AST
    /// pre-scan read it back so a method has a single stable identity.
    pub fn insert_method_def_id(&mut self, receiver: DefId, name: Symbol, method: DefId) {
        self.method_def_ids.insert((receiver, name), method);
    }

    pub fn lookup_method_def_id(&self, receiver: DefId, name: Symbol) -> Option<DefId> {
        self.method_def_ids.get(&(receiver, name)).copied()
    }

    pub fn allocate_crate_id(&mut self) -> CrateId {
        CrateId(self.allocate_def_id())
    }

    /// Look up a method by name on a trait bound at a given DefId.
    pub fn lookup_method(&self, def_id: DefId, name: Symbol) -> Option<&FunctionSignature<'input>> {
        if let Some(trait_binding) = self.trait_defs.get(&def_id) {
            trait_binding
                .methods
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, sig)| sig)
        } else {
            None
        }
    }
}

// ── Send/Sync audit ─────────────────────────────────────────────
//
// Compile-time assertions, not tests.  They fail to COMPILE (not to
// run) when a type stops being shareable, which is the whole point:
// `QueryProvider: Sync` (src/hir/query/mod.rs:1511) means every piece
// of compiler state the provider borrows must be `Sync`, or `par_get`
// cannot hand it to rayon.  Keeping them here means the compiler finds
// any regression the moment someone reintroduces an `Rc` / `RefCell`.
#[cfg(all(test, not(feature = "shuttle")))]
mod send_sync_audit {
    use super::*;
    use crate::hir::resolver::ResolutionMap;
    use crate::hir::traits::TraitEnv;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn symbol_table_is_send_sync() {
        assert_send_sync::<SymbolTable<'static>>();
    }

    #[test]
    fn trait_env_is_send_sync() {
        assert_send_sync::<TraitEnv<'static>>();
    }

    #[test]
    fn resolution_map_is_send_sync() {
        assert_send_sync::<ResolutionMap<'static>>();
    }
}
