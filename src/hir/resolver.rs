use crate::ast::visit::replace_ident_in_expr;
use crate::ast::*;
use crate::diagnostics::ErrCode;
use crate::diagnostics::{DiagCtxt, Diagnostic, DiagnosticLevel};
use crate::hir::builtins;
use crate::hir::symbol::*;
use crate::hir::traits::{ImplCandidate, TraitEnv};
use crate::symbol::Symbol;
use regex_syntax;
use smallvec::{SmallVec, smallvec};

/// Recursively search an AST type for a reference to one of `params`
/// (the enum's declared type parameters).  Used to reject GADT `when`
/// constraints whose RIGHT-HAND side references another type parameter
/// of the same enum (`when T == U and U == T` would register a mutual
/// refinement cycle that `resolve_binding_tail` chases until
/// `MAX_CHAIN_DEPTH`).  `exists` variables are NOT in `params`, so
/// `when T == X` (witness stays opaque) is unaffected.
fn find_param_ref_in_type<'input>(
    ty: &Type<'input>,
    params: &[TypeParam<'input>],
) -> Option<Symbol> {
    match ty {
        Type::Path(path, _) if path.len() == 1 => params
            .iter()
            .find(|tp| tp.name == path[0])
            .map(|tp| tp.name),
        Type::Generic(base, args, _) => find_param_ref_in_type(base, params).or_else(|| {
            args.iter().find_map(|arg| match arg {
                GenericArg::Positional(t) | GenericArg::Named(_, t) => {
                    find_param_ref_in_type(t, params)
                }
                GenericArg::NamedConst(_, ac) => find_param_ref_in_expr(ac.value, params),
                GenericArg::Const(_) => None,
            })
        }),
        Type::Tuple(elems, _) => elems.iter().find_map(|e| find_param_ref_in_type(e, params)),
        Type::Slice(elem, _) => find_param_ref_in_type(elem, params),
        Type::Array(elem, _, _) => find_param_ref_in_type(elem, params),
        Type::Reference { inner, .. } => find_param_ref_in_type(inner, params),
        Type::Pointer(inner, _, _) => find_param_ref_in_type(inner, params),
        Type::Function {
            params: ps, ret, ..
        } => ps
            .iter()
            .find_map(|e| find_param_ref_in_type(e, params))
            .or_else(|| find_param_ref_in_type(ret, params)),
        Type::Projection {
            impl_type,
            trait_path,
            ..
        } => find_param_ref_in_type(impl_type, params)
            .or_else(|| find_param_ref_in_type(trait_path, params)),
        Type::DynTrait(bounds, _) => bounds
            .iter()
            .find_map(|e| find_param_ref_in_type(e, params)),
        // Defensive: `Type::Expr` arises from const-generic / array-size
        // positions (`[T; N]`'s `N`).  Unreachable as a `when` RHS via
        // `parse_type`, but a recursive walk keeps E064 complete if a
        // future syntax route reaches here.
        Type::Expr(expr, _) => find_param_ref_in_expr(expr, params),
        // Existential binding: search the base type for same-enum parameter
        // references (e.g. `exists X: T` where `T` is a same-enum param).
        Type::Exists { base, .. } => find_param_ref_in_type(base, params),
        _ => None,
    }
}

/// A GADT `when` RHS is "provably concrete" for the E065 contradiction check
/// when it mentions no `exists` witness (at ANY depth — an opaque witness may
/// equal anything) and every path it references resolves to a non-alias
/// binding (two different alias names may still alias the same type).  Any
/// other shape (forward references, unregistered names, projection/exists
/// forms) is not provable at the resolver stage and must NOT trigger a hard
/// error — a false positive (rejecting valid code) is worse than a missed
/// diagnostic.
fn rhs_is_provably_concrete<'input>(
    ct: &crate::ast::Type,
    exists_params: &[Symbol],
    symbols: &SymbolTable<'input>,
) -> bool {
    match ct {
        crate::ast::Type::Path(p, _) => {
            // A bare single-segment path naming an `exists` witness is opaque.
            if p.len() == 1 && exists_params.iter().any(|ep| ep == &p[0]) {
                return false;
            }
            // The builtin primitives are concrete by construction (they are
            // not symbol-table bindings, so the lookup below would fail).
            if p.len() == 1
                && (p[0].eq_str("Int")
                    || p[0].eq_str("UInt")
                    || p[0].eq_str("Float")
                    || p[0].eq_str("Bool")
                    || p[0].eq_str("Char")
                    || p[0].eq_str("Byte")
                    || p[0].eq_str("USize")
                    // `Range<T>` is a builtin value type — the sentinel ADT a range literal denotes — so it
                    // is concrete by construction; there is no symbol-table binding to look up.
                    || p[0].eq_str("Range"))
            {
                return true;
            }
            // The path must resolve to a concrete (non-alias) binding.
            match symbols
                .lookup_type_by_path(p)
                .and_then(|d| symbols.lookup_type_by_def_id(d))
            {
                Some(b) => !matches!(b.kind, TypeKind::Alias),
                None => false,
            }
        }
        crate::ast::Type::Generic(base, args, _) => {
            rhs_is_provably_concrete(base, exists_params, symbols)
                && args.iter().all(|a| match a {
                    crate::ast::GenericArg::Positional(t) | crate::ast::GenericArg::Named(_, t) => {
                        rhs_is_provably_concrete(t, exists_params, symbols)
                    }
                    crate::ast::GenericArg::Const(ac) => {
                        crate::hir::type_eq::const_expr_is_ground(&ac.value)
                    }
                    crate::ast::GenericArg::NamedConst(_, ac) => {
                        crate::hir::type_eq::const_expr_is_ground(&ac.value)
                    }
                })
        }
        crate::ast::Type::Reference { inner, .. } => {
            rhs_is_provably_concrete(inner, exists_params, symbols)
        }
        crate::ast::Type::Pointer(t, _, _) => rhs_is_provably_concrete(t, exists_params, symbols),
        crate::ast::Type::Slice(t, _) => rhs_is_provably_concrete(t, exists_params, symbols),
        crate::ast::Type::Array(t, size, _) => {
            rhs_is_provably_concrete(t, exists_params, symbols)
                && crate::hir::type_eq::const_expr_is_ground(size)
        }
        crate::ast::Type::Tuple(es, _) => es
            .iter()
            .all(|e| rhs_is_provably_concrete(e, exists_params, symbols)),
        crate::ast::Type::Function { params, ret, .. } => {
            params
                .iter()
                .all(|p| rhs_is_provably_concrete(p, exists_params, symbols))
                && rhs_is_provably_concrete(ret, exists_params, symbols)
        }
        crate::ast::Type::Union(es, _) => es
            .iter()
            .all(|e| rhs_is_provably_concrete(e, exists_params, symbols)),
        crate::ast::Type::Never(_)
        | crate::ast::Type::Literal(..)
        | crate::ast::Type::Regex(..)
        | crate::ast::Type::Error(_) => true,
        // Projection, DynTrait, Exists, WhereShorthand, Expr<'input>: not provably
        // concrete at the resolver stage — be conservative (skip the check).
        _ => false,
    }
}

/// Expression-side counterpart of `find_param_ref_in_type`: recursively
/// search an AST expression for an `Ident` whose name is one of `params`.
/// Used for `Type::Expr` (const-generic / array-size) positions.
fn find_param_ref_in_expr<'input>(
    expr: &Expr<'input>,
    params: &[TypeParam<'input>],
) -> Option<Symbol> {
    match expr {
        Expr::Ident(name, _) => params.iter().find(|tp| tp.name == *name).map(|tp| tp.name),
        Expr::Literal(_, _) => None,
        Expr::TypeAnnotated { expr: inner, .. }
        | Expr::UnaryOp { expr: inner, .. }
        | Expr::Cast { expr: inner, .. } => find_param_ref_in_expr(inner, params),
        Expr::BinaryOp { left, right, .. } => {
            find_param_ref_in_expr(left, params).or_else(|| find_param_ref_in_expr(right, params))
        }
        Expr::Call { callee, args, .. } => find_param_ref_in_expr(callee, params)
            .or_else(|| args.iter().find_map(|a| find_param_ref_in_expr(a, params))),
        Expr::Index { base, index, .. } => {
            find_param_ref_in_expr(base, params).or_else(|| find_param_ref_in_expr(index, params))
        }
        Expr::FieldAccess { base, .. } | Expr::AttrAccess { base, .. } => {
            find_param_ref_in_expr(base, params)
        }
        Expr::Range { start, end, .. } => start
            .as_ref()
            .and_then(|s| find_param_ref_in_expr(s, params))
            .or_else(|| end.as_ref().and_then(|e| find_param_ref_in_expr(e, params))),
        Expr::Tuple(elems, _) | Expr::Array(elems, _) => {
            elems.iter().find_map(|e| find_param_ref_in_expr(e, params))
        }
        Expr::Block(stmts, _) => stmts.iter().find_map(|s| match s {
            Stmt::Expression(e) => find_param_ref_in_expr(e, params),
            // Defensive: `Type::Expr` cannot currently appear as a `when`
            // RHS (`parse_type` does not route through `parse_expr`), so
            // this branch is unreachable today — but if a future grammar
            // change makes it reachable, every statement's expression
            // positions must be traversed or E064's param-reference check
            // silently under-reports.  The arms below keep the traversal
            // complete for the statement kinds that can carry expressions.
            Stmt::VariableDef { value: Some(v), .. } => find_param_ref_in_expr(v, params),
            Stmt::If { cond, .. } => find_param_ref_in_expr(cond, params),
            _ => None,
        }),
        _ => None,
    }
}
use rustc_hash::FxHashMap;

/// Represents the result of partially resolving a multi-segment path
/// (e.g. `Foo::bar::Baz` where only `Foo` is known at resolver time).
#[derive(Debug, Clone)]
pub enum PartialRes {
    /// Fully resolved — all path segments are known.
    Full(Res),
    /// Only the prefix `base` could be resolved; `remaining` segments
    /// must be resolved during type-checking.
    Unresolved { base: Res, remaining: usize },
    /// Resolution encountered an error.
    Err,
}

/// A resolved name/item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Res {
    Def(DefId),
    Type(DefId),
    Module(DefId),
    Primitive,
}

/// Workspace module imports: module alias -> exported item name -> local symbol.
///
/// The workspace linker injects imported declarations into the module program
/// and records qualified names here; resolver/checker map `alias::item` to the
/// injected declaration.  Non-workspace compilation leaves this empty.
pub(crate) type ModuleAliases = FxHashMap<Symbol, FxHashMap<Symbol, Symbol>>;
pub(crate) type HiddenImports = rustc_hash::FxHashSet<Symbol>;

/// Pre-resolved name resolution results, populated by NameResolver and consumed by TypeChecker.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolutionMap<'input> {
    pub type_def_ids: FxHashMap<Symbol, DefId>,
    pub type_bindings: FxHashMap<DefId, TypeBinding<'input>>,
    /// Partial resolution of value paths (multi-segment), keyed by the first segment.
    pub value_resolutions: FxHashMap<Symbol, PartialRes>,
    /// Partial resolution of type paths (multi-segment), keyed by the first segment.
    pub type_resolutions: FxHashMap<Symbol, PartialRes>,
    /// Qualified module imports linked by the workspace driver.
    pub module_aliases: ModuleAliases,
    /// Names imported only through a bare/aliased module import; they are
    /// reachable through the qualified alias but not in the unqualified scope.
    pub hidden_imports: rustc_hash::FxHashSet<Symbol>,
    /// Whether a top-level `main` function was found during resolution.
    pub has_main: bool,
}
use crate::hir::types::*;
use rustc_hash::FxHashMap as HashMap;

pub struct NameResolver<'a, 'src, 'input> {
    ctx: &'a mut TypeContext<'input>,
    symbols: SymbolTable<'input>,
    trait_env: TraitEnv<'input>,
    diagnostics: DiagCtxt<'src>,
    /// The source buffer this resolver's diagnostics may borrow.  Attached
    /// to every source-less diagnostic at the resolution boundary so that
    /// downstream emitters can render snippets without cloning the source.
    source: Option<&'src str>,
    current_scope: usize,
    current_function: Option<DefId>,
    current_type: Option<DefId>,
    import_map: Vec<ImportEntry>,
    local_crate_id: CrateId,
    /// Whether a top-level function named `main` was resolved.
    has_main: bool,
    /// Temporary mapping of type parameter names to GenericParam TypeIds
    /// used when resolving types inside an `impl<T>` block.
    current_impl_type_params: Option<HashMap<Symbol, TypeId>>,
    /// The Adt `TypeId` currently having its variant-payload expansion
    /// registered (re-entrancy guard: resolving a self-referential payload
    /// re-enters `resolve_type_expr` for the same enum — a second
    /// registration attempt would recurse; the guard makes the inner call a
    /// no-op and the outer registration completes the cycle).
    adt_expansion_guard: Option<TypeId>,
    /// The resolved `for_type` of the current `impl` block, used to resolve
    /// `Self` in method bodies and associated type defaults.
    current_impl_for_type: Option<TypeId>,
    /// Pre-resolved name resolutions for the type checker.
    resolution_map: ResolutionMap<'input>,
    /// Current module path for registering full-qualified type paths.
    module_path: Vec<Symbol>,
    /// Layout aliases defined with `layout Name { ... }`.
    layout_aliases: HashMap<Symbol, Vec<Attribute<'input>>>,
    /// `--enable-experimental`: when set, `Int<bits>` / `UInt<bits>`
    /// accept widths up to 128 (SYNTAX.md §Types: "1..64 (up to 128
    /// with `--enable-experimental`)").
    enable_experimental: bool,
    /// The builtin `Drop` trait's DefId — LAZILY resolved on the first
    /// `is_drop` check and cached (the builtin traits may not all be
    /// registered by `register_builtins` at `NameResolver::new` time;
    /// by the first `impl` resolution the symbols are populated).  The
    /// `is_drop` comparison uses this anchor instead of re-querying the
    /// symbol table on every `impl`.
    builtin_drop_def_id: Option<DefId>,
}

struct ImportEntry {
    path: Vec<Symbol>,
    alias: Option<Symbol>,
    items: Option<Vec<Symbol>>,
    span: Span,
}

impl<'a, 'src, 'input: 'a> NameResolver<'a, 'src, 'input> {
    pub fn new(
        ctx: &'a mut TypeContext<'input>,
        local_crate_id: CrateId,
        source: Option<&'src str>,
        enable_experimental: bool,
    ) -> Self {
        let mut symbols = SymbolTable::new(local_crate_id);
        let mut trait_env = TraitEnv::new();
        // Register built-in types (Result, Option, Channel, etc.) so that
        // the resolver can resolve them in type annotations like
        // `fn f() -> Result<(), Int<32>>`.
        builtins::register_builtins(&mut symbols, &mut trait_env, ctx, enable_experimental);
        NameResolver {
            ctx,
            symbols,
            trait_env,
            diagnostics: DiagCtxt::new(),
            source,
            current_scope: 0,
            current_function: None,
            current_type: None,
            import_map: Vec::new(),
            local_crate_id,
            has_main: false,
            current_impl_type_params: None,
            adt_expansion_guard: None,
            current_impl_for_type: None,
            resolution_map: ResolutionMap::default(),
            module_path: Vec::new(),
            layout_aliases: HashMap::default(),
            enable_experimental,
            builtin_drop_def_id: None,
        }
    }

    pub fn set_module_aliases(&mut self, aliases: ModuleAliases) {
        self.resolution_map.module_aliases = aliases;
    }

    pub fn set_hidden_imports(&mut self, hidden: HiddenImports) {
        self.resolution_map.hidden_imports = hidden;
    }

    /// Rewrite `alias::item` (and any trailing path segments) to the injected
    /// local declaration symbol.  Empty map means no workspace linkage.
    fn mapped_module_path(&self, path: &[Symbol]) -> Option<Vec<Symbol>> {
        if path.len() < 2 {
            return None;
        }
        let local = *self
            .resolution_map
            .module_aliases
            .get(&path[0])?
            .get(&path[1])?;
        let mut mapped = Vec::with_capacity(path.len() - 1);
        mapped.push(local);
        mapped.extend_from_slice(&path[2..]);
        Some(mapped)
    }

    pub fn resolve_program(
        &mut self,
        program: &Program<'input, 'src>,
    ) -> (
        SymbolTable<'input>,
        TraitEnv<'input>,
        DiagCtxt<'src>,
        ResolutionMap<'input>,
    ) {
        for item in &program.items {
            self.resolve_item(item);
        }

        let symbols = std::mem::replace(&mut self.symbols, SymbolTable::new(self.local_crate_id));
        let trait_env = std::mem::replace(&mut self.trait_env, TraitEnv::new());
        let mut resolution_map = std::mem::take(&mut self.resolution_map);
        resolution_map.has_main = self.has_main;
        let mut diags = std::mem::take(&mut self.diagnostics);
        if let Some(source) = self.source {
            diags.attach_source(source);
        }

        (symbols, trait_env, diags, resolution_map)
    }

    /// Incremental resolution: processes only `new_items` and merges the
    /// results into the pre-existing `symbols`, `trait_env`, and `resolution_map`
    /// from a previous `resolve_program` call.
    ///
    /// Use this after Phase 2 `generate` expansion, where only newly generated
    /// items need name resolution — the existing declarations are already resolved.
    ///
    /// ⚠️  Generated items are processed in order: if a type alias references
    /// another generated type, the referenced type MUST appear first in `new_items`.
    /// Function bodies are deferred (signature-only resolution), so mutual
    /// function references are safe regardless of order.
    ///
    /// The global DefId allocator (`allocate_def_id`) continues from where the
    /// previous resolution left off, so there is no DefId collision risk.
    pub fn resolve_incremental(
        &mut self,
        new_items: &[Item<'input>],
        existing_symbols: SymbolTable<'input>,
        existing_trait_env: TraitEnv<'input>,
        existing_resolution_map: ResolutionMap<'input>,
    ) -> (
        SymbolTable<'input>,
        TraitEnv<'input>,
        DiagCtxt<'src>,
        ResolutionMap<'input>,
    ) {
        // Restore existing resolution state.
        self.has_main = existing_resolution_map.has_main;
        self.symbols = existing_symbols;
        self.trait_env = existing_trait_env;
        self.resolution_map = existing_resolution_map;
        self.diagnostics = DiagCtxt::new();
        self.current_scope = 0;

        // Only resolve the newly generated items.
        for item in new_items {
            self.resolve_item(item);
        }

        // Take results (same pattern as resolve_program).
        let symbols = std::mem::replace(&mut self.symbols, SymbolTable::new(self.local_crate_id));
        let trait_env = std::mem::replace(&mut self.trait_env, TraitEnv::new());
        let mut resolution_map = std::mem::take(&mut self.resolution_map);
        resolution_map.has_main = self.has_main;
        let mut diags = std::mem::take(&mut self.diagnostics);
        if let Some(source) = self.source {
            diags.attach_source(source);
        }

        (symbols, trait_env, diags, resolution_map)
    }

    fn resolve_item(&mut self, item: &Item<'input>) {
        match item {
            Item::FunctionDef {
                span,
                attributes,
                name,
                params,
                return_type,
                body,
                type_params,
                where_clause,
                is_comptime,
                is_async,
                is_pub,
                contracts,
                ..
            } => {
                let def_id = self.allocate_def_id();

                // Register generic parameters BEFORE collecting the function signature,
                // so that resolve_type_expr can resolve T in `def foo<T>(x: T) -> T`.
                let mut param_map = HashMap::default();
                for (i, tp) in type_params.iter().enumerate() {
                    let ty_id = self.ctx.generic_param(i, tp.name);
                    param_map.insert(tp.name, ty_id);
                }
                self.current_impl_type_params = Some(param_map);

                // Compute the attribute-derived flags BEFORE the mutable
                // `collect_function_signature` call (which holds a `&mut
                // self` borrow through its returned signature).
                let is_pure = self.has_pure_attribute(attributes);
                let is_ieee_contracts = self.has_ieee_contracts_attribute(attributes);
                let hints = self.extract_hints(attributes);

                let sig = self.collect_function_signature(
                    *name,
                    params,
                    return_type.as_ref(),
                    type_params,
                    where_clause.clone(),
                    contracts.to_vec(),
                );
                // Own the signature so the `&mut self` borrow from
                // `collect_function_signature` ends before the root insert
                // below re-borrows `self.symbols`.
                let sig = sig.clone();

                let binding = FunctionBinding {
                    def_id,
                    signature: sig,
                    is_pub: *is_pub,
                    is_comptime: *is_comptime,
                    is_async: *is_async,
                    is_pure,
                    is_ieee_contracts,
                    is_extern: false,
                    hints,
                    contracts: contracts.to_vec(),
                    attributes: attributes.to_vec(),
                };
                // Nested function definitions are resolved via `resolve_stmt`
                // inside an enclosing function's body scope — but the checker
                // patches the return type via `update_function_return_type`
                // starting from the ROOT scope, so nested defs must be
                // registered at the root too (rustc-style item collection).
                // (The resolver's own `current_scope` does NOT control the
                // SymbolTable<'input>'s scope — hence the dedicated root insert.)
                if let Err(diag) = self.symbols.insert_function_at_root(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
                if name.eq_str("main") {
                    self.has_main = true;
                }

                self.enter_scope();
                self.current_function = Some(def_id);

                for param in *params {
                    let ty = if let Some(ty) = &param.ty {
                        self.resolve_type_expr(ty)
                    } else {
                        self.ctx.error()
                    };
                    let binding = VariableBinding {
                        ty,
                        mutable: false,
                        span: param.span,
                        def_id: self.allocate_def_id(),
                        is_pub: false,
                    };
                    if let Err(diag) = self
                        .symbols
                        .insert_variable(param.name, binding, param.span)
                    {
                        self.diagnostics.push(diag);
                    }
                }

                if let Some(body) = body {
                    for stmt in *body {
                        self.resolve_stmt(stmt);
                    }
                }

                self.current_function = None;
                self.current_impl_type_params = None;
                self.exit_scope();
            }
            Item::TypeDef {
                span,
                attributes,
                name,
                params,
                definition,
                is_pub,
                ..
            } => {
                let def_id = self.allocate_def_id();
                // Register type name in the resolution map for the type checker
                self.resolution_map.type_def_ids.insert(*name, def_id);
                let type_params = params.clone();

                // Register generic parameters so that resolve_type_expr can
                // resolve T in `type Option<T> = enum { None, Some(T) }`.
                let mut param_map = HashMap::default();
                for (i, tp) in params.iter().enumerate() {
                    let ty_id = self.ctx.generic_param(i, tp.name);
                    param_map.insert(tp.name, ty_id);
                }
                // Save the previous param map and install the new one.
                let prev_param_map = self.current_impl_type_params.take();
                self.current_impl_type_params = Some(param_map);
                let kind = match definition {
                    TypeDefinition::Struct(_, _) => TypeKind::Struct,
                    TypeDefinition::Enum(_, _, _) => TypeKind::Enum,
                    TypeDefinition::Alias(_, _) => TypeKind::Alias,
                    TypeDefinition::Opaque(_, _) => TypeKind::Opaque,
                    TypeDefinition::TraitDef { .. } => TypeKind::Trait,
                    TypeDefinition::ImplBlock { .. } => TypeKind::Impl,
                    TypeDefinition::Constraint(_) => TypeKind::Constraint,
                };

                let mut fields = Vec::new();
                let mut variants = Vec::new();
                let mut alias_ast = None;
                let invariant = None;
                let mut default_value = None;
                let mut no_default = false;
                let mut missing_match = None;
                let exhaustive = attributes.iter().any(|a| a.name.eq_str("exhaustive"));

                match definition {
                    TypeDefinition::Struct(fields_def, _) => {
                        fields = fields_def
                            .iter()
                            .map(|f| {
                                let field_ty = self.resolve_type_expr(&f.ty);
                                FieldBinding {
                                    name: f.name,
                                    ty: field_ty,
                                    default: f.default.clone(),
                                    span: f.span,
                                }
                            })
                            .collect();
                    }
                    TypeDefinition::Enum(variants_def, mm, modifiers) => {
                        variants = variants_def.to_vec();
                        // The §Copy derivation: a generic enum is Copy iff
                        // EVERY variant payload is Copy (the value holds
                        // one variant) — collect the payloads into the ADT
                        // fields so `adt_is_copy` checks them uniformly.
                        for v in variants_def.iter() {
                            if let Some(p) = &v.payload {
                                // Recursive payloads (`Cons((Int<32>, &mut List))`)
                                // reference the ADT itself, which is not yet in
                                // the symbol table at this point — drop the
                                // "undefined type" diagnostics produced here;
                                // the field's type is then the error type
                                // (conservative for the §Copy derivation).
                                // The type checker RE-VALIDATES the field type
                                // later, so a genuine error (e.g. a misspelled
                                // payload type) is reported there, not lost.
                                let before = self.diagnostics.unreported_len();
                                let pt = self.resolve_type_expr(p);
                                if self.diagnostics.unreported_len() > before {
                                    self.diagnostics.truncate_unreported(before);
                                }
                                fields.push(FieldBinding {
                                    name: v.name,
                                    ty: pt,
                                    default: None,
                                    span: v.span,
                                });
                            }
                        }
                        missing_match = mm.clone();
                        // ── GADT constraint parameter name validation ───
                        // Check that every `when` constraint parameter is a
                        // declared type parameter of this enum, OR an
                        // existentially quantified variable in this variant.
                        for v in &variants {
                            for (pn, ct) in &v.eq_spec {
                                let in_params = params.iter().any(|tp| tp.name == *pn);
                                let in_exists = v.exists_params.iter().any(|ep| ep == pn);
                                if !in_params && !in_exists {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "unknown type parameter `{}` in GADT `when` constraint",
                                            pn,
                                        ))
                                        .with_code_str(ErrCode::E062)
                                        .with_span(*span)
                                        .with_help(
                                            format!(
                                                "`{}` is not a type parameter of this enum \
                                                 or an `exists` variable in this variant; \
                                                 use one of: {}",
                                                pn,
                                                params
                                                    .iter()
                                                    .map(|tp| tp.name.as_str())
                                                    .chain(
                                                        v.exists_params
                                                            .iter()
                                                            .map(|ep| ep.as_str())
                                                    )
                                                    .collect::<Vec<_>>()
                                                    .join(", "),
                                            ),
                                        ),
                                    );
                                }
                                // ── GADT constraint RHS validation ──
                                // The right-hand side of a `when` constraint
                                // must NOT reference another type parameter
                                // of the SAME enum: `when T == U and U == T`
                                // would register a mutual refinement cycle
                                // (A → B, B → A) that `resolve_binding_tail`
                                // would chase until MAX_CHAIN_DEPTH.  An
                                // `exists` variable IS allowed on the RHS
                                // (`when T == X` — the witness stays opaque).
                                if let Some(bad) = find_param_ref_in_type(ct, &params) {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "GADT `when` constraint right-hand side references \
                                             type parameter `{}` of the same enum",
                                            bad,
                                        ))
                                        .with_code_str(ErrCode::E064)
                                        .with_span(ct.span())
                                        .with_help(
                                            "the right-hand side of `when` must be a concrete \
                                             type or an `exists` variable, not another type \
                                             parameter of this enum",
                                        ),
                                    );
                                }
                            }
                            // ── Exists parameter name duplication check ──
                            // An `exists X` variable must not shadow an enum
                            // type parameter name.
                            for ep in &v.exists_params {
                                if params.iter().any(|tp| tp.name == *ep) {
                                    self.diagnostics.push(
                                        Diagnostic::error(format!(
                                            "`exists {}` shadows enum type parameter `{}`",
                                            ep, ep,
                                        ))
                                        .with_code_str(ErrCode::E063)
                                        .with_span(*span)
                                        .with_help(
                                            format!(
                                                "rename the `exists` variable or the type parameter"
                                            ),
                                        ),
                                    );
                                }
                            }
                            // ── GADT constraint satisfiability check (E065) ──
                            // A variant whose `when` constraints force the same
                            // type parameter to two DIFFERENT concrete types
                            // (`when T == Int<32> and T == Bool`) is unsatisfiable:
                            // the variant cannot be constructed at ANY instantiation
                            // — a provable logical contradiction (unlike the
                            // payload/constraint heuristic, which stays a warning).
                            for (i, (pn, ct1)) in v.eq_spec.iter().enumerate() {
                                for (pn2, ct2) in v.eq_spec.iter().skip(i + 1) {
                                    if pn2 != pn {
                                        continue;
                                    }
                                    // Only fire when BOTH RHS are provably concrete:
                                    // an `exists` witness (at ANY depth — the witness
                                    // may equal anything) or an alias path (two names
                                    // may alias the same type) keeps the pair
                                    // satisfiable, so the syntactic inequality is not
                                    // a provable contradiction.
                                    if !rhs_is_provably_concrete(
                                        ct1,
                                        &v.exists_params,
                                        &self.symbols,
                                    ) || !rhs_is_provably_concrete(
                                        ct2,
                                        &v.exists_params,
                                        &self.symbols,
                                    ) {
                                        continue;
                                    }
                                    // Nominal comparison: the RESOLVED top-level
                                    // constructor identity (`Int` and `core::Int`
                                    // are the same type), then the generic args.
                                    // `None` (unresolvable form) is conservative —
                                    // no contradiction asserted.
                                    let differ = match (
                                        crate::hir::type_eq::concrete_ctor_key(
                                            ct1,
                                            &v.exists_params,
                                            &self.symbols,
                                        ),
                                        crate::hir::type_eq::concrete_ctor_key(
                                            ct2,
                                            &v.exists_params,
                                            &self.symbols,
                                        ),
                                    ) {
                                        (Some(k1), Some(k2)) => {
                                            k1 != k2
                                                || !crate::hir::type_eq::type_args_eq_ignoring_spans(
                                                    ct1,
                                                    ct2,
                                                    &v.exists_params,
                                                    &self.symbols,
                                                )
                                        }
                                        _ => false,
                                    };
                                    if differ {
                                        self.diagnostics.push(
                                            Diagnostic::error(format!(
                                                "GADT `when` constraints on `{}` are \
                                                 contradictory ({} vs {}); the variant cannot \
                                                 be constructed at any instantiation",
                                                pn,
                                                ast_type_display(ct1),
                                                ast_type_display(ct2),
                                            ))
                                            .with_code_str(ErrCode::E065)
                                            .with_span(ct2.span())
                                            .with_help(
                                                "the same type parameter is constrained to two \
                                                 different concrete types; make the constraints \
                                                 consistent",
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                        // ── GADT + `with default` prohibition (SYNTAX.md §"Type-level Default Values") ──
                        // Only *generic* GADT enums whose `when` constraints involve
                        // their type parameters (or `exists` variables) cannot have a
                        // default value — a single default cannot satisfy all possible
                        // instantiations.  Non-generic enums whose constraints reference
                        // only global constants are unaffected.
                        let constraints_involve_type_params = !params.is_empty()
                            && variants.iter().any(|v| {
                                v.eq_spec.iter().any(|(pn, _)| {
                                    params.iter().any(|tp| tp.name == *pn)
                                        || v.exists_params.contains(pn)
                                })
                            });
                        if constraints_involve_type_params {
                            for m in modifiers.iter() {
                                if matches!(m, crate::ast::TypeModifier::Default(_)) {
                                    self.diagnostics.push(
                                        Diagnostic::error(
                                            "GADT enum with generic type parameters cannot have a `with default` clause"
                                        )
                                        .with_code_str(ErrCode::E061)
                                        .with_span(*span)
                                        .with_help(
                                            "a GADT enum's type parameters are constrained by `when` clauses, \
                                             so a single default value cannot satisfy all variants"
                                        )
                                        .with_suggestion(
                                            "remove the `with default` clause, or make the enum non-generic"
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    TypeDefinition::Alias(ty, mods) => {
                        alias_ast = Some(ty.clone());
                        for m in mods.iter() {
                            match m {
                                TypeModifier::Default(expr) => default_value = Some(expr.clone()),
                                TypeModifier::NoDefault => no_default = true,
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }

                let mut c_layout = false;
                let mut transparent = false;
                let mut packed = false;
                let mut endian = None;
                let mut bit_order = None;
                let mut align = None;
                let mut pad = None;
                let mut expanded_attrs = attributes.to_vec();
                for attr in attributes.iter() {
                    if attr.name.eq_str("layout") {
                        for arg in &attr.args {
                            if let crate::ast::Expr::Ident(name, _) = arg {
                                if name.eq_str("C") {
                                    c_layout = true;
                                } else if let Some(alias_attrs) = self.layout_aliases.get(&name) {
                                    for alias_attr in alias_attrs {
                                        if !expanded_attrs.iter().any(|a| a.name == alias_attr.name)
                                        {
                                            expanded_attrs.push(alias_attr.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if attr.name.eq_str("transparent") {
                        transparent = true;
                    }
                    if attr.name.eq_str("packed") {
                        packed = true;
                    }
                    if attr.name.eq_str("endian") {
                        match attr.args.first() {
                            Some(crate::ast::Expr::Ident(name, _)) if name.eq_str("little") => {
                                endian = Some(crate::ast::Endianness::Little);
                            }
                            Some(crate::ast::Expr::Ident(name, _)) if name.eq_str("big") => {
                                endian = Some(crate::ast::Endianness::Big);
                            }
                            Some(crate::ast::Expr::Ident(name, _)) => {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "`@endian` expects `little` or `big`, got `{}`",
                                        name
                                    ))
                                    .with_code_str(ErrCode::E061)
                                    .with_span(attr.span)
                                    .with_suggestion("write `@endian(little)` or `@endian(big)`"),
                                );
                            }
                            Some(_) => {
                                self.diagnostics.push(
                                    Diagnostic::error("`@endian` requires an identifier argument (`little` or `big`)")
                                        .with_code_str(ErrCode::E061)
                                        .with_span(attr.span)
                                        .with_suggestion("write `@endian(little)` or `@endian(big)`"),
                                );
                            }
                            None => {
                                self.diagnostics.push(
                                    Diagnostic::error("`@endian` requires an argument")
                                        .with_code_str(ErrCode::E061)
                                        .with_span(attr.span)
                                        .with_suggestion(
                                            "write `@endian(little)` or `@endian(big)`",
                                        ),
                                );
                            }
                        }
                    }
                    if attr.name.eq_str("bit_order") {
                        match attr.args.first() {
                            Some(crate::ast::Expr::Ident(name, _)) if name.eq_str("lsb_to_msb") => {
                                bit_order = Some(crate::ast::BitOrder::LsbToMsb);
                            }
                            Some(crate::ast::Expr::Ident(name, _)) if name.eq_str("msb_to_lsb") => {
                                bit_order = Some(crate::ast::BitOrder::MsbToLsb);
                            }
                            Some(crate::ast::Expr::Ident(name, _)) => {
                                self.diagnostics.push(
                                    Diagnostic::error(format!("`@bit_order` expects `lsb_to_msb` or `msb_to_lsb`, got `{}`", name))
                                        .with_code_str(ErrCode::E061)
                                        .with_span(attr.span)
                                        .with_suggestion("write `@bit_order(lsb_to_msb)` or `@bit_order(msb_to_lsb)`"),
                                );
                            }
                            Some(_) => {
                                self.diagnostics.push(
                                    Diagnostic::error("`@bit_order` requires an identifier argument")
                                        .with_code_str(ErrCode::E061)
                                        .with_span(attr.span)
                                        .with_suggestion("write `@bit_order(lsb_to_msb)` or `@bit_order(msb_to_lsb)`"),
                                );
                            }
                            None => {
                                self.diagnostics.push(
                                    Diagnostic::error("`@bit_order` requires an argument")
                                        .with_code_str(ErrCode::E061)
                                        .with_span(attr.span)
                                        .with_suggestion("write `@bit_order(lsb_to_msb)` or `@bit_order(msb_to_lsb)`"),
                                );
                            }
                        }
                    }
                    if attr.name.eq_str("align") || attr.name.eq_str("pad") {
                        match attr.args.first() {
                            Some(crate::ast::Expr::Literal(crate::ast::Literal::Int(n), _)) => {
                                if attr.name.eq_str("align") {
                                    align = Some(n.to_u64().unwrap_or(0));
                                }
                                if attr.name.eq_str("pad") {
                                    pad = Some(n.to_u64().unwrap_or(0));
                                }
                            }
                            Some(_) => {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "`@{}` requires an integer argument",
                                        attr.name
                                    ))
                                    .with_code_str(ErrCode::E060)
                                    .with_span(attr.span)
                                    .with_suggestion(format!(
                                        "write `@{}(N)` where N is a power of two",
                                        attr.name
                                    )),
                                );
                            }
                            None => {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "`@{}` requires an integer argument",
                                        attr.name
                                    ))
                                    .with_code_str(ErrCode::E060)
                                    .with_span(attr.span)
                                    .with_suggestion(format!("write `@{}(128)`", attr.name)),
                                );
                            }
                        }
                    }
                }

                // Register the ADT definition (struct/enum) — the §Copy
                // derivation (`type_is_copy`) queries the fields.
                if matches!(kind, TypeKind::Struct | TypeKind::Enum) {
                    self.ctx.register_adt(
                        def_id,
                        crate::hir::types::AdtDef {
                            fields: fields.iter().map(|f| f.ty).collect(),
                            field_names: fields.iter().map(|f| f.name).collect(),
                            has_drop: false,
                        },
                    );
                }

                let binding = TypeBinding {
                    def_id,
                    is_pub: *is_pub,
                    params: type_params.to_vec(),
                    kind,
                    span: *span,
                    alias_ast,
                    attributes: attributes.to_vec(),
                    fields,
                    variants,
                    invariant,
                    default_value,
                    no_default,
                    crate_id: self.symbols.local_crate_id,
                    missing_match,
                    exhaustive,
                    c_layout,
                    transparent,
                    expanded_layout_attrs: expanded_attrs,
                    packed,
                    endian,
                    bit_order,
                    align,
                    pad,
                };
                if let Err(diag) = self.symbols.insert_type(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
                // Register the fully-qualified path for multi-segment resolution.
                {
                    let mut full_path = self.module_path.clone();
                    full_path.push(*name);
                    let full = Symbol::intern(
                        &full_path
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join("::"),
                    );
                    self.symbols.register_full_path(full, def_id);
                }
                // Populate the resolution map for the type checker
                if let Some(b) = self.symbols.lookup_type(*name) {
                    self.resolution_map.type_bindings.insert(def_id, b.clone());
                }
                // Restore the previous type param map (if any).
                self.current_impl_type_params = prev_param_map;
            }
            Item::TraitDef {
                span,
                name,
                type_params,
                super_traits,
                where_clause,
                methods,
                associated_types,
                attributes,
                is_pub,
                ..
            } => {
                let def_id = self.allocate_def_id();
                let prev_param_map = self.current_impl_type_params.take();
                let prev_impl_for_type = self.current_impl_for_type;

                // `Self` occupies GenericParam index 0. Trait parameters
                // occupy 1.., matching the argument order used by
                // `Predicate::Trait.args` and `ImplCandidate::trait_args`.
                let self_param = self.ctx.generic_param(0, Symbol::intern("Self"));
                self.current_impl_for_type = Some(self_param);
                let mut param_map = HashMap::default();
                for (i, tp) in type_params.iter().enumerate() {
                    let ty_id = self.ctx.generic_param(i + 1, tp.name);
                    param_map.insert(tp.name, ty_id);
                }
                self.current_impl_type_params = Some(param_map.clone());

                let mut method_bindings = Vec::new();
                for method in methods.iter() {
                    // Method-scoped generic parameters occupy indices after
                    // Self + the trait's own parameters.
                    let mut method_map = param_map.clone();
                    let base = type_params.len() + 1;
                    for (i, tp) in method.type_params.iter().enumerate() {
                        method_map.insert(
                            tp.name,
                            self.ctx.generic_param(base + i, tp.name),
                        );
                    }
                    self.current_impl_type_params = Some(method_map);
                    // Own the signature so the `&mut self` borrow from
                    // `collect_trait_method_signature` ends before the next
                    // loop iteration.
                    let sig = self.collect_trait_method_signature(method).clone();
                    self.current_impl_type_params = Some(param_map.clone());
                    method_bindings.push((method.name, sig));
                }

                // A subtrait's implementations owe whatever the parent declared, so the declaration list is
                // resolved to trait refs (including generic arguments) here rather than left empty.
                let resolved_super_traits: Vec<ResolvedTraitRef> = super_traits
                    .iter()
                    .filter_map(|super_trait| self.resolve_trait_ref_from_type(super_trait))
                    .collect();

                // Resolve bounds on the trait parameters (inline and where
                // clause) into (subject, trait_id, args) triples. The checker
                // substitutes them with each impl's trait arguments and carries
                // them as sub-obligations of matching impls.
                let mut where_bounds: Vec<(TypeId, DefId, Vec<TypeId>)> = Vec::new();
                for (i, tp) in type_params.iter().enumerate() {
                    if tp.bounds.is_empty() {
                        continue;
                    }
                    let subject = self.ctx.generic_param(i + 1, tp.name);
                    for bound in tp.bounds.iter() {
                        if let Some(tr) = self.resolve_trait_ref_from_type(bound) {
                            where_bounds.push((subject, tr.trait_id, tr.args));
                        }
                    }
                }
                if let Some(wc) = where_clause {
                    for pred in wc.predicates.iter() {
                        let subject = self.resolve_type_expr(&pred.ty);
                        for bound in pred.bounds.iter() {
                            if let Some(tr) = self.resolve_trait_ref_from_type(bound) {
                                where_bounds.push((subject, tr.trait_id, tr.args));
                            }
                        }
                    }
                }

                self.current_impl_for_type = prev_impl_for_type;
                self.current_impl_type_params = prev_param_map;

                let default_methods: Vec<crate::hir::symbol::DefaultMethod<'input>> = methods
                    .iter()
                    .filter_map(|method| {
                        method.body.map(|body| crate::hir::symbol::DefaultMethod {
                            name: method.name,
                            type_params: method.type_params.clone(),
                            params: method.params,
                            return_type: method.return_type.clone(),
                            contracts: method.contracts.to_vec(),
                            body,
                        })
                    })
                    .collect();
                let binding = TraitBinding {
                    def_id,
                    is_pub: *is_pub,
                    type_params: type_params.to_vec(),
                    where_bounds,
                    methods: method_bindings,
                    default_methods,
                    associated_types: associated_types
                        .iter()
                        .map(|at| (at.name, at.default.clone()))
                        .collect(),
                    super_traits: resolved_super_traits,
                    span: *span,
                    attributes: attributes.to_vec(),
                    crate_id: self.symbols.local_crate_id,
                };
                if let Err(diag) = self.symbols.insert_trait(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            Item::ImplBlock {
                span,
                attributes,
                trait_path,
                for_type,
                methods,
                associated_types,
                where_clause,
                type_params,
                ..
            } => {
                // Build mapping of type parameter names for this impl block
                let mut param_map = HashMap::default();
                for (i, tp) in type_params.iter().enumerate() {
                    let ty_id = self.ctx.generic_param(i, tp.name);
                    param_map.insert(tp.name, ty_id);
                }
                self.current_impl_type_params = Some(param_map);

                let resolved_for = self.resolve_type_expr(for_type);
                self.current_impl_for_type = Some(resolved_for);
                let resolved_trait = trait_path.as_ref().and_then(|tp| {
                    // Extract the path from the trait type for lookup.
                    match tp {
                        Type::Path(path, _) => self.resolve_trait_path(path),
                        Type::Generic(base, _, _) => match base {
                            Type::Path(path, _) => self.resolve_trait_path(path),
                            _ => {
                                let ty = self.resolve_type_expr(tp);
                                self.ctx.get_def_id_for_type(ty)
                            }
                        },
                        _ => {
                            // For complex trait types (e.g. `Add<Int<32>>`),
                            // resolve as a type expression and get the DefId.
                            let ty = self.resolve_type_expr(tp);
                            self.ctx.get_def_id_for_type(ty)
                        }
                    }
                });

                // The §Copy derivation: an `impl Drop for T` marks the
                // ADT as non-Copy (`type_is_copy` consults `has_drop`).
                if let Some(rt) = &resolved_trait {
                    // The fully precise check: compare the RESOLVED trait
                    // DefId against the builtin `Drop` DefId.  The anchor
                    // is lazily resolved from the resolver's own `symbols`
                    // (the builtin traits are registered into it; NOT the
                    // TypeChecker's `builtin_registry`, which is populated
                    // only AFTER name resolution — the resolver runs
                    // first) and cached — a user-defined trait named
                    // `Drop` has a DIFFERENT DefId and no longer marks
                    // the ADT non-Copy.
                    if self.builtin_drop_def_id.is_none() {
                        self.builtin_drop_def_id = self
                            .symbols
                            .lookup_trait(Symbol::intern("Drop"))
                            .map(|b| b.def_id);
                    }
                    let is_drop = Some(*rt) == self.builtin_drop_def_id;
                    if is_drop {
                        if let crate::hir::types::TypeData::Adt { def_id, .. } =
                            *self.ctx.get(resolved_for)
                        {
                            self.ctx.set_adt_has_drop(def_id);
                        }
                    }
                    let _ = rt;
                }

                self.enter_scope();
                let binding = ImplBinding {
                    def_id: self.allocate_def_id(),
                    methods: methods.to_vec(),
                    span: *span,
                };
                self.symbols.insert_impl(binding, *span);

                // Keep current_impl_type_params active so method body resolution
                // can resolve type parameters like `T` in `impl<T> Foo for Bar { ... }`.
                // It is cleared after the impl block is fully processed.

                let has_auto_deref = attributes.iter().any(|a| a.name.eq_str("auto_deref"));

                // Pre-resolve method param types using the impl's type param mapping,
                // so generic params like `T` are properly substituted in lookup_method.
                // Each method ALSO gets its OWN DefId here — the "assoc item"
                // identity (mirroring rustc's `AssocItem.def_id`) — registered
                // under (receiver type DefId, name) so the AST pre-scan
                // (`collect_function_effects`) and the checker agree on the
                // method's identity even before the impl is registered.
                let receiver_def = self.ctx.get_def_id_for_type(resolved_for);
                let mut resolved_methods = Vec::new();
                let impl_base = type_params.len();
                for method in *methods {
                    let method_def = self.allocate_def_id();
                    if let Some(receiver_def) = receiver_def {
                        self.symbols
                            .insert_method_def_id(receiver_def, method.name, method_def);
                    }
                    // Register method-scoped generics for signature resolution,
                    // then restore the impl-level map for the next method.
                    let saved_map = self.current_impl_type_params.clone();
                    let mut method_map = saved_map.clone().unwrap_or_default();
                    for (i, tp) in method.type_params.iter().enumerate() {
                        method_map.insert(
                            tp.name,
                            self.ctx.generic_param(impl_base + i, tp.name),
                        );
                    }
                    self.current_impl_type_params = Some(method_map);
                    let mut param_tys: SmallVec<[TypeId; 4]> =
                        SmallVec::with_capacity(method.params.len());
                    for p in method.params {
                        if let Some(ref param_ty) = p.ty {
                            let resolved_ty = self.resolve_self_in_type(param_ty, for_type);
                            param_tys.push(self.resolve_type_expr(&resolved_ty));
                        } else {
                            param_tys.push(self.ctx.error());
                        }
                    }
                    let resolved_ret = self.resolve_self_in_type(&method.return_type, for_type);
                    let ret_ty = self.resolve_type_expr(&resolved_ret);
                    self.current_impl_type_params = saved_map;
                    resolved_methods.push(crate::hir::traits::MethodInfo {
                        def_id: method_def,
                        name: method.name,
                        type_params: method.type_params.clone(),
                        method_param_base: impl_base,
                        param_names: method.params.iter().map(|param| param.name).collect(),
                        param_tys,
                        ret_ty,
                        span: method.span,
                        attributes: method.attributes.clone(),
                        contracts: method.contracts.clone(),
                        has_auto_deref,
                    });
                }

                // Resolve associated types from the impl block.
                let mut assoc_tys = Vec::new();
                for at in associated_types.iter() {
                    if let Some(ref default) = at.default {
                        let resolved = self.resolve_type_expr(default);
                        assoc_tys.push((at.name, resolved));
                    }
                }

                if let Some(trait_id) = resolved_trait {
                    let candidate = ImplCandidate {
                        trait_id,
                        for_type: resolved_for,
                        methods: methods.to_vec(),
                        resolved_methods,
                        assoc_tys,
                        has_auto_deref,
                        // context, arity, trait_args, where_clause_bounds are
                        // populated by the checker (checker/mod.rs) which
                        // performs the actual add_impl call.  The resolver
                        // no longer registers impls — it only resolves method
                        // signatures for method lookup.  See the deferral
                        // NOTE below.
                        context: vec![],
                        arity: 0,
                        trait_args: vec![],
                        where_clause_bounds: vec![],
                        span: *span,
                    };
                    // NOTE: Impl registration is deferred to the type checker
                    // (checker/mod.rs).  Registering here AND in the checker
                    // would cause double registration, triggering false
                    // positives in the overlap check.  The candidate is
                    // discarded after resolution.
                    let _ = candidate;
                }

                // Clear impl type params so they don't leak into subsequent statements.
                self.current_impl_type_params = None;
                self.current_impl_for_type = None;

                self.exit_scope();
            }
            Item::Import {
                path,
                items,
                alias,
                span,
            } => {
                self.import_map.push(ImportEntry {
                    path: path.to_vec(),
                    alias: *alias,
                    items: items.map(|i| i.to_vec()),
                    span: *span,
                });
                // Resolve the import path against the symbol table and register
                // the imported symbols in the current scope.
                let resolved_items: Option<Vec<Symbol>> = items.map(|i| i.to_vec());
                let resolved = self.resolve_import_path(path, &resolved_items, alias, *span);
                if let Err(diag) = resolved {
                    self.diagnostics.push(diag);
                }
            }
            Item::Edition(version, span) => match crate::hir::types::Edition::from_str(version) {
                Some(ed) => self.ctx.set_edition(ed),
                None => {
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown edition `{}`", version))
                            .with_code_str(ErrCode::E070)
                            .with_span(*span)
                            .with_suggestion("use a valid edition: `\"2024\"` or `\"2026\"`"),
                    );
                }
            },
            Item::LayoutDef {
                name, attributes, ..
            } => {
                // Register a layout alias so that @layout(AliasName) can be expanded.
                if self.layout_aliases.contains_key(name) {
                    self.diagnostics.push(
                        Diagnostic::error(format!("duplicate layout alias `{}`", name))
                            .with_span(Span::new(FileId::DUMMY, 0, 0)),
                    );
                } else {
                    self.layout_aliases.insert(*name, attributes.to_vec());
                }
            }
            Item::Constraint {
                name,
                params,
                predicates,
                span,
                is_pub,
                ..
            } => {
                // Register type parameters so T resolves in constraint body.
                let mut param_map = HashMap::default();
                for (i, tp) in params.iter().enumerate() {
                    let ty_id = self.ctx.generic_param(i, tp.name);
                    param_map.insert(tp.name, ty_id);
                }
                self.current_impl_type_params = Some(param_map);
                let resolved_predicates: Vec<ConstraintPredicate> = predicates
                    .iter()
                    .map(|p| {
                        let subject = self.resolve_type_expr(&p.ty);
                        let bounds: Vec<TypeId> = p
                            .bounds
                            .iter()
                            .map(|b| {
                                // Before attempting type resolution, check whether this
                                // bound is a trait name — traits are not registered as
                                // types, so resolve_type_expr would produce an error.
                                if let Type::Path(path, _) = b
                                    && path.len() == 1
                                    && let Some(trait_binding) = self.symbols.lookup_trait(path[0])
                                {
                                    return self.ctx.dyn_trait(vec![trait_binding.def_id]);
                                }
                                self.resolve_type_expr(b)
                            })
                            .collect();
                        ConstraintPredicate { subject, bounds }
                    })
                    .collect();
                self.current_impl_type_params = None;
                let binding = ConstraintBinding {
                    is_pub: *is_pub,
                    predicates: resolved_predicates,
                    params: params.to_vec(),
                    span: *span,
                };
                if let Err(diag) = self.symbols.insert_constraint(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            Item::ExternFunction {
                abi,
                name,
                params,
                return_type,
                span,
                attributes,
                is_pub,
                ..
            } => {
                let def_id = self.allocate_def_id();
                // Compute attribute-derived flags BEFORE the mutable
                // `collect_function_signature` call.
                let is_ieee_contracts = self.has_ieee_contracts_attribute(attributes);
                let hints = self.extract_hints(attributes);
                let sig = self.collect_function_signature(
                    *name,
                    params,
                    Some(return_type),
                    &[],
                    None,
                    Vec::new(),
                );
                let binding = FunctionBinding {
                    def_id,
                    signature: sig,
                    is_pub: *is_pub,
                    is_comptime: false,
                    is_async: false,
                    is_pure: false,
                    is_ieee_contracts,
                    is_extern: true,
                    hints,
                    contracts: Vec::new(),
                    attributes: attributes.to_vec(),
                };
                if let Err(diag) = self.symbols.insert_function(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            Item::ComptimeBlock { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Item::Const {
                name,
                ty,
                value,
                span,
                is_pub,
                ..
            } => {
                let ty_id = self.resolve_type_expr(ty);
                let _ = self.resolve_expr(value);
                let binding = VariableBinding {
                    ty: ty_id,
                    mutable: false,
                    span: *span,
                    def_id: self.allocate_def_id(),
                    is_pub: *is_pub,
                };
                if let Err(diag) = self.symbols.insert_variable(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            Item::Static {
                name,
                ty,
                value,
                span,
                is_pub,
                ..
            } => {
                let ty_id = self.resolve_type_expr(ty);
                if let Some(value) = value {
                    let _ = self.resolve_expr(value);
                }
                let binding = VariableBinding {
                    ty: ty_id,
                    mutable: false,
                    span: *span,
                    def_id: self.allocate_def_id(),
                    is_pub: *is_pub,
                };
                if let Err(diag) = self.symbols.insert_variable(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            _ => {
                let stmt_span = item.span();
                self.diagnostics.push(
                    Diagnostic::error(
                        "`set` and `let` statements are not allowed at the top level; only declarations (`def`, `type`, `trait`, `import`, `impl`, `constraint`, `comptime`, `extern`, `edition`) are permitted here",
                    )
                    .with_code_str(ErrCode::E018)
                    .with_span(stmt_span),
                );
            }
        }
    }

    fn resolve_stmt(&mut self, stmt: &Stmt<'input>) {
        match stmt {
            // Items nested in a body (rustc-style: a nested `def`/`type` is
            // registered like a top-level item).  `Item::ComptimeBlock` is
            // resolved by `resolve_item` too — its body statements are
            // resolved in a fresh scope.
            Stmt::Item(item) => self.resolve_item(item),
            Stmt::VariableDef {
                kind,
                mutable,
                name,
                pattern,
                ty,
                value,
                else_branch,
                span,
                type_captures,
                ..
            } => {
                if let Some(name) = name {
                    let ty_id = if let Some(ty) = ty {
                        self.resolve_type_expr(ty)
                    } else {
                        if let Some(value) = value {
                            self.resolve_expr(value).unwrap_or_else(|| self.ctx.error())
                        } else {
                            self.diagnostics.push(
                                Diagnostic::error("cannot infer type without initializer")
                                    .with_span(*span),
                            );
                            self.ctx.error()
                        }
                    };

                    let binding = VariableBinding {
                        ty: ty_id,
                        mutable: *mutable,
                        span: *span,
                        def_id: self.allocate_def_id(),
                        is_pub: false,
                    };
                    // Pre-populate resolution map for the type checker
                    if let Err(diag) = self.symbols.insert_variable(*name, binding, *span) {
                        self.diagnostics.push(diag);
                    }
                }

                // `set auto<T> = expr` — register each capture name as a type
                // in the resolution map so that comptime code can reference it.
                for cap in type_captures.iter() {
                    // Allocate a unique DefId for each capture so that
                    // placeholder bindings don't collide in the type_defs map.
                    let cap_def_id = self.allocate_def_id();
                    let _placeholder = self.ctx.error();
                    self.resolution_map
                        .type_def_ids
                        .insert(cap.name, cap_def_id);
                    // The actual type binding will be updated by the checker
                    // after inferring the expression's type.
                    let binding = TypeBinding {
                        def_id: cap_def_id,
                        is_pub: false,
                        params: vec![],
                        kind: TypeKind::Alias,
                        span: *span,
                        alias_ast: None,
                        attributes: vec![],
                        fields: vec![],
                        variants: vec![],
                        invariant: None,
                        default_value: None,
                        no_default: true,
                        crate_id: self.local_crate_id,
                        missing_match: None,
                        exhaustive: false,
                        c_layout: false,
                        transparent: false,
                        expanded_layout_attrs: vec![],
                        packed: false,
                        endian: None,
                        bit_order: None,
                        align: None,
                        pad: None,
                    };
                    self.symbols.insert_type(cap.name, binding, *span).ok();
                }

                if let Some(pattern) = pattern {
                    self.resolve_pattern(pattern);
                }

                if let Some(else_branch) = else_branch {
                    self.enter_scope();
                    for stmt in *else_branch {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
            }
            Stmt::Expression(expr) => {
                self.resolve_expr(expr);
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.resolve_expr(cond);
                self.enter_scope();
                for stmt in *then_branch {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();

                if let Some(else_branch) = else_branch {
                    self.enter_scope();
                    for stmt in *else_branch {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
            }
            Stmt::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                self.resolve_expr(scrutinee);
                self.resolve_pattern(pattern);
                self.enter_scope();
                for stmt in *then_branch {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();

                if let Some(else_branch) = else_branch {
                    self.enter_scope();
                    for stmt in *else_branch {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
            }
            Stmt::While {
                cond,
                body,
                invariant,
                decreases,
                ..
            } => {
                self.resolve_expr(cond);
                if let Some(inv) = invariant {
                    self.resolve_expr(inv);
                }
                if let Some(dec) = decreases {
                    self.resolve_expr(dec);
                }
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::WhileLet {
                pattern,
                scrutinee,
                body,
                invariant,
                decreases,
                ..
            } => {
                self.resolve_expr(scrutinee);
                self.resolve_pattern(pattern);
                if let Some(inv) = invariant {
                    self.resolve_expr(inv);
                }
                if let Some(dec) = decreases {
                    self.resolve_expr(dec);
                }
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::For {
                pattern,
                iterable,
                body,
                invariant,
                decreases,
                ..
            } => {
                self.resolve_expr(iterable);
                self.resolve_pattern(pattern);
                if let Some(inv) = invariant {
                    self.resolve_expr(inv);
                }
                if let Some(dec) = decreases {
                    self.resolve_expr(dec);
                }
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::Loop { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::Leave { .. } => {}
            Stmt::Continue { .. } => {}
            Stmt::Return { value, .. } => {
                if let Some(value) = value {
                    self.resolve_expr(value);
                }
            }
            Stmt::Assign { target, value, .. } => {
                self.resolve_expr(target.expr());
                self.resolve_expr(value);
            }
            Stmt::ScopeCleanup { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::Unsafe { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::GhostVariableDef { inner, .. } => {
                self.resolve_stmt(inner);
            }
            Stmt::Isolate { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
            }
            Stmt::Trigger { .. } => {}
            _ => {}
        }
    }

    fn resolve_expr(&mut self, expr: &Expr<'input>) -> Option<TypeId> {
        match expr {
            Expr::Literal(lit, _span) => {
                let ty = self.literal_type(lit);
                Some(ty)
            }
            Expr::Ident(name, span) => {
                if let Some(binding) = self.symbols.lookup_variable(*name, *span) {
                    Some(binding.ty)
                } else if !self.resolution_map.hidden_imports.contains(name)
                    && let Some(func) = self.symbols.lookup_function(*name)
                {
                    let sig = func.signature.clone();
                    let ty = self.ctx.function(
                        sig.params.iter().map(|p| p.ty).collect(),
                        sig.return_type.get(),
                    );
                    Some(ty)
                } else if !self.resolution_map.hidden_imports.contains(name)
                    && let Some(_ty_binding) = self.symbols.lookup_type(*name)
                {
                    None
                } else if name.eq_str("result") {
                    // `result` in `ensures` clauses is resolved by the checker.
                    None
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(format!("undefined name: {}", name)).with_span(*span),
                    );
                    Some(self.ctx.error())
                }
            }
            Expr::TypeAnnotated { expr, ty, .. } => {
                let _ = self.resolve_type_expr(ty);
                self.resolve_expr(expr)
            }
            Expr::BinaryOp { left, right, .. } => {
                self.resolve_expr(left);
                self.resolve_expr(right);
                None
            }
            Expr::UnaryOp { expr, .. } => {
                self.resolve_expr(expr);
                None
            }
            Expr::Call { callee, args, .. } => {
                self.resolve_expr(callee);
                for arg in *args {
                    self.resolve_expr(arg);
                }
                None
            }
            Expr::Index { base, index, .. } => {
                self.resolve_expr(base);
                self.resolve_expr(index);
                None
            }
            Expr::FieldAccess { base, .. } => {
                self.resolve_expr(base);
                None
            }
            Expr::AttrAccess { base, .. } => {
                self.resolve_expr(base);
                None
            }
            Expr::Cast { expr, ty, .. } => {
                self.resolve_expr(expr);
                let _ = self.resolve_type_expr(ty);
                None
            }
            Expr::Range { start, end, .. } => {
                if let Some(start) = start {
                    self.resolve_expr(start);
                }
                if let Some(end) = end {
                    self.resolve_expr(end);
                }
                None
            }
            Expr::StructLit { path, args, fields, .. } => {
                for arg in *args {
                    match arg {
                        GenericArg::Positional(ty) | GenericArg::Named(_, ty) => {
                            self.resolve_type_expr(ty);
                        }
                        GenericArg::Const(ac) => {
                            self.resolve_expr(ac.value);
                        }
                        GenericArg::NamedConst(_, ac) => {
                            self.resolve_expr(ac.value);
                        }
                    }
                }
                let def_id = self.resolve_type_path(path);
                for (_, value) in *fields {
                    self.resolve_expr(value);
                }
                if let Some(def_id) = def_id
                    && let Some(binding) = self.symbols.lookup_type_by_def_id(def_id)
                    && binding.kind == TypeKind::Struct
                {
                    return Some(self.ctx.struct_ty(def_id, smallvec![]));
                }
                None
            }
            Expr::EnumLit {
                path,
                variant,
                payload,
                ..
            } => {
                if let Some(payload) = payload {
                    self.resolve_expr(payload);
                }
                if let Some(def_id) = self.resolve_type_path(path)
                    && let Some(binding) = self.symbols.lookup_type_by_def_id(def_id)
                    && binding.kind == TypeKind::Enum
                {
                    return Some(self.ctx.enum_ty(def_id, smallvec![]));
                }
                None
            }
            Expr::Move(expr, ..) => {
                self.resolve_expr(expr);
                None
            }
            Expr::Tuple(exprs, ..) => {
                let mut elems: SmallVec<[TypeId; 4]> = SmallVec::new();
                for e in *exprs {
                    if let Some(ty) = self.resolve_expr(e) {
                        elems.push(ty);
                    } else {
                        elems.push(self.ctx.error());
                    }
                }
                Some(self.ctx.tuple(elems))
            }
            Expr::Array(exprs, ..) => {
                let mut elem_ty = None;
                for e in *exprs {
                    if let Some(ty) = self.resolve_expr(e)
                        && elem_ty.is_none()
                    {
                        elem_ty = Some(ty);
                    }
                }
                Some(
                    self.ctx
                        .array(elem_ty.unwrap_or(self.ctx.error()), exprs.len() as u64),
                )
            }
            Expr::Closure {
                params,
                return_type,
                body,
                ..
            } => {
                self.enter_scope();
                for param in *params {
                    let ty = if let Some(ty) = &param.ty {
                        self.resolve_type_expr(ty)
                    } else {
                        self.ctx.error()
                    };
                    let binding = VariableBinding {
                        ty,
                        mutable: false,
                        span: param.span,
                        def_id: self.allocate_def_id(),
                        is_pub: false,
                    };
                    if let Err(diag) = self
                        .symbols
                        .insert_variable(param.name, binding, param.span)
                    {
                        self.diagnostics.push(diag);
                    }
                }
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();

                let ret_ty = if let Some(ret) = return_type {
                    self.resolve_type_expr(ret)
                } else {
                    self.ctx.unit()
                };
                let param_tys: SmallVec<[TypeId; 4]> = params
                    .iter()
                    .map(|p| {
                        if let Some(ty) = &p.ty {
                            self.resolve_type_expr(ty)
                        } else {
                            self.ctx.error()
                        }
                    })
                    .collect();
                Some(self.ctx.function(param_tys, ret_ty))
            }
            Expr::Try { expr, .. } => {
                self.resolve_expr(expr);
                None
            }
            Expr::UnsafeBlock { body, .. } => {
                self.enter_scope();
                for stmt in *body {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();
                Some(self.ctx.unit())
            }
            Expr::Catch { expr, branches, .. } => {
                self.resolve_expr(expr);
                for branch in *branches {
                    self.resolve_pattern(&branch.pattern);
                    if let Some(bind) = &branch.bind {
                        let binding = VariableBinding {
                            ty: self.ctx.error(),
                            mutable: false,
                            span: branch.span,
                            def_id: self.allocate_def_id(),
                            is_pub: false,
                        };
                        if let Err(diag) = self.symbols.insert_variable(*bind, binding, branch.span)
                        {
                            self.diagnostics.push(diag);
                        }
                    }
                    self.enter_scope();
                    for stmt in branch.body {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
                None
            }
            Expr::LeaveWith { expr, .. } => {
                self.resolve_expr(expr);
                Some(self.ctx.never())
            }
            Expr::Await { expr, .. } => {
                self.resolve_expr(expr);
                None
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.resolve_expr(cond);
                self.enter_scope();
                for stmt in *then_branch {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();

                if let Some(else_branch) = else_branch {
                    self.enter_scope();
                    for stmt in *else_branch {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
                None
            }
            Expr::IfLet {
                pattern,
                scrutinee,
                then_branch,
                else_branch,
                ..
            } => {
                self.resolve_expr(scrutinee);
                self.resolve_pattern(pattern);
                self.enter_scope();
                for stmt in *then_branch {
                    self.resolve_stmt(stmt);
                }
                self.exit_scope();

                if let Some(else_branch) = else_branch {
                    self.enter_scope();
                    for stmt in *else_branch {
                        self.resolve_stmt(stmt);
                    }
                    self.exit_scope();
                }
                None
            }
            Expr::Match {
                scrutinee, arms, ..
            } => {
                self.resolve_expr(scrutinee);
                for arm in *arms {
                    self.resolve_pattern(&arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.resolve_expr(guard);
                    }
                    self.resolve_expr(&arm.body);
                }
                None
            }
            Expr::Block(stmts, ..) => {
                self.enter_scope();
                let mut last_ty = None;
                for stmt in *stmts {
                    if let Stmt::Expression(expr) = stmt {
                        last_ty = self.resolve_expr(expr);
                    } else {
                        self.resolve_stmt(stmt);
                    }
                }
                self.exit_scope();
                last_ty
            }
            Expr::Quantified { range, body, .. } => {
                self.resolve_expr(range);
                self.resolve_expr(body);
                Some(self.ctx.error())
            }
            Expr::PolyBox { expr, .. } => {
                self.resolve_expr(expr);
                Some(self.ctx.error())
            }
            Expr::PolyUnbox { expr, .. } => {
                self.resolve_expr(expr);
                Some(self.ctx.error())
            }
            Expr::Old(expr, _) => {
                self.resolve_expr(expr);
                None
            }
            Expr::Path(path, _) => {
                if self.mapped_module_path(path).is_some() {
                    return Some(self.ctx.error());
                }
                self.diagnostics.push(
                    Diagnostic::error(format!(
                        "unresolved path: {}",
                        path.iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join("::")
                    ))
                    .with_span(Span::new(FileId::DUMMY, 0, 0)),
                );
                Some(self.ctx.error())
            }
            Expr::GenericPath(_, args, _) => {
                for arg in *args {
                    match arg {
                        GenericArg::Positional(ty) | GenericArg::Named(_, ty) => {
                            self.resolve_type_expr(ty);
                        }
                        GenericArg::Const(ac) => {
                            self.resolve_expr(ac.value);
                        }
                        GenericArg::NamedConst(_, ac) => {
                            self.resolve_expr(ac.value);
                        }
                    }
                }
                Some(self.ctx.error())
            }
            Expr::Error(..) => Some(self.ctx.error()),
            Expr::TypeInfo(ty, _) => {
                // @typeInfo!(Type) — resolve the type argument, return Unit.
                self.resolve_type_expr(ty);
                Some(self.ctx.unit())
            }
            Expr::LayoutOf(ty, _) => {
                // layout_of!(Type) — resolve the type argument, return error type
                // as a placeholder (the actual LayoutDescriptor is computed at
                // comptime, but the type system cannot determine it here).
                self.resolve_type_expr(ty);
                Some(self.ctx.error())
            }
            Expr::CompileError(msg, span) => {
                // @compile_error!("msg") — emit an error and continue (deferred to checker).
                Some(self.ctx.error())
            }
            Expr::Task { body, .. } => {
                for s in *body {
                    self.resolve_stmt(s);
                }
                Some(self.ctx.unit())
            }
        }
    }

    fn resolve_pattern(&mut self, pattern: &Pattern<'input>) {
        match pattern {
            Pattern::Wildcard(..) => {}
            Pattern::Ident(name, span) => {
                let binding = VariableBinding {
                    ty: self.ctx.error(),
                    mutable: false,
                    span: *span,
                    def_id: self.allocate_def_id(),
                    is_pub: false,
                };
                if let Err(diag) = self.symbols.insert_variable(*name, binding, *span) {
                    self.diagnostics.push(diag);
                }
            }
            Pattern::Literal(expr, ..) => {
                self.resolve_expr(expr);
            }
            Pattern::Tuple(patterns, ..) => {
                for p in *patterns {
                    self.resolve_pattern(p);
                }
            }
            Pattern::Struct { fields, .. } => {
                for (_, p) in *fields {
                    self.resolve_pattern(p);
                }
            }
            Pattern::Enum { inner, .. } => {
                if let Some(inner) = inner {
                    self.resolve_pattern(inner);
                }
            }
            Pattern::Annotated { inner, ty, .. } => {
                self.resolve_pattern(inner);
                self.resolve_type_expr(ty);
            }
            Pattern::Or(patterns, ..) => {
                for p in *patterns {
                    self.resolve_pattern(p);
                }
            }
            Pattern::Slice(before, slice, after, ..) => {
                for p in *before {
                    self.resolve_pattern(p);
                }
                if let Some(slice) = slice {
                    self.resolve_pattern(slice);
                }
                for p in *after {
                    self.resolve_pattern(p);
                }
            }
            Pattern::Error(..) => {}
        }
    }

    /// Register the κ variant-payload expansion for the enum
    /// instantiation `(def_id, args)` if not yet registered (see
    /// `TypeContext::adt_expansions`).
    ///
    /// The payload ASTs are resolved with the enum's own type parameters
    /// temporarily bound to the instantiation's arguments (installed into
    /// `current_impl_type_params`), so a self-referential payload
    /// (`List<T>` in `type List<T> = enum { Cons(T, List<T>), Nil }`)
    /// resolves to the very same Adt `TypeId` — producing the back-edge
    /// that the κ graph solver (`kappa.rs`) classifies by cycle variance.
    ///
    /// Fail-closed boundaries (no registration, the pre-expansion behavior):
    /// - existential variants (payloads need fresh skolems per use site),
    /// - payload resolution pushing any diagnostic (genuine error — the
    ///   diagnostics are truncated and the registration is skipped),
    /// - re-entrant self-reference (the guard: the outer registration
    ///   completes first and covers the cycle).
    ///
    /// Called from the two enum `Path` resolution branches below; the
    /// re-entrancy guard makes payload-driven re-entry a no-op.
    fn register_adt_expansion(&mut self, def_id: DefId, args: &SmallVec<[TypeId; 4]>) {
        if self.adt_expansion_guard.is_some() {
            return; // re-entrant: the outer call covers this instantiation
        }
        let adt_ty = self.ctx.enum_ty(def_id, args.clone());
        if self.ctx.adt_expansion_known(adt_ty) {
            return;
        }
        let binding = match self.symbols.lookup_type_by_def_id(def_id).cloned() {
            Some(b) => b,
            None => return,
        };
        if !matches!(binding.kind, TypeKind::Enum) {
            return;
        }
        // Existential variants: payloads reference `exists` parameters that
        // need fresh skolems at every use site — not expressible as one
        // static expansion.  Skip (fail-closed).
        if binding.variants.iter().any(|v| !v.exists_params.is_empty()) {
            return;
        }
        self.adt_expansion_guard = Some(adt_ty);
        // Bind the enum's type parameters to the instantiation's args.
        let mut param_map = HashMap::default();
        for (i, tp) in binding.params.iter().enumerate() {
            if let Some(&arg) = args.get(i) {
                param_map.insert(tp.name, arg);
            }
        }
        let prev = self.current_impl_type_params.take();
        self.current_impl_type_params = Some(param_map);
        let mut payloads: Vec<TypeId> = Vec::with_capacity(binding.variants.len());
        let mut ok = true;
        for v in &binding.variants {
            let pt = match &v.payload {
                None => self.ctx.unit(),
                Some(p) => {
                    let before = self.diagnostics.unreported_len();
                    let pt = self.resolve_type_expr(p);
                    // A payload referencing an undefined type (genuine
                    // error) truncates its diagnostic and skips the whole
                    // registration.
                    if self.diagnostics.unreported_len() > before {
                        self.diagnostics.truncate_unreported(before);
                        ok = false;
                        break;
                    }
                    pt
                }
            };
            payloads.push(pt);
        }
        self.current_impl_type_params = prev;
        self.adt_expansion_guard = None;
        if !ok {
            return;
        }
        self.ctx.register_adt_expansion(adt_ty, payloads);
    }

    fn resolve_type_expr(&mut self, ty: &Type<'input>) -> TypeId {
        // Stage 4: a `dyn Trait` anywhere in the unit breaks parametricity
        // (runtime type reification distinguishes instantiations).  The
        // resolver is the single-threaded, UNIT-LEVEL chokepoint: the
        // parallel checker pass gives each rayon worker its own
        // `TypeContext`, so a hook that fires only on a worker's context
        // under-approximates the unit-wide guarantee.  Setting the gate
        // here — on the unit's context, which every worker is forked
        // from — is the authoritative site.  (The checker's FnCtxt
        // DynTrait hook remains as defense-in-depth for worker-local
        // queries.)  Nested positions are covered: this method recurses
        // into all type sub-expressions.
        if let Type::DynTrait(..) = ty {
            self.ctx.parametricity.break_parametricity();
        }
        match ty {
            Type::Path(path, span) => {
                // Check if this name refers to `Self` in an impl block.
                if path.len() == 1
                    && path[0].eq_str("Self")
                    && let Some(self_ty) = self.current_impl_for_type
                {
                    return self_ty;
                }
                // Check if this name refers to an impl type parameter (e.g. `T` in `impl<T>`)
                if path.len() == 1
                    && let Some(ref param_map) = self.current_impl_type_params
                    && let Some(&ty_id) = param_map.get(&path[0])
                {
                    return ty_id;
                }
                if let Some(def_id) = self.resolve_type_path(path) {
                    let alias = self
                        .symbols
                        .lookup_type_by_def_id(def_id)
                        .and_then(|b| b.alias_ast.clone());
                    if let Some(alias) = alias {
                        self.resolve_type_expr(&alias)
                    } else if let Some(binding) = self.symbols.lookup_type_by_def_id(def_id) {
                        match binding.kind {
                            TypeKind::Struct => self.ctx.struct_ty(def_id, smallvec![]),
                            TypeKind::Enum => {
                                let args: SmallVec<[TypeId; 4]> = smallvec![];
                                let ty = self.ctx.enum_ty(def_id, args.clone());
                                self.register_adt_expansion(def_id, &args);
                                ty
                            }
                            _ => self.ctx.error(),
                        }
                    } else {
                        self.ctx.error()
                    }
                } else {
                    // Check for built-in types
                    let name = path[0];
                    if name.eq_str("Bool") {
                        self.ctx.bool()
                    } else if name.eq_str("Char") {
                        self.ctx.char()
                    } else if name.eq_str("Byte") {
                        self.ctx.byte()
                    } else if name.eq_str("USize") || name.eq_str("usize") {
                        // SYNTAX.md §Platform Word Type spells the builtin `usize`; `USize` is the
                        // canonicalised spelling the resolver used to accept on its own, and both must
                        // name the platform word type so `const N: usize` has a value type.
                        self.ctx.usize()
                    } else if name.eq_str("Unit") {
                        self.diagnostics.push(
                            Diagnostic::error("use `()` instead of `Unit`")
                                .with_code_str(ErrCode::E031)
                                .with_help(
                                    "Posita uses `()` (empty tuple) to express the unit type",
                                )
                                .with_suggestion("replace `Unit` with `()`"),
                        );
                        self.ctx.error()
                    } else if name.eq_str("Never") {
                        self.ctx.never()
                    } else if name.eq_str("Int")
                        || name.eq_str("UInt")
                        || name.eq_str("Float")
                        || name.eq_str("Rational")
                    {
                        // These require type arguments; handled in Type::Generic
                        self.ctx.error()
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "undefined type: {}",
                                path.iter()
                                    .map(|s| s.as_str())
                                    .collect::<Vec<_>>()
                                    .join("::")
                            ))
                            .with_span(*span),
                        );
                        self.ctx.error()
                    }
                }
            }
            Type::Generic(base, args, span) => {
                // Handle generic built-in types (Int, UInt, Float) by matching base path
                if let Type::Path(path, _) = base
                    && path.len() == 1
                {
                    if path[0].eq_str("Int") {
                        return match self.resolve_int_width(args.get(0)) {
                            Some(bits) => self.ctx.int(bits, true),
                            None => self.ctx.error(),
                        };
                    } else if path[0].eq_str("Range") {
                        let elem = match args.first() {
                            Some(crate::ast::GenericArg::Positional(elem))
                            | Some(crate::ast::GenericArg::Named(_, elem)) => elem,
                            _ => {
                                self.diagnostics.push(
                                    Diagnostic::error("`Range<T>` needs one type argument")
                                        .with_span(*span),
                                );
                                return self.ctx.error();
                            }
                        };
                        let elem = self.resolve_type_expr(elem);
                        return self.ctx.alloc(crate::hir::types::TypeData::Adt {
                            kind: crate::hir::types::AdtKind::Struct,
                            def_id: crate::hir::types::DefId::SENTINEL_RANGE,
                            args: smallvec::smallvec![elem],
                            lifetimes: Default::default(),
                        });
                    } else if path[0].eq_str("UInt") {
                        return match self.resolve_int_width(args.get(0)) {
                            Some(bits) => self.ctx.int(bits, false),
                            None => self.ctx.error(),
                        };
                    } else if path[0].eq_str("Float") {
                        let bits = self
                            .extract_int_from_type(args[0].ty().as_ref())
                            .unwrap_or(64);
                        return self.ctx.float(bits);
                    } else if path[0].eq_str("Rational") {
                        let p = self
                            .extract_int_from_type(args[0].ty().as_ref())
                            .unwrap_or(16);
                        let q = self
                            .extract_int_from_type(args[1].ty().as_ref())
                            .unwrap_or(16);
                        return self.ctx.rational(p as u8, q as u8);
                    } else if path[0].eq_str("Ptr") {
                        let mut size = self.ctx.usize();
                        let mut pointee = self.ctx.error();
                        let mut mutable = false;
                        let mut positional = 0usize;
                        for arg in args.iter() {
                            match arg {
                                crate::ast::GenericArg::Named(name, ty)
                                    if name.eq_str("size") =>
                                {
                                    size = self.resolve_type_expr(ty);
                                }
                                crate::ast::GenericArg::Named(name, ty)
                                    if name.eq_str("pointee") =>
                                {
                                    pointee = self.resolve_type_expr(ty);
                                }
                                crate::ast::GenericArg::Named(name, ty)
                                    if name.eq_str("mutability") =>
                                {
                                    if let Type::Path(parts, _) = ty {
                                        mutable = parts
                                            .first()
                                            .is_some_and(|p| p.eq_str("mut"));
                                    }
                                }
                                crate::ast::GenericArg::Positional(ty) => {
                                    match positional {
                                        0 => size = self.resolve_type_expr(ty),
                                        1 => pointee = self.resolve_type_expr(ty),
                                        _ => {}
                                    }
                                    positional += 1;
                                }
                                _ => {}
                            }
                        }
                        return if mutable {
                            self.ctx.ptr_mut(size, pointee)
                        } else {
                            self.ctx.ptr(size, pointee)
                        };
                    } else if path[0].eq_str("USize") {
                        return self.ctx.usize();
                    }
                }
                let base_ty = self.resolve_type_expr(base);
                if let Some(def_id) = self.ctx.get_def_id_for_type(base_ty) {
                    let binding = self.symbols.lookup_type_by_def_id(def_id).cloned();
                    if let Some(binding) = binding {
                        let mut arg_tys: SmallVec<[TypeId; 4]> = SmallVec::new();
                        let mut lifetime_args: SmallVec<[Option<Symbol>; 2]> = SmallVec::new();
                        for arg in args.iter() {
                            let is_lifetime = matches!(
                                arg,
                                crate::ast::GenericArg::Positional(Type::Path(parts, _))
                                    if parts.len() == 1
                                        && parts[0].as_str().starts_with('\'')
                            );
                            if is_lifetime {
                                let crate::ast::GenericArg::Positional(Type::Path(parts, _)) =
                                    arg
                                else {
                                    unreachable!()
                                };
                                let raw = parts[0].as_str();
                                let name = raw.strip_prefix('\'').unwrap_or(raw);
                                lifetime_args.push(Some(Symbol::intern(name)));
                            } else {
                                arg_tys.push(self.resolve_type_expr(arg.ty().as_ref()));
                            }
                        }
                        let lifetime_param_count = binding
                            .params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, crate::ast::TypeParamKind::Lifetime)
                            })
                            .count();
                        let lifetimes: SmallVec<[Option<Symbol>; 2]> = if lifetime_args.is_empty()
                        {
                            if lifetime_param_count == 0 {
                                Default::default()
                            } else {
                                let mut lifetimes: SmallVec<[Option<Symbol>; 2]> =
                                    SmallVec::new();
                                for _ in 0..lifetime_param_count {
                                    lifetimes
                                        .push(Some(self.ctx.fresh_lifetime_symbol()));
                                }
                                lifetimes
                            }
                        } else {
                            lifetime_args
                        };
                        match binding.kind {
                            TypeKind::Struct => self
                                .ctx
                                .struct_ty_with_lifetimes(def_id, arg_tys, lifetimes),
                            TypeKind::Enum => {
                                let ty = self
                                    .ctx
                                    .enum_ty_with_lifetimes(def_id, arg_tys.clone(), lifetimes);
                                self.register_adt_expansion(def_id, &arg_tys);
                                ty
                            }
                            _ => {
                                self.diagnostics.push(
                                    Diagnostic::error("generic type arguments on non-generic type")
                                        .with_span(*span),
                                );
                                self.ctx.error()
                            }
                        }
                    } else {
                        self.diagnostics
                            .push(Diagnostic::error("type definition not found").with_span(*span));
                        self.ctx.error()
                    }
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("expected a path type for generic base").with_span(*span),
                    );
                    self.ctx.error()
                }
            }
            Type::Reference {
                inner: ty,
                mutable,
                lifetime,
                ..
            } => {
                let inner = self.resolve_type_expr(ty);
                // Keep the explicit lifetime annotation (`&'a T`) in the
                // resolved type for the region solver.
                self.ctx.reference_with_lifetime(inner, *mutable, *lifetime)
            }
            Type::Pointer(ty, mutable, ..) => {
                let inner = self.resolve_type_expr(ty);
                if *mutable {
                    self.ctx.pointer_mut(inner)
                } else {
                    self.ctx.pointer(inner)
                }
            }
            Type::Slice(ty, ..) => {
                let inner = self.resolve_type_expr(ty);
                self.ctx.slice(inner)
            }
            Type::Array(ty, size, span) => {
                let inner = self.resolve_type_expr(ty);
                if let Expr::Literal(Literal::Int(size_val), _) = size {
                    self.ctx.array(inner, size_val.to_u64().unwrap_or(0))
                } else if let Expr::Ident(name, _) = size {
                    // A named length: rustc's unevaluated `Const`. It is usually a `const` parameter, and
                    // the unit-level resolver cannot know whether the name is one — the type checker does,
                    // and it rejects a name that is not a `const` parameter at its own resolution site.
                    // Recording the name keeps `[T; N]` a usable type in signatures instead of an error.
                    self.ctx.array_symbolic(inner, *name)
                } else {
                    self.diagnostics.push(
                        Diagnostic::error("array size must be a compile-time constant integer")
                            .with_span(*span),
                    );
                    self.ctx.error()
                }
            }
            Type::Tuple(tys, ..) => {
                let elems: SmallVec<[TypeId; 4]> =
                    tys.iter().map(|t| self.resolve_type_expr(t)).collect();
                self.ctx.tuple(elems)
            }
            Type::Function { params, ret, .. } => {
                let param_tys = params.iter().map(|p| self.resolve_type_expr(p)).collect();
                let ret_ty = self.resolve_type_expr(ret);
                self.ctx.function(param_tys, ret_ty)
            }
            Type::Forall { lifetime, body, .. } => {
                // Higher-ranked type `for<'a> T`: the lifetime is
                // universally quantified — allocate a fresh binder index
                // (the checker skolemizes it at the call site).
                let body_ty = self.resolve_type_expr(body);
                self.ctx
                    .forall(self.ctx.fresh_param_index(), *lifetime, body_ty)
            }
            Type::Projection {
                impl_type,
                trait_path,
                assoc_name: name,
                span: _,
            } => {
                let impl_ty = self.resolve_type_expr(impl_type);
                let Some(trait_ref) = self.resolve_trait_ref_from_type(trait_path) else {
                    return self.ctx.error();
                };
                self.ctx
                    .associated_type(trait_ref.trait_id, *name, impl_ty, trait_ref.args)
            }
            Type::DynTrait(traits, ..) => {
                let trait_ids: Vec<DefId> = traits
                    .iter()
                    .filter_map(|t| {
                        if let Type::Path(path, _) = t {
                            self.resolve_type_path(path)
                        } else {
                            None
                        }
                    })
                    .collect();
                self.ctx.dyn_trait(trait_ids)
            }
            Type::Exists {
                name,
                base,
                invariant,
                ..
            } => {
                let base_ty = self.resolve_type_expr(base);
                self.ctx.exists(
                    self.ctx.fresh_param_index(),
                    *name,
                    base_ty,
                    (*invariant).clone(),
                )
            }
            Type::WhereShorthand {
                base,
                invariant,
                span,
            } => {
                // Desugar `type T = Base where value > 0` into `exists _where_N: Base invariant _where_N > 0`.
                let name = Symbol::intern(&format!("_where_{}", span.start));
                let arena = self
                    .ctx
                    .arena
                    .expect("arena required for the where-invariant desugar");
                let inv = replace_ident_in_expr(arena, &invariant, Symbol::intern("value"), name);
                let base_ty = self.resolve_type_expr(base);
                self.ctx
                    .exists(self.ctx.fresh_param_index(), name, base_ty, (*inv).clone())
            }
            Type::Literal(expr, ..) => self.resolve_expr(expr).unwrap_or(self.ctx.error()),
            Type::Never(..) => self.ctx.never(),
            Type::Union(tys, ..) => self.ctx.error(),
            Type::Error(..) => self.ctx.error(),
            Type::Expr(expr, ..) => self.resolve_expr(expr).unwrap_or(self.ctx.error()),
            Type::Regex(pattern, _) => {
                // Pattern<'input> validated by the parser at parse time.  `Type::Regex` is
                // only constructed by the parser — there is no macro expansion or
                // deserialization path that produces `ast::Type::Regex` nodes.
                // The `debug_assert!` below is a safety net for debug builds only.
                debug_assert!(
                    regex_syntax::parse(pattern).is_ok(),
                    "Regex pattern should have been validated at parse time: {}",
                    pattern,
                );
                self.ctx.regex(Symbol::intern(pattern))
            }
        }
    }

    fn resolve_type_path(&mut self, path: &[Symbol]) -> Option<DefId> {
        if path.is_empty() {
            return None;
        }
        if let Some(mapped) = self.mapped_module_path(path) {
            return self.symbols.lookup_type_by_path(&mapped);
        }
        if path.len() == 1 && self.resolution_map.hidden_imports.contains(&path[0]) {
            return None;
        }
        self.symbols.lookup_type_by_path(path)
    }

    fn resolve_trait_path(&mut self, path: &[Symbol]) -> Option<DefId> {
        if path.is_empty() {
            return None;
        }
        if let Some(mapped) = self.mapped_module_path(path) {
            return self.symbols.lookup_trait_by_path(&mapped);
        }
        if path.len() == 1 && self.resolution_map.hidden_imports.contains(&path[0]) {
            return None;
        }
        self.symbols.lookup_trait_by_path(path)
    }

    /// Resolve a trait path from a bound `Type` (e.g. `Foo` or `Add<Int<32>>`)
    /// to its declaration plus resolved positional generic arguments.
    fn resolve_trait_ref_from_type(&mut self, bound: &Type<'input>) -> Option<ResolvedTraitRef> {
        let (path, args) = match bound {
            Type::Path(path, _) => (path, &[][..]),
            Type::Generic(base, args, _) => match &**base {
                Type::Path(path, _) => (path, *args),
                _ => return None,
            },
            _ => return None,
        };
        let trait_id = self.resolve_trait_path(path)?;
        let mut resolved_args = Vec::new();
        for arg in args {
            match arg {
                GenericArg::Positional(ty) => resolved_args.push(self.resolve_type_expr(ty)),
                GenericArg::Const(ac) => {
                    let expr_ty = Type::Expr(ac.value, ac.span);
                    resolved_args.push(self.resolve_type_expr(&expr_ty));
                }
                // Named arguments are associated-type bindings, not trait
                // generic parameters.
                GenericArg::Named(..) | GenericArg::NamedConst(..) => {}
            }
        }
        Some(ResolvedTraitRef {
            trait_id,
            args: resolved_args,
        })
    }

    fn extract_int_from_type(&self, ty: &Type<'input>) -> Option<u32> {
        match ty {
            Type::Literal(Expr::Literal(Literal::Int(val), _), _) if *val <= 64 => {
                val.to_u64().map(|n: u64| n as u32)
            }
            _ => None,
        }
    }

    /// Bit width of an `Int<..>` / `UInt<..>` type argument.
    ///
    /// * a literal width in `1..=64` — or `1..=128` with
    ///   `--enable-experimental` (SYNTAX.md §Types: "1..64 (up to 128
    ///   with `--enable-experimental`)") — resolves to that width;
    /// * a literal width outside the range — `Int<0>`, `Int<999>`, a
    ///   negative or beyond-`u64` literal — reports a diagnostic on the
    ///   width and resolves to `None` (the caller substitutes the error
    ///   type);
    /// * a non-literal argument (generic parameter, const expression)
    ///   keeps the historical default width.
    ///
    /// The suffix desugaring (`42i999` → `42: Int<999>`) routes through
    /// here, so a bad suffix width reports exactly like the hand-written
    /// annotation.  The checker's `FnCtxt::resolve_type` resolves the
    /// same AST again and must stay silent for invalid widths — this
    /// function owns the diagnostic (the resolver runs first).
    fn resolve_int_width(&mut self, arg: Option<&GenericArg<'input>>) -> Option<u32> {
        const DEFAULT_INT_WIDTH: u32 = 32;
        let Some(arg) = arg else {
            return Some(DEFAULT_INT_WIDTH);
        };
        let max_bits: u64 = if self.enable_experimental { 128 } else { 64 };
        let ty = arg.ty();
        if let Type::Literal(Expr::Literal(Literal::Int(val), _), lit_span) = ty.as_ref() {
            if let Some(n) = val.to_u64()
                && (1..=max_bits).contains(&n)
            {
                return Some(n as u32);
            }
            // A width in 65..=128 without the flag is the one failure
            // with a fix the user can act on — point at it directly.
            let help = if !self.enable_experimental && matches!(val.to_u64(), Some(65..=128)) {
                "bit widths above 64 require `--enable-experimental`".to_string()
            } else {
                format!(
                    "SYNTAX.md §Types: `bits` must be a compile-time \
                     constant in 1..={max_bits}, e.g. `Int<32>`"
                )
            };
            self.diagnostics.push(
                Diagnostic::error(format!("integer bit width must be in 1..={max_bits}"))
                    .with_span(*lit_span)
                    .with_help(help),
            );
            return None;
        }
        Some(DEFAULT_INT_WIDTH)
    }

    fn enter_scope(&mut self) {
        self.current_scope = self.symbols.push_scope();
    }

    fn exit_scope(&mut self) {
        self.symbols.pop_scope();
    }

    fn allocate_def_id(&mut self) -> DefId {
        self.symbols.allocate_def_id()
    }

    fn get_stmt_span(&self, stmt: &Stmt<'input>) -> Option<Span> {
        match stmt {
            Stmt::VariableDef { span, .. } => Some(*span),
            Stmt::Item(item) => Some(item.span()),
            _ => None,
        }
    }

    fn has_pure_attribute(&self, attributes: &[Attribute<'input>]) -> bool {
        attributes.iter().any(|attr| attr.name.eq_str("pure"))
    }

    fn has_ieee_contracts_attribute(&self, attributes: &[Attribute<'input>]) -> bool {
        attributes
            .iter()
            .any(|attr| attr.name.eq_str("ieee_contracts"))
    }

    fn extract_hints(&self, attributes: &[Attribute<'input>]) -> Vec<Expr<'input>> {
        attributes
            .iter()
            .filter(|attr| attr.name.eq_str("hint"))
            .flat_map(|attr| attr.args.clone())
            .collect()
    }

    fn literal_type(&mut self, lit: &Literal) -> TypeId {
        match lit {
            Literal::Int(_) => self.ctx.int(32, true),
            Literal::Float(_) => self.ctx.float(64),
            Literal::Char(_) => self.ctx.char(),
            Literal::Byte(_) => self.ctx.byte(),
            Literal::String(_) => self.ctx.slice(self.ctx.byte()),
            Literal::ByteString(_) => self.ctx.slice(self.ctx.byte()),
            Literal::Bool(_) => self.ctx.bool(),
        }
    }

    fn collect_function_signature(
        &mut self,
        name: Symbol,
        params: &[Param<'input>],
        return_type: Option<&Type<'input>>,
        type_params: &[TypeParam<'input>],
        where_clause: Option<WhereClause<'input>>,
        contracts: Vec<crate::ast::Contract<'input>>,
    ) -> FunctionSignature<'input> {
        FunctionSignature {
            params: params
                .iter()
                .map(|p| {
                    let ty =
                        p.ty.as_ref()
                            .map_or(self.ctx.error(), |t| self.resolve_type_expr(t));
                    Parameter {
                        name: p.name,
                        ty,
                        span: p.span,
                        default: p.default.clone(),
                    }
                })
                .collect(),
            return_type: ReturnTypeSlot::new(match return_type {
                Some(t) => self.resolve_type_expr(t),
                None => self.ctx.unit(),
            }),
            type_params: type_params.to_vec(),
            // A `where` bound is an obligation at every instantiation, so the signature has to carry the
            // predicates that state it — a lookup-time `None` left the bound unenforceable.
            where_clause,
            contracts,
        }
    }

    fn collect_trait_method_signature(
        &mut self,
        method: &TraitMethod<'input>,
    ) -> FunctionSignature<'input> {
        FunctionSignature {
            params: method
                .params
                .iter()
                .map(|p| {
                    let ty =
                        p.ty.as_ref()
                            .map_or(self.ctx.error(), |t| self.resolve_type_expr(t));
                    Parameter {
                        name: p.name,
                        ty,
                        span: p.span,
                        default: p.default.clone(),
                    }
                })
                .collect(),
            return_type: ReturnTypeSlot::new(self.resolve_type_expr(&method.return_type)),
            type_params: method.type_params.clone(),
            where_clause: None,
            // The declaration's clauses are the obligation an implementation inherits, so they travel with
            // the trait's signature rather than being re-declared by every impl.
            contracts: method.contracts.to_vec(),
        }
    }

    #[must_use]
    pub fn into_symbols(self) -> SymbolTable<'input> {
        self.symbols
    }

    pub fn diagnostics(&self) -> &DiagCtxt<'src> {
        &self.diagnostics
    }

    /// Recursively substitute `Self` in an AST type with `self_ty`.
    /// Needed for resolving method signatures in impl blocks, where
    /// `&self` desugars to `Self` which resolve_type_expr cannot handle.
    fn resolve_self_in_type(&self, ty: &Type<'input>, self_ty: &Type<'input>) -> Type<'input> {
        match ty {
            Type::Path(p, s) if p.len() == 1 && (p[0].eq_str("Self") || p[0].eq_str("self")) => {
                self_ty.clone()
            }
            Type::Reference {
                inner,
                mutable,
                span: s,
                ..
            } => Type::Reference {
                inner: self
                    .ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(inner, self_ty)),
                mutable: *mutable,
                lifetime: None,
                span: *s,
            },
            Type::Pointer(inner, mutable, s) => Type::Pointer(
                self.ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(inner, self_ty)),
                *mutable,
                *s,
            ),
            Type::Generic(base, args, span) => {
                let new_base = self.resolve_self_in_type(base, self_ty);
                let new_args: Vec<GenericArg<'input>> = args
                    .iter()
                    .map(|a| match a {
                        GenericArg::Positional(t) => {
                            GenericArg::Positional(self.resolve_self_in_type(t, self_ty))
                        }
                        GenericArg::Named(n, t) => {
                            GenericArg::Named(*n, self.resolve_self_in_type(t, self_ty))
                        }
                        GenericArg::Const(ac) => GenericArg::Const(crate::ast::AnonConst {
                            value: ac.value,
                            span: ac.span,
                        }),
                        GenericArg::NamedConst(n, ac) => {
                            GenericArg::NamedConst(
                                *n,
                                crate::ast::AnonConst {
                                    value: ac.value,
                                    span: ac.span,
                                },
                            )
                        }
                    })
                    .collect();
                let arena = self
                    .ctx
                    .arena
                    .expect("arena required for type construction");
                Type::Generic(
                    arena.alloc(new_base),
                    arena.alloc_slice_clone(&new_args),
                    *span,
                )
            }
            Type::Tuple(tys, span) => Type::Tuple(
                {
                    let mapped: Vec<Type<'input>> = tys
                        .iter()
                        .map(|t| self.resolve_self_in_type(t, self_ty))
                        .collect();
                    self.ctx
                        .arena
                        .expect("arena required for type construction")
                        .alloc_slice_clone(&mapped)
                },
                *span,
            ),
            Type::Slice(inner, span) => Type::Slice(
                self.ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(inner, self_ty)),
                *span,
            ),
            Type::Array(inner, size, span) => Type::Array(
                self.ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(inner, self_ty)),
                *size,
                *span,
            ),
            Type::DynTrait(traits, span) => Type::DynTrait(
                {
                    let mapped: Vec<Type<'input>> = traits
                        .iter()
                        .map(|t| self.resolve_self_in_type(t, self_ty))
                        .collect();
                    self.ctx
                        .arena
                        .expect("arena required for type construction")
                        .alloc_slice_clone(&mapped)
                },
                *span,
            ),
            Type::Function { params, ret, span } => Type::Function {
                params: {
                    let mapped: Vec<Type<'input>> = params
                        .iter()
                        .map(|p| self.resolve_self_in_type(p, self_ty))
                        .collect();
                    self.ctx
                        .arena
                        .expect("arena required for type construction")
                        .alloc_slice_clone(&mapped)
                },
                ret: self
                    .ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(ret, self_ty)),
                span: *span,
            },
            Type::Projection {
                impl_type,
                trait_path,
                assoc_name,
                span,
            } => Type::Projection {
                impl_type: self
                    .ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(impl_type, self_ty)),
                trait_path: self
                    .ctx
                    .arena
                    .expect("arena required for type construction")
                    .alloc(self.resolve_self_in_type(trait_path, self_ty)),
                assoc_name: *assoc_name,
                span: *span,
            },
            other => other.clone(),
        }
    }

    /// Resolve an import path against the symbol table and register aliases
    /// in the current scope.  Supports:
    ///   `import path::to::item;`           → alias = last segment
    ///   `import path::to::item as alias;`  → alias = explicit name
    ///   `import path::to::{a, b};`         → each item by explicit name
    fn resolve_import_path(
        &mut self,
        path: &[Symbol],
        items: &Option<Vec<Symbol>>,
        alias: &Option<Symbol>,
        span: Span,
    ) -> Result<(), Diagnostic<'src>> {
        let import_name = alias.as_ref().or_else(|| path.last()).copied();

        // First try to resolve as a type.
        if let Some(def_id) = self.symbols.lookup_type_by_path(path) {
            if let Some(name) = &import_name {
                self.resolution_map.type_def_ids.insert(*name, def_id);
                if let Some(binding) = self.symbols.lookup_type_by_def_id(def_id).cloned() {
                    self.symbols.insert_type(*name, binding, span).ok();
                }
                // Register the import's original full path for re-export resolution.
                let full_path = Symbol::intern(
                    &path
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join("::"),
                );
                self.symbols.register_full_path(full_path, def_id);
            }
            // `import path::{ items }`
            if let Some(item_list) = items {
                for item in item_list {
                    let item_path = [*item];
                    if let Some(item_def_id) = self.symbols.lookup_type_by_path(&item_path) {
                        self.resolution_map.type_def_ids.insert(*item, item_def_id);
                        if let Some(binding) =
                            self.symbols.lookup_type_by_def_id(item_def_id).cloned()
                        {
                            self.symbols.insert_type(*item, binding, span).ok();
                        }
                        // Register the full path: path::to::item
                        let mut full_item_path = path.to_vec();
                        full_item_path.push(*item);
                        let full_item_str = Symbol::intern(
                            &full_item_path
                                .iter()
                                .map(|s| s.as_str())
                                .collect::<Vec<_>>()
                                .join("::"),
                        );
                        self.symbols.register_full_path(full_item_str, item_def_id);
                    }
                }
            }
            return Ok(());
        }

        // Try as a trait — supports multi-segment paths.
        if let Some(trait_def_id) = self.symbols.lookup_trait_by_path(path)
            && let Some(trait_binding) = self.symbols.lookup_trait_by_def_id(trait_def_id).cloned()
        {
            if let Some(name) = &import_name {
                self.symbols.insert_trait(*name, trait_binding, span).ok();
            }
            // `import path::{ items }` — also import traits
            if let Some(item_list) = items {
                for item in item_list {
                    let item_path = [*item];
                    if let Some(item_def_id) = self.symbols.lookup_trait_by_path(&item_path)
                        && let Some(item_binding) =
                            self.symbols.lookup_trait_by_def_id(item_def_id).cloned()
                    {
                        self.symbols.insert_trait(*item, item_binding, span).ok();
                    }
                }
            }
            return Ok(());
        }

        // Try as a function — single-segment only for now;
        // multi-segment function imports require module hierarchy support.
        if path.len() == 1
            && let Some(func_binding) = self.symbols.lookup_function(path[0]).cloned()
        {
            if let Some(name) = &import_name
                && let Err(diag) = self.symbols.insert_function(*name, func_binding, span)
            {
                self.diagnostics.push(diag);
            }
            return Ok(());
        }

        Err(Diagnostic::error(format!(
            "cannot resolve import `{}`",
            path.iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join("::"),
        ))
        .with_span(span))
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;
    use crate::parser::Parser;

    /// Parse and resolve a Posita source, returning the resolver's symbol table.
    fn resolve_source(
        source: &str,
    ) -> Result<
        (
            SymbolTable<'static>,
            TraitEnv<'static>,
            ResolutionMap<'static>,
            TypeContext<'static>,
        ),
        Vec<String>,
    > {
        let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        let arena: &'static crate::arena::SyncArena<'static> =
            Box::leak(Box::new(crate::arena::SyncArena::new(bump)));
        let mut ctx = TypeContext::new();
        let mut parser = Parser::new(source, FileId::DUMMY, arena);
        let program = parser.parse_program().map_err(|diags| {
            diags
                .into_iter()
                .map(|mut d| {
                    // `*_kind` diagnostics derive `message` lazily; the
                    // emitter humanizes at its render boundary.
                    d.humanize();
                    d.message().to_string()
                })
                .collect::<Vec<_>>()
        })?;
        let local_crate_id = CrateId(DefId(0));
        let mut resolver = NameResolver::new(&mut ctx, local_crate_id, Some(source), false);
        let (symbols, trait_env, diags, resolution_map) = resolver.resolve_program(&program);
        if diags.has_errors() {
            return Err(diags
                .into_inner()
                .into_iter()
                .map(|mut d| {
                    // `*_kind` diagnostics derive `message` lazily; the
                    // emitter humanizes at its render boundary.
                    d.humanize();
                    d.message().to_string()
                })
                .collect::<Vec<_>>());
        }
        Ok((symbols, trait_env, resolution_map, ctx))
    }

    #[test]
    fn test_resolve_empty_program() {
        let result = resolve_source("");
        assert!(result.is_ok(), "empty program: {:?}", result.err());
    }

    #[test]
    fn test_resolve_function_def() {
        let result = resolve_source("def main() -> Int<32> { return 0; }");
        assert!(result.is_ok(), "function def: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let func = symbols.lookup_function(Symbol::intern("main"));
        assert!(func.is_some(), "main should be registered");
    }

    #[test]
    fn test_resolve_type_def_struct() {
        let result = resolve_source("type Point = struct { x: Int<32>, y: Int<32> }");
        assert!(result.is_ok(), "struct type: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let binding = symbols.lookup_type(Symbol::intern("Point"));
        assert!(binding.is_some(), "Point should be registered");
        if let Some(b) = binding {
            assert_eq!(b.fields.len(), 2, "Point should have 2 fields");
        }
    }

    #[test]
    fn test_resolve_type_def_enum() {
        let result = resolve_source("type MyOption<T> = enum { None, Some(T) }");
        assert!(result.is_ok(), "enum type: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let binding = symbols.lookup_type(Symbol::intern("MyOption"));
        assert!(binding.is_some(), "MyOption should be registered");
        if let Some(b) = binding {
            assert_eq!(b.params.len(), 1, "MyOption should have 1 type param");
            assert_eq!(b.variants.len(), 2, "MyOption should have 2 variants");
        }
    }

    #[test]
    fn test_resolve_type_alias() {
        let result = resolve_source("type MyInt = Int<32>");
        assert!(result.is_ok(), "type alias: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let binding = symbols.lookup_type(Symbol::intern("MyInt"));
        assert!(binding.is_some(), "MyInt should be registered");
        assert!(
            binding.unwrap().alias_ast.is_some(),
            "MyInt should have an alias AST"
        );
    }

    #[test]
    fn test_resolve_layout_alias() {
        let result = resolve_source(
            "layout Mmio {
                 packed,
                 little_endian;
             }",
        );
        assert!(result.is_ok(), "layout alias: {:?}", result.err());
    }

    #[test]
    fn test_resolve_transparent_attr() {
        let result = resolve_source(
            "@transparent
             type Wrapper = struct { inner: Int<32> }",
        );
        assert!(result.is_ok(), "transparent: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let binding = symbols.lookup_type(Symbol::intern("Wrapper"));
        assert!(
            binding.unwrap().transparent,
            "Wrapper should be transparent"
        );
    }

    #[test]
    fn test_resolve_layout_c_attr() {
        let result = resolve_source(
            "@layout(C)
             type CStruct = struct { x: Int<32> }",
        );
        assert!(result.is_ok(), "layout(C): {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let binding = symbols.lookup_type(Symbol::intern("CStruct"));
        assert!(binding.unwrap().c_layout, "CStruct should have c_layout");
    }

    #[test]
    fn test_resolve_generic_function() {
        let result = resolve_source("def id<T>(x: T) -> T { return x; }");
        assert!(result.is_ok(), "generic function: {:?}", result.err());
        let (symbols, _, _, _) = result.unwrap();
        let func = symbols.lookup_function(Symbol::intern("id"));
        assert!(func.is_some(), "id should be registered");
        assert!(
            !func.unwrap().signature.type_params.is_empty(),
            "id should have type params"
        );
    }

    #[test]
    fn test_resolve_trait_and_impl() {
        let result = resolve_source(
            "trait Show { }
             impl Show for Int<32> { }",
        );
        assert!(result.is_ok(), "trait + impl: {:?}", result.err());
    }

    #[test]
    fn test_resolve_duplicate_function() {
        let result = resolve_source(
            "def f() -> Int<32> { return 0; }
             def f() -> Int<32> { return 1; }",
        );
        assert!(result.is_err(), "duplicate function should error");
    }
}
