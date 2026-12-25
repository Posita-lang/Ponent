use crate::ast::FileId;
use crate::ast::{EnumVariant, Span, Type, TypeParam, TypeParamKind};
use crate::hir::symbol::{SymbolTable, TraitBinding, TypeBinding, TypeKind};
use crate::hir::traits::{ImplCandidate, TraitEnv};
use crate::hir::types::{DefId, TypeContext};
use crate::symbol::Symbol;
use smallvec::smallvec;

/// Insert a trait with no associated types into the symbol table.
fn insert_trait<'input>(symbols: &mut SymbolTable<'input>, name: &str, def_id: &mut DefId) {
    insert_trait_with_params(symbols, name, def_id, Vec::new());
}

/// Insert a trait with explicit generic parameters and no associated types.
fn insert_trait_with_params<'input>(
    symbols: &mut SymbolTable<'input>,
    name: &str,
    def_id: &mut DefId,
    type_params: Vec<TypeParam<'input>>,
) {
    *def_id = symbols.allocate_def_id();
    let binding = TraitBinding {
        def_id: *def_id,
        is_pub: true,
        type_params,
        where_bounds: vec![],
        methods: vec![],
        default_methods: vec![],
        associated_types: vec![],
        super_traits: vec![],
        span: Span::new(FileId::DUMMY, 0, 0),
        attributes: vec![],
        crate_id: symbols.local_crate_id,
    };
    if let Err(e) = symbols.insert_trait(
        Symbol::intern(name),
        binding,
        Span::new(FileId::DUMMY, 0, 0),
    ) {
        panic!("duplicate builtin registration: {:?}", e);
    }
}

/// Insert a trait with associated types into the symbol table.
fn insert_trait_with_assoc_types<'input>(
    symbols: &mut SymbolTable<'input>,
    name: &str,
    def_id: &mut DefId,
    associated_types: Vec<(Symbol, Option<Type<'input>>)>,
    span: Span,
) {
    *def_id = symbols.allocate_def_id();
    let binding = TraitBinding {
        def_id: *def_id,
        is_pub: true,
        type_params: vec![],
        where_bounds: vec![],
        methods: vec![],
        default_methods: vec![],
        associated_types,
        super_traits: vec![],
        span,
        attributes: vec![],
        crate_id: symbols.local_crate_id,
    };
    // A duplicate registration is a pre-registration bug — surface it
    // explicitly instead of silently swallowing the conflict (the
    // returned Diagnostic carries the message; the `span` argument lets
    // a caller with a real source location report precisely).
    if let Err(e) = symbols.insert_trait(Symbol::intern(name), binding, span) {
        panic!("duplicate builtin trait registration: {:?}", e);
    }
}

pub fn register_builtins<'input>(
    symbols: &mut SymbolTable<'input>,
    trait_env: &mut TraitEnv<'input>,
    ctx: &mut TypeContext<'input>,
    enable_experimental: bool,
) {
    let mut add_id = DefId(0);
    let mut sub_id = DefId(0);
    let mut mul_id = DefId(0);
    let mut div_id = DefId(0);
    let mut rem_id = DefId(0);
    let mut bitand_id = DefId(0);
    let mut bitor_id = DefId(0);
    let mut bitxor_id = DefId(0);
    let mut shl_id = DefId(0);
    let mut shr_id = DefId(0);
    let mut eq_id = DefId(0);
    let mut neq_id = DefId(0);
    let mut lt_id = DefId(0);
    let mut gt_id = DefId(0);
    let mut le_id = DefId(0);
    let mut ge_id = DefId(0);
    let mut and_id = DefId(0);
    let mut or_id = DefId(0);
    let mut ord_id = DefId(0);
    let mut neg_id = DefId(0);
    let mut not_id = DefId(0);

    insert_trait(symbols, "Add", &mut add_id);
    insert_trait(symbols, "Sub", &mut sub_id);
    insert_trait(symbols, "Mul", &mut mul_id);
    insert_trait(symbols, "Div", &mut div_id);
    insert_trait(symbols, "Rem", &mut rem_id);
    insert_trait(symbols, "BitAnd", &mut bitand_id);
    insert_trait(symbols, "BitOr", &mut bitor_id);
    insert_trait(symbols, "BitXor", &mut bitxor_id);
    insert_trait(symbols, "Shl", &mut shl_id);
    insert_trait(symbols, "Shr", &mut shr_id);
    insert_trait(symbols, "Eq", &mut eq_id);
    insert_trait(symbols, "Neq", &mut neq_id);
    insert_trait(symbols, "Lt", &mut lt_id);
    insert_trait(symbols, "Gt", &mut gt_id);
    insert_trait(symbols, "Le", &mut le_id);
    insert_trait(symbols, "Ge", &mut ge_id);
    insert_trait(symbols, "And", &mut and_id);
    insert_trait(symbols, "Or", &mut or_id);
    insert_trait(symbols, "Ord", &mut ord_id);
    insert_trait(symbols, "Neg", &mut neg_id);
    insert_trait(symbols, "Not", &mut not_id);

    let int_arith_traits = [
        add_id, sub_id, mul_id, div_id, rem_id, bitand_id, bitor_id, bitxor_id, shl_id, shr_id,
        eq_id, ord_id, not_id,
    ];
    // Register arithmetic/bitwise trait impls for ALL legal integer widths.
    // `TypeContext::int()` accepts bits 1..=64 (SYNTAX.md — the type system
    // admits e.g. `Int<17>` / `Int<23>`), so a hardcoded {8,16,32,64} set
    // left those legal types WITHOUT any Add/Sub/... impl — arithmetic on
    // them failed with E030 "no trait implementation found for `Add`".
    // Signed: Int<N>; Unsigned: UInt<N> for every N in 1..=64, extended to
    // 1..=128 only under `--enable-experimental` (SYNTAX.md §Types: bit
    // widths above 64 require the flag).  The flag-off subset cannot be
    // *written* — `resolve_int_width` rejects it — so registering the
    // wider impls unconditionally would be unreachable dead weight: the
    // trait env is deep-cloned per function-body check
    // (`TraitEnv::clone_for_worker`, query/queries.rs), so every extra
    // impl is paid on every body checked.  Gate the bound to match the
    // widths the resolver will actually admit.
    let max_width: u32 = if enable_experimental { 128 } else { 64 };
    let all_widths: Vec<(u32, bool)> = (1..=max_width)
        .flat_map(|bits| [(bits, true), (bits, false)])
        .collect();
    for &(bits, signed) in &all_widths {
        let int_ty = ctx.int(bits, signed);
        for &trait_id in &int_arith_traits {
            if let Err(e) = trait_env.add_impl(
                ImplCandidate {
                    trait_id,
                    for_type: int_ty,
                    methods: vec![],
                    resolved_methods: vec![],
                    assoc_tys: vec![],
                    has_auto_deref: false,
                    context: vec![],
                    arity: 0,
                    trait_args: vec![],
                    where_clause_bounds: Vec::new(),
                    span: Span::new(FileId::DUMMY, 0, 0),
                },
                symbols,
                ctx,
                true, // trusted — built-in impl
            ) {
                // Orphan (CoverageViolation) is EXPECTED for the compiler's
                // own built-in impls — the orphan rule does not apply to
                // pre-registered standard-library impls.  Ignore knowingly
                // (this is not a duplicate-definition conflict).
                let _ = e;
            }
        }
        // Neg (unary `-`) only applies to signed integers.
        if signed {
            if let Err(e) = trait_env.add_impl(
                ImplCandidate {
                    trait_id: neg_id,
                    for_type: int_ty,
                    methods: vec![],
                    resolved_methods: vec![],
                    assoc_tys: vec![],
                    has_auto_deref: false,
                    context: vec![],
                    arity: 0,
                    trait_args: vec![],
                    where_clause_bounds: Vec::new(),
                    span: Span::new(FileId::DUMMY, 0, 0),
                },
                symbols,
                ctx,
                true, // trusted — built-in impl
            ) {
                // Orphan (CoverageViolation) is EXPECTED for the compiler's
                // own built-in impls — the orphan rule does not apply to
                // pre-registered standard-library impls.  Ignore knowingly
                // (this is not a duplicate-definition conflict).
                let _ = e;
            }
        }
    }
    // Types declared with a non-default overflow policy (`Int<8> with
    // overflow = saturate` / `wrap`) are DIFFERENT TypeIds and need
    // their own arithmetic surface.  Trap is the
    // default policy registered above via `ctx.int`/`ctx.uint`.
    for &(bits, signed) in &all_widths {
        for policy in [
            crate::ast::OverflowPolicy::Wrap,
            crate::ast::OverflowPolicy::Saturate,
        ] {
            // `UInt<N>` resolves to `Int { bits, signed: false, policy }`
            // internally (not a distinct `UInt` TypeData) — register the
            // SAME representation so the trait solver matches.  `ctx.uint`
            // / `uint_with_overflow` build the `UInt` variant, which is a
            // different TypeId and would leave `with overflow = saturate`
            // types without Add/Ord impls.
            let int_ty = ctx.int_with_overflow(bits, signed, policy);
            for &trait_id in &int_arith_traits {
                if let Err(e) = trait_env.add_impl(
                    ImplCandidate {
                        trait_id,
                        for_type: int_ty,
                        methods: vec![],
                        resolved_methods: vec![],
                        assoc_tys: vec![],
                        has_auto_deref: false,
                        context: vec![],
                        arity: 0,
                        trait_args: vec![],
                        where_clause_bounds: Vec::new(),
                        span: Span::new(FileId::DUMMY, 0, 0),
                    },
                    symbols,
                    ctx,
                    true, // trusted — built-in impl
                ) {
                    // Orphan (CoverageViolation) is EXPECTED for the
                    // compiler's own built-in impls — the orphan rule
                    // does not apply to pre-registered stdlib impls.
                    let _ = e;
                }
            }
            // Neg (unary `-`) only applies to signed integers.
            if signed {
                if let Err(e) = trait_env.add_impl(
                    ImplCandidate {
                        trait_id: neg_id,
                        for_type: int_ty,
                        methods: vec![],
                        resolved_methods: vec![],
                        assoc_tys: vec![],
                        has_auto_deref: false,
                        context: vec![],
                        arity: 0,
                        trait_args: vec![],
                        where_clause_bounds: Vec::new(),
                        span: Span::new(FileId::DUMMY, 0, 0),
                    },
                    symbols,
                    ctx,
                    true, // trusted — built-in impl
                ) {
                    let _ = e;
                }
            }
        }
    }

    // USize (the machine-word unsigned integer) gets the same arithmetic/
    // bitwise/equality/ordering surface as the fixed-width unsigned types
    // (but no `Neg` — it is unsigned).  The no-op fulfillment loop previously
    // masked this gap: `usize + 1` type-checked but the `Add` obligation was
    // never enforced.  With the loop fixed, arithmetic on USize must resolve
    // against these impls or every `+`/`==`/`<` on USize would be rejected.
    let usize_ty = ctx.usize();
    for &trait_id in &int_arith_traits {
        if let Err(e) = trait_env.add_impl(
            ImplCandidate {
                trait_id,
                for_type: usize_ty,
                methods: vec![],
                resolved_methods: vec![],
                assoc_tys: vec![],
                has_auto_deref: false,
                context: vec![],
                arity: 0,
                trait_args: vec![],
                where_clause_bounds: Vec::new(),
                span: Span::new(FileId::DUMMY, 0, 0),
            },
            symbols,
            ctx,
            true, // trusted — built-in impl
        ) {
            // Orphan (CoverageViolation) is EXPECTED for the compiler's
            // own built-in impls — the orphan rule does not apply to
            // pre-registered standard-library impls.  Ignore knowingly
            // (this is not a duplicate-definition conflict).
            let _ = e;
        }
    }

    // Register Not impl for Bool.  And/Or are handled directly by the
    // type checker and do not route through traits.
    let bool_ty = ctx.bool();
    for &trait_id in &[not_id] {
        if let Err(e) = trait_env.add_impl(
            ImplCandidate {
                trait_id,
                for_type: bool_ty,
                methods: vec![],
                resolved_methods: vec![],
                assoc_tys: vec![],
                has_auto_deref: false,
                context: vec![],
                arity: 0,
                trait_args: vec![],
                where_clause_bounds: Vec::new(),
                span: Span::new(FileId::DUMMY, 0, 0),
            },
            symbols,
            ctx,
            true, // trusted — built-in impl
        ) {
            // Orphan (CoverageViolation) is EXPECTED for the compiler's
            // own built-in impls — the orphan rule does not apply to
            // pre-registered standard-library impls.  Ignore knowingly
            // (this is not a duplicate-definition conflict).
            let _ = e;
        }
    }

    let float64 = ctx.float(64);
    for &trait_id in &[
        add_id, sub_id, mul_id, div_id, rem_id, eq_id, ord_id, neg_id,
    ] {
        if let Err(e) = trait_env.add_impl(
            ImplCandidate {
                trait_id,
                for_type: float64,
                methods: vec![],
                resolved_methods: vec![],
                assoc_tys: vec![],
                has_auto_deref: false,
                context: vec![],
                arity: 0,
                trait_args: vec![],
                where_clause_bounds: Vec::new(),
                span: Span::new(FileId::DUMMY, 0, 0),
            },
            symbols,
            ctx,
            true, // trusted — built-in impl
        ) {
            // Orphan (CoverageViolation) is EXPECTED for the compiler's
            // own built-in impls — the orphan rule does not apply to
            // pre-registered standard-library impls.  Ignore knowingly
            // (this is not a duplicate-definition conflict).
            let _ = e;
        }
    }

    // Register built-in Rational<p,q> types with arithmetic trait impls.
    let rational_arith_traits = [
        add_id, sub_id, mul_id, div_id, rem_id, eq_id, ord_id, neg_id,
    ];
    for &(p, q) in &[(8, 8), (16, 16), (32, 16), (32, 32)] {
        let rty = ctx.rational(p, q);
        for &trait_id in &rational_arith_traits {
            if let Err(e) = trait_env.add_impl(
                ImplCandidate {
                    trait_id,
                    for_type: rty,
                    methods: vec![],
                    resolved_methods: vec![],
                    assoc_tys: vec![],
                    has_auto_deref: false,
                    context: vec![],
                    arity: 0,
                    trait_args: vec![],
                    where_clause_bounds: Vec::new(),
                    span: Span::new(FileId::DUMMY, 0, 0),
                },
                symbols,
                ctx,
                true, // trusted — built-in impl
            ) {
                // Orphan (CoverageViolation) is EXPECTED for the compiler's
                // own built-in impls — the orphan rule does not apply to
                // pre-registered standard-library impls.  Ignore knowingly
                // (this is not a duplicate-definition conflict).
                let _ = e;
            }
        }
    }

    // ── Standard library types: Result, Option ────────────────────────

    // Result<T, E>
    {
        let def_id = symbols.allocate_def_id();
        let result_t = TypeParam {
            name: Symbol::intern("T"),
            bounds: &[],
            kind: TypeParamKind::Type,
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let result_e = TypeParam {
            name: Symbol::intern("E"),
            bounds: &[],
            kind: TypeParamKind::Type,
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let ok_variant = EnumVariant {
            name: Symbol::intern("Ok"),
            payload: Some(Type::Path(
                Box::leak(vec![Symbol::intern("T")].into_boxed_slice()),
                Span::new(FileId::DUMMY, 0, 0),
            )),
            eq_spec: Vec::new(),
            exists_params: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let err_variant = EnumVariant {
            name: Symbol::intern("Err"),
            payload: Some(Type::Path(
                Box::leak(vec![Symbol::intern("E")].into_boxed_slice()),
                Span::new(FileId::DUMMY, 0, 0),
            )),
            eq_spec: Vec::new(),
            exists_params: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let binding = TypeBinding {
            def_id,
            is_pub: true,
            params: vec![result_t, result_e],
            kind: TypeKind::Enum,
            span: Span::new(FileId::DUMMY, 0, 0),
            alias_ast: None,
            attributes: vec![],
            fields: vec![],
            variants: vec![ok_variant, err_variant],
            invariant: None,
            default_value: None,
            no_default: true,
            crate_id: symbols.local_crate_id,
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
        if let Err(e) = symbols.insert_type(
            Symbol::intern("Result"),
            binding,
            Span::new(FileId::DUMMY, 0, 0),
        ) {
            panic!("duplicate builtin registration: {:?}", e);
        }
    }

    // Option<T>
    {
        let def_id = symbols.allocate_def_id();
        let option_t = TypeParam {
            name: Symbol::intern("T"),
            bounds: &[],
            kind: TypeParamKind::Type,
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let none_variant = EnumVariant {
            name: Symbol::intern("None"),
            payload: None,
            eq_spec: Vec::new(),
            exists_params: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let some_variant = EnumVariant {
            name: Symbol::intern("Some"),
            payload: Some(Type::Path(
                Box::leak(vec![Symbol::intern("T")].into_boxed_slice()),
                Span::new(FileId::DUMMY, 0, 0),
            )),
            eq_spec: Vec::new(),
            exists_params: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let binding = TypeBinding {
            def_id,
            is_pub: true,
            params: vec![option_t],
            kind: TypeKind::Enum,
            span: Span::new(FileId::DUMMY, 0, 0),
            alias_ast: None,
            attributes: vec![],
            fields: vec![],
            variants: vec![none_variant, some_variant],
            invariant: None,
            default_value: None,
            no_default: true,
            crate_id: symbols.local_crate_id,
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
        if let Err(e) = symbols.insert_type(
            Symbol::intern("Option"),
            binding,
            Span::new(FileId::DUMMY, 0, 0),
        ) {
            panic!("duplicate builtin registration: {:?}", e);
        }
    }

    // ── Future trait ──────────────────────────────────────────────────
    //
    // Future is a trait with an associated type `Output`.
    //   trait Future {
    //       type Output;
    //   }
    //
    // async functions return `Future<T>` (a built-in enum type that serves
    // as the concrete return type).  The trait is used by `await` to extract
    // the Output type via projection: given `Future<T>`, `Future::Output = T`.
    //
    // The `Future<T>` enum with a single `Output(T)` variant stores the
    // eventual value.  This mirrors Rust's design where `Future` is a trait
    // and async fn returns `impl Future<Output = T>`.

    // 1) Register the Future enum type (concrete return type of async fns)
    let future_enum_def_id = symbols.allocate_def_id();
    {
        let future_t = TypeParam {
            name: Symbol::intern("T"),
            bounds: &[],
            kind: TypeParamKind::Type,
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let output_variant = EnumVariant {
            name: Symbol::intern("Output"),
            payload: Some(Type::Path(
                Box::leak(vec![Symbol::intern("T")].into_boxed_slice()),
                Span::new(FileId::DUMMY, 0, 0),
            )),
            eq_spec: Vec::new(),
            exists_params: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let binding = TypeBinding {
            def_id: future_enum_def_id,
            is_pub: true,
            params: vec![future_t],
            kind: TypeKind::Enum,
            span: Span::new(FileId::DUMMY, 0, 0),
            alias_ast: None,
            attributes: vec![],
            fields: vec![],
            variants: vec![output_variant],
            invariant: None,
            default_value: None,
            no_default: true,
            crate_id: symbols.local_crate_id,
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
        if let Err(e) = symbols.insert_type(
            Symbol::intern("Future"),
            binding,
            Span::new(FileId::DUMMY, 0, 0),
        ) {
            panic!("duplicate builtin registration: {:?}", e);
        }
    }

    // 2) Register the Future trait with associated type `Output`.
    //    Builtin pre-registration has no source location, so the
    //    placeholder span is passed explicitly (a caller with a real
    //    source span would pass it here for precise error reports).
    let mut future_trait_id = DefId(0);
    insert_trait_with_assoc_types(
        symbols,
        "Future",
        &mut future_trait_id,
        vec![(Symbol::intern("Output"), None)],
        Span::new(FileId::DUMMY, 0, 0),
    );

    // 3) Register `impl Future for Future<T>` where `Output = T`.
    //    This is the key bridge: for any concrete `Future<T>` type,
    //    the `Output` associated type resolves to `T`.
    //
    //    We register a generic impl using a generic param index 0.
    let future_output_ty = ctx.generic_param(0, Symbol::intern("T"));
    let future_for_ty = ctx.enum_ty(future_enum_def_id, smallvec![future_output_ty]);
    if let Err(e) = trait_env.add_impl(
        ImplCandidate {
            trait_id: future_trait_id,
            for_type: future_for_ty,
            methods: vec![],
            resolved_methods: vec![],
            assoc_tys: vec![(Symbol::intern("Output"), future_output_ty)],
            has_auto_deref: false,
            context: vec![future_output_ty],
            arity: 1, // Future<T> has one generic param T
            trait_args: vec![],
            where_clause_bounds: Vec::new(),
            span: Span::new(FileId::DUMMY, 0, 0),
        },
        symbols,
        ctx,
        true, // trusted — built-in impl
    ) {
        // Orphan (CoverageViolation) is EXPECTED for the compiler's
        // own built-in impls — the orphan rule does not apply to
        // pre-registered standard-library impls.  Ignore knowingly
        // (this is not a duplicate-definition conflict).
        let _ = e;
    }

    // ── Iterator trait + `Range<T>: Iterator` ────────────────────────
    //
    // The iteration protocol the `for` loop is meant to be defined against: `Iterator` carries the element
    // type as the associated type `Item`, and a range implements it with `Item = T`.
    //
    // What this establishes today: the trait, the associated type and the impl exist as type-level facts.
    // What it does NOT establish: `r.next()` resolution — the method-call lookup unifies the impl's
    // `for_type` against the receiver, and the impl is registered against a type built in this registration
    // context, so that unification does not fire for a checker-side `Range<UInt<32>>` (observed: "no field or
    // method 'next' on this type"). Registering a `next` signature without that resolution would be a claim
    // the tree cannot back, so the method is deliberately absent until the lookup is fixed.
    let mut iterator_trait_id = DefId(0);
    insert_trait_with_assoc_types(
        symbols,
        "Iterator",
        &mut iterator_trait_id,
        vec![(Symbol::intern("Item"), None)],
        Span::new(FileId::DUMMY, 0, 0),
    );
    {
        let range_t = ctx.generic_param(0, Symbol::intern("T"));
        let range_ty = ctx.alloc(crate::hir::types::TypeData::Adt {
            kind: crate::hir::types::AdtKind::Struct,
            def_id: crate::hir::types::DefId::SENTINEL_RANGE,
            args: smallvec![range_t],
            lifetimes: Default::default(),
        });
        if let Err(e) = trait_env.add_impl(
            ImplCandidate {
                trait_id: iterator_trait_id,
                for_type: range_ty,
                methods: vec![],
                resolved_methods: vec![],
                assoc_tys: vec![(Symbol::intern("Item"), range_t)],
                has_auto_deref: false,
                context: vec![range_t],
                arity: 1,
                trait_args: vec![],
                where_clause_bounds: Vec::new(),
                span: Span::new(FileId::DUMMY, 0, 0),
            },
            symbols,
            ctx,
            true,
        ) {
            // The orphan rule does not apply to a pre-registered builtin impl.
            let _ = e;
        }
    }

    // Register standard traits for error suggestions and future use
    let from_t = TypeParam {
        name: Symbol::intern("T"),
        bounds: &[],
        kind: TypeParamKind::Type,
        span: Span::new(FileId::DUMMY, 0, 0),
    };
    insert_trait_with_params(symbols, "From", &mut DefId(0), vec![from_t.clone()]);
    insert_trait_with_params(symbols, "Into", &mut DefId(0), vec![from_t]);
    insert_trait(symbols, "Sized", &mut DefId(0));
    insert_trait(symbols, "Drop", &mut DefId(0));
    // NOTE: `Deref` / `DerefMut` are NOT placeholder-registered — they
    // are USER-DEFINABLE traits (SYNTAX.md §Method-Call Auto-
    // Dereferencing: `@auto_deref impl Deref for Rc<T>`).  A placeholder
    // registration made the names undeclarable ("trait 'Deref' already
    // defined") and the auto-deref machinery dead.  The autoderef chain
    // (`try_deref_trait_step`) resolves `Deref` through the user's
    // definition via `lookup_trait`.

    // ── Channel<T> type ──────────────────────────────────────────
    // `Channel<T>` is a built-in type constructor for typed channels.
    // Syntax: `Channel<Int<32>>::new(16)` → (Sender, Receiver)
    // Currently registered as a minimal placeholder (no variants, no methods).
    // A full implementation will add Send(T)/Recv(T) payload variants
    // and the associated new() method.
    {
        let channel_t = TypeParam {
            name: Symbol::intern("T"),
            bounds: &[],
            kind: TypeParamKind::Type,
            span: Span::new(FileId::DUMMY, 0, 0),
        };
        let binding = TypeBinding {
            def_id: symbols.allocate_def_id(),
            is_pub: true,
            params: vec![channel_t],
            kind: TypeKind::Enum,
            span: Span::new(FileId::DUMMY, 0, 0),
            alias_ast: None,
            attributes: vec![],
            fields: vec![],
            variants: vec![],
            invariant: None,
            default_value: None,
            no_default: true,
            crate_id: symbols.local_crate_id,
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
        if let Err(e) = symbols.insert_type(
            Symbol::intern("Channel"),
            binding,
            Span::new(FileId::DUMMY, 0, 0),
        ) {
            panic!("duplicate builtin registration: {:?}", e);
        }
    }
}
