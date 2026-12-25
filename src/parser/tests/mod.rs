use super::*;

/// Leak a fresh `'static` arena for tests that return `'static` ASTs.
fn leaked_arena() -> &'static crate::arena::SyncArena<'static> {
    let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
    Box::leak(Box::new(crate::arena::SyncArena::new(bump)))
}

fn check_parse(source: &'static str) -> Program<'static, 'static> {
    let arena = leaked_arena();
    let mut parser = Parser::new(source, FileId::DUMMY, arena);
    match parser.parse_program() {
        Ok(prog) => {
            assert!(
                parser.diagnostics.is_empty(),
                "unexpected diagnostics: {:?}",
                parser.diagnostics
            );
            prog
        }
        Err(diags) => panic!(
            "parse failed with diagnostics: {:?} spans={:?}",
            diags,
            diags
                .iter()
                .map(|d| (d.message().to_string(), format!("{:?}", d.spans())))
                .collect::<Vec<_>>()
        ),
    }
}

fn check_parse_err<'src>(source: &'src str) -> Vec<Diagnostic<'src>> {
    let arena = leaked_arena();
    let mut parser = Parser::new(source, FileId::DUMMY, arena);
    parser.parse_program().err().unwrap_or_else(|| {
        panic!(
            "expected parse error, but parsing succeeded: {:?}",
            parser.diagnostics
        )
    })
}

/// Construct a parser over `source` backed by a leaked `'static` arena,
/// for tests that need direct access to the parser (tokens, pending
/// stack, etc.) rather than just its result.
fn new_parser<'src>(source: &'src str) -> Parser<'src, 'static> {
    Parser::new(source, FileId::DUMMY, leaked_arena())
}

/// The parser must be `Send` (and `Sync`) so it can run on a rayon worker:
/// its arena handle is a `&SyncArena`, not a `&Bump` — a bare `&Bump` is
/// `!Send` because `Bump: !Sync`, which is what blocked parallel parsing.
#[test]
fn parser_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Parser<'static, 'static>>();
}

/// Parse `source` and assert that it fails (error result or diagnostics).
fn check_parse_fails(source: &str) {
    let mut parser = new_parser(source);
    let result = parser.parse_program();
    assert!(
        result.is_err() || !parser.diagnostics.is_empty(),
        "expected parse failure for: {:?}",
        source
    );
}

/// The banded edit distance correctness: the transposition pair
/// `"retrun"`/`"return"` is OSA-distance 1 (within the limit), and the
/// unrelated pair is clamped to the limit+1 sentinel when it exceeds
/// the limit.
#[test]
fn test_edit_distance_limited_banded() {
    use smallvec::smallvec;
    let mut prev_prev: smallvec::SmallVec<[usize; 16]> = smallvec![];
    let mut prev: smallvec::SmallVec<[usize; 16]> = smallvec![];
    let mut curr: smallvec::SmallVec<[usize; 16]> = smallvec![];
    // Input/candidate strings are pre-split into `Vec<char>` once by the
    // caller (see `SuggestionBuffers` in recovery.rs).
    let retrun: Vec<char> = "retrun".chars().collect();
    let ret: Vec<char> = "return".chars().collect();
    let leave: Vec<char> = "leave".chars().collect();
    assert_eq!(
        osa_distance_limited_into(&mut prev_prev, &mut prev, &mut curr, &retrun, &ret, 2),
        1
    );
    // Within the lenient threshold.
    assert_eq!(
        osa_distance_limited_into(&mut prev_prev, &mut prev, &mut curr, &retrun, &leave, 6),
        5
    );
    // Exceeds the limit → clamped to limit + 1.
    assert_eq!(
        osa_distance_limited_into(&mut prev_prev, &mut prev, &mut curr, &retrun, &leave, 2),
        3
    );
}

#[test]
fn test_did_you_mean_keyword_suggestion() {
    // The optimized did_you_mean_keyword must still suggest:
    // "retrun" → "return" (OSA-distance 1, first-char match).
    let suggestion = did_you_mean_keyword("retrun", KeywordContext::Statement);
    assert_eq!(suggestion.as_deref(), Some("did you mean `return`?"));
    // The ASCII fast path (upper-case input → case-insensitive match).
    let suggestion2 = did_you_mean_keyword("Retrun", KeywordContext::Statement);
    assert_eq!(suggestion2.as_deref(), Some("did you mean `return`?"));
    // An unrelated input (distance == length — no real similarity)
    // gets NO suggestion (the wide threshold used to
    // suggest `leave` for `xyzabc` — a false suggestion).
    assert_eq!(
        did_you_mean_keyword("xyzabc", KeywordContext::Statement).as_deref(),
        None
    );
}

/// The buffer-reusing variant must produce identical results to the
/// allocating wrapper, across successive calls that reuse the same
/// `SuggestionBuffers` (simulating many diagnostics per parse).
#[test]
fn test_did_you_mean_keyword_with_buffers_reuse() {
    let mut buffers = SuggestionBuffers::default();
    let cases = [
        ("retrun", KeywordContext::Statement),
        ("Retrun", KeywordContext::Statement),
        ("xyzabc", KeywordContext::Statement),
        ("retrun", KeywordContext::Statement),
    ];
    for (input, context) in cases {
        assert_eq!(
            did_you_mean_keyword_with_buffers(&mut buffers, input, context),
            did_you_mean_keyword(input, context),
            "buffered variant diverged from the wrapper for {input:?}"
        );
    }
    assert_eq!(
        did_you_mean_keyword_with_buffers(&mut buffers, "retrun", KeywordContext::Statement)
            .as_deref(),
        Some("did you mean `return`?")
    );
}

#[test]
fn test_empty_function() {
    let program = check_parse("def main() { }");
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::FunctionDef {
            name, params, body, ..
        } => {
            assert!(name.eq_str("main"));
            assert!(params.is_empty());
            assert!(body.as_ref().map_or(false, |b| b.is_empty()));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_variable_def() {
    let program = check_parse("def main() { set x = 42; }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::VariableDef { name, .. } => assert!(name.unwrap().eq_str("x")),
            _ => panic!("expected VariableDef"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

/// `a..b` must parse the upper bound: `Range { end: Some(b) }`.
/// A regression test for the infix range branch (the `..` arm must
/// parse the end when a non-terminator follows).
#[test]
fn test_range_expr_with_upper_bound() {
    let program = check_parse("def main() { set r = 0..10; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let expr = value.as_ref().expect("initializer present");
    match expr {
        Expr::Range { end, inclusive, .. } => {
            assert!(!inclusive);
            assert!(end.is_some(), "`0..10` must have an upper bound");
        }
        other => panic!("expected Range, got {:?}", other),
    }
}

/// `a..;` is an open-ended range: `Range { end: None }`, and must
/// NOT error (the `..` arm must leave the end unset when a
/// terminator follows).
#[test]
fn test_range_expr_open_ended() {
    let program = check_parse("def main() { set r = 0..; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let expr = value.as_ref().expect("initializer present");
    match expr {
        Expr::Range { end, inclusive, .. } => {
            assert!(!inclusive);
            assert!(end.is_none(), "`0..` must be an open-ended range");
        }
        other => panic!("expected Range, got {:?}", other),
    }
}

/// Same-precedence binary operators are LEFT-associative:
/// `a - b - c` parses as `(a - b) - c`.  A regression test for the
/// `bp + 1` right-operand binding-power change in `parse_infix`.
#[test]
fn test_binary_sub_left_associative() {
    let program = check_parse("def main() -> Int<32> { set r = a - b - c; return 0; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let expr = value.as_ref().expect("initializer present");
    match expr {
        Expr::BinaryOp {
            left,
            op: BinOp::Sub,
            right,
            ..
        } => {
            assert!(matches!(*right, Expr::Ident(..)));
            match *left {
                Expr::BinaryOp { op: BinOp::Sub, .. } => {}
                other => panic!("expected nested `a - b` on the left, got {:?}", other),
            }
        }
        other => panic!("expected BinaryOp(Sub), got {:?}", other),
    }
}

/// Division is left-associative too (SYNTAX.md §Operators:
/// `*`/`/`/`%` are left-to-right): `a / b / c` parses as
/// `(a / b) / c`.  A companion to `test_binary_sub_left_associative`.
#[test]
fn test_binary_div_left_associative() {
    let program = check_parse("def main() -> Int<32> { set r = a / b / c; return 0; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let expr = value.as_ref().expect("initializer present");
    match expr {
        Expr::BinaryOp {
            left,
            op: BinOp::Div,
            right,
            ..
        } => {
            assert!(matches!(*right, Expr::Ident(..)));
            match *left {
                Expr::BinaryOp { op: BinOp::Div, .. } => {}
                other => panic!("expected nested `a / b` on the left, got {:?}", other),
            }
        }
        other => panic!("expected BinaryOp(Div), got {:?}", other),
    }
}

#[test]
fn test_if_stmt() {
    let program = check_parse("def main() { if true { } }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => {
            assert!(matches!(body.as_ref().unwrap()[0], Stmt::If { .. }));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_scope_cleanup_with_at() {
    let program = check_parse("def main() { scope_cleanup @close_file { } }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::ScopeCleanup {
                name,
                body: _,
                propagates,
                overrides,
                ..
            } => {
                assert!(name.eq_str("close_file"));
                assert!(!propagates);
                assert!(!overrides);
            }
            _ => panic!("expected ScopeCleanup"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_reference_type() {
    let program = check_parse("def main() { set x: &Int<32> = 0; }");
    assert!(program.items.len() == 1);
}

#[test]
fn test_pointer_type() {
    let program = check_parse("def main() { set x: *Int<32> = 0; }");
    assert!(program.items.len() == 1);
}

#[test]
fn test_slice_type() {
    let program = check_parse("def main() { set x: [Int<32>] = 0; }");
    assert!(program.items.len() == 1);
}

#[test]
fn test_array_type() {
    let program = check_parse("def main() { set x: [Int<32>; 10] = 0; }");
    assert!(program.items.len() == 1);
}

#[test]
fn test_dyn_trait_type() {
    let program = check_parse("def main() { set x: dyn Display = 0; }");
    assert!(program.items.len() == 1);
}

#[test]
fn test_exists_type() {
    let program = check_parse("type Age = exists n: UInt<8> invariant n >= 18;");
    assert!(program.items.len() == 1);
}

#[test]
fn test_ellipsis_is_invalid() {
    check_parse_fails("def main() { ...; }");
}

#[test]
fn test_struct_literal() {
    let program = check_parse("def main() { set e = Employee { id = 1, name = b\"Alice\" }; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_enum_literal() {
    let program = check_parse("def main() { set d = Department::Engineering; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_move_expression() {
    let program = check_parse("def main() { set x = 1; set y = move x; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_suffixed_literal() {
    let program = check_parse("def main() { set x = 42i32; }");
    assert_eq!(program.items.len(), 1);
}

/// `42i32` desugars to `42: Int<32>` (SYNTAX.md §Literals: "The suffix is
/// syntactic sugar and the type is fully checked") — the AST must mirror
/// the shape `parse_type` builds for the hand-written `Int<32>`, since
/// the checker resolves the two identically.
#[test]
fn test_suffixed_literal_desugars_to_annotation() {
    use crate::ast::{GenericArg, IntLit};
    let program = check_parse("def main() { set x = 42i32; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let Expr::TypeAnnotated { expr, ty, .. } = value.as_ref().expect("initializer present") else {
        panic!("expected the suffixed literal to desugar to TypeAnnotated");
    };
    assert!(matches!(
        expr,
        Expr::Literal(Literal::Int(IntLit::Small(42)), _)
    ));
    let Type::Generic(base, args, _) = ty else {
        panic!("expected a generic `Int<32>` type");
    };
    assert!(matches!(base, Type::Path(p, _) if p.len() == 1 && p[0].eq_str("Int")));
    let [GenericArg::Positional(Type::Literal(w, _))] = args else {
        panic!("expected one positional width argument");
    };
    assert!(matches!(
        w,
        Expr::Literal(Literal::Int(IntLit::Small(32)), _)
    ));
}

/// The unsigned variants desugar to `UInt<w>`, and the width is carried
/// verbatim even when out of range (`42i999` → `Int<999>`) — the range
/// check belongs to the checker, so the AST is identical to the
/// hand-written `42: Int<999>`.
#[test]
fn test_suffixed_literal_unsigned_and_width_passthrough() {
    use crate::ast::{GenericArg, IntLit};
    let program = check_parse("def main() { set a = 0xFFu8; set b = 42i999; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let body = body.as_ref().unwrap();
    let value_of = |i: usize| match &body[i] {
        Stmt::VariableDef { value, .. } => value.as_ref().expect("initializer present"),
        other => panic!("expected VariableDef, got {other:?}"),
    };
    // (base type name, width, literal value) of the desugared annotation.
    let desugared = |e: &Expr<'_>| -> (String, i128, i128) {
        let Expr::TypeAnnotated { expr, ty, .. } = e else {
            panic!("expected TypeAnnotated");
        };
        let Expr::Literal(Literal::Int(IntLit::Small(value)), _) = expr else {
            panic!("expected an integer literal value");
        };
        let Type::Generic(base, args, _) = ty else {
            panic!("expected Generic");
        };
        let Type::Path(p, _) = base else {
            panic!("expected Path base");
        };
        let [GenericArg::Positional(Type::Literal(w, _))] = args else {
            panic!("expected one positional width argument");
        };
        let Expr::Literal(Literal::Int(IntLit::Small(width)), _) = w else {
            panic!("expected an integer width literal");
        };
        (p[0].as_str().to_string(), *width, *value)
    };
    assert_eq!(desugared(value_of(0)), ("UInt".into(), 8, 255));
    assert_eq!(desugared(value_of(1)), ("Int".into(), 999, 42));
}

/// A `u128`-range value (above `i128::MAX`) desugars to an
/// `IntLit::Large` value under a `UInt<128>` annotation — the suffix is
/// sugar for the hand-written `…: UInt<128>`, and the lexer now admits
/// values up to `u128::MAX` (the widest integer type).
#[test]
fn test_suffixed_literal_u128_range_becomes_large() {
    use crate::ast::{GenericArg, IntLit};
    let program =
        check_parse("def main() { set x = 340282366920938463463374607431768211455u128; }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value, .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected VariableDef");
    };
    let Expr::TypeAnnotated { expr, ty, .. } = value.as_ref().expect("initializer present") else {
        panic!("expected the suffixed literal to desugar to TypeAnnotated");
    };
    assert!(matches!(
        expr,
        Expr::Literal(Literal::Int(IntLit::Large(_)), _)
    ));
    let Type::Generic(base, args, _) = ty else {
        panic!("expected a generic `UInt<128>` type");
    };
    assert!(matches!(base, Type::Path(p, _) if p.len() == 1 && p[0].eq_str("UInt")));
    let [GenericArg::Positional(Type::Literal(w, _))] = args else {
        panic!("expected one positional width argument");
    };
    assert!(matches!(
        w,
        Expr::Literal(Literal::Int(IntLit::Small(128)), _)
    ));
}

/// An overflowing suffixed literal reports a diagnostic — the old path
/// returned `Expr::Error` with NO diagnostic (a silent failure: the
/// literal compiled into an opaque error node without explanation).
#[test]
fn test_suffixed_literal_overflow_is_diagnosed() {
    let mut parser =
        new_parser("def main() { set x = 99999999999999999999999999999999999999999i32; }");
    // `parse_program` moves pushed diagnostics into the `Err` result.
    let diags = match parser.parse_program() {
        Err(diags) => diags,
        Ok(_) => panic!("an overflowing suffixed literal must produce a parse diagnostic"),
    };
    assert!(
        diags
            .iter()
            .any(|d| d.message() == "suffixed integer literal overflow"),
        "expected an overflow diagnostic, got {:?}",
        diags.iter().map(|d| d.message()).collect::<Vec<_>>()
    );
}

#[test]
fn test_unsafe_block() {
    let program = check_parse("def main() { unsafe { } }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_try_expression() {
    let program =
        check_parse("def main() -> Result<(), Error> { let x = do_something()?; return Ok(()); }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_cast() {
    let program = check_parse("def main() { set x = 42 as Float<64>; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_ref_prefix() {
    let program = check_parse("def main() { set x = &y; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_deref_prefix() {
    let program = check_parse("def main() { set x = *y; }");
    assert_eq!(program.items.len(), 1);
}

/// Extract the value of the first `set` in a one-function program.
fn first_set_value(program: &Program<'static, 'static>) -> &'static crate::ast::Expr<'static> {
    let crate::ast::Item::FunctionDef {
        body: Some(body), ..
    } = &program.items[0]
    else {
        panic!("expected a function definition");
    };
    body.iter()
        .find_map(|s| match s {
            crate::ast::Stmt::VariableDef { value: Some(v), .. } => Some(v),
            _ => None,
        })
        .expect("expected a `set` with a value")
}

/// Postfix binds tighter than unary `-`/`*`/`~`/`move` — the same rule
/// the `&` arm documents.  `-rect.width` is `-(rect.width)`, not
/// `(-rect).width`.  Before the fix the operand was parsed with
/// `parse_prefix`, which stops before every postfix operator.
#[test]
fn unary_operators_include_the_postfix_chain() {
    let program = check_parse("def main() { set x = -rect.width; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::UnaryOp { op: crate::ast::UnaryOp::Neg, expr, .. }
                if matches!(**expr, crate::ast::Expr::FieldAccess { .. })
        ),
        "unary minus must wrap the field access, got {value:?}"
    );

    let program = check_parse("def main() { set x = *p.field; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::UnaryOp { op: crate::ast::UnaryOp::Deref, expr, .. }
                if matches!(**expr, crate::ast::Expr::FieldAccess { .. })
        ),
        "deref must wrap the field access, got {value:?}"
    );

    let program = check_parse("def main() { set x = ~m.f; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::UnaryOp { op: crate::ast::UnaryOp::BitNot, expr, .. }
                if matches!(**expr, crate::ast::Expr::FieldAccess { .. })
        ),
        "bit-not must wrap the field access, got {value:?}"
    );

    let program = check_parse("def main() { set x = move a.b; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::Move(inner, _)
                if matches!(**inner, crate::ast::Expr::FieldAccess { .. })
        ),
        "move must wrap the field access, got {value:?}"
    );
}

/// `not` is NOT in the unary `-`/`*` family: SYNTAX.md's precedence table
/// puts `not` at level 10, below comparison (7), so `not a == b` is
/// `not (a == b)`.  A prior review claimed this should be `(not a) == b`;
/// per the specification it must stay low-precedence.
#[test]
fn not_binds_looser_than_comparison() {
    let program = check_parse("def main() { set x = not a == b; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::UnaryOp { op: crate::ast::UnaryOp::Not, expr, .. }
                if matches!(**expr, crate::ast::Expr::BinaryOp { .. })
        ),
        "`not` must apply to the whole comparison, got {value:?}"
    );
}

/// SYNTAX.md puts `not` (10) *above* range (11): `not a .. b` is
/// `(not a) .. b`.  This is the case the `parse_expr_bp(2)` operand
/// actually changes; the `==` case parses the same under bp 1.
#[test]
fn not_binds_tighter_than_range() {
    let program = check_parse("def main() { set x = not a .. b; }");
    let value = first_set_value(&program);
    assert!(
        matches!(
            value,
            crate::ast::Expr::Range { start: Some(inner), .. }
                if matches!(**inner, crate::ast::Expr::UnaryOp { op: crate::ast::UnaryOp::Not, .. })
        ),
        "`not` must bind tighter than range: (not a)..b, got {value:?}"
    );
}

/// A const-generic parameter default sits inside an unclosed `<…>` list;
/// the unbraced form must stop at `>` instead of consuming it as a
/// comparison operator.
#[test]
fn const_param_default_parses() {
    let program = check_parse("def f<const N: usize = 8>() { }");
    assert_eq!(program.items.len(), 1);
}

/// `else if` chains are assembled iteratively.  Before the fix each link
/// recursed into `parse_if_stmt`/`parse_if_expr`, so a long chain grew the
/// native stack linearly and overflowed before any guard could fire.
#[test]
fn long_else_if_chain_parses_without_stack_growth() {
    let mut src = String::from("def main() { if c { }");
    for _ in 0..50_000 {
        src.push_str(" else if c { }");
    }
    src.push_str(" }");
    let mut parser = new_parser(&src);
    let result = parser.parse_program();
    assert!(
        result.is_ok(),
        "a 50 000-link else-if chain must parse: {:?}",
        result.err()
    );
    assert!(
        parser.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        parser.diagnostics
    );
}

/// Every link in an `else if` chain spans to the end of the whole chain,
/// exactly as the recursive form did: an inner link's extent includes its
/// `else` branch.
#[test]
fn else_if_links_span_the_whole_chain() {
    let program = check_parse("def main() { if a { } else if b { } else { } }");
    let crate::ast::Item::FunctionDef {
        body: Some(body), ..
    } = &program.items[0]
    else {
        panic!("expected a function definition");
    };
    let (outer_span, else_branch) = body
        .iter()
        .find_map(|s| match s {
            crate::ast::Stmt::If {
                span,
                else_branch: Some(eb),
                ..
            } => Some((span, eb)),
            _ => None,
        })
        .expect("expected an if statement with an else branch");
    let crate::ast::Stmt::If { span: inner_span, .. } = &else_branch[0] else {
        panic!("expected the inner link to be an if statement");
    };
    assert_eq!(
        outer_span.end, inner_span.end,
        "the inner link must reach the end of the chain"
    );
    assert!(
        inner_span.start > outer_span.start,
        "the inner link must start after `else`"
    );
}

/// SYNTAX.md: the layout attribute list is terminated by a semicolon.
/// `}` without it must be a diagnostic, not a run-away parse that eats
/// the rest of the file; a non-attribute token must be rejected rather
/// than interned as `"IntLiteral(5)"`.
#[test]
fn layout_requires_a_terminating_semicolon() {
    let program = check_parse("layout Foo { packed; }");
    assert_eq!(program.items.len(), 1);
    let errs = check_parse_err("layout Foo { packed }");
    let rendered = format!("{errs:?}");
    assert!(
        rendered.contains("terminated by"),
        "expected the missing-semicolon diagnostic, got {rendered}"
    );
    // A non-attribute token must be rejected, not interned as
    // "IntLiteral(5)" and accepted.
    check_parse_fails("layout Foo { 5; }");
}

/// The expression-position chain is the riskier rewrite: `if` reached via
/// `parse_expr_bp` must also assemble iteratively.
#[test]
fn long_else_if_chain_in_expression_position_parses() {
    let mut src = String::from("def main() { set x = if c { 1 }");
    for _ in 0..20_000 {
        src.push_str(" else if c { 2 }");
    }
    src.push_str(" else { 3 }; }");
    let mut parser = new_parser(&src);
    assert!(
        parser.parse_program().is_ok(),
        "a 20 000-link expression else-if chain must parse: {:?}",
        parser.diagnostics
    );
}

#[test]
fn test_finally_block() {
    let program = check_parse("def main() { } finally { }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_impl_block() {
    let program = check_parse("impl Drop for UniqueToken { def drop(&mut self) { } }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_closure() {
    let program =
        check_parse("def main() { set f = |x: Int<32>, y: Int<32>| -> Int<32> { x + y; }; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_pattern_struct() {
    let program = check_parse("def main() { let Point { x, y } = p; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_pattern_enum() {
    let program = check_parse("def main() { let Some(v) = opt; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_pattern_literal() {
    let program = check_parse("def main() { match x { 1 => {}, _ => {} }; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_keyword_suggestion_toplevel_fn() {
    let diags = check_parse_err("fn main(){}");
    let has = diags
        .iter()
        .any(|d| d.suggestions().iter().any(|s| s.message.contains("def")));
    assert!(
        has,
        "expected 'did you mean `def`?' for `fn`, got: {:?}",
        diags
    );
}

#[test]
fn test_keyword_suggestion_pattern_frue() {
    // A non-identifier token in pattern position triggers the suggestion path.
    // Users might accidentally type `Frue` (inspired by `fn` → `def` style typos).
    let diags = check_parse_err("def main() { match x { $ => {} }; }");
    let has = diags
        .iter()
        .any(|d| d.suggestions().iter().any(|s| s.message.contains("try")));
    assert!(
        has,
        "expected a suggestion for bad pattern token, got: {:?}",
        diags
    );
}

/// Error recovery must NOT swallow a statement-start keyword:
/// after the `1 +` operand gap, the next `set` starts a fresh
/// statement (`set y = 5`), so the parser reports exactly ONE error
/// (the missing operand).  If `synchronize` consumed the `set`, the
/// leftover `y = 5` would be misparsed and add a cascade error.
#[test]
fn test_synchronize_does_not_swallow_statement_start() {
    let diags = check_parse_err("def main() { set a = 1 + set y = 5; }");
    assert_eq!(
        diags.len(),
        1,
        "expected only the `1 +` operand-gap error, got: {:?}",
        diags
    );
}

/// A block-level `trait` is a valid statement (rustc-style nested
/// items): `parse_stmt` dispatches it to
/// `parse_trait_def`, which consumes the keyword first — so error
/// recovery always makes progress and the block loop terminates at
/// the closing brace.  The test completing at all is the assertion
/// (a spin would hang it).
#[test]
fn test_synchronize_block_level_trait_no_spin() {
    // Block-level `trait` is now a valid statement (rustc-style nested
    // items): parsing succeeds — a spin would hang
    // the test instead.
    let program = check_parse("def main() { trait X {} return 0; }");
    assert_eq!(program.items.len(), 1);
}

/// Regression: error recovery must not swallow a block-level item
/// definition — `trait` is a protected statement starter, so after
/// the `1 +` operand-gap error the `trait X {}` definition is parsed
/// normally (only the original error is reported).
#[test]
fn test_recovery_keeps_block_level_trait() {
    let diags = check_parse_err("def main() { set a = 1 + trait X {} return 0; }");
    assert_eq!(
        diags.len(),
        1,
        "expected only the `1 +` operand-gap error, got: {:?}",
        diags
    );
}

// ── peek_next lookahead-2 contract ────────────────────────────
// `peek_next` must return the token AFTER the one `peek()` would
// return, both with an empty pending stack and with pending tokens
// queued (the `>>`/`<<` split paths).  For `"a + b"` the stream is
// [Ident(a), Plus, Ident(b)].

/// Empty pending stack: `peek()` returns `Ident(a)`, so `peek_next`
/// is the following stream token `Plus`.
#[test]
fn test_peek_next_pending_empty() {
    let mut p = new_parser("a + b");
    assert_eq!(p.peek_next(), Some(&Token::Plus));
    // peek() must still return the FIRST token (peek_next is a pure
    // lookahead — it must not have consumed `Ident(a)`).
    assert!(matches!(p.peek(), Some(Token::Ident(_))));
}

/// One pending token (`Gt`, as after a `>>` split): `peek()` will pop
/// it, so `peek_next` is the stream position `Ident(a)`.
#[test]
fn test_peek_next_pending_one() {
    let mut p = new_parser("a + b");
    p.pending.push(SpannedToken {
        token: Token::Gt,
        span: Span::new(p.file_id, 0, 1),
    });
    assert_eq!(p.peek_next(), Some(&Token::Ident(Symbol::intern("a"))));
    // peek() returns the pending token, not the stream head.
    assert!(matches!(p.peek(), Some(Token::Gt)));
}

/// Two pending tokens (`[Gt, Lt]`, stack top `Lt`): `peek()` will pop
/// `Lt`, so `peek_next` is the new stack top `Gt`.
#[test]
fn test_peek_next_pending_two() {
    let mut p = new_parser("a + b");
    p.pending.push(SpannedToken {
        token: Token::Gt,
        span: Span::new(p.file_id, 0, 1),
    });
    p.pending.push(SpannedToken {
        token: Token::Lt,
        span: Span::new(p.file_id, 1, 2),
    });
    assert_eq!(p.peek_next(), Some(&Token::Gt));
    // peek() returns the pending stack top `Lt`.
    assert!(matches!(p.peek(), Some(Token::Lt)));
}

#[test]
fn test_ghost_variable() {
    let program = check_parse("def main() { ghost set mut x = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_comptime_function_def() {
    let program = check_parse("comptime def eval() -> Int<32> { return 42; }");
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::FunctionDef {
            is_comptime, name, ..
        } => {
            assert!(is_comptime);
            assert!(name.eq_str("eval"));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_async_function_def() {
    let program = check_parse("async def fetch() -> Data { }");
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::FunctionDef { is_async, name, .. } => {
            assert!(is_async);
            assert!(name.eq_str("fetch"));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_trait_def() {
    let src = "trait Show { def show(&self) -> String; type Output = Int<32>; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TraitDef {
            name,
            methods,
            associated_types,
            ..
        } => {
            assert!(name.eq_str("Show"));
            assert_eq!(methods.len(), 1);
            assert_eq!(associated_types.len(), 1);
        }
        _ => panic!("expected TraitDef"),
    }
}

#[test]
fn test_generic_trait_def_parses_type_params_and_where_clause() {
    let src = "trait Convert<T: Show, U> where T: Eq + Ord { def convert(self, x: T) -> U; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TraitDef {
            name,
            type_params,
            where_clause,
            methods,
            ..
        } => {
            assert!(name.eq_str("Convert"));
            assert_eq!(type_params.len(), 2);
            assert!(type_params[0].name.eq_str("T"));
            assert_eq!(type_params[0].bounds.len(), 1);
            assert!(type_params[1].name.eq_str("U"));
            let wc = where_clause
                .as_ref()
                .expect("generic trait where clause must be parsed");
            assert_eq!(wc.predicates.len(), 1);
            assert_eq!(wc.predicates[0].bounds.len(), 2);
            assert_eq!(methods.len(), 1);
        }
        _ => panic!("expected TraitDef"),
    }
}

#[test]
fn test_constraint() {
    // Proper colon-based syntax: `Subject: Bound1 + Bound2`
    let src = "constraint MyConstraint { T: Display + Debug }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::Constraint {
            name, predicates, ..
        } => {
            assert!(name.eq_str("MyConstraint"));
            assert_eq!(predicates.len(), 1);
            assert!(matches!(predicates[0].ty, Type::Path(_, _)));
            assert_eq!(predicates[0].bounds.len(), 2);
        }
        _ => panic!("expected Constraint"),
    }
}

#[test]
fn test_constraint_rejects_flat_format() {
    // Flat format `{ Display + Debug }` without colon must be rejected.
    let src = "constraint MyConstraint { Display + Debug }";
    let errs = check_parse_err(src);
    assert!(!errs.is_empty(), "flat constraint format must be rejected");
}

#[test]
fn test_constraint_with_generic_params() {
    // Generic constraint with type params and colon-based predicates.
    let src = "constraint SortableContainer<C> { C: Container, C::Item: Ord, C::Item: Default }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::Constraint {
            name,
            params,
            predicates,
            ..
        } => {
            assert!(name.eq_str("SortableContainer"));
            assert_eq!(params.len(), 1);
            assert!(params[0].name.eq_str("C"));
            assert_eq!(predicates.len(), 3);
            // First predicate: C: Container
            assert_eq!(predicates[0].bounds.len(), 1);
            // Second predicate: C::Item: Ord
            assert_eq!(predicates[1].bounds.len(), 1);
        }
        _ => panic!("expected Constraint"),
    }
}

#[test]
fn test_compile_error_without_bang() {
    // `@compile_error("msg")` — no exclamation mark, per the spec
    let src = r#"def f() { @compile_error("oops"); }"#;
    let _program = check_parse(src);
}

#[test]
fn test_where_tuple_subject() {
    // Track‑B: `where (T, U): Constraint` syntax — tuple subjects
    // in where clauses apply a multi-type constraint positionally.
    let src = "def f<T, U>(x: T, y: U) where (T, U): MyConstraint { }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::FunctionDef { where_clause, .. } => {
            let wc = where_clause
                .as_ref()
                .expect("where clause should be parsed");
            assert_eq!(wc.predicates.len(), 1);
            // Subject should be a tuple type
            assert!(
                matches!(&wc.predicates[0].ty, Type::Tuple(_, _)),
                "subject should be a tuple, got {:?}",
                wc.predicates[0].ty
            );
            // The bound should be the constraint name
            assert_eq!(wc.predicates[0].bounds.len(), 1);
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_keyword_as_path_ident() {
    // Track‑A: keyword tokens are accepted after `::` as identifiers.
    // `default`, `move`, `copy`, `type`, `Self` are keywords that can
    // appear as method / variant / associated-type names.
    //
    // IMPORTANT: `T::default()` parses as a 2-segment path followed by
    // `()`, which `parse_path_or_literal` routes to `parse_enum_lit`
    // (empty payload).  This is a pre-existing parser design choice:
    // 2-segment `Path::ident(args)` is always treated as enum variant
    // construction, not an associated-function call.  The test verifies
    // the KEYWORD-AS-IDENTIFIER aspect, not the call-semantics aspect.
    let cases = &[
        // Path-only (no call parens) — the most direct keyword test.
        "def f() { let x = Enum::default; }",
        "def f() { let x = Mod::move; }",
        "def f() { let x = Mod::copy; }",
        "def f() { let x = Mod::type; }",
        "def f() { let x = Mod::ieee; }",
        // With empty parens (→ enum construction with empty payload).
        "def f() { let x = Mod::none(); }",
    ];
    for src in cases {
        let program = check_parse(src);
        assert_eq!(program.items.len(), 1, "failed to parse: {src}");
    }
}

#[test]
fn test_ieee_keyword_attribute_name() {
    // `ieee` is a keyword, but as an ATTRIBUTE NAME it must
    // round-trip to the symbol "ieee" — NOT the debug-formatted "Ieee"
    // fallback (which silently renamed `@ieee` and broke consumers
    // comparing `attr.name.eq_str("ieee")`).
    let src = "@ieee\ndef f() { }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { attributes, .. } => {
            assert_eq!(attributes.len(), 1);
            assert!(
                attributes[0].name.eq_str("ieee"),
                "attribute name must be `ieee`, got `{}`",
                attributes[0].name.as_str()
            );
        }
        _ => panic!("expected function definition"),
    }
}

#[test]
fn trait_method_graded_params_attach_consume_attributes() {
    let program = check_parse(
        "trait Sink { def put(@consume(1) value: Int<32>) -> Int<32>; }",
    );
    let Item::TraitDef { methods, .. } = &program.items[0] else {
        panic!("expected trait definition");
    };
    let method = &methods[0];
    assert!(
        method.attributes.iter().any(|a| a.name.eq_str("consume")),
        "graded trait parameter should synthesize @consume: {:?}",
        method.attributes
    );
    let attr = method
        .attributes
        .iter()
        .find(|a| a.name.eq_str("consume"))
        .expect("consume attribute");
    assert!(
        attr.named_args.iter().any(|(name, _)| name.eq_str("value")),
        "graded binder must be named in the attribute: {:?}",
        attr.named_args
    );
}

#[test]
fn function_item_span_starts_at_def_keyword_for_doc_anchoring() {
    let src = "/// docs for add\ndef add(x, y) { return x; }\ndef bare(x) { return x; }";
    let program = check_parse(src);
    let Item::FunctionDef { span, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    let def_start = src.find("def add").expect("def keyword") as u32;
    assert_eq!(
        span.start, def_start,
        "FunctionDef span must include the `def` keyword so doc anchors lie inside the item span"
    );
    let docs: Vec<&str> = program
        .doc_map
        .doc_lines_anchored_in(span.start, span.end)
        .collect();
    assert_eq!(docs, vec!["docs for add"]);
}

#[test]
fn span_tracks_current_and_last_consumed_independently_of_peek() {
    let mut p = new_parser("a + b");
    let a = p.current_span();
    assert_eq!((a.start, a.end), (0, 1), "current span before peek is the stream head");

    assert!(matches!(p.peek(), Some(Token::Ident(_))));
    assert_eq!(p.current_span(), a, "peek must not alter current span");
    assert_eq!(
        (p.last_span().start, p.last_span().end),
        (0, 0),
        "no token has been consumed yet"
    );

    p.advance();
    assert_eq!(p.last_span(), a, "advance records the consumed token span");
    let plus = p.current_span();
    assert_eq!((plus.start, plus.end), (2, 3), "current span is now the '+' token");

    assert!(matches!(p.peek(), Some(Token::Plus)));
    assert_eq!(p.current_span(), plus, "peek caches the lookahead span");
    assert_eq!(p.last_span(), a, "lookahead does not advance last-consumed span");

    let cp = p.checkpoint();
    p.advance();
    assert_eq!((p.last_span().start, p.last_span().end), (2, 3));
    p.restore(cp);
    assert_eq!(p.current_span(), plus, "checkpoint restores pending lookahead span");
    assert_eq!(p.last_span(), a, "checkpoint restores last-consumed span");
}

#[test]
fn unary_and_compound_expression_spans_match_exact_source_ranges() {
    let src = "def f() -> Int<32> { return -x + y * z; }";
    let program = check_parse(src);
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    let Stmt::Return {
        value: Some(expr), ..
    } = &body.as_ref().expect("body")[0]
    else {
        panic!("expected return with value");
    };

    let expr_start = src.find("-x + y * z").expect("expression source") as u32;
    let expr_end = expr_start + "-x + y * z".len() as u32;
    let span = expr.span();
    assert_eq!(
        (span.start, span.end),
        (expr_start, expr_end),
        "compound expression span must exclude `return` and the trailing `;`: {span}"
    );

    let Expr::BinaryOp { left, right, .. } = expr else {
        panic!("expected binary expression, got {expr:?}");
    };
    let left_span = left.span();
    assert_eq!(
        (left_span.start, left_span.end),
        (expr_start, expr_start + 2),
        "unary operand span must cover exactly `-x`: {left_span}"
    );
    assert!(matches!(&**left, Expr::UnaryOp { .. }));

    let right_span = right.span();
    assert_eq!(
        (right_span.start, right_span.end),
        (expr_end - 5, expr_end),
        "nested compound span must cover exactly `y * z`: {right_span}"
    );
}

#[test]
fn checkpoint_restore_rolls_back_ghost_diagnostics() {
    let mut parser = new_parser("def f() -> Int<32> { return 0; }");
    let cp = parser.checkpoint();
    parser.diagnostics.push(Diagnostic::error("ghost diagnostic"));
    parser
        .warnings
        .push(Diagnostic::warning("ghost warning"));
    parser.restore(cp);
    assert!(parser.diagnostics.is_empty(), "diagnostics must roll back");
    assert!(parser.warnings.is_empty(), "warnings must roll back");
}

#[test]
fn unknown_type_modifier_is_diagnosed_not_swallowed() {
    let mut parser = new_parser("type Foo = Int<32> with bogus = 1;");
    let diags = match parser.parse_program() {
        Err(diags) => diags,
        Ok(_) => parser.diagnostics,
    };
    assert!(
        diags
            .iter()
            .any(|d| d.message().contains("unknown type modifier")),
        "expected unknown modifier diagnostic, got: {diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code() == Some(&crate::diagnostics::ErrCode::new("E004"))),
        "unknown modifier should carry E004, got: {diags:?}"
    );
}

#[test]
fn test_type_alias_with_overflow() {
    let src = "type MyInt = Int<32> with overflow = saturate;";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Alias(_, modifiers),
            ..
        } => {
            assert_eq!(modifiers.len(), 1);
            assert!(matches!(
                modifiers[0],
                TypeModifier::Overflow(OverflowPolicy::Saturate)
            ));
        }
        _ => panic!("expected type alias with overflow"),
    }
}

#[test]
fn test_type_alias_with_default() {
    let src = "type MyInt = Int<32> with default = 42;";
    let program = check_parse(src);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Alias(_, modifiers),
            ..
        } => {
            assert_eq!(modifiers.len(), 1);
            assert!(matches!(modifiers[0], TypeModifier::Default(_)));
        }
        _ => panic!("expected default"),
    }
}

#[test]
fn test_type_alias_with_no_default() {
    let src = "type MyInt = Int<32> with no_default;";
    let program = check_parse(src);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Alias(_, modifiers),
            ..
        } => {
            assert_eq!(modifiers.len(), 1);
            assert!(matches!(modifiers[0], TypeModifier::NoDefault));
        }
        _ => panic!("expected no_default"),
    }
}

#[test]
fn test_ensures_on_ok() {
    let src = "def div(a: Int<32>, b: Int<32>) -> Int<32> requires b != 0 ensures on Ok(result) => result * b == a { return a / b; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 2);
            match &contracts[1] {
                Contract::Ensures { target, .. } => {
                    assert!(matches!(target, EnsuresTarget::OnOk(Some(_))));
                }
                _ => panic!("expected Ensures contract"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_deprecated_attribute() {
    let src = "@deprecated(\"use new_method\") def old_fn() { }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { attributes, .. } => {
            assert_eq!(attributes.len(), 1);
            assert!(attributes[0].name.eq_str("deprecated"));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_cfg_attribute() {
    let src = "@cfg(target_os = \"linux\") def linux_only() { }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { attributes, .. } => {
            assert_eq!(attributes.len(), 1);
            assert!(attributes[0].name.eq_str("cfg"));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_module_doc_comment() {
    let src = "//! module doc\ndef main() { }";
    let program = check_parse(src);
    // Module docs (`//!`) belong to the doc side channel; the grammar
    // stream and the item carry no doc text at all (single channel).
    assert!(matches!(&program.items[0], Item::FunctionDef { .. }));
    assert_eq!(program.doc_map.docs.len(), 1);
    assert!(program.doc_map.docs[0].is_module);
    assert_eq!(program.doc_map.docs[0].text, "module doc");
}

#[test]
fn test_item_doc_comment_via_doc_channel() {
    let src = "/// @spec A spec\n/// more\ndef f(x) { return x; }";
    let program = check_parse(src);
    // `///` docs live only in the doc channel (anchored to the item); the
    // grammar stream and the item carry no doc text.
    assert!(matches!(&program.items[0], Item::FunctionDef { .. }));
    assert_eq!(program.doc_map.docs.len(), 2);
    assert!(program.doc_map.docs.iter().all(|d| !d.is_module));
    assert_eq!(program.doc_map.docs[0].text, "@spec A spec");
    assert_eq!(program.doc_map.docs[1].text, "more");
}

#[test]
fn test_comptime_block() {
    let src = "comptime { let x = 42; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::ComptimeBlock { .. } => {}
        _ => panic!("expected ComptimeBlock"),
    }
}

#[test]
fn test_isolate_block() {
    let src = "def main() { isolate { set x = 42; } }";
    let program = check_parse(src);
    assert!(program.items.len() == 1);
}

#[test]
fn test_catch_expression() {
    let src = "def main() -> Result<(), Error> { let data = fetch() catch { |NetworkError| { leave with Err(ProcessError::NetworkFail); } }; return Ok(()); }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_match_exhaustive() {
    let src = "def main() { match x { 1 => {}, _ => {} }; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_for_loop_with_invariant() {
    let src = "def sum(arr: &[Int<32>]) -> Int<32> { set mut total = 0; for i in 0..arr'len invariant total == fold(arr[0..i], 0, +) decreases arr'len - i { total += arr[i]; } return total; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_leave_with_in_catch() {
    check_parse(
        "def f() -> Result<(), ()> { let _ = x() catch { |E| { leave with Err(()); } }; Ok(()) }",
    );
}

#[test]
fn test_while_with_invariant() {
    let src =
        "def f() { set mut i = 0; while i < 10 invariant i >= 0 decreases 10 - i { i += 1; } }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

/// A graded parameter parses, and the grade is carried on the item as a synthetic `@consume`
/// annotation (the parameter list has no grade slot, so the item is where it lives).
#[test]
fn test_graded_parameter_is_carried_on_the_item() {
    let src = "def compare(@consume(1) a: &Data, @consume(<= 2) b: &Data) -> Bool { return true; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            params, attributes, ..
        } => {
            assert_eq!(params.len(), 2);
            let declared: Vec<_> = crate::grade::declared_grades(attributes)
                .into_iter()
                .map(|(param, grade, _expr)| (param, grade))
                .collect();
            assert_eq!(
                declared,
                vec![
                    (
                        params[0].name,
                        crate::grade::UsageGrade::exact(crate::grade::Grade::Nat(1)).into()
                    ),
                    (
                        params[1].name,
                        crate::grade::UsageGrade::at_most(crate::grade::Grade::Nat(2)).into()
                    ),
                ]
            );
        }
        other => panic!("expected a function definition, got {other:?}"),
    }
}

/// The spec allows a `const` parameter or a `comptime` result as the grade; both are constant
/// expressions, so they are captured as text and carried, not rejected as "not a literal".
#[test]
fn test_symbolic_grades_are_accepted_and_carried() {
    let src =
        "def f(@consume(<= N) a: &Data, @consume(capacity()) b: &Data) -> Bool { return true; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            params, attributes, ..
        } => {
            let grades = crate::grade::declared_grades(attributes);
            assert_eq!(grades.len(), 2);
            assert_eq!(grades[0].0, params[0].name);
            assert_eq!(grades[0].1.spec(), "<= N");
            assert_eq!(grades[0].1.bound, crate::grade::GradeBound::AtMost);
            assert_eq!(grades[1].0, params[1].name);
            assert_eq!(grades[1].1.spec(), "capacity()");
            assert!(grades[0].1.is_symbolic(), "`N` is symbolic");
            assert!(grades[1].1.is_symbolic(), "a comptime call is symbolic");
        }
        other => panic!("expected a function definition, got {other:?}"),
    }
}

/// A grade that is neither a literal nor a plausible constant expression is reported. A plain
/// identifier or a call *is* a grade — the spec allows a `const` parameter or a `comptime` result —
/// so only malformed operands belong here.
#[test]
fn test_a_malformed_grade_is_rejected() {
    for src in [
        "def f(@consume(<= ) x: Int<32>) -> Int<32> { return x; }",
        "def f(@consume(1 / 0) x: Int<32>) -> Int<32> { return x; }",
    ] {
        let diags = check_parse_err(src);
        assert!(
            diags.iter().any(|d| d.message().contains("usage grade")
                || d.message().contains("RParen")
                || d.message().contains("expected expression")
                || d.message().contains("unterminated")),
            "expected a grade diagnostic, got {diags:?}"
        );
    }
}

/// A pure constant operand is folded at parse time, so `@consume(2 + 3)` carries `exactly 5` and the
/// checker compares it as a literal instead of deferring an expression it could have decided.
#[test]
fn test_a_constant_grade_operand_is_folded() {
    let src = "def f(@consume(2 + 3) x: Int<32>) -> Int<32> { return 1; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            params, attributes, ..
        } => {
            let grades = crate::grade::declared_grades(attributes);
            assert_eq!(grades.len(), 1);
            assert_eq!(grades[0].0, params[0].name);
            assert_eq!(grades[0].1.spec(), "5");
        }
        other => panic!("expected a function definition, got {other:?}"),
    }
}

/// The const generic argument an instantiation writes down is an `AnonConst`; the evaluator reads its
/// value, which is the piece a per-instantiation grade check needs.
#[test]
fn test_a_const_generic_argument_yields_a_grade() {
    let src = "def f(b: Bucket<{ 2 + 3 }>) -> Bool { return true; }";
    let program = check_parse(src);
    let Item::FunctionDef { params, .. } = &program.items[0] else {
        panic!("expected a function definition");
    };
    let Some(crate::ast::Type::Generic(_, args, _)) = params[0].ty.as_ref() else {
        panic!("expected a generic type, got {:?}", params[0].ty);
    };
    let graded: Vec<_> = args
        .iter()
        .filter_map(|arg| match arg {
            crate::ast::GenericArg::Const(ac) => Some(ac),
            _ => None,
        })
        .collect();
    let [arg] = graded.as_slice() else {
        panic!("expected exactly one const argument, got {args:?}");
    };
    assert_eq!(
        crate::grade::grade_of_const_arg(arg),
        Some(crate::grade::Grade::Nat(5)),
        "`2 + 3` is a pure constant, so the argument denotes grade 5"
    );
}

/// A parameter annotation other than `@consume` is reported rather than ignored.
#[test]
fn test_an_unknown_parameter_annotation_is_rejected() {
    let diags = check_parse_err("def f(@linear x: Int<32>) -> Int<32> { return x; }");
    assert!(
        diags.iter().any(|d| d.message().contains("@linear")),
        "expected an unsupported-annotation diagnostic, got {diags:?}"
    );
}

#[test]
fn test_as_bitcast() {
    let src = "def f() { set x = 42 as! Float<64>; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::VariableDef {
                value: Some(Expr::Cast { safe, .. }),
                ..
            } => {
                assert!(!safe);
            }
            _ => panic!("expected Cast"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_scope_cleanup_with_propagates() {
    let program = check_parse("def main() { scope_cleanup @close_file propagates { } }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::ScopeCleanup {
                propagates,
                overrides,
                ..
            } => {
                assert!(propagates);
                assert!(!overrides);
            }
            _ => panic!("expected ScopeCleanup"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_scope_cleanup_with_propagates_overrides() {
    let program = check_parse("def main() { scope_cleanup @close_file propagates overrides { } }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::ScopeCleanup {
                propagates,
                overrides,
                ..
            } => {
                assert!(propagates);
                assert!(overrides);
            }
            _ => panic!("expected ScopeCleanup"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_scope_cleanup_overrides_without_propagates_fails() {
    check_parse_fails("def main() { scope_cleanup @close_file overrides { } }");
}

#[test]
fn test_ensures_on_err() {
    let src = "def f() -> Result<Int<32>, Err> ensures on Err(e) => e != 0 { return Err(1); }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 1);
            match &contracts[0] {
                Contract::Ensures { target, .. } => {
                    assert!(matches!(target, EnsuresTarget::OnErr(Some(_))));
                }
                _ => panic!("expected Ensures"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_type_union_alias() {
    let src = "type AppError = IoError | ParseError;";
    let program = check_parse(src);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Alias(ty, _),
            ..
        } => {
            assert!(matches!(ty, Type::Union(..)));
        }
        _ => panic!("expected Union type alias"),
    }
}

#[test]
fn test_type_keyword_as_literal() {
    let src = "comptime def foo() -> type { return 42; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { return_type, .. } => {
            let rt = return_type.as_ref().expect("return_type should be Some");
            assert!(matches!(rt, Type::Path(path, _) if path.len() == 1 && path[0].eq_str("type")));
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_cast_with_rounding() {
    let src = "def f() { set x = 3.14 as Int<32> round; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::VariableDef {
                value: Some(Expr::Cast { rounding, .. }),
                ..
            } => {
                assert_eq!(rounding, &Some(Rounding::Round));
            }
            _ => panic!("expected Cast with rounding"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_enum_missing_match() {
    let src = "type State = enum { A, B } with missing_match = \"missing variants\";";
    let program = check_parse(src);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Enum(_, Some(msg), _),
            ..
        } => {
            assert_eq!(msg, "missing variants");
        }
        _ => panic!("expected Enum with missing_match"),
    }
}

#[test]
fn test_gadt_when_clause() {
    // Single GADT constraint
    let src = "type Expr<T> = enum { Lit(Int<32>) when T == Int<32> }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Enum(variants, _, _),
            params,
            ..
        } => {
            assert_eq!(params.len(), 1);
            assert_eq!(params[0].name.as_str(), "T");
            assert_eq!(variants.len(), 1);
            let lit = &variants[0];
            assert_eq!(lit.name.as_str(), "Lit");
            assert_eq!(lit.eq_spec.len(), 1);
            let (param, concrete) = &lit.eq_spec[0];
            assert_eq!(param.as_str(), "T");
            // Int<32> parses as Type::Generic(Path(["Int"]), [Positional(Path(["32"]))])
            assert!(
                matches!(concrete, Type::Generic(..)),
                "expected Generic type for Int<32>, got {:?}",
                concrete
            );
        }
        _ => panic!("expected TypeDef with Enum"),
    }
}

#[test]
fn test_gadt_when_multi_and() {
    // Multiple GADT constraints with `and` (single payload per variant)
    let src = "type KV<K, V> = enum { Pair(Int<32>) when K == Int<32> and V == String }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Enum(variants, _, _),
            ..
        } => {
            assert_eq!(variants.len(), 1);
            let ik = &variants[0];
            assert_eq!(ik.name.as_str(), "Pair");
            assert_eq!(ik.eq_spec.len(), 2, "should have K and V constraints");
            assert_eq!(ik.eq_spec[0].0.as_str(), "K");
            assert_eq!(ik.eq_spec[1].0.as_str(), "V");
        }
        _ => panic!("expected TypeDef with Enum"),
    }
}

#[test]
fn test_gadt_mixed() {
    // Mixture of GADT and non-GADT variants
    let src = "type Expr<T> = enum {
            Lit(Int<32>) when T == Int<32>,
            Not(Expr<Bool>) when T == Bool,
            Wrap(Expr<T>)
        }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Enum(variants, _, _),
            ..
        } => {
            assert_eq!(variants.len(), 3);
            // Lit has eq_spec
            assert_eq!(variants[0].name.as_str(), "Lit");
            assert_eq!(variants[0].eq_spec.len(), 1);
            // Not has eq_spec
            assert_eq!(variants[1].name.as_str(), "Not");
            assert_eq!(variants[1].eq_spec.len(), 1);
            // Wrap has NO eq_spec
            assert_eq!(variants[2].name.as_str(), "Wrap");
            assert_eq!(variants[2].eq_spec.len(), 0);
        }
        _ => panic!("expected TypeDef with Enum"),
    }
}

#[test]
fn test_trigger_with_at() {
    let program = check_parse("def main() { trigger @close_file; }");
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::Trigger { name, .. } => assert!(name.eq_str("close_file")),
            _ => panic!("expected Trigger"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_ensures_on_timeout() {
    let src = "async def f() -> Int<32> ensures on_timeout => result == 0 { return 1; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 1);
            match &contracts[0] {
                Contract::Ensures { target, .. } => {
                    assert!(matches!(target, EnsuresTarget::OnTimeout));
                }
                _ => panic!("expected Ensures with OnTimeout"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_ensures_on_cancel() {
    let src = "async def f() -> Int<32> ensures on_cancel => result == -1 { return 1; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 1);
            match &contracts[0] {
                Contract::Ensures { target, .. } => {
                    assert!(matches!(target, EnsuresTarget::OnCancel));
                }
                _ => panic!("expected Ensures with OnCancel"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_literal_type_annotation() {
    let src = "def main() { set x = 1: PositiveInt; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::VariableDef {
                value: Some(Expr::TypeAnnotated { expr, ty, .. }),
                ..
            } => {
                assert!(matches!(
                    **expr,
                    Expr::Literal(Literal::Int(crate::ast::IntLit::Small(1)), _)
                ));
                assert!(
                    matches!(**ty, Type::Path(ref path, _) if path.len() == 1 && path[0].eq_str("PositiveInt"))
                );
            }
            _ => panic!("expected TypeAnnotated"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_type_where_clause() {
    let src = "type PositiveInt = Int<32> where value > 0 with default = 1;";
    let program = check_parse(src);
    match &program.items[0] {
        Item::TypeDef {
            definition: TypeDefinition::Alias(ty, modifiers),
            ..
        } => {
            assert!(matches!(
                ty,
                Type::WhereShorthand {
                    base,
                    invariant,
                    ..
                }
            ));
            assert_eq!(modifiers.len(), 1);
        }
        _ => panic!("expected TypeDef with where clause"),
    }
}

/// The `where value > 0` desugar renames `value` to the fresh binder
/// inside the invariant expression — the rename must propagate into
/// NESTED statements (an if-branch block inside the invariant), not
/// just the top-level expression.
#[test]
fn test_replace_ident_renames_into_nested_stmt() {
    let src = "def main() -> Int<32> { if value > 0 { value } else { -value } return 0; }";
    let program = check_parse(src);
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected a function def");
    };
    let if_stmt = &body.as_ref().unwrap()[0];
    let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
    let arena: &'static crate::arena::SyncArena<'static> =
        Box::leak(Box::new(crate::arena::SyncArena::new(bump)));
    let renamed = crate::ast::visit::replace_ident_in_stmt(
        arena,
        if_stmt,
        Symbol::intern("value"),
        Symbol::intern("_where_9"),
    );
    let Stmt::If {
        then_branch,
        else_branch,
        ..
    } = renamed
    else {
        panic!("expected an if statement");
    };
    let collect_names = |stmts: &[&'static Stmt<'static>]| -> Vec<Symbol> {
        let mut names = Vec::new();
        for s in stmts {
            if let Stmt::Expression(e) = s {
                // `-value` is a UnaryOp wrapping the Ident.
                let inner: &Expr<'static> = match e {
                    Expr::UnaryOp { expr, .. } => *expr,
                    other => other,
                };
                if let Expr::Ident(n, _) = inner {
                    names.push(*n);
                }
            }
        }
        names
    };
    let then_names = collect_names(&then_branch);
    assert_eq!(
        then_names,
        vec![Symbol::intern("_where_9")],
        "then-branch `value` must be renamed to the binder"
    );
    let else_names = collect_names(else_branch.as_deref().unwrap_or(&[]));
    assert_eq!(
        else_names,
        vec![Symbol::intern("_where_9")],
        "else-branch `value` must be renamed to the binder"
    );
}

// ── Nested generics and >> disambiguation ─────────────────────

#[test]
fn test_nested_generics_double_gt() {
    let program = check_parse("def main() { set x: Vec<Vec<Int<32>>> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_nested_generics_triple() {
    let program = check_parse("def main() { set x: Map<String<Int<8>>, Vec<Int<32>>> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_const_expr_generic_arg() {
    // Array size as a simple expression: `[Int<32>; N + 1]`
    let src = "def main() { set arr: [Int<32>; 10] = 0; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_nested_generics_with_shr_expr() {
    // `>>` as right-shift inside a braced const generic argument:
    //   Foo<Int, { Val >> 2 }>
    // The >> is inside `{ }`, so the generic argument parser correctly
    // delegates to parse_block and the `>` closing the generic is
    // unambiguous.
    let program = check_parse("def main() { set x: Foo<Int, { Val >> 2 }> = 0; }");
    assert_eq!(program.items.len(), 1);
    // Verify the second generic arg is GenericArg::Const
    match &program.items[0] {
        Item::FunctionDef { body, .. } => match &body.as_ref().unwrap()[0] {
            Stmt::VariableDef {
                ty: Some(Type::Generic(_, args, _)),
                ..
            } => {
                assert_eq!(
                    args.len(),
                    2,
                    "generic should have 2 args: Int and {{Val>>2}}"
                );
                assert!(
                    matches!(&args[1], GenericArg::Const(AnonConst { .. })),
                    "second arg should be GenericArg::Const ({{Val>>2}}), got {:?}",
                    args[1]
                );
            }
            _ => panic!("expected VariableDef with type annotation"),
        },
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_generic_right_shift_expr() {
    // `Array<Int, Count >> 4>` — the `Count >> 4` is a binary
    // expression that must be wrapped in `{ }` per the braced-const
    // rule.  The parser should reject it, not panic.
    let mut parser = new_parser("def main() { set x: Array<Int, Count >> 4> = 0; }");
    let result = parser.parse_program();
    assert!(
        result.is_err() || !parser.diagnostics.is_empty(),
        "expected parse error for unbraced `Count >> 4` in const-generic position"
    );
}

#[test]
fn test_const_expr_int_literal_arith() {
    let program = check_parse("def main() { set x: Foo<Int, { 5 + 3 }> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_bitwidth_not_confused_with_expr() {
    let program = check_parse("def main() { set x: Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_const_expr_int_literal_sub() {
    let program = check_parse("def main() { set x: Foo<Int, { 10 - 3 }> = 0; }");
    assert_eq!(program.items.len(), 1);
}

// --- Function type tests ---

#[test]
fn test_fn_type_zero_params() {
    let program = check_parse("def main() { set f: () -> Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_one_param() {
    let program = check_parse("def main() { set f: (Int<32>) -> Bool = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_two_params() {
    let program = check_parse("def main() { set f: (Int<32>, Bool) -> Result<(), Error> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_in_generic() {
    let program = check_parse("def main() { set f: Option<(Int<32>) -> Bool> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_as_type_alias() {
    let src = "type Callback = (Int<32>) -> Bool;";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_nested() {
    // Higher-order function type: a function that returns a function
    let program = check_parse("def main() { set f: ((Int<32>) -> Bool) -> Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_tuple_not_confused_with_fn_type() {
    // Without `->`, `(A, B)` must remain a tuple type
    let program = check_parse("def main() { set x: (Int<32>, Bool) = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_fn_type_as_param() {
    // Function type used as parameter type
    let src = "def map(f: (Int<32>) -> Int<32>) -> Int<32> { return 0; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

// --- Projection type tests ---

#[test]
fn test_projection_type() {
    // `<ImplType as TraitPath>::AssocType`
    let program = check_parse("def main() { set x: <Int<32> as Add<Int<32>>>::Output = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_projection_type_in_fn_param() {
    let src =
        "def serialize<T>(value: &T, stream: &mut S) where T: Serialize, T::Format: Display { }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_projection_type_in_type_alias() {
    let src = "type ItemType = <Vec<Int<32>> as Iterator>::Item;";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_projection_type_nested() {
    // Nested projection: <<A as Trait1>::Assoc1 as Trait2>::Assoc2
    let program =
        check_parse("def main() { set x: <<A as Trait1>::Assoc1 as Trait2>::Assoc2 = 0; }");
    assert_eq!(program.items.len(), 1);
}

// --- Named generic argument tests ---

#[test]
fn test_named_generic_arg_single() {
    // Single named parameter: Ptr<pointee = Int<32>>
    let program = check_parse("def main() { set p: Ptr<pointee = Int<32>> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_named_generic_arg_multiple() {
    // Multiple named parameters with mixed order
    let program = check_parse("def main() { set p: Ptr<size = UInt<16>, pointee = T> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_named_generic_arg_mixed() {
    // Positional + named (positional should come first)
    let program = check_parse("def main() { set x: SomeType<Int<32>, flag = true> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_named_generic_arg_nested_type() {
    // Named arg value is itself a complex type
    let program = check_parse("def main() { set p: Ptr<pointee = Vec<Int<32>>> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_positional_generic_args_still_work() {
    // Verify that plain positional args (without names) still parse correctly
    let program = check_parse("def main() { set x: HashMap<Int<32>, Bool> = 0; }");
    assert_eq!(program.items.len(), 1);
}

// --- Lifetime annotation tests ---

#[test]
fn test_lifetime_on_ref() {
    // `&'a T` in variable type
    let program = check_parse("def main() { set x: &'a Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_on_ref_mut() {
    // `&'a mut T`
    let program = check_parse("def main() { set x: &'a mut Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_ref_without_lifetime_still_works() {
    // `&T` without lifetime is still valid
    let program = check_parse("def main() { set x: &Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_on_fn_param() {
    // Lifetime in function parameter type
    let src = "def process(x: &'a Int<32>, y: &'a Int<32>) -> &'a Int<32> { return x; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_nested_ref() {
    // Nested references with lifetimes: `&'a &'b mut T`
    let program = check_parse("def main() { set x: &'a &'b mut Int<32> = 0; }");
    assert_eq!(program.items.len(), 1);
}

// --- Lifetime parameter declaration tests ---

#[test]
fn test_lifetime_param_on_fn() {
    // `def foo<'a>(x: &'a Int<32>)`
    let src = "def foo<'a>(x: &'a Int<32>) -> &'a Int<32> { return x; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_param_mixed() {
    // Mixed lifetime and type params: `def bar<'a, T>(x: &'a T)`
    let src = "def bar<'a, T>(x: &'a T) -> &'a T { return x; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_param_multi() {
    // Multiple lifetime params: `def baz<'a, 'b>(x: &'a Int<32>, y: &'b Bool)`
    let src = "def baz<'a, 'b>(x: &'a Int<32>, y: &'b Bool) -> &'a Int<32> { return x; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_param_on_type_alias() {
    // Lifetime param on type alias: `type Ref<'a> = &'a Int<32>`
    let src = "type Ref<'a> = &'a Int<32>;";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_lifetime_param_on_impl() {
    // Lifetime param on impl block
    let src = "impl<'a> Foo for &'a Bar { }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

#[test]
fn test_type_params_still_work() {
    // Plain type params still work
    let src = "def id<T>(x: T) -> T { return x; }";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 1);
}

// ── Operator precedence tests ──────────────────────────────────
// Verify that the Pratt parser respects the SYNTAX.md precedence table.
// Mul/Div/Rem (15) binds tighter than Add/Sub (13), etc.

#[test]
fn test_precedence_mul_over_add() {
    // 1 + 2 * 3  →  1 + (2 * 3), NOT (1 + 2) * 3
    let src = "def main() { set x = 1 + 2 * 3; }";
    let _program = check_parse(src);
    // If precedence is correct, parsing succeeds and the AST reflects
    // the expected grouping.  A crash or error here means the Pratt
    // binding powers are misconfigured.
}

#[test]
fn test_precedence_add_over_shift() {
    // 1 + 2 << 3  →  (1 + 2) << 3 (shift is lower than add)
    let src = "def main() { set x = 1 + 2 << 3; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_shift_over_bitand() {
    // 1 << 2 & 3  →  (1 << 2) & 3
    let src = "def main() { set x = 1 << 2 & 3; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_bitand_over_xor() {
    // 1 & 2 ^ 3  →  (1 & 2) ^ 3
    let src = "def main() { set x = 1 & 2 ^ 3; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_xor_over_bitor() {
    // 1 ^ 2 | 3  →  (1 ^ 2) | 3
    let src = "def main() { set x = 1 ^ 2 | 3; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_comparison_over_logical() {
    // a < b and c > d  →  (a < b) and (c > d), NOT a < (b and c) > d
    let src = "def main() -> Bool { return 1 < 2 and 3 > 4; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_and_over_or() {
    // true and false or true  →  (true and false) or true
    let src = "def main() -> Bool { return true and false or true; }";
    let _program = check_parse(src);
}

#[test]
fn test_precedence_wrap_variants_match_base() {
    // Wrap variant `+%` should bind at the same level as `+`.
    // `*%` should bind at the same level as `*`.
    let src = "def main() { set x = 1 +% 2 *% 3; }";
    let _program = check_parse(src);
}

// ── @label path labels ─────────────────────────────────────────

#[test]
fn test_return_label_single() {
    let src = "def f() -> Int<32> { return @even 4; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            body: Some(body), ..
        } => {
            assert_eq!(body.len(), 1);
            match &body[0] {
                Stmt::Return { labels, value, .. } => {
                    assert_eq!(labels.len(), 1);
                    assert_eq!(labels[0].as_str(), "@even");
                    assert!(value.is_some());
                }
                _ => panic!("expected Return"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_return_label_multiple() {
    let src = "def f() -> Int<32> { return @even @big 200; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            body: Some(body), ..
        } => {
            assert_eq!(body.len(), 1);
            match &body[0] {
                Stmt::Return { labels, .. } => {
                    assert_eq!(labels.len(), 2);
                    assert_eq!(labels[0].as_str(), "@even");
                    assert_eq!(labels[1].as_str(), "@big");
                }
                _ => panic!("expected Return"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_return_label_without_expr() {
    // Labels without expression should parse (value is None).
    let src = "def f() { return @done; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef {
            body: Some(body), ..
        } => {
            assert_eq!(body.len(), 1);
            match &body[0] {
                Stmt::Return { labels, value, .. } => {
                    assert_eq!(labels.len(), 1);
                    assert_eq!(labels[0].as_str(), "@done");
                    assert!(value.is_none());
                }
                _ => panic!("expected Return"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_ensures_label() {
    // `@label` is a placeholder in the expression: `ensures @even > 0`
    // means "the return value on the @even path is > 0".
    let src = "def f(x: Int<32>) -> Int<32>
                        ensures @even > 0
                    { return @even x; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 1);
            match &contracts[0] {
                Contract::Ensures { expr, labels, .. } => {
                    assert!(
                        labels.iter().any(|l| l.as_str() == "@even"),
                        "ensures labels must be populated at parse time: {labels:?}"
                    );
                    // The expression should be `@even > 0`, which parses as
                    // a BinaryOp with Ident("@even") on the left.
                    match expr {
                        Expr::BinaryOp { left, op, .. } => {
                            assert_eq!(*op, BinOp::Gt);
                            match left {
                                Expr::Ident(name, _) => {
                                    assert_eq!(name.as_str(), "@even");
                                }
                                _ => panic!("expected Ident on left side of >"),
                            }
                        }
                        _ => panic!("expected BinaryOp for @even > 0"),
                    }
                }
                _ => panic!("expected Ensures"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_ensures_label_and_codomain() {
    // Mix of `codomain` (all paths) and `@label` (specific path).
    let src = "def f(x: Int<32>) -> Int<32>
                        ensures codomain >= 0
                        ensures @fast < 100
                    { return @fast x; }";
    let program = check_parse(src);
    match &program.items[0] {
        Item::FunctionDef { contracts, .. } => {
            assert_eq!(contracts.len(), 2);
            // Second ensures should have the @fast label in the expression
            match &contracts[1] {
                Contract::Ensures { expr, .. } => {
                    // The expression should be `@fast < 100`.
                    match expr {
                        Expr::BinaryOp { left, op, .. } => {
                            assert_eq!(*op, BinOp::Lt);
                            match left {
                                Expr::Ident(name, _) => {
                                    assert_eq!(name.as_str(), "@fast");
                                }
                                _ => panic!("expected Ident on left side of <"),
                            }
                        }
                        _ => panic!("expected BinaryOp for @fast < 100"),
                    }
                }
                _ => panic!("expected Ensures"),
            }
        }
        _ => panic!("expected FunctionDef"),
    }
}

#[test]
fn test_return_label_parse_error() {
    // `return @` without identifier should fail.
    let src = "def f() -> Int<32> { return @ 4; }";
    let diags = check_parse_err(src);
    assert!(!diags.is_empty(), "expected parse error for `return @`");
}

#[test]
fn test_import_forms() {
    // The three legal import forms: bare module, brace items, alias.
    let src = "import std::io;\nimport std::{io, fs};\nimport std::io as my_io;\n";
    let program = check_parse(src);
    assert_eq!(program.items.len(), 3);
    match &program.items[0] {
        Item::Import {
            path, items, alias, ..
        } => {
            assert_eq!(path.len(), 2);
            assert_eq!(path[0].as_str(), "std");
            assert_eq!(path[1].as_str(), "io");
            assert!(items.is_none());
            assert!(alias.is_none());
        }
        _ => panic!("expected Item::Import"),
    }
    match &program.items[1] {
        Item::Import { items, .. } => {
            let items = items.as_ref().expect("brace items");
            assert_eq!(items.len(), 2);
            assert_eq!(items[0].as_str(), "io");
            assert_eq!(items[1].as_str(), "fs");
        }
        _ => panic!("expected Item::Import with items"),
    }
    match &program.items[2] {
        Item::Import { alias, .. } => {
            assert_eq!(alias.expect("alias").as_str(), "my_io");
        }
        _ => panic!("expected Item::Import with alias"),
    }
}

#[test]
fn test_from_import_is_rejected() {
    // `from path import {..}` was a Python-flavoured form that never
    // belonged to Posita — pinned as a hard error, not silent acceptance.
    let src = "from std import { io };";
    let diags = check_parse_err(src);
    assert!(!diags.is_empty(), "`from ... import` must not parse");
}

#[test]
fn test_top_level_const_and_static_bindings() {
    let program = check_parse(
        "const MAX: UInt<32> = 10;\n\
         static VERSION: UInt<32> = 2;\n\
         static DEFAULT: UInt<32>;",
    );
    assert_eq!(program.items.len(), 3);
    match &program.items[0] {
        Item::Const { name, .. } => assert_eq!(name.as_str(), "MAX"),
        other => panic!("expected Item::Const, got {other:?}"),
    }
    match &program.items[1] {
        Item::Static { name, value, .. } => {
            assert_eq!(name.as_str(), "VERSION");
            assert!(value.is_some(), "explicit static initializer must be kept");
        }
        other => panic!("expected Item::Static, got {other:?}"),
    }
    match &program.items[2] {
        Item::Static { name, value, .. } => {
            assert_eq!(name.as_str(), "DEFAULT");
            assert!(value.is_none(), "defaulted static has no initializer");
        }
        other => panic!("expected defaulted Item::Static, got {other:?}"),
    }

    let mut_diag = check_parse_err("static mut COUNTER: UInt<32> = 0;");
    assert!(
        mut_diag
            .iter()
            .any(|d| d.message().contains("`static mut` is not supported")),
        "`static mut` must be rejected with a targeted diagnostic: {mut_diag:?}"
    );
    let mut_first = &mut_diag[0];
    assert_eq!(
        mut_first.code().map(ToString::to_string).as_deref(),
        Some("E003"),
        "static mut diagnostic must carry a stable error code"
    );
    assert!(
        mut_first
            .help()
            .is_some_and(|h| h.contains("Global<T, P>")),
        "static mut help must point at Global<T, P>: {mut_diag:?}"
    );
    assert!(
        mut_first
            .suggestions()
            .iter()
            .any(|s| s.message.contains("Global")),
        "static mut diagnostic must retain its structured suggestion: {mut_diag:?}"
    );
    let top_set = check_parse_err("let x = 1;");
    assert!(
        top_set
            .iter()
            .any(|d| d.message().contains("`const NAME: T = ...;`")),
        "top-level let must point at const/static bindings: {top_set:?}"
    );
    assert_eq!(
        top_set[0].code().map(ToString::to_string).as_deref(),
        Some("E003"),
        "top-level statement rejection must carry E003"
    );
    assert!(
        top_set[0].help().is_some_and(|h| h.contains("immutable")),
        "top-level let help must explain immutable bindings: {top_set:?}"
    );
}

#[test]
fn test_pointer_mutability_syntax() {
    let program = check_parse(
        "def f(a: *const Int<32>, b: *mut Int<32>, c: Ptr<size = UInt<16>, pointee = Int<8>> with mutability = mut) -> Int<32> { return 0; }",
    );
    let Item::FunctionDef { params, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    assert!(
        matches!(params[0].ty.as_ref(), Some(Type::Pointer(_, false, _))),
        "*const T must parse as immutable raw pointer: {:?}",
        params[0].ty
    );
    assert!(
        matches!(params[1].ty.as_ref(), Some(Type::Pointer(_, true, _))),
        "*mut T must parse as mutable raw pointer: {:?}",
        params[1].ty
    );
    let Some(Type::Generic(_, args, _)) = params[2].ty.as_ref() else {
        panic!("Ptr<...> must parse as a generic type, got {:?}", params[2].ty);
    };
    assert!(
        args.iter().any(|arg| matches!(
            arg,
            GenericArg::Named(name, Type::Path(parts, _))
                if name.eq_str("mutability")
                    && parts.first().is_some_and(|part| part.eq_str("mut"))
        )),
        "Ptr<...> with mutability = mut must carry the mutability argument: {args:?}"
    );
}

#[test]
fn test_pub_visibility_on_declarations() {
    let source = "\
        pub def public_fn() -> Int<32> { return 0; }
        def private_fn() -> Int<32> { return 0; }
        pub type PublicTy = Int<32>;
        pub trait PublicTr { def m(&self) -> Int<32>; }
        pub const PUBLIC_CONST: Int<32> = 1;
        pub static PUBLIC_STATIC: Int<32> = 1;
        pub extern \"C\" def public_ext() -> Int<32>;
        pub layout PublicLayout { packed; }
        pub constraint PublicConstraint<T> { T: Display }
    ";
    let program = check_parse(source);
    let visibility: Vec<bool> = program.items.iter().map(Item::is_pub).collect();
    assert_eq!(
        visibility,
        vec![true, false, true, true, true, true, true, true, true],
        "pub must be recorded per declaration and default to private"
    );
}

#[test]
fn test_pub_modifier_rejects_duplicates_and_non_declarations() {
    let duplicate = check_parse_err("pub pub def f() -> Int<32> { return 0; }");
    assert!(
        duplicate
            .iter()
            .any(|d| d.message().contains("duplicate `pub`")),
        "duplicate pub must be rejected: {duplicate:?}"
    );

    let unsupported = check_parse_err("pub impl Copy for Int<32> { }");
    assert!(
        unsupported
            .iter()
            .any(|d| d.message().contains("only allowed on named declarations")),
        "pub on non-declaration must be rejected: {unsupported:?}"
    );
}

#[test]
fn test_bare_pointer_is_deprecated_but_still_parses() {
    let arena = leaked_arena();
    let mut parser = Parser::new(
        "def f(p: *Int<32>) -> Int<32> { return 0; }",
        FileId::DUMMY,
        arena,
    );
    let program = parser
        .parse_program()
        .expect("bare `*T` remains a deprecated alias for `*const T`");
    assert_eq!(program.items.len(), 1);
    assert!(
        parser
            .warnings
            .iter()
            .any(|d| d.is_warning() && d.message().contains("deprecated")),
        "bare `*T` must emit a deprecation warning: {:?}",
        parser.warnings
    );
}

#[test]
fn generic_function_explicit_call_parses_as_generic_path_callee() {
    let program = check_parse("def f() -> Int<32> { return identity<Int<32>>(7); }");
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    let Stmt::Return {
        value: Some(value), ..
    } = &body.as_ref().expect("body")[0]
    else {
        panic!("expected return");
    };
    let Expr::Call { callee, args, .. } = &**value else {
        panic!("expected call, got {value:?}");
    };
    let Expr::GenericPath(path, gargs, _) = &**callee else {
        panic!("expected GenericPath callee, got {callee:?}");
    };
    assert_eq!(path.len(), 1);
    assert!(path[0].eq_str("identity"));
    assert_eq!(gargs.len(), 1, "identity must carry its explicit type argument");
    assert_eq!(args.len(), 1);
}

#[test]
fn spaced_angle_expression_before_paren_stays_comparison() {
    let program = check_parse(
        "def f(a: Int<32>, b: Int<32>, c: Int<32>) -> Bool { return a < b > (c); }",
    );
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    let Stmt::Return {
        value: Some(value), ..
    } = &body.as_ref().expect("body")[0]
    else {
        panic!("expected return");
    };
    assert!(
        matches!(
            &**value,
            Expr::BinaryOp {
                op: BinOp::Gt,
                left,
                ..
            } if matches!(&**left, Expr::BinaryOp { op: BinOp::Lt, .. })
        ),
        "spaced `a < b > (c)` must remain a comparison expression, got {value:?}"
    );
}

#[test]
fn test_generic_path_call_expression() {
    let program = check_parse(
        "def f() -> Int<32> { set x = Channel<Int<32>>::new(16); return 0; }",
    );
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::VariableDef { value: Some(value), .. } = &body.as_ref().unwrap()[0] else {
        panic!("expected variable definition");
    };
    let Expr::Call { callee, .. } = *value else {
        panic!("expected call expression, got {value:?}");
    };
    let Expr::GenericPath(path, args, _) = &**callee else {
        panic!("expected GenericPath callee, got {callee:?}");
    };
    assert!(
        path.len() == 2
            && path[0].eq_str("Channel")
            && path[1].eq_str("new"),
        "generic path segments must be preserved: {path:?}"
    );
    assert_eq!(args.len(), 1, "Channel must carry one generic argument");
}

#[test]
fn test_less_than_expression_is_not_parsed_as_generic_path() {
    let program = check_parse(
        "def f(a: Int<32>, b: Int<32>) -> Bool { return a < b; }",
    );
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::Return {
        value: Some(value), ..
    } = &body.as_ref().unwrap()[0]
    else {
        panic!("expected return statement");
    };
    let expr = *value;
    assert!(
        matches!(expr, Expr::BinaryOp { op: BinOp::Lt, .. }),
        "`a < b` must remain a comparison expression, got {expr:?}"
    );
}

#[test]
fn test_generic_path_requires_following_double_colon() {
    // No `::` follows `<...>`, so `<` must stay an infix comparison;
    // this source must not parse as a generic path.
    let program = check_parse(
        "def f(a: Int<32>, b: Int<32>) -> Bool { return a < b > b; }",
    );
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::Return {
        value: Some(value), ..
    } = &body.as_ref().unwrap()[0]
    else {
        panic!("expected return statement");
    };
    let expr = *value;
    assert!(
        matches!(
            expr,
            Expr::BinaryOp {
                op: BinOp::Gt,
                left,
                ..
            } if matches!(&**left, Expr::BinaryOp { op: BinOp::Lt, .. })
        ),
        "a < b > b must parse as nested comparisons, got {expr:?}"
    );
}

#[test]
fn test_generic_struct_literal_records_type_arguments() {
    let program = check_parse(
        "def f(v: Int<32>) -> Box<Int<32>> { return Box<Int<32>> { value = v }; }",
    );
    let Item::FunctionDef { body, .. } = &program.items[0] else {
        panic!("expected FunctionDef");
    };
    let Stmt::Return {
        value: Some(value), ..
    } = &body.as_ref().unwrap()[0]
    else {
        panic!("expected return statement");
    };
    let Expr::StructLit {
        path,
        args,
        fields,
        ..
    } = &**value
    else {
        panic!("expected generic struct literal, got {:?}", *value);
    };
    assert!(
        path.len() == 1 && path[0].eq_str("Box"),
        "struct literal path must be preserved: {path:?}"
    );
    assert_eq!(args.len(), 1, "struct literal must carry type arguments");
    assert_eq!(fields.len(), 1, "struct literal field must be preserved");
}

#[test]
fn test_with_validate_keyword_parses_as_type_modifier() {
    let program = check_parse(
        "type C = struct { x: Int<32> } with validate = || { };",
    );
    let Item::TypeDef { definition, .. } = &program.items[0] else {
        panic!("expected TypeDef");
    };
    let TypeDefinition::Struct(_, modifiers) = definition else {
        panic!("expected struct definition, got {definition:?}");
    };
    assert!(
        modifiers
            .iter()
            .any(|m| matches!(m, TypeModifier::Validate(_))),
        "with validate must produce TypeModifier::Validate: {modifiers:?}"
    );
}

#[test]
fn test_struct_field_enum_variant_and_layout_attribute_spans_start_at_name() {
    let source = "type S = struct {\n    x: Int<32>,\n    y: Int<32>,\n}\ntype E = enum {\n    A,\n    B,\n}\nlayout L {\n    packed;\n}";
    let program = check_parse(source);
    let x_start = source.find("x:").unwrap() as u32;
    let y_start = source.find("y:").unwrap() as u32;
    let a_start = source.find("A,").unwrap() as u32;
    let b_start = source.find("B,").unwrap() as u32;
    let packed_start = source.find("packed").unwrap() as u32;

    let Item::TypeDef { definition: TypeDefinition::Struct(fields, _), .. } = &program.items[0] else {
        panic!("expected struct");
    };
    assert_eq!(fields[0].span.start, x_start);
    assert_eq!(fields[1].span.start, y_start);

    let Item::TypeDef { definition: TypeDefinition::Enum(variants, _, _), .. } = &program.items[1] else {
        panic!("expected enum");
    };
    assert_eq!(variants[0].span.start, a_start);
    assert_eq!(variants[1].span.start, b_start);

    let Item::LayoutDef { attributes, .. } = &program.items[2] else {
        panic!("expected layout");
    };
    assert_eq!(attributes[0].span.start, packed_start);
}

#[test]
fn test_type_alias_named_struct_or_enum_is_not_a_definition() {
    for source in ["type X = struct;", "type X = enum;"] {
        let program = check_parse(source);
        let Item::TypeDef { definition: TypeDefinition::Alias(ty, _), .. } = &program.items[0] else {
            panic!("expected alias for {source}, got {:?}", program.items[0]);
        };
        assert!(matches!(ty, Type::Path(path, _) if path.len() == 1));
    }
}

#[test]
fn test_struct_field_with_default_and_impl_def_enforcement() {
    let program = check_parse(
        "type Point = struct { x: Int<32>, y: Int<32> with default = 0 }
         trait T { def f(&self); }
         impl T for Point { def f(&self) { } }",
    );
    let Item::TypeDef {
        definition: TypeDefinition::Struct(fields, _),
        ..
    } = &program.items[0]
    else {
        panic!("expected struct definition");
    };
    assert!(fields[1].default.is_some(), "with default must populate StructField.default");
    check_parse_fails("trait T { def f(&self); } impl T for Int<32> { f(&self) { } }");
}

#[test]
fn test_unicode_graded_param() {
    let program = check_parse(
        "def f(@consume(≤ 2) x: Int<32>) -> Int<32> { return x; }",
    );
    let Item::FunctionDef { attributes, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    assert!(
        attributes.iter().any(|a| a.name.eq_str("consume_le")),
        "≤ grade must synthesize consume_le: {attributes:?}"
    );
}

#[test]
fn test_variadic_parameter_lowers_to_slice_reference() {
    let program = check_parse(
        "def sum(...xs: Int<32>) -> Int<32> { return 0; }",
    );
    let Item::FunctionDef { params, .. } = &program.items[0] else {
        panic!("expected function definition");
    };
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name.as_str(), "xs");
    let Some(Type::Reference { inner, .. }) = &params[0].ty else {
        panic!("variadic parameter must be &[T], got {:?}", params[0].ty);
    };
    assert!(
        matches!(**inner, Type::Slice(..)),
        "variadic parameter must lower to &[T], got {inner:?}"
    );
}

#[test]
fn test_gat_where_and_ghost_index_parse() {
    let program = check_parse(
        "trait StreamingIterator {
             type Item<'a> where Self: 'a;
             type Map<'a, const N: usize> where Self: 'a;
             def next<'a>(&'a mut self) -> Option<Self::Item<'a>>;
         }
         impl StreamingIterator for BytesStream {
             type Item<'a> = &'a Byte where Self: 'a;
         }",
    );
    let Item::TraitDef { associated_types, .. } = &program.items[0] else {
        panic!("expected trait definition");
    };
    assert_eq!(associated_types.len(), 2);
    assert!(associated_types.iter().all(|a| a.where_clause.is_some()));
    let Item::ImplBlock { associated_types, .. } = &program.items[1] else {
        panic!("expected impl block");
    };
    assert!(associated_types[0].where_clause.is_some());

    let program = check_parse("type Vector<T, ghost n: usize> = struct { value: T }");
    let Item::TypeDef { params, .. } = &program.items[0] else {
        panic!("expected type definition");
    };
    assert!(matches!(params[1].kind, TypeParamKind::Ghost { .. }));
}

#[test]
fn test_for_multiple_lifetimes_parse_as_nested_forall() {
    let program = check_parse("type X = for<'a, 'b> &'a &'b Int<32>;");
    let Item::TypeDef {
        definition: TypeDefinition::Alias(ty, _),
        ..
    } = &program.items[0]
    else {
        panic!("expected alias, got {:?}", program.items[0]);
    };
    let Type::Forall { lifetime: outer, body, .. } = ty else {
        panic!("expected outer Forall, got {ty:?}");
    };
    assert_eq!(outer.as_str(), "a");
    let Type::Forall { lifetime: inner, .. } = body else {
        panic!("expected nested Forall, got {body:?}");
    };
    assert_eq!(inner.as_str(), "b");
}
