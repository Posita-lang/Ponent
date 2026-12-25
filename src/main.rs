#![deny(clippy::correctness)]
#![warn(
    clippy::suspicious,
    clippy::style,
    clippy::complexity,
    clippy::perf,
    clippy::inline_trait_bounds,
    clippy::undocumented_unsafe_blocks,
    clippy::needless_pass_by_value,
    clippy::redundant_clone,
    clippy::mem_forget,
    clippy::large_enum_variant
)]

pub use smallvec;

mod arena;
mod ast;
mod cli;
mod diagnostics;
mod grade;
mod pool;
mod hir {
    pub mod bc_fallback;
    pub mod bii;
    pub mod builtins;
    pub mod cfg;
    pub mod cfg_graph;
    pub mod checker;
    pub mod comptime;
    pub mod generate;
    pub mod hir;
    pub mod infer;
    #[cfg(all(test, not(feature = "shuttle")))]
    mod infer_tests;
    pub mod loop_infer;
    pub(crate) mod loop_ir;
    pub mod octagon;
    pub mod parametricity;
    pub mod place;
    pub mod polonius;
    pub mod query;
    pub mod resolver;
    pub mod shape_var;
    pub mod smt;
    pub mod symbol;
    pub mod target;
    pub mod traits;
    pub mod type_eq;
    pub mod types;
    pub mod visit;
    // Debug-only tracing / diagnostics module.
    #[cfg(debug_assertions)]
    pub mod anya;
}
mod lexer;
mod loader;
mod mir;
mod parser;
mod sat;
mod session;
mod sexp_ext;
mod source_map;
mod symbol;
mod sync;
mod vfs;

use crate::diagnostics::ErrCode;
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

use clap::Parser;
use diagnostics::{
    ColorChoice, DiagCtxt, DiagFilter, DiagOpts, Diagnostic, Emitter, FixHints, HumanRenderer,
    JsonRenderer, ShortRenderer, sink,
};
use hir::checker::TypeChecker;
use hir::resolver::NameResolver;
use hir::types::{CrateId, DefId, TypeContext};
use session::CompilerSession;
use std::io::{IsTerminal, Write as _};
use std::process;
use to_method::To as _;
use vfs::VfsBackend as _;

/// Attach source text to all diagnostics in a slice so the emitter can
/// render `^`-underline annotations (Rust-style source context).
///
/// Diagnostics borrow the source buffer directly (`&'src str`) instead of
/// holding an owned copy, so this is a cheap pointer write per diagnostic.
fn attach_source_to_diags<'src>(
    diags: &mut [Diagnostic<'src>],
    source: &'src str,
    file_name: &str,
) {
    for diag in diags.iter_mut() {
        if diag.source().is_none() {
            diag.set_source(source);
        }
        if diag.file_name() == "<input>" {
            diag.set_file_name(file_name);
        }
    }
}

/// Workspace module imports: module alias -> exported item name -> local symbol.
type WorkspaceModuleAliases = rustc_hash::FxHashMap<
    crate::symbol::Symbol,
    rustc_hash::FxHashMap<crate::symbol::Symbol, crate::symbol::Symbol>,
>;
type WorkspaceHiddenImports = rustc_hash::FxHashSet<crate::symbol::Symbol>;

/// Phase 1 (generate expansion) → name resolution → Phase 2 (generate
/// expansion with resolution) → incremental resolution — all inside one
/// function so each phase's `&mut ctx` borrow is scoped sequentially.
fn resolve_and_expand<'src, 'input>(
    ctx: &mut TypeContext<'input>,
    program: ast::Program<'input, 'src>,
    local_crate_id: CrateId,
    source: &'src str,
    file_name: &str,
    enable_experimental: bool,
    module_aliases: WorkspaceModuleAliases,
    hidden_imports: WorkspaceHiddenImports,
) -> (
    ast::Program<'input, 'src>,
    hir::symbol::SymbolTable<'input>,
    hir::traits::TraitEnv<'input>,
    Vec<Diagnostic<'src>>,
    hir::resolver::ResolutionMap<'input>,
) {
    // Phase 1: expand `generate` blocks before name resolution.
    let mut expander = hir::generate::GenerateExpander::new_phase1(ctx);
    // The second component is `new_items` (the items the expander produced),
    // not diagnostics: phase 1 has no resolver, so those items are already in
    // `expanded_items`, and phase 2 re-expands from the *expanded* program.
    // Dropping the duplicate list is therefore lossless — there is no
    // diagnostic channel to lose here.
    let (expanded_items, _phase1_new_items) = expander.expand_program(program.items);
    let program = ast::Program {
        items: expanded_items,
        span: program.span,
        doc_map: program.doc_map,
    };
    // Name resolution (the resolver's `&mut ctx` borrow ends here).
    let (symbols, trait_env, resolver_diags, resolution_map) = {
        let mut resolver =
            NameResolver::new(ctx, local_crate_id, Some(source), enable_experimental);
        resolver.set_module_aliases(module_aliases.clone());
        resolver.set_hidden_imports(hidden_imports.clone());
        resolver.resolve_program(&program)
    };
    let mut all_diags = resolver_diags.into_inner();
    attach_source_to_diags(&mut all_diags, source, file_name);
    // Phase 2: expand with name resolution complete.
    let mut expander = hir::generate::GenerateExpander::new_phase2(ctx, &symbols);
    let (expanded_items, new_items) = expander.expand_program(program.items);
    let program = ast::Program {
        items: expanded_items,
        span: program.span,
        doc_map: program.doc_map,
    };
    // Incremental resolution for newly expanded items.
    let (symbols, trait_env, resolver_diags, resolution_map) = if !new_items.is_empty() {
        let mut resolver =
            NameResolver::new(ctx, local_crate_id, Some(source), enable_experimental);
        resolver.set_module_aliases(module_aliases);
        resolver.set_hidden_imports(hidden_imports);
        resolver.resolve_incremental(&new_items, symbols, trait_env, resolution_map)
    } else {
        (symbols, trait_env, DiagCtxt::new(), resolution_map)
    };
    let mut phase2_diags = resolver_diags.into_inner();
    attach_source_to_diags(&mut phase2_diags, source, file_name);
    all_diags.extend(phase2_diags);
    (program, symbols, trait_env, all_diags, resolution_map)
}

/// Resolve a target from CLI argument: load a JSON file, look up a builtin,
/// or fall back to the host target.
fn resolve_target(target_opt: &Option<String>) -> Result<hir::target::Target, String> {
    match target_opt {
        Some(name) => {
            let path = std::path::Path::new(name);
            if path.is_file() {
                // Try loading as a JSON target spec.
                match hir::target::Target::from_json(path) {
                    Ok(target) => Ok(target),
                    Err(e) => {
                        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                        Err(if ext != "json" {
                            format!(
                                "`{}` is not a valid target spec (expected `.json` file)\n\
                                     note: file extension is `.{}`\n\
                                     help: rename the file to `{}` or convert it to JSON.",
                                name,
                                ext,
                                path.with_extension("json").display()
                            )
                        } else {
                            format!("invalid target spec `{}`: {}", name, e)
                        })
                    }
                }
            } else {
                // Try as a built-in target name.
                hir::target::Target::builtin(name).ok_or_else(|| {
                    let targets = [
                        "  x86_64-linux-gnu",
                        "  aarch64-linux-gnu",
                        "  riscv64",
                        "  wasm32",
                        "  arm-eabi",
                        "  custom-template",
                    ];
                    format!("unknown target `{}`\navailable built-in targets:\n{}\n  or provide a path to a .json target spec file.",
                        name, targets.join("\n"))
                })
            }
        }
        None => Ok(hir::target::Target::host()),
    }
}

/// Compiler options shared by the `Parse` and `Check` handlers.
struct CompilerOptions {
    target: Option<String>,
    strict: bool,
    enable_experimental: bool,
    feature: std::sync::Arc<[String]>,
    debug: bool,
}

fn main() {
    // The parse arena lives only for this `main` call — nothing borrows it
    // past process exit, so there is no reason to leak it, and `'input` is a
    // plain local lifetime rather than `'static`.  Every allocation goes
    // through the `SyncArena` (never the bare `&Bump`), so the arena's
    // allocation lock is always respected.
    let mut bump = bumpalo::Bump::new();
    let session_sync_arena = crate::arena::SyncArena::new(&mut bump);
    let vfs = vfs::FsBackend;

    let cli = cli::Cli::parse();
    // `--fix` is only meaningful for the `check` subcommand; silently ignoring
    // it elsewhere lets a user believe a file was patched when it was not.
    if cli.fix && !matches!(&cli.command, cli::Command::Check { .. }) {
        usage_error("--fix is only supported by `ponent check`");
    }
    // One parser for the flag: `ColorChoice`'s strict `FromStr` (the lenient inherent
    // `from_str` it replaced could only disagree with this call site).
    let color_choice = match cli.color.parse::<ColorChoice>() {
        Ok(choice) => choice,
        Err(_) => usage_error(format!(
            "unknown --color value `{}` (valid: auto, always, never)",
            cli.color
        )),
    };

    let mut diag_opts = DiagOpts::detect();
    diag_opts.use_color = color_choice.resolve();
    diag_opts.only_codes = cli
        .only_code
        .iter()
        .map(compact_str::CompactString::from)
        .collect();
    diag_opts.only_categories = match cli
        .only_category
        .iter()
        .map(|s| s.parse::<diagnostics::ErrorCategory>())
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(c) => c,
        Err(msg) => usage_error(msg),
    };
    diag_opts.only_files = cli
        .only_file
        .iter()
        .map(compact_str::CompactString::from)
        .collect();
    diag_opts.allow_codes = cli
        .allow
        .iter()
        .map(compact_str::CompactString::from)
        .collect();
    diag_opts.quiet = cli.quiet;
    diag_opts.no_wrap = cli.no_wrap;

    let opts = CompilerOptions {
        target: cli.target,
        strict: cli.strict,
        enable_experimental: cli.enable_experimental,
        feature: cli.feature.to::<std::sync::Arc<[String]>>(),
        debug: cli.debug,
    };

    // `--error-format` used to fall through to the human renderer on any typo.
    // Validate it here, next to `--color`/`--fix-hints`, so all three share one
    // discipline (and `--json` overriding it stays a documented precedence
    // rather than a silent one).
    match cli.error_format.as_str() {
        "human" | "json" | "short" => {}
        other => usage_error(format!(
            "unknown --error-format value `{other}` (valid: human, json, short)"
        )),
    }

    let fix_hints = match cli.fix_hints.as_str() {
        "auto" => FixHints::Auto,
        "review" => FixHints::Review,
        "all" => FixHints::All,
        other => usage_error(format!(
            "unknown --fix-hints value `{other}` (valid: auto, review, all)"
        )),
    };

    let fix_verify = match cli.fix_verify.as_str() {
        "parse" => FixVerify::Parse,
        "none" => FixVerify::None,
        other => usage_error(format!(
            "unknown --fix-verify value `{other}` (valid: parse, none)"
        )),
    };

    // `process::exit` from a rayon worker would tear down the whole batch.
    // The single process exit lives at the end of `main`.
    let code = match cli.command {
        cli::Command::Lex { file } => {
            report(run_lex(&file, &vfs), &cli.error_format, diag_opts)
        }
        cli::Command::Parse { file, ast, json } => {
            let fmt = if json {
                "json".to_string()
            } else {
                cli.error_format.clone()
            };
            let code = report(
                run_parse(&file, ast, &opts, &session_sync_arena, &vfs),
                &fmt,
                diag_opts,
            );
            if code == 0 && !ast {
                println!("Type checking succeeded.");
            }
            code
        }
        cli::Command::Check { file, project, json } => {
            let fmt = if json {
                "json".to_string()
            } else {
                cli.error_format.clone()
            };
            if let Some(project) = project {
                if cli.fix {
                    usage_error("--fix is only supported for single-file `ponent check`");
                }
                let code = report(
                    run_workspace_check(&project, &opts, &session_sync_arena, &vfs),
                    &fmt,
                    diag_opts,
                );
                if code == 0 {
                    println!("Workspace check succeeded.");
                }
                code
            } else {
                let file = file.unwrap_or_else(|| {
                    usage_error("`ponent check` requires a source file or `--project <DIR>`")
                });
                let mut outcome = run_check(&file, &opts, &session_sync_arena, &vfs);
            // `--fix` applies machine-applicable suggestions to the source file
            // in place, then re-runs the check to confirm the fix.
            if cli.fix
                && let Err(ref diags) = outcome
            {
                // Only fix what the user would actually see: the old code
                // applied suggestions from diagnostics `--allow`/`--only-*`
                // had filtered out.
                let filter = DiagFilter::from_opts(&diag_opts);
                let fixable: Vec<Diagnostic<'_>> = diags
                    .iter()
                    .filter(|d| d.matches_filter_with(&filter))
                    .cloned()
                    .map(|mut d| {
                        d.humanize();
                        d
                    })
                    .collect();
                // Use the exact source snapshot the diagnostics were produced
                // from, not a fresh `read_to_string` that may have raced an
                // editor/build-system write.
                let src_owned = diags
                    .iter()
                    .find_map(|d| d.source())
                    .map(str::to_owned)
                    .unwrap_or_else(|| vfs.read_file(&file).unwrap_or_default());
                // **Verified application.** A suggestion is a claim about text the caller may have
                // edited since. Under `--fix-verify=parse` every atomic unit is re-parsed before
                // anything is written: a unit whose application breaks the parse is rolled back and
                // reported (what it was, the likely cause, what to do next) instead of leaving a
                // broken file behind. `--fix-verify=none` restores the raw behaviour.
                let (fixed, n) = match fix_verify {
                    FixVerify::Parse => {
                        let set = diagnostics::FixSet::collect(&fixable, fix_hints);
                        let file_id = fixable.iter().find_map(|d| d.source_file()).or_else(|| {
                            fixable
                                .iter()
                                .find_map(|d| d.spans().first().map(|s| s.file))
                        });
                        match file_id {
                            Some(id) => {
                                let verified = diagnostics::apply_verified_with(
                                    &set,
                                    src_owned.as_str(),
                                    id,
                                    |text| verify_parses(text, &session_sync_arena),
                                );
                                for rejection in &verified.rejected {
                                    eprintln!("warning: {rejection}");
                                }
                                (verified.text, verified.applied)
                            }
                            // No `FileId` to attribute the edits to: fall back to the single-file
                            // convenience, which asserts rather than splicing into the wrong buffer.
                            None => diagnostics::apply_fixes(&fixable, &src_owned, fix_hints),
                        }
                    }
                    FixVerify::None => diagnostics::apply_fixes(&fixable, &src_owned, fix_hints),
                };
                if n > 0 {
                    match vfs.write_file(&file, fixed.as_bytes()) {
                        Ok(()) => {
                            eprintln!(
                                "applied {n} fix{} to `{}`",
                                if n == 1 { "" } else { "es" },
                                file
                            );
                            // Re-check: a fix that introduced a new error must
                            // be surfaced instead of exiting 0 on the pre-fix
                            // diagnostics.
                            outcome = run_check(&file, &opts, &session_sync_arena, &vfs);
                        }
                        Err(e) => {
                            outcome = Err(vec![Diagnostic::error(format!(
                                "failed to write fixes to `{file}`: {e}"
                            ))
                            .with_help("check file permissions and available disk space")]);
                        }
                    }
                }
            }
            let code = report(outcome, &fmt, diag_opts);
            if code == 0 {
                println!("Type checking succeeded.");
            }
            code
            }
        }
        cli::Command::Workspace { path, json } => {
            let fmt = if json {
                "json".to_string()
            } else {
                cli.error_format.clone()
            };
            let code = report(
                run_workspace_check(&path, &opts, &session_sync_arena, &vfs),
                &fmt,
                diag_opts,
            );
            if code == 0 {
                println!("Workspace check succeeded.");
            }
            code
        }
        cli::Command::Explain { code, serve } => {
            run_explain(code, color_choice, serve);
            0
        }
        cli::Command::Mir { file, json } => {
            let fmt = if json {
                "json".to_string()
            } else {
                cli.error_format.clone()
            };
            report(
                run_mir(&file, &opts, &session_sync_arena, &vfs),
                &fmt,
                diag_opts,
            )
        }
    };
    if code != 0 {
        process::exit(code);
    }
}

/// Render a usage error through the diagnostic system and exit with status 2.
///
/// Usage errors are not compiler diagnostics, but routing them through the
/// same renderer keeps colour/`--quiet`/format behaviour consistent and stops
/// a second ad-hoc error format from drifting away from `report`.
fn usage_error(msg: impl Into<String>) -> ! {
    let mut opts = DiagOpts::detect();
    opts.use_color = std::io::stderr().is_terminal();
    let _ = report(Err(vec![Diagnostic::error(msg.into())]), "human", opts);
    process::exit(2);
}

/// Render a handler's diagnostics and return the process exit code: `1` when
/// any diagnostic is an error, `0` otherwise (warnings alone do not fail).
fn report<'a>(
    outcome: Result<(), Vec<Diagnostic<'a>>>,
    error_format: &str,
    diag_opts: DiagOpts,
) -> i32 {
    let mut diags = match outcome {
        Ok(()) => return 0,
        Err(diags) => diags,
    };
    // Exit code reflects the *filtered* set: `--only-code=E030` on a batch
    // that contains only warnings is a clean exit, matching rustc's
    // `-A`-style semantics where allowed diagnostics do not fail the build.
    let filter = DiagFilter::from_opts(&diag_opts);
    let any_visible_errors = diags
        .iter()
        .any(|d| d.is_error() && d.matches_filter_with(&filter));
    let use_color = diag_opts.use_color;
    match error_format {
        "json" => {
            let mut emitter = Emitter::new(JsonRenderer::new_compact(), sink::stderr(), diag_opts);
            let _ = emitter.emit_all_mut_humanized(&mut diags);
        }
        "short" => {
            let renderer = if use_color {
                ShortRenderer::colored()
            } else {
                ShortRenderer::new()
            };
            let mut emitter = Emitter::new(renderer, sink::stderr(), diag_opts);
            let _ = emitter.emit_all_mut_humanized(&mut diags);
        }
        _ => {
            let renderer = HumanRenderer::with_opts(use_color, Some(&diag_opts));
            let mut emitter = Emitter::new(renderer, sink::stderr(), diag_opts);
            let _ = emitter.emit_all_mut_humanized(&mut diags);
        }
    }
    i32::from(any_visible_errors)
}

/// Derive a deterministic module path for a single CLI source file.
fn source_map_module_path(file: &str) -> source_map::ModulePath {
    let stem = std::path::Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("main");
    source_map::ModulePath::new(stem.to_string())
}

/// Read a source file through the active VFS backend and turn VFS / UTF-8
/// failures into user-facing diagnostics.
fn read_source_via_vfs<'src>(
    backend: &dyn vfs::VfsBackend,
    file: &str,
) -> Result<String, Diagnostic<'src>> {
    let bytes = backend.read_file_bytes(file).map_err(|e| {
        Diagnostic::error(format!("failed to read `{file}`: {e}"))
            .with_help("check that the file exists and is readable")
    })?;
    String::from_utf8(bytes).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        Diagnostic::error(format!("invalid UTF-8 in `{file}` at byte {at}"))
            .with_help("source files must be valid UTF-8")
    })
}

/// Lex a file, printing each token.  Never exits.
fn run_lex(
    file: &str,
    backend: &dyn vfs::VfsBackend,
) -> Result<(), Vec<Diagnostic<'static>>> {
    // Don't attach source — the file couldn't be read, so there is no
    // source code to display.  The emitter closes the box with └─.
    let source_text = read_source_via_vfs(backend, file).map_err(|d| vec![d])?;
    let lexer = lexer::Token::lexer(&source_text);
    let mut errors = Vec::new();
    // One lock for the whole dump: `println!` takes the stdout lock and flushes
    // a line per token, i.e. tens of thousands of lock/flush pairs on a large
    // file.  The buffer is flushed before returning so diagnostics that follow
    // on stderr keep their relative order.
    use std::io::Write as _;
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for result in lexer {
        match result {
            // Every token in this stream is a grammar token: comments and whitespace live on the
            // lexer's trivia/doc channels, so the dump used to filter `WhitespaceOrComment` for a
            // variant that no longer exists.
            Ok(token) => {
                let _ = writeln!(out, "{:?}", token);
            }
            Err(_) => errors.push(Diagnostic::error("invalid token")),
        }
    }
    let _ = std::io::Write::flush(&mut out);
    drop(out);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Parse a file, and unless `--ast` was given, resolve and type-check it.
///
/// Returns the diagnostics to render; never calls `process::exit`, so it is
/// safe to invoke from a rayon worker.
/// The pipeline `parse`, `check` and `mir` share: read → register with a
/// `SourceMap` → parse → resolve/expand → type-check, with every diagnostic
/// attached to `source`.
///
/// Only what happens after a *successful* check differs, so that is the
/// `on_checked` hook.  `require_main` is an explicit parameter rather than an
/// implicit per-caller difference: `parse` and `check` compile a program and
/// need an entry point, while `mir` only dumps a lowered body.  The previous
/// three copies had already drifted — `mir` lacked the `main` check and `check`
/// dropped the checker's warnings on the failure path — which is exactly what
/// one implementation prevents.
fn compile_frontend<'a>(
    file: &str,
    opts: &CompilerOptions,
    sync_arena: &'a arena::SyncArena<'a>,
    backend: &dyn vfs::VfsBackend,
    require_main: bool,
    on_checked: impl FnOnce(&hir::hir::HirProgram<'a>),
) -> Result<(), Vec<Diagnostic<'a>>> {
    let source_text = read_source_via_vfs(backend, file).map_err(|d| vec![d])?;
    // Copy the source into the leaked arena so the diagnostics that borrow it
    // outlive this call and can be rendered by `main`; the owned `String` is
    // dropped immediately after, so only one copy of each file is retained.
    let source: &'a str = sync_arena.alloc_str(&source_text);
    drop(source_text);
    let source_map = source_map::SourceMap::new();
    let module_path = source_map_module_path(file);
    let file_id = source_map
        .insert(
            std::path::PathBuf::from(file),
            module_path,
            source.as_bytes(),
            hir::types::Edition::latest(),
            None,
        )
        .map_err(|e| {
            vec![Diagnostic::error(format!(
                "failed to register `{file}`: {e}"
            ))]
        })?;

    let mut parser = parser::Parser::new(source, file_id, sync_arena);
    let program = match parser.parse_program() {
        Ok(p) => p,
        Err(mut diagnostics) => {
            attach_source_to_diags(&mut diagnostics, source, file);
            return Err(diagnostics);
        }
    };
    let mut parse_warnings = std::mem::take(&mut parser.warnings);
    attach_source_to_diags(&mut parse_warnings, source, file);
    let target = match resolve_target(&opts.target) {
        Ok(t) => t,
        Err(msg) => return Err(vec![Diagnostic::error(msg)]),
    };
    let mut ctx = TypeContext::new_with_target(target.clone());
    // A `SyncArena`, not a bare `&Bump`: a bare `&Bump` makes `TypeContext`
    // neither `Send` nor `Sync`, which is what blocked queries from being handed
    // it.  See `crate::arena`.
    ctx.arena = Some(sync_arena);
    let local_crate_id = CrateId(DefId(0));
    // Phase-1 expansion → resolve → phase-2 expansion → incremental resolve.
    let (program, symbols, trait_env, mut all_diags, resolution_map) = resolve_and_expand(
        &mut ctx,
        program,
        local_crate_id,
        source,
        file,
        opts.enable_experimental,
        Default::default(),
        Default::default(),
    );
    all_diags.extend(parse_warnings);
    // From here the session owns the pipeline state, so a query can be handed
    // all of it through one provider.
    let mut session = CompilerSession::new(ctx, symbols, trait_env, resolution_map, target);
    let has_main = session.resolution_map.has_main;
    let mut checker = TypeChecker::new_with_source(
        &mut session.ctx,
        &session.symbols,
        &mut session.trait_env,
        // `TypeChecker` takes the map by value, so the session keeps its own
        // copy for queries to read.
        std::sync::Arc::clone(&session.resolution_map),
        opts.strict,
        opts.enable_experimental,
        std::sync::Arc::clone(&opts.feature),
        opts.debug,
        Some(source),
    );
    let checker_result = checker.check_program(&program);
    // Checker diagnostics (warnings, notes) are collected even on success.
    let mut checker_diag_vec = checker.take_diagnostics().into_inner();
    attach_source_to_diags(&mut checker_diag_vec, source, file);
    match checker_result {
        Ok(hir_program) => {
            let mut diags = checker_diag_vec;
            diags.extend(all_diags);
            if require_main && !has_main {
                let mut main_diag = vec![
                    Diagnostic::error("`main` function not found in crate")
                        .with_code_str(ErrCode::E062)
                        .with_help("add a `def main() { ... }` function as the entry point"),
                ];
                attach_source_to_diags(&mut main_diag, source, file);
                diags.extend(main_diag);
            }
            if diags.iter().any(|d| d.is_error()) {
                return Err(diags);
            }
            on_checked(&hir_program);
            if diags.is_empty() { Ok(()) } else { Err(diags) }
        }
        Err(errors) => {
            let mut diags = errors.into_inner();
            attach_source_to_diags(&mut diags, source, file);
            // Merge the checker's pre-fatal warnings and the resolver's
            // diagnostics — neither may be dropped.
            diags.extend(checker_diag_vec);
            diags.extend(all_diags);
            Err(diags)
        }
    }
}

fn run_parse<'a>(
    file: &str,
    ast: bool,
    opts: &CompilerOptions,
    sync_arena: &'a arena::SyncArena<'a>,
    backend: &dyn vfs::VfsBackend,
) -> Result<(), Vec<Diagnostic<'a>>> {
    if ast {
        // `--ast` is a dump mode: it stops right after parsing, so it shares
        // only the read/register/parse prefix with the full frontend.
        let source_text = read_source_via_vfs(backend, file).map_err(|d| vec![d])?;
        let source: &'a str = sync_arena.alloc_str(&source_text);
        drop(source_text);
        let source_map = source_map::SourceMap::new();
        let module_path = source_map_module_path(file);
        let file_id = source_map
            .insert(
                std::path::PathBuf::from(file),
                module_path,
                source.as_bytes(),
                hir::types::Edition::latest(),
                None,
            )
            .map_err(|e| {
                vec![Diagnostic::error(format!(
                    "failed to register `{file}`: {e}"
                ))]
            })?;
        let mut parser = parser::Parser::new(source, file_id, sync_arena);
        return match parser.parse_program() {
            Ok(program) => {
                println!("{:#?}", program);
                Ok(())
            }
            Err(mut diagnostics) => {
                attach_source_to_diags(&mut diagnostics, source, file);
                Err(diagnostics)
            }
        };
    }
    compile_frontend(file, opts, sync_arena, backend, true, |_| {})
}

/// Parse, resolve, and type-check a file.  Never calls `process::exit`.
/// How `--fix` checks its own output before writing it back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FixVerify {
    /// Write the fixed text without checking it (the pre-verification behaviour).
    None,
    /// The rewritten file must re-parse cleanly; a unit that does not is rolled back and reported.
    Parse,
}

/// `--fix-verify=parse`: the candidate text must parse with no diagnostics.
///
/// Parsing is the cheapest sound check that a splice landed in a syntactically valid position, and it
/// is what catches the whole class "the suggestion was authored for a different construct". A
/// semantic re-check is the natural next level; it costs a full frontend run per candidate unit, which
/// is why it is not the default.
fn verify_parses<'a>(text: &str, sync_arena: &'a arena::SyncArena<'a>) -> Result<(), String> {
    let mut parser = parser::Parser::new(text, crate::ast::FileId::DUMMY, sync_arena);
    match parser.parse_program() {
        Ok(_) => match parser.diagnostics.first() {
            None => Ok(()),
            Some(diag) => Err(diag.message().to_string()),
        },
        Err(diags) => Err(diags
            .first()
            .map(|d| d.message().to_string())
            .unwrap_or_else(|| "the rewritten text does not parse".to_string())),
    }
}

fn run_check<'a>(
    file: &str,
    opts: &CompilerOptions,
    sync_arena: &'a arena::SyncArena<'a>,
    backend: &dyn vfs::VfsBackend,
) -> Result<(), Vec<Diagnostic<'a>>> {
    // `check` compiles a program, so it requires an entry point exactly like
    // `parse` does.
    compile_frontend(file, opts, sync_arena, backend, true, |_| {})
}

/// Check a multi-file workspace directory through the same VFS backend and
/// loader pipeline used by the library-level multi-file tests:
/// scan (`plan_from_dir`) → parallel load/parse (`load_tree`) → import/export
/// resolution (`resolve_and_check`) → diagnostics attached per `FileId`.
fn run_workspace_check<'a>(
    root: &str,
    opts: &CompilerOptions,
    sync_arena: &'a arena::SyncArena<'a>,
    backend: &dyn vfs::VfsBackend,
) -> Result<(), Vec<Diagnostic<'a>>> {
    let target = match resolve_target(&opts.target) {
        Ok(target) => target,
        Err(msg) => return Err(vec![Diagnostic::error(msg)]),
    };
    let plan = loader::plan_from_dir(backend, std::path::Path::new(root)).map_err(|msg| {
        vec![Diagnostic::error(format!("cannot scan workspace `{root}`: {msg}"))
            .with_help("check that the directory exists and contains .ps or .pos source files")]
    })?;
    if plan.is_empty() {
        return Err(vec![Diagnostic::error(format!(
            "no `.ps` or `.pos` source files found in workspace `{root}`"
        ))
        .with_help("add source files or point the workspace at the project root")]);
    }

    let source_map = source_map::SourceMap::new();
    let outcome = loader::load_tree(
        backend,
        &source_map,
        plan,
        hir::types::Edition::latest(),
    );

    // LoadedFile owns its per-file source and arena cell, so diagnostics
    // returned from this function cannot borrow them.  Copy each canonical
    // source once into the caller-owned session arena, which outlives the
    // returned diagnostics (one copy per file for the diagnostics lifetime).
    // Files that failed before producing a LoadedFile have no span to attach.
    let mut sources: Vec<Option<(&'a str, &'a str)>> = vec![None; source_map.len()];
    for file in &outcome.loaded {
        let name = source_map
            .file_or_dummy(file.id)
            .physical_path
            .display()
            .to_string();
        let text: &'a str = sync_arena.alloc_str(file.text());
        // The name goes into the session arena too, not just the text: a
        // foreign source entry carries **both** under the diagnostic's
        // lifetime, and a locally-owned `String` would borrow from this
        // function's stack frame instead.
        let name: &'a str = sync_arena.alloc_str(&name);
        sources[file.id.as_u32() as usize] = Some((text, name));
    }
    let attach = |mut diag: Diagnostic<'a>| -> Diagnostic<'a> {
        let file_id = diag.source_file().or_else(|| {
            diag.spans()
                .primary_ref()
                .first()
                .map(|span| span.file)
        });
        if let Some(file_id) = file_id
            && let Some((text, name)) = sources
                .get(file_id.as_u32() as usize)
                .and_then(Option::as_ref)
        {
            if diag.source().is_none() {
                diag.set_source_for(file_id, text);
            }
            if diag.file_name() == "<input>" {
                diag.set_file_name(name);
            }
        }
        // Register a **foreign source** for every other file this diagnostic
        // mentions.
        //
        // The primary attachment above covers the diagnostic's *own* file.
        // A cross-module diagnostic — an imported item's type error, a cycle
        // label that names another module's import site — also points at
        // other files, and without a foreign entry the renderer had no text
        // for them: it could draw the anchor but not the foreign section, so
        // the user saw a coordinate with no source line under it.
        //
        // The file set is collected from the **labels** as well as the
        // primary spans: a cross-file annotation is a label, and the label
        // path is where the foreign coordinates live.  `label_spans` does
        // not require humanization, so this works for the kind-built
        // diagnostics the checker hands back.
        let mut foreign: Vec<ast::FileId> = Vec::new();
        for span in diag.spans().primary_ref().iter().copied() {
            foreign.push(span.file);
        }
        for span in diag.label_spans() {
            foreign.push(span.file);
        }
        for fid in foreign {
            if Some(fid) == file_id {
                continue; // the primary attachment already covers it
            }
            if fid == ast::FileId::DUMMY {
                continue; // synthetic spans name no file
            }
            if let Some((text, name)) = sources.get(fid.as_u32() as usize).and_then(Option::as_ref)
                && !diag.foreign_sources().iter().any(|(f, _, _)| *f == fid)
            {
                diag = diag.with_foreign_source(fid, *name, text);
            }
        }
        diag
    };

    let mut diags: Vec<Diagnostic<'a>> = Vec::new();
    for diag in outcome.fatal {
        diags.push(attach(diag));
    }
    for diag in outcome.warnings {
        diags.push(attach(diag));
    }
    let programs: Vec<&ast::Program<'_, '_>> =
        outcome.loaded.iter().map(loader::LoadedFile::program).collect();
    for diag in loader::resolve_and_check(&programs, &source_map) {
        diags.push(attach(diag));
    }

    // Type-check every module with imported public items linked into its
    // local program.  Import/export validation above still owns module-level
    // errors (E122-E126); the linker consumes only resolved, public items and
    // omits the original `Import` items so resolution sees a complete local
    // declaration set.
    let by_id: rustc_hash::FxHashMap<ast::FileId, &loader::LoadedFile> =
        outcome.loaded.iter().map(|file| (file.id, file)).collect();
    for file in &outcome.loaded {
        let id = file.id;
        let name = sources
            .get(id.as_u32() as usize)
            .and_then(Option::as_ref)
            .map(|(_, name)| name.clone())
            .unwrap_or_default();
        let (linked, module_aliases, hidden_imports) =
            link_workspace_program(file, &by_id, &source_map);
        let module_diags = typecheck_workspace_module(
            linked,
            file.text(),
            &name,
            opts,
            &target,
            Some(sync_arena),
            module_aliases,
            hidden_imports,
        );
        for diag in module_diags {
            // Imported declarations live in their defining module's file.
            // That module owns their diagnostics; keep only diagnostics whose
            // **any** primary span belongs to this module (or is synthetic).
            //
            // The old check looked at `.first()` — the *earliest* primary
            // span only.  A diagnostic whose earliest span is in another
            // module but which also carries a span in this one (a
            // cross-module type error with labels on both sides) was then
            // dropped from *both* modules' outputs and silently lost.  The
            // "any" rule keeps it where it is anchored, and the workspace
            // dedup below collapses the copy the other module emits.
            let belongs = diag.spans().primary_ref().iter().any(|span| {
                span.file == id || span.file == ast::FileId::DUMMY
            });
            if !belongs && !diag.spans().primary_ref().is_empty() {
                continue;
            }
            diags.push(attach(diag));
        }
    }

    // Workspace-level dedup: a diagnostic that names two modules (an
    // imported item's error, a cycle's import sites) is produced by each
    // module's check, and the per-module filter above keeps every copy that
    // touches *any* of its files.  Collapse identical findings so the user
    // sees one box per finding, not one per participating module.
    //
    // The key is the **rendered identity** — code, level, message text, and
    // the diagnostic's own file/span — not `stable_id`, because `stable_id`
    // is only stable after `humanize` and hashes a subset (it excludes
    // labels).  Two diagnostics with the same message and same anchor are
    // the same finding; keeping the first occurrence keeps the deterministic
    // order (`outcome.loaded` is sorted by module path).
    if !diags.is_empty() {
        let mut seen: rustc_hash::FxHashSet<(Option<String>, String, String)> =
            rustc_hash::FxHashSet::default();
        let mut deduped: Vec<Diagnostic<'a>> = Vec::with_capacity(diags.len());
        for diag in diags {
            let key = (
                diag.code().map(|c| c.to_string()),
                diag.display_message().into_owned(),
                diag.file_name().to_string(),
            );
            if seen.insert(key) {
                deduped.push(diag);
            }
        }
        diags = deduped;
    }

    if diags.is_empty() {
        Ok(())
    } else {
        Err(diags)
    }
}

/// Build one module's linked program: local items plus public items imported
/// from other workspace modules.  Import items themselves are omitted here
/// because `resolve_and_check` already validated module/export edges.
fn link_workspace_program<'a>(
    file: &'a loader::LoadedFile,
    by_id: &rustc_hash::FxHashMap<ast::FileId, &'a loader::LoadedFile>,
    source_map: &source_map::SourceMap,
) -> (
    ast::Program<'a, 'a>,
    WorkspaceModuleAliases,
    WorkspaceHiddenImports,
) {
    let program = file.program();
    let mut items: Vec<ast::Item<'a>> = Vec::with_capacity(program.items.len());
    let mut imported: rustc_hash::FxHashSet<(ast::FileId, crate::symbol::Symbol)> = Default::default();
    let mut aliases: WorkspaceModuleAliases = Default::default();
    let mut explicit_visible: WorkspaceHiddenImports = Default::default();
    let mut bare_imported: WorkspaceHiddenImports = Default::default();
    for item in &program.items {
        let ast::Item::Import {
            path,
            items: names,
            alias,
            ..
        } = item
        else {
            items.push(item.clone());
            continue;
        };
        let module = source_map::ModulePath::new(
            path.iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join("::"),
        );
        let Some(target_id) = source_map.file_id_by_module(&module) else {
            continue;
        };
        let Some(target) = by_id.get(&target_id) else {
            continue;
        };
        let target_program = target.program();
        if let Some(names) = names {
            for name in *names {
                explicit_visible.insert(*name);
                for target_item in &target_program.items {
                    if target_item.is_pub()
                        && loader::item_name(target_item) == Some(*name)
                        && imported.insert((target_id, *name))
                    {
                        items.push(imported_item_for_link(target_item));
                    }
                }
            }
            if let Some(alias) = alias {
                // `import path::{...} as alias` also exposes the explicit
                // items under a qualified namespace.
                let table = aliases.entry(*alias).or_default();
                for name in *names {
                    table.insert(*name, *name);
                }
            }
        } else {
            // Bare/aliased module import: expose its public declarations to
            // qualified resolution only; unqualified lookup of these names is
            // rejected through `hidden_imports`.
            let Some(alias) = alias.or_else(|| path.last().copied()) else {
                continue;
            };
            let table = aliases.entry(alias).or_default();
            for target_item in &target_program.items {
                if target_item.is_pub()
                    && let Some(name) = loader::item_name(target_item)
                {
                    table.insert(name, name);
                    bare_imported.insert(name);
                    if imported.insert((target_id, name)) {
                        items.push(imported_item_for_link(target_item));
                    }
                }
            }
        }
    }
    let hidden_imports = bare_imported
        .into_iter()
        .filter(|name| !explicit_visible.contains(name))
        .collect();
    (
        ast::Program {
            items,
            span: program.span,
            doc_map: program.doc_map.clone(),
        },
        aliases,
        hidden_imports,
    )
}

fn imported_item_for_link<'a>(item: &ast::Item<'a>) -> ast::Item<'a> {
    let mut cloned = item.clone();
    if let ast::Item::FunctionDef { body, finally, .. } = &mut cloned {
        // The defining module type-checks its own body; importers only need
        // the signature/attributes so a bad imported body is reported once.
        *body = None;
        *finally = None;
    }
    cloned
}

/// Type-check one linked workspace module through the same
/// resolve/expand → checker pipeline as `compile_frontend`, honoring
/// `strict`, `enable_experimental`, `feature` and `debug` from `opts`.
fn typecheck_workspace_module<'a>(
    program: ast::Program<'a, 'a>,
    source: &'a str,
    file_name: &str,
    opts: &CompilerOptions,
    target: &hir::target::Target,
    arena: Option<&'a arena::SyncArena<'a>>,
    module_aliases: WorkspaceModuleAliases,
    hidden_imports: WorkspaceHiddenImports,
) -> Vec<Diagnostic<'static>> {
    let mut ctx: TypeContext<'a> = TypeContext::new_with_target(target.clone());
    ctx.arena = arena;
    let local_crate_id = CrateId(DefId(0));
    let (program, symbols, trait_env, mut all_diags, resolution_map) = resolve_and_expand(
        &mut ctx,
        program,
        local_crate_id,
        source,
        file_name,
        opts.enable_experimental,
        module_aliases,
        hidden_imports,
    );
    let mut session = CompilerSession::new(ctx, symbols, trait_env, resolution_map, target.clone());
    let mut checker = TypeChecker::new_with_source(
        &mut session.ctx,
        &session.symbols,
        &mut session.trait_env,
        std::sync::Arc::clone(&session.resolution_map),
        opts.strict,
        opts.enable_experimental,
        std::sync::Arc::clone(&opts.feature),
        opts.debug,
        Some(source),
    );
    let checker_result = checker.check_program(&program);
    let mut diags: Vec<Diagnostic<'static>> = checker
        .take_diagnostics()
        .into_inner()
        .into_iter()
        .map(Diagnostic::into_owned_detached)
        .collect();
    match checker_result {
        Ok(_) => {
            diags.extend(
                all_diags
                    .into_iter()
                    .map(Diagnostic::into_owned_detached),
            );
        }
        Err(errors) => {
            let errors = errors.into_inner();
            diags.extend(
                errors
                    .into_iter()
                    .map(Diagnostic::into_owned_detached),
            );
            diags.extend(
                all_diags
                    .into_iter()
                    .map(Diagnostic::into_owned_detached),
            );
        }
    }
    diags
}

fn run_mir<'a>(
    file: &str,
    opts: &CompilerOptions,
    sync_arena: &'a arena::SyncArena<'a>,
    backend: &dyn vfs::VfsBackend,
) -> Result<(), Vec<Diagnostic<'a>>> {
    // `mir` only dumps a lowered body, so it does **not** require an entry
    // point — the one intentional difference from `parse`/`check`, now an
    // explicit argument instead of a copy that forgot the check.
    compile_frontend(file, opts, sync_arena, backend, false, |hir_program| {
        // One lock + buffer for the whole dump; `println!` per function locked
        // and flushed stdout once per body on a large program.
        use std::io::Write as _;
        let stdout = std::io::stdout();
        let mut out = std::io::BufWriter::new(stdout.lock());
        let lowering_context = mir::build::MirLoweringContext::from_program(hir_program);
        for item in &hir_program.items {
            if matches!(item, hir::hir::HirStmt::FunctionDef { .. }) {
                let _ = writeln!(
                    out,
                    "{}",
                    mir::build::lower_function_with_context(item, &lowering_context).pretty()
                );
            } else if let Some(body) = mir::build::lower_global_binding(item, &lowering_context) {
                let _ = writeln!(out, "{}", body.pretty());
            }
        }
        let _ = out.flush();
    })
}

/// Show an error-code explanation (blocking while the explain server runs).
fn run_explain(code: Option<String>, color: ColorChoice, serve: bool) {
    if serve {
        run_explain_serve(code);
        return;
    }
    let use_color = color.resolve();
    match code {
        Some(code) => {
            // Start the local explain server on a random port.
            let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
                Ok(l) => l,
                Err(e) => usage_error(format!("failed to bind explain server: {e}")),
            };
            let port = listener.local_addr().unwrap().port();
            // Called once per process; a re-set would be a bug, so surface it.
            if let Err(previous) = diagnostics::error_code::set_explain_port(port) {
                eprintln!("warning: explain port already set to {previous}, ignoring {port}");
            }

            let explanation = diagnostics::explain_error_code(&code, use_color);
            println!("{}", explanation);

            let explain_code = code.clone();
            // The code is untrusted CLI input; `explain_server_url` encodes it
            // as a single path segment so it cannot escape the path or smuggle
            // control bytes into the URL handed to the browser.
            let url = diagnostics::error_code::explain_server_url(port, &explain_code);
            // Open the browser in a background thread so the server can
            // accept connections.
            let url_bg = url.clone();
            std::thread::spawn(move || {
                let _ = open_browser(&url_bg);
            });

            eprintln!(
                "Serving error explanations at {url} \
                 (Ctrl+C to stop; exits after 10s idle)"
            );

            // Bounded persistent server: every registered code (including the
            // page's "See also" links) is served, then the process returns
            // after an idle window instead of exiting as soon as E007 is
            // written.
            let served = diagnostics::explain_server::serve_explain_persistent_bounded(
                &listener,
                std::time::Duration::from_secs(10),
            );
            served.unwrap_or_else(|e| {
                eprintln!("warning: explain server error: {e}");
            });
        }
        None => {
            print!("{}", diagnostics::list_error_codes(use_color));
        }
    }
}

/// Persistent explain server: opens the browser, then blocks serving the
/// index at `/` and per-code pages at `/<code>` until Ctrl+C.
fn run_explain_serve(initial_code: Option<String>) {
    let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) => usage_error(format!("failed to bind explain server: {e}")),
    };
    let port = listener.local_addr().unwrap().port();
    let _ = diagnostics::error_code::set_explain_port(port);

    let url = match initial_code.as_deref() {
        Some(code) => diagnostics::error_code::explain_server_url(port, code),
        None => compact_str::format_compact!("http://127.0.0.1:{port}/"),
    };
    println!("Serving error explanations at {url}");
    println!("Press Ctrl+C to stop.");

    let url_bg = url.clone();
    std::thread::spawn(move || {
        let _ = open_browser(&url_bg);
    });

    if let Err(e) = diagnostics::explain_server::serve_explain_persistent(&listener) {
        eprintln!("explain server error: {e}");
    }
}

/// Open a URL in the user's default browser.

#[cfg(target_os = "linux")]
fn open_browser(url: &str) -> std::io::Result<()> {
    std::process::Command::new("xdg-open").arg(url).spawn()?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn open_browser(url: &str) -> std::io::Result<()> {
    std::process::Command::new("open").arg(url).spawn()?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn open_browser(url: &str) -> std::io::Result<()> {
    std::process::Command::new("cmd")
        // `start`'s first quoted argument is the window *title*, so an
        // empty title must be passed explicitly before the URL; otherwise
        // Windows opens an empty console instead of the page.
        .args(["/c", "start", "", url])
        .spawn()?;
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn open_browser(_url: &str) -> std::io::Result<()> {
    Ok(()) // silently no-op on unsupported platforms
}

#[cfg(all(test, not(feature = "shuttle")))]
mod verify_tests {
    use super::*;

    /// A leaked arena for the verifier, mirroring the parser tests: the verifier's parser borrows the
    /// arena for the lifetime of the check, and a test process reuses one arena.
    fn leaked_arena() -> &'static arena::SyncArena<'static> {
        let bump: &'static mut bumpalo::Bump = Box::leak(Box::new(bumpalo::Bump::new()));
        Box::leak(Box::new(arena::SyncArena::new(bump)))
    }

    /// `--fix-verify=parse` accepts text that parses and rejects text that does not, reporting why —
    /// the rejection reason is what the warning quotes back to the user.
    #[test]
    fn the_parse_verifier_splits_valid_from_broken_text() {
        let arena = leaked_arena();
        assert!(
            verify_parses("def f() -> Int<32> { return 1; }", arena).is_ok(),
            "valid text must verify"
        );
        let reason = verify_parses("def f( {", arena).expect_err("broken text must be rejected");
        assert!(
            !reason.is_empty(),
            "a rejection must carry the reason, not just a flag"
        );
    }

    #[test]
    fn cli_accepts_project_flag_and_workspace_subcommand() {
        use clap::Parser as _;
        let check = cli::Cli::try_parse_from(["ponent", "check", "--project", "/tmp/project"])
            .expect("check --project must parse");
        assert!(matches!(
            check.command,
            cli::Command::Check {
                file: None,
                project: Some(ref dir),
                ..
            } if dir == "/tmp/project"
        ));
        let workspace = cli::Cli::try_parse_from(["ponent", "workspace", "/tmp/project"])
            .expect("workspace subcommand must parse");
        assert!(matches!(
            workspace.command,
            cli::Command::Workspace { ref path, .. } if path == "/tmp/project"
        ));
    }

    #[test]
    fn workspace_check_loads_modules_and_reports_import_diagnostics() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/main.ps",
            "import utils::math;\ndef main() -> Int<32> { return 0; }",
        );
        backend.insert_file(
            "/src/utils/math.pos",
            "def add(a: Int<32>, b: Int<32>) -> Int<32> { return a + b; }",
        );
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("valid multi-file workspace must check");

        backend.insert_file(
            "/src/main.ps",
            "import missing::module;\ndef main() -> Int<32> { return 0; }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("unresolved import must fail workspace check");
        assert!(
            diags
                .iter()
                .any(|d| d.message().contains("unresolved module `missing::module`")),
            "workspace diagnostics must include import-resolution errors: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| d.source().is_some()),
            "workspace diagnostics must carry their file source for rendering"
        );
    }

    #[test]
    fn workspace_typecheck_reports_import_free_module_errors() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/bad.ps",
            "def bad() -> Int<32> { return missing_symbol; }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("type errors in import-free workspace modules must be reported");
        assert!(
            diags
                .iter()
                .any(|d| d.is_error() && d.message().contains("missing_symbol")),
            "missing type-check diagnostic: {diags:?}"
        );
        assert!(
            diags.iter().any(|d| d.source().is_some()),
            "type-check diagnostics must carry their module source"
        );
    }

    #[test]
    fn workspace_typecheck_links_imported_items_across_modules() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/utils/math.ps",
            "pub def add(a: Int<32>, b: Int<32>) -> Int<32> { return a + b; }",
        );
        backend.insert_file(
            "/src/main.ps",
            "import utils::math::{add};\ndef main() -> Int<32> { return add(1, 2); }",
        );
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("imported public function must be visible to workspace type checking");

        backend.insert_file(
            "/src/main.ps",
            "import utils::math::{add};\ndef main() -> Int<32> { return add(\"bad\", 2); }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("type errors in calls to imported functions must be reported");
        assert!(
            diags.iter().any(|d| d.is_error() && d.source().is_some()),
            "cross-module type errors must carry the caller source: {diags:?}"
        );
    }

    #[test]
    fn workspace_typecheck_resolves_module_qualified_and_aliased_imports() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/utils/math.ps",
            "pub def add(a: Int<32>, b: Int<32>) -> Int<32> { return a + b; }\n\
             pub type Number = Int<32>;",
        );
        backend.insert_file(
            "/src/main.ps",
            "import utils::math as m;\n\
             def main() -> Int<32> { return m::add(1, 2); }",
        );
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("module alias qualified function call must type-check");

        backend.insert_file(
            "/src/main.ps",
            "import utils::math;\n\
             def main() -> Int<32> { return math::add(1, 2); }",
        );
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("bare module import qualified function call must type-check");

        backend.insert_file(
            "/src/main.ps",
            "import utils::math as m;\n\
             def id(x: m::Number) -> Int<32> { return x; }",
        );
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("qualified imported type alias must resolve");

        backend.insert_file(
            "/src/main.ps",
            "import utils::math as m;\n\
             def main() -> Int<32> { return m::add(\"bad\", 2); }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("type errors in qualified imported calls must be reported");
        assert!(
            diags.iter().any(|d| d.is_error() && d.source().is_some()),
            "qualified cross-module type errors must carry caller source: {diags:?}"
        );

        backend.insert_file(
            "/src/main.ps",
            "import utils::math;\n\
             def main() -> Int<32> { return add(1, 2); }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("bare module import must not expose unqualified functions");
        assert!(
            diags.iter().any(|d| d.is_error() && d.source().is_some()),
            "unqualified bare-import leakage must be reported in caller source: {diags:?}"
        );

        backend.insert_file(
            "/src/main.ps",
            "import utils::math;\n\
             def id(x: Number) -> Int<32> { return x; }",
        );
        assert!(
            run_workspace_check("/src", &opts, arena, &backend).is_err(),
            "bare module import must not expose unqualified types"
        );
    }

    #[test]
    fn workspace_typecheck_reports_imported_item_errors_once() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/utils/bad.ps",
            "pub def bad() -> Int<32> { return \"wrong\"; }",
        );
        backend.insert_file(
            "/src/main.ps",
            "import utils::bad::{bad};\ndef main() -> Int<32> { return 0; }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("error in imported declaration's defining module must fail workspace");
        let wrong_return_errors = diags
            .iter()
            .filter(|d| d.is_error() && d.message().contains("Int<32>"))
            .count();
        assert_eq!(
            wrong_return_errors, 1,
            "imported declaration diagnostics must be reported once, got: {diags:?}"
        );
    }

    /// A cross-file diagnostic must register a **foreign source** for every
    /// other file it names.
    ///
    /// The renderer draws one section per distinct file a diagnostic points
    /// at, and without the foreign entry the section has no text to quote —
    /// the user sees a bare coordinate.  A cycle diagnostic is the cleanest
    /// case: one label per import site, spread over both modules.
    #[test]
    fn workspace_cross_file_diagnostic_registers_foreign_sources() {
        let arena = leaked_arena();
        let opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/a.ps",
            "import b;\ndef fa() -> Int<32> { return 0; }",
        );
        backend.insert_file(
            "/src/b.ps",
            "import a;\ndef fb() -> Int<32> { return 0; }",
        );
        let diags = run_workspace_check("/src", &opts, arena, &backend)
            .expect_err("a cyclic import must fail the workspace check");
        let cycle = diags
            .iter()
            .find(|d| d.message().contains("cyclic module import"))
            .expect("the cycle diagnostic must be present");
        assert!(
            !cycle.foreign_sources().is_empty(),
            "a cross-file diagnostic must register its other file(s) as foreign sources; \
             labels: {:?}",
            cycle.spans().primary_ref().len()
        );
        assert!(
            cycle.foreign_sources().iter().any(|(_, _, text)| {
                text.contains("import a") || text.contains("import b")
            }),
            "the foreign source must carry the other module's text"
        );
    }

    #[test]
    fn workspace_typecheck_honors_strict_and_experimental_options() {
        let arena = leaked_arena();
        let mut opts = CompilerOptions {
            target: None,
            strict: false,
            enable_experimental: false,
            feature: std::sync::Arc::from(Vec::<String>::new()),
            debug: false,
        };
        let mut backend = vfs::MemoryBackend::new();
        backend.insert_file(
            "/src/wide.ps",
            "def wide(x: Int<128>) -> Int<128> { return x; }",
        );
        assert!(
            run_workspace_check("/src", &opts, arena, &backend).is_err(),
            "Int<128> must be rejected without --enable-experimental"
        );
        opts.enable_experimental = true;
        run_workspace_check("/src", &opts, arena, &backend)
            .expect("--enable-experimental must propagate into workspace type checking");

        let mut strict_backend = vfs::MemoryBackend::new();
        strict_backend.insert_file(
            "/src/trusted.ps",
            "@trusted
             def unsafe_fn(x: Int<32>) -> Int<32>
                 requires x > 0
                 ensures x > 0
             { return x; }",
        );
        opts.enable_experimental = false;
        opts.strict = false;
        run_workspace_check("/src", &opts, arena, &strict_backend)
            .expect("non-strict workspace should accept contract-bearing @trusted");
        opts.strict = true;
        assert!(
            run_workspace_check("/src", &opts, arena, &strict_backend).is_err(),
            "strict workspace must reject @trusted without @link_proof"
        );
    }

    #[test]
    fn vfs_source_reader_surfaces_success_and_diagnostics() {
        let mut mem = vfs::MemoryBackend::new();
        mem.insert_file("/src/main.pos", "def main() -> Int<32> { return 1; }");
        let text = read_source_via_vfs::<'static>(&mem, "/src/main.pos")
            .expect("memory-backed source read must succeed");
        assert!(text.contains("def main"));

        let err = read_source_via_vfs::<'static>(&mem, "/src/missing.pos")
            .expect_err("missing file must become a diagnostic");
        assert!(
            err.message().contains("failed to read `/src/missing.pos`"),
            "diagnostic must identify the failed path: {}",
            err.message()
        );
        assert!(
            err.help().is_some_and(|h| h.contains("readable")),
            "read failure must carry an actionable help message"
        );
    }
}
