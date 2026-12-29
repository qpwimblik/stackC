//! `rust_boost` v2.2.0 — Portable CLI for RustBoost compile speed, dynamic LLD proxy,
//! E-Graph `.rs` superoptimization, Standby RAM pre-warming, A/B measure & SIMD/IT-sec crate export.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::deep_hw::cli_opt_value;
use stackc::rust_boost_core::{
    apply_rust_boost_to_config, default_cargo_config_path, default_rust_boost_data_dir,
    export_defender_script, export_pgo_script, format_apply_json, format_audit_json,
    format_audit_report, format_bench_json, format_bench_report, format_doctor_json,
    format_egraph_json, format_egraph_report, init_project_cargo_config_ex,
    inspect_rust_boost_doctor, is_lld_proxy_invocation, json_escape, probe_rust_boost_host,
    restore_rust_boost_config, run_egraph_superopt, run_lld_proxy, run_rust_boost_bench,
    run_rust_boost_doctor, RustBoostApplyOpts, RUST_BOOST_VERSION,
};
use stackc::rust_boost_export::export_rust_boost_rt_crate;
use stackc::rust_boost_opt::{
    format_measure_json, format_measure_report, format_opt_rs_batch_json,
    format_opt_rs_batch_report, format_prewarm_json, format_prewarm_report,
    measure_ab_link_and_disasm, opt_rust_path, prewarm_rust_toolchain_and_project,
};

fn print_rb_help() {
    println!(
        "RustBoost v{RUST_BOOST_VERSION} — Portable Rust Speed, E-Graph & SIMD Toolkit\n\
         Usage:\n\
           rust_boost [audit] [--json]                     Probe toolchain, CPU topology, ISA & Cargo config\n\
           rust_boost doctor [project_dir] [--json]        Check shadowing configs, env, Cargo.toml & tools\n\
           rust_boost project-init <dir> [--v3] [--dry-run] [--json]\n\
           rust_boost apply [flags]                        Verify (4-tier LLD ladder) & apply to Cargo config\n\
             --v3 | --v4 | --native-cpu                    Opt in to CPU-specific codegen (default: portable)\n\
             --jobs=N                                      Override parallel build job count\n\
             --no-lld                                      Skip LLD and use host baseline linker\n\
             --dry-run                                     Preview merged config.toml without writing\n\
             --config=<path>                               Target a specific Cargo config.toml\n\
             --json | --quiet                              Machine-readable JSON or minimal output\n\
           rust_boost restore [--config=<path>] [--json]   Restore backup or strip RustBoost lines\n\
           rust_boost bench [--json]                       Run SIMD/BMI2/FastMod/align(64) benchmarks\n\
           rust_boost egraph \"<expr>\" [--cost=fma|latency|size] [--json]\n\
           rust_boost opt-rs <file.rs|dir> [--cost=fma|latency|size] [--json]\n\
           rust_boost prewarm [project_dir] [--budget-mb=N] [--json]\n\
           rust_boost measure [project_dir] [--json]       Fair rlib A/B link time & llvm-objdump audit\n\
           rust_boost export-crate <dir> [--with-itsec] [--json]\n\
           rust_boost pgo [project_dir] [--json]           Write portable llvm-profdata PGO script\n\
           rust_boost defender-script [project_dir] [--json]\n\
           rust_boost --pause ...                          Wait for Enter before exiting\n\
           rust_boost --version | --help"
    );
}

fn validate_cli_flags(args: &[String]) -> Result<(), String> {
    let value_flags = ["--config", "--jobs", "--cost", "--budget-mb"];
    let bool_flags = [
        "-h", "--help", "-V", "--version", "/?", "/help", "--from-installer", "--pause",
        "--no-lld", "--v3", "--v4", "--native-cpu", "--quiet", "--with-itsec", "--json",
        "--dry-run",
    ];
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            if i + 1 >= args.len() {
                return Err(format!("Flag {a} requires a value"));
            }
            i += 2;
            continue;
        }
        if a.starts_with("--config=")
            || a.starts_with("--jobs=")
            || a.starts_with("--cost=")
            || a.starts_with("--budget-mb=")
            || bool_flags.contains(&a)
        {
            i += 1;
            continue;
        }
        if a.starts_with('-') {
            return Err(format!("Unknown flag: {a} (run `rust_boost --help` for usage)"));
        }
        i += 1;
    }
    let cpu_modes = [
        args.iter().any(|a| a == "--v3"),
        args.iter().any(|a| a == "--v4"),
        args.iter().any(|a| a == "--native-cpu"),
    ]
    .into_iter()
    .filter(|&b| b)
    .count();
    if cpu_modes > 1 {
        return Err("Flags --v3, --v4, and --native-cpu are mutually exclusive".to_string());
    }
    if let Some(jv) = cli_opt_value(args, "--jobs") {
        let n = jv
            .parse::<usize>()
            .map_err(|_| format!("Invalid --jobs value: '{jv}' (expected positive integer)"))?;
        if n == 0 {
            return Err("--jobs must be >= 1".to_string());
        }
    }
    if let Some(bv) = cli_opt_value(args, "--budget-mb") {
        let n = bv
            .parse::<u64>()
            .map_err(|_| format!("Invalid --budget-mb value: '{bv}' (expected positive integer)"))?;
        if n == 0 {
            return Err("--budget-mb must be >= 1".to_string());
        }
    }
    Ok(())
}

fn collect_positionals(args: &[String]) -> Vec<&str> {
    let value_flags = ["--config", "--jobs", "--cost", "--budget-mb"];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if a.starts_with('-') || a == "/?" || a == "/help" {
            i += 1;
            continue;
        }
        out.push(a);
        i += 1;
    }
    out
}

fn print_err(json: bool, tag: &str, msg: &str) {
    if json {
        println!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(msg));
    } else {
        eprintln!("{tag}|{msg}");
    }
}

fn maybe_pause(should_pause: bool) {
    if should_pause {
        use std::io::Write as _;
        print!("\nPress Enter to exit...");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let exe_arg = raw_args.first().cloned();
    let args: Vec<String> = raw_args.into_iter().skip(1).collect();

    // Fast path: dynamic zero-toolchain-path `rust-lld` proxy invocation.
    if is_lld_proxy_invocation(exe_arg.as_deref(), &args) {
        let code = run_lld_proxy(&args);
        return ExitCode::from(code.clamp(0, 255) as u8);
    }

    let pause = args.iter().any(|a| a == "--pause");
    let json = args.iter().any(|a| a == "--json");
    let dry_run = args.iter().any(|a| a == "--dry-run");
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help" || a == "/?" || a == "/help")
    {
        print_rb_help();
        maybe_pause(pause);
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        if json {
            println!("{{\"version\":\"{}\"}}", json_escape(RUST_BOOST_VERSION));
        } else {
            println!("rust_boost {RUST_BOOST_VERSION}");
        }
        maybe_pause(pause);
        return ExitCode::SUCCESS;
    }
    if let Err(e) = validate_cli_flags(&args) {
        print_err(json, "RUST_BOOST_ERR", &e);
        maybe_pause(pause);
        return ExitCode::FAILURE;
    }

    let cfg_override = cli_opt_value(&args, "--config").map(PathBuf::from);
    let target_cfg = cfg_override
        .clone()
        .unwrap_or_else(default_cargo_config_path);

    if args.iter().any(|a| a == "--from-installer") {
        let audit = probe_rust_boost_host(Some(&target_cfg));
        let mut summary = format_audit_report(&audit);
        if audit.rustc_present {
            let opts = RustBoostApplyOpts {
                quiet: true,
                ..RustBoostApplyOpts::default()
            };
            match apply_rust_boost_to_config(&target_cfg, &opts) {
                Ok(rep) => {
                    summary.push_str(&format!(
                        "\nAPPLY_OK|cfg={}|host={}|lld_verified={}|lld_mode={}|jobs={}|cpu={}|smoke_ms={}|note={}\n",
                        rep.config_path, rep.host_triple, rep.lld_verified, rep.lld_mode,
                        rep.jobs_applied, rep.target_cpu_mode, rep.smoke_link_ms, rep.fallback_note
                    ));
                }
                Err(e) => summary.push_str(&format!("\nAPPLY_SKIPPED|{e}\n")),
            }
        } else {
            summary.push_str("\nAPPLY_SKIPPED|rustc not installed yet — run 'rust_boost apply' after installing Rust.\n");
        }
        let data_dir = default_rust_boost_data_dir();
        let _ = fs::create_dir_all(&data_dir);
        if let Err(e) = fs::write(data_dir.join("install_summary.txt"), summary) {
            eprintln!("RUST_BOOST_WARN|install_summary_write_failed|{e}");
        }
        return ExitCode::SUCCESS;
    }

    let pos = collect_positionals(&args);
    let cmd = pos.first().copied().unwrap_or("audit");
    let arg1 = pos.get(1).copied();
    let code = match cmd {
        "audit" => {
            let audit = probe_rust_boost_host(cfg_override.as_deref());
            print!("{}", if json { format_audit_json(&audit) } else { format_audit_report(&audit) });
            ExitCode::SUCCESS
        }
        "doctor" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            if json {
                print!("{}", format_doctor_json(&inspect_rust_boost_doctor(&dir, cfg_override.as_deref())));
            } else {
                print!("{}", run_rust_boost_doctor(&dir, cfg_override.as_deref()));
            }
            ExitCode::SUCCESS
        }
        "project-init" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            let v3 = args.iter().any(|a| a == "--v3");
            match init_project_cargo_config_ex(&dir, v3, dry_run) {
                Ok(msg) => {
                    if json {
                        println!("{{\"ok\":true,\"dry_run\":{dry_run},\"path\":\"{}\",\"message\":\"{}\"}}", json_escape(&dir.join(".cargo/config.toml").to_string_lossy()), json_escape(&msg));
                    } else {
                        print!("{msg}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        "apply" => {
            let quiet = args.iter().any(|a| a == "--quiet");
            let opts = RustBoostApplyOpts {
                use_lld: !args.iter().any(|a| a == "--no-lld"),
                native_cpu: args.iter().any(|a| a == "--native-cpu"),
                x86_64_v3: args.iter().any(|a| a == "--v3"),
                x86_64_v4: args.iter().any(|a| a == "--v4"),
                jobs: cli_opt_value(&args, "--jobs").and_then(|s| s.parse::<usize>().ok()),
                quiet,
                dry_run,
            };
            match apply_rust_boost_to_config(&target_cfg, &opts) {
                Ok(rep) => {
                    if json {
                        print!("{}", format_apply_json(&rep));
                    } else if !quiet {
                        let tag = if rep.dry_run { "RUST_BOOST_DRY_RUN" } else { "RUST_BOOST_APPLIED" };
                        println!(
                            "{tag}|cfg={}|host={}|backup={}|lld_verified={}|lld_mode={}|jobs={}|cpu={}|smoke_ms={}|note={}",
                            rep.config_path, rep.host_triple, rep.backup_created, rep.lld_verified,
                            rep.lld_mode, rep.jobs_applied, rep.target_cpu_mode, rep.smoke_link_ms,
                            if rep.fallback_note.is_empty() { "ok" } else { &rep.fallback_note }
                        );
                        if rep.dry_run && !rep.preview_toml.is_empty() {
                            print!("\n{}", rep.preview_toml);
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if json || !quiet {
                        print_err(json, "RUST_BOOST_ERR", &e);
                    }
                    ExitCode::FAILURE
                }
            }
        }
        "restore" => {
            let quiet = args.iter().any(|a| a == "--quiet");
            match restore_rust_boost_config(&target_cfg) {
                Ok(msg) => {
                    if json {
                        println!("{{\"ok\":true,\"message\":\"{}\"}}", json_escape(&msg));
                    } else if !quiet {
                        println!("RUST_BOOST_RESTORE|{msg}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if json || !quiet {
                        print_err(json, "RUST_BOOST_ERR", &e);
                    }
                    ExitCode::FAILURE
                }
            }
        }
        "bench" => {
            let b = run_rust_boost_bench();
            print!("{}", if json { format_bench_json(&b) } else { format_bench_report(&b) });
            ExitCode::SUCCESS
        }
        "egraph" => {
            let expr = arg1.unwrap_or("");
            let cost = cli_opt_value(&args, "--cost").unwrap_or_else(|| "fma".to_string());
            if expr.is_empty() {
                print_err(json, "RUST_BOOST_EGRAPH_ERR", "Usage: rust_boost egraph \"<expr>\" [--cost=fma|latency|size]");
                ExitCode::FAILURE
            } else {
                match run_egraph_superopt(expr, &cost) {
                    Ok(res) => {
                        print!("{}", if json { format_egraph_json(&res) } else { format_egraph_report(&res) });
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        print_err(json, "RUST_BOOST_EGRAPH_ERR", &e);
                        ExitCode::FAILURE
                    }
                }
            }
        }
        "opt-rs" => {
            let Some(file) = arg1 else {
                print_err(json, "RUST_BOOST_OPT_RS_ERR", "Usage: rust_boost opt-rs <file.rs|dir> [--cost=fma|latency|size]");
                maybe_pause(pause);
                return ExitCode::FAILURE;
            };
            let cost = cli_opt_value(&args, "--cost").unwrap_or_else(|| "fma".to_string());
            match opt_rust_path(&PathBuf::from(file), &cost) {
                Ok(reps) => {
                    print!("{}", if json { format_opt_rs_batch_json(&reps) } else { format_opt_rs_batch_report(&reps) });
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_OPT_RS_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        "prewarm" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            let budget_mb = cli_opt_value(&args, "--budget-mb")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(512);
            let rep = prewarm_rust_toolchain_and_project(&dir, budget_mb);
            print!("{}", if json { format_prewarm_json(&rep) } else { format_prewarm_report(&rep) });
            ExitCode::SUCCESS
        }
        "measure" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match measure_ab_link_and_disasm(&dir) {
                Ok(rep) => {
                    print!("{}", if json { format_measure_json(&rep) } else { format_measure_report(&rep) });
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_MEASURE_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        "export-crate" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("rust_boost_rt"));
            let with_itsec = args.iter().any(|a| a == "--with-itsec");
            match export_rust_boost_rt_crate(&dir, with_itsec) {
                Ok(p) => {
                    if json {
                        println!("{{\"ok\":true,\"path\":\"{}\",\"with_itsec\":{with_itsec}}}", json_escape(&p));
                    } else {
                        println!("RUST_BOOST_EXPORT_OK|{p}|with_itsec={with_itsec}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        "pgo" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match export_pgo_script(&dir) {
                Ok(p) => {
                    if json {
                        println!("{{\"ok\":true,\"script_path\":\"{}\"}}", json_escape(&p));
                    } else {
                        println!("RUST_BOOST_PGO_SCRIPT|{p}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        "defender-script" => {
            let dir = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match export_defender_script(&dir) {
                Ok(p) => {
                    if json {
                        println!("{{\"ok\":true,\"script_path\":\"{}\"}}", json_escape(&p));
                    } else {
                        println!("RUST_BOOST_DEFENDER_SCRIPT|{p}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    print_err(json, "RUST_BOOST_ERR", &e);
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            print_err(json, "RUST_BOOST_ERR", &format!("Unknown command: {cmd}"));
            if !json {
                print_rb_help();
            }
            ExitCode::FAILURE
        }
    };
    maybe_pause(pause);
    code
}
