//! `rust_boost` v2.0.0 — Portable CLI for RustBoost compile speed, dynamic LLD proxy,
//! E-Graph `.rs` superoptimization, Standby RAM pre-warming, A/B measure & SIMD/IT-sec crate export.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::rust_boost_core::{
    apply_rust_boost_to_config, default_cargo_config_path, default_rust_boost_data_dir,
    export_defender_script, export_pgo_script, format_audit_report, format_bench_report,
    format_egraph_report, init_project_cargo_config, is_lld_proxy_invocation,
    probe_rust_boost_host, restore_rust_boost_config, run_egraph_superopt, run_lld_proxy,
    run_rust_boost_bench, run_rust_boost_doctor, RustBoostApplyOpts, RUST_BOOST_VERSION,
};
use stackc::rust_boost_export::export_rust_boost_rt_crate;
use stackc::rust_boost_opt::{
    format_measure_report, format_opt_rs_report, format_prewarm_report, measure_ab_link_and_disasm,
    opt_rust_source_file, prewarm_rust_toolchain_and_project,
};

fn print_rb_help() {
    println!(
        "RustBoost v{RUST_BOOST_VERSION} — Portable Rust Speed, E-Graph & SIMD Toolkit\n\
         Usage:\n\
           rust_boost [audit]                          Probe toolchain, hybrid CPU topology, ISA & Cargo config\n\
           rust_boost doctor [project_dir]             Check shadowing configs, Defender, RAM & companion tools\n\
           rust_boost project-init <dir> [--v3]        Write CI-safe zero-path .cargo/config.toml & profile guide\n\
           rust_boost apply [flags]                    Verify (4-tier LLD ladder) & apply to Cargo config\n\
             --v3 | --v4 | --native-cpu                Opt in to CPU-specific codegen (default: portable)\n\
             --jobs=N                                  Override parallel build job count\n\
             --no-lld                                  Skip LLD and use MSVC/GNU baseline linker\n\
             --config=<path>                           Target a specific Cargo config.toml\n\
             --quiet                                   Minimal output\n\
           rust_boost restore [--config=<path>]        Restore backup or strip RustBoost lines\n\
           rust_boost bench                            Run SIMD/BMI2/FastMod/align(64) benchmarks\n\
           rust_boost egraph \"<expr>\" [--cost=fma|latency|size]\n\
           rust_boost opt-rs <file.rs> [--cost=fma|latency|size]\n\
           rust_boost prewarm [project_dir] [--budget-mb=N]\n\
           rust_boost measure [project_dir]            Real A/B link time & llvm-objdump instruction audit\n\
           rust_boost export-crate <dir> [--with-itsec]\n\
           rust_boost pgo [project_dir]                Write portable llvm-profdata PGO script\n\
           rust_boost defender-script [project_dir]    Write auditable Defender exclusion script\n\
           rust_boost --version | --help"
    );
}

fn opt_value(args: &[String], prefix: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(prefix).map(|s| s.to_string()))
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

    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        print_rb_help();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("rust_boost {RUST_BOOST_VERSION}");
        return ExitCode::SUCCESS;
    }

    let cfg_override = opt_value(&args, "--config=").map(PathBuf::from);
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
                        rep.config_path,
                        rep.host_triple,
                        rep.lld_verified,
                        rep.lld_mode,
                        rep.jobs_applied,
                        rep.target_cpu_mode,
                        rep.smoke_link_ms,
                        rep.fallback_note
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

    let cmd = args.first().map(|s| s.as_str()).unwrap_or("audit");
    match cmd {
        "audit" => {
            let audit = probe_rust_boost_host(cfg_override.as_deref());
            print!("{}", format_audit_report(&audit));
            ExitCode::SUCCESS
        }
        "doctor" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            print!("{}", run_rust_boost_doctor(&dir, cfg_override.as_deref()));
            ExitCode::SUCCESS
        }
        "project-init" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let v3 = args.iter().any(|a| a == "--v3");
            match init_project_cargo_config(&dir, v3) {
                Ok(msg) => {
                    print!("{msg}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_ERR|{e}");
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
                jobs: opt_value(&args, "--jobs=").and_then(|s| s.parse::<usize>().ok()),
                quiet,
            };
            match apply_rust_boost_to_config(&target_cfg, &opts) {
                Ok(rep) => {
                    if !quiet {
                        println!(
                            "RUST_BOOST_APPLIED|cfg={}|host={}|backup={}|lld_verified={}|lld_mode={}|jobs={}|cpu={}|smoke_ms={}|note={}",
                            rep.config_path,
                            rep.host_triple,
                            rep.backup_created,
                            rep.lld_verified,
                            rep.lld_mode,
                            rep.jobs_applied,
                            rep.target_cpu_mode,
                            rep.smoke_link_ms,
                            if rep.fallback_note.is_empty() { "ok" } else { &rep.fallback_note }
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if !quiet {
                        eprintln!("RUST_BOOST_ERR|{e}");
                    }
                    ExitCode::FAILURE
                }
            }
        }
        "restore" => {
            let quiet = args.iter().any(|a| a == "--quiet");
            match restore_rust_boost_config(&target_cfg) {
                Ok(msg) => {
                    if !quiet {
                        println!("RUST_BOOST_RESTORE|{msg}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if !quiet {
                        eprintln!("RUST_BOOST_ERR|{e}");
                    }
                    ExitCode::FAILURE
                }
            }
        }
        "bench" => {
            let b = run_rust_boost_bench();
            print!("{}", format_bench_report(&b));
            ExitCode::SUCCESS
        }
        "egraph" => {
            let expr = args.get(1).map(|s| s.as_str()).unwrap_or("");
            let cost = opt_value(&args, "--cost=").unwrap_or_else(|| "fma".to_string());
            if expr.is_empty() {
                eprintln!("Usage: rust_boost egraph \"<expr>\" [--cost=fma|latency|size]");
                return ExitCode::FAILURE;
            }
            match run_egraph_superopt(expr, &cost) {
                Ok(res) => {
                    print!("{}", format_egraph_report(&res));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_EGRAPH_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "opt-rs" => {
            let Some(file) = args.get(1).filter(|a| !a.starts_with("--")) else {
                eprintln!("Usage: rust_boost opt-rs <file.rs> [--cost=fma|latency|size]");
                return ExitCode::FAILURE;
            };
            let cost = opt_value(&args, "--cost=").unwrap_or_else(|| "fma".to_string());
            match opt_rust_source_file(&PathBuf::from(file), &cost) {
                Ok(rep) => {
                    print!("{}", format_opt_rs_report(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_OPT_RS_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "prewarm" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let budget_mb = opt_value(&args, "--budget-mb=")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(512);
            let rep = prewarm_rust_toolchain_and_project(&dir, budget_mb);
            print!("{}", format_prewarm_report(&rep));
            ExitCode::SUCCESS
        }
        "measure" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match measure_ab_link_and_disasm(&dir) {
                Ok(rep) => {
                    print!("{}", format_measure_report(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_MEASURE_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "export-crate" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("rust_boost_rt"));
            let with_itsec = args.iter().any(|a| a == "--with-itsec");
            match export_rust_boost_rt_crate(&dir, with_itsec) {
                Ok(p) => {
                    println!("RUST_BOOST_EXPORT_OK|{p}|with_itsec={with_itsec}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "pgo" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match export_pgo_script(&dir) {
                Ok(p) => {
                    println!("RUST_BOOST_PGO_SCRIPT|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "defender-script" => {
            let dir = args
                .get(1)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match export_defender_script(&dir) {
                Ok(p) => {
                    println!("RUST_BOOST_DEFENDER_SCRIPT|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("RUST_BOOST_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("Unknown command: {cmd}");
            print_rb_help();
            ExitCode::FAILURE
        }
    }
}
