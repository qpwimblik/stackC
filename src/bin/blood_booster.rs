//! `blood_booster` v1.3.0 — Portable Blood Language Speed, `BLOOD_CPU` Compatibility Guard,
//! Certified `.blood` E-Graph Superoptimizer, 4-Worker SAT Portfolio, PZR1 rANS Packing & FFI CLI.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::blood_boost_core::{
    apply_blood_boost, default_blood_booster_data_dir, export_blood_agent_skill,
    export_blood_defender_script, export_blood_toolchain_script, format_blood_apply_json,
    format_blood_audit, format_blood_audit_json, format_blood_doctor, format_blood_doctor_json,
    init_blood_project, inspect_blood_doctor, json_escape, maybe_pause, print_cli_err,
    probe_blood_host, restore_blood_boost, run_blood_boosted, run_blood_proxy, BloodApplyOpts,
    BLOOD_BOOSTER_VERSION,
};
use stackc::blood_boost_ext::{
    pack_pzr1_file, run_blood_ext_bench, run_blood_verify_sat, unpack_pzr1_file,
};
use stackc::blood_boost_ffi::export_blood_ffi_package;
use stackc::blood_boost_opt::{
    format_blood_measure_json, format_blood_measure_report, format_blood_prewarm_json,
    format_blood_prewarm_report, format_opt_blood_batch_json, format_opt_blood_batch_report,
    measure_blood_ab, opt_blood_path, prewarm_blood_toolchain_and_cache,
};
use stackc::deep_hw::cli_opt_value;
use stackc::rust_boost_core::{
    format_bench_json, format_bench_report, format_egraph_json, format_egraph_report,
    run_egraph_superopt, run_rust_boost_bench,
};

fn print_help() {
    println!(
        "BloodBooster v{BLOOD_BOOSTER_VERSION} — Portable Blood Compatibility, Speed & FFI Toolkit\n\
         Usage:\n\
           blood_booster [audit] [--json]                    Probe blood, bloodc, clang>=16, lld, wasm-ld, MSVC & ISA\n\
           blood_booster doctor [project_dir] [--json]       Check SIGILL risk, Defender, allow_ffi & crypto warnings\n\
           blood_booster apply [--cpu=auto|generic|v3|v4|native] [--dry-run] [--state-dir=<dir>] [--json]\n\
           blood_booster restore [--state-dir=<dir>] [--json] Restore prior BLOOD_CPU & clean env files\n\
           blood_booster project-init <dir> [--dry-run] [--json]\n\
           blood_booster agent-skill <dir> [--json]          Generate BLOOD_BOOST_SKILL.md (skill.copy flow)\n\
           blood_booster opt-blood <file.blood|dir> [--cost=fma|latency|size] [--json]\n\
           blood_booster egraph \"<expr>\" [--cost=fma|latency|size] [--json]\n\
           blood_booster verify-sat \"<cnf_file|cnf|preset>\" [--strategy=auto|cdcl|probsat|portfolio] [--json]\n\
           blood_booster pack <in_file> <out.pzr1> [--json]  32-way parallel rANS artifact compress\n\
           blood_booster unpack <in.pzr1> <out_file> [--json] 32-way parallel rANS artifact decompress\n\
           blood_booster prewarm [project_dir] [--budget-mb=N] [--json]\n\
           blood_booster measure [project_dir] [--json]      A/B LLVM/Clang/LLD compile & objdump audit\n\
           blood_booster bench [--json]                      Host SIMD/BMI2/W1.58A8/Poly4/PZR1 bench\n\
           blood_booster run-boosted [--bloodc] [--pin-pcores] [--prewarm] -- <args...>\n\
           blood_booster export-ffi <dir> [--with-itsec] [--json]\n\
           blood_booster defender-script [dir] [--json]\n\
           blood_booster toolchain-script [dir] [--json]\n\
           blood_booster --lld-proxy <args...> | --clang-proxy <args...>\n\
           blood_booster --version | --help | --pause"
    );
}

fn validate_flags(args: &[String]) -> Result<(), String> {
    let val_flags = ["--cpu", "--cost", "--budget-mb", "--state-dir", "--strategy"];
    let bool_flags = [
        "-h", "--help", "/?", "/help", "-V", "--version", "--json", "--dry-run", "--quiet",
        "--pause", "--from-installer", "--with-itsec", "--bloodc", "--no-env", "--pin-pcores",
        "--prewarm",
    ];
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if val_flags.contains(&a) {
            if i + 1 >= args.len() {
                return Err(format!("Flag {a} requires a value"));
            }
            i += 2;
            continue;
        }
        if val_flags.iter().any(|f| a.starts_with(&format!("{f}="))) || bool_flags.contains(&a) {
            i += 1;
            continue;
        }
        if a.starts_with('-') {
            return Err(format!("Unknown flag: {a} (run `blood_booster --help`)"));
        }
        i += 1;
    }
    if let Some(c) = cli_opt_value(args, "--cpu") {
        if !matches!(c.to_ascii_lowercase().as_str(), "auto" | "generic" | "v3" | "x86-64-v3" | "v4" | "x86-64-v4" | "native") {
            return Err(format!("Invalid --cpu value '{c}' (expected auto|generic|v3|v4|native)"));
        }
    }
    if let Some(cost) = cli_opt_value(args, "--cost") {
        if !matches!(cost.to_ascii_lowercase().as_str(), "fma" | "latency" | "lat" | "size" | "codesize") {
            return Err(format!("Invalid --cost value '{cost}' (expected fma|latency|size)"));
        }
    }
    if let Some(st) = cli_opt_value(args, "--strategy") {
        if !matches!(st.to_ascii_lowercase().as_str(), "auto" | "cdcl" | "probsat" | "portfolio") {
            return Err(format!("Invalid --strategy value '{st}' (expected auto|cdcl|probsat|portfolio)"));
        }
    }
    if let Some(b) = cli_opt_value(args, "--budget-mb") {
        let n = b.parse::<u64>().map_err(|_| format!("Invalid --budget-mb '{b}'"))?;
        if n == 0 {
            return Err("--budget-mb must be >= 1".to_string());
        }
    }
    Ok(())
}

fn collect_pos(args: &[String]) -> Vec<&str> {
    let val_flags = ["--cpu", "--cost", "--budget-mb", "--state-dir", "--strategy"];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" { break; }
        if val_flags.contains(&a) { i += 2; continue; }
        if a.starts_with('-') || a == "/?" || a == "/help" { i += 1; continue; }
        out.push(a);
        i += 1;
    }
    out
}

fn print_err(json: bool, msg: &str) {
    print_cli_err(json, "BLOOD_BOOSTER_ERR", msg);
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exe_name_low = std::env::args()
        .next()
        .and_then(|s| PathBuf::from(s).file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
        .unwrap_or_default();
    if !exe_name_low.starts_with("blood_booster") {
        if exe_name_low.contains("lld") {
            return ExitCode::from(run_blood_proxy("lld", &args).clamp(0, 255) as u8);
        }
        if exe_name_low.contains("clang") {
            return ExitCode::from(run_blood_proxy("clang", &args).clamp(0, 255) as u8);
        }
    }
    if let Some(first) = args.first().map(|s| s.as_str()) {
        if first == "--lld-proxy" {
            return ExitCode::from(run_blood_proxy("lld", &args[1..]).clamp(0, 255) as u8);
        }
        if first == "--clang-proxy" {
            return ExitCode::from(run_blood_proxy("clang", &args[1..]).clamp(0, 255) as u8);
        }
    }

    let pause = args.iter().any(|a| a == "--pause");
    let json = args.iter().any(|a| a == "--json");
    let dry_run = args.iter().any(|a| a == "--dry-run");
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help" || a == "/?" || a == "/help") {
        print_help();
        maybe_pause(pause);
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        if json {
            println!("{{\"version\":\"{}\"}}", json_escape(BLOOD_BOOSTER_VERSION));
        } else {
            println!("blood_booster {BLOOD_BOOSTER_VERSION}");
        }
        maybe_pause(pause);
        return ExitCode::SUCCESS;
    }
    if let Err(e) = validate_flags(&args) {
        print_err(json, &e);
        maybe_pause(pause);
        return ExitCode::FAILURE;
    }

    if args.iter().any(|a| a == "--from-installer") {
        let is_sys = std::env::var("USERNAME").map(|u| u.eq_ignore_ascii_case("SYSTEM")).unwrap_or(false)
            || std::env::var("USERPROFILE").map(|p| p.to_ascii_lowercase().ends_with("\\systemprofile")).unwrap_or(false);
        if is_sys {
            eprintln!("BLOOD_BOOSTER_SKIPPED|system_account");
            return ExitCode::SUCCESS;
        }
        let a = probe_blood_host();
        let mut summary = format_blood_audit(&a);
        match apply_blood_boost(&BloodApplyOpts { quiet: true, ..Default::default() }, None, true) {
            Ok(r) => summary.push_str(&format!(
                "\nAPPLY_OK|blood_cpu={}|smoke_verified={}|backend={}|env={}\n",
                r.blood_cpu_selected, r.smoke_verified, r.smoke_backend, r.env_file_path
            )),
            Err(e) => summary.push_str(&format!("\nAPPLY_SKIPPED|{e}\n")),
        }
        let d = default_blood_booster_data_dir();
        let _ = fs::create_dir_all(&d);
        if let Err(e) = fs::write(d.join("install_summary.txt"), summary) {
            eprintln!("BLOOD_BOOSTER_WARN|install_summary_write_failed|{e}");
        }
        return ExitCode::SUCCESS;
    }

    let state_dir = cli_opt_value(&args, "--state-dir").map(PathBuf::from);
    let persist_env = !args.iter().any(|a| a == "--no-env") && state_dir.is_none();
    let pos = collect_pos(&args);
    let cmd = pos.first().copied().unwrap_or("audit");
    let arg1 = pos.get(1).copied();

    let code = match cmd {
        "audit" => {
            let a = probe_blood_host();
            print!("{}", if json { format_blood_audit_json(&a) } else { format_blood_audit(&a) });
            ExitCode::SUCCESS
        }
        "doctor" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            let rep = inspect_blood_doctor(&d);
            print!("{}", if json { format_blood_doctor_json(&rep) } else { format_blood_doctor(&rep) });
            ExitCode::SUCCESS
        }
        "apply" => {
            let opts = BloodApplyOpts {
                cpu_mode: cli_opt_value(&args, "--cpu").unwrap_or_else(|| "auto".to_string()),
                dry_run,
                quiet: args.iter().any(|a| a == "--quiet"),
            };
            match apply_blood_boost(&opts, state_dir.as_deref(), persist_env) {
                Ok(r) => {
                    if json {
                        print!("{}", format_blood_apply_json(&r));
                    } else if !opts.quiet {
                        let tag = if r.dry_run { "BLOOD_BOOST_DRY_RUN" } else { "BLOOD_BOOST_APPLIED" };
                        println!("{tag}|blood_cpu={}|smoke={}|backend={}|env_updated={}|file={}", r.blood_cpu_selected, r.smoke_verified, r.smoke_backend, r.user_env_updated, r.env_file_path);
                        if r.dry_run { print!("\n{}", r.preview_text); }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "restore" => {
            match restore_blood_boost(state_dir.as_deref(), persist_env) {
                Ok(m) => {
                    if json { println!("{{\"ok\":true,\"message\":\"{}\"}}", json_escape(&m)); } else if !args.iter().any(|a| a == "--quiet") { println!("BLOOD_BOOST_RESTORE|{m}"); }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "project-init" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match init_blood_project(&d, dry_run) {
                Ok(m) => {
                    if json { println!("{{\"ok\":true,\"dry_run\":{dry_run},\"message\":\"{}\"}}", json_escape(&m)); } else { println!("{m}"); }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "agent-skill" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match export_blood_agent_skill(&d) {
                Ok(p) => {
                    if json { println!("{{\"ok\":true,\"path\":\"{}\"}}", json_escape(&p)); } else { println!("BLOOD_BOOST_SKILL|{p}"); }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "opt-blood" => {
            let Some(p) = arg1 else {
                print_err(json, "Usage: blood_booster opt-blood <file.blood|dir>");
                maybe_pause(pause);
                return ExitCode::FAILURE;
            };
            let cost = cli_opt_value(&args, "--cost").unwrap_or_else(|| "fma".to_string());
            match opt_blood_path(&PathBuf::from(p), &cost) {
                Ok(reps) => {
                    print!("{}", if json { format_opt_blood_batch_json(&reps) } else { format_opt_blood_batch_report(&reps) });
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "egraph" => {
            let expr = arg1.unwrap_or("");
            let cost = cli_opt_value(&args, "--cost").unwrap_or_else(|| "fma".to_string());
            if expr.is_empty() {
                print_err(json, "Usage: blood_booster egraph \"<expr>\"");
                ExitCode::FAILURE
            } else {
                match run_egraph_superopt(expr, &cost) {
                    Ok(r) => { print!("{}", if json { format_egraph_json(&r) } else { format_egraph_report(&r) }); ExitCode::SUCCESS }
                    Err(e) => { print_err(json, &e); ExitCode::FAILURE }
                }
            }
        }
        "verify-sat" => {
            let spec_arg = arg1.unwrap_or("preset=rand150");
            let spec_path = PathBuf::from(spec_arg);
            let spec_txt = if spec_path.is_file() {
                match fs::read_to_string(&spec_path) {
                    Ok(s) => s,
                    Err(e) => {
                        print_err(json, &format!("read {}: {e}", spec_path.display()));
                        maybe_pause(pause);
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                spec_arg.to_string()
            };
            let strat = cli_opt_value(&args, "--strategy").unwrap_or_else(|| "auto".to_string());
            let r = run_blood_verify_sat(&spec_txt, &strat);
            if r.strategy == "portfolio" {
                if json {
                    println!(
                        "{{\"version\":\"{}\",\"strategy\":\"portfolio\",\"verdict\":\"{}\",\"ok\":{},\"verified\":{},\"num_clauses\":{},\"conflicts\":{},\"winner_worker\":\"{}\",\"workers_used\":{},\"shared_clauses\":{},\"elapsed_ms\":{:.3}}}",
                        json_escape(BLOOD_BOOSTER_VERSION), json_escape(&r.verdict), r.ok, r.verified,
                        r.num_clauses, r.conflicts, json_escape(&r.winner_worker), r.workers_used,
                        r.shared_clauses, r.elapsed_ms
                    );
                } else {
                    println!(
                        "BLOOD_BOOST_SAT|strategy=portfolio|winner={}|workers={}|shared={}|verdict={}|ok={}|verified={}/{}|conflicts={}|ms={:.3}",
                        r.winner_worker, r.workers_used, r.shared_clauses, r.verdict, r.ok,
                        r.verified, r.num_clauses, r.conflicts, r.elapsed_ms
                    );
                }
            } else if json {
                println!("{{\"version\":\"{}\",\"strategy\":\"{}\",\"verdict\":\"{}\",\"ok\":{},\"verified\":{},\"num_clauses\":{},\"conflicts\":{}}}", json_escape(BLOOD_BOOSTER_VERSION), json_escape(&r.strategy), json_escape(&r.verdict), r.ok, r.verified, r.num_clauses, r.conflicts);
            } else {
                println!("BLOOD_BOOST_SAT|strategy={}|verdict={}|ok={}|verified={}/{}|conflicts={}", r.strategy, r.verdict, r.ok, r.verified, r.num_clauses, r.conflicts);
            }
            ExitCode::SUCCESS
        }
        "pack" => {
            let (Some(in_p), Some(out_p)) = (arg1, pos.get(2).copied()) else {
                print_err(json, "Usage: blood_booster pack <in_file> <out.pzr1>");
                maybe_pause(pause);
                return ExitCode::FAILURE;
            };
            let mask = probe_blood_host().topology.p_core_mask;
            match pack_pzr1_file(&PathBuf::from(in_p), &PathBuf::from(out_p), mask) {
                Ok(s) => {
                    if json {
                        println!("{{\"ok\":true,\"raw_bytes\":{},\"packed_bytes\":{},\"ratio\":{:.3},\"elapsed_ms\":{:.2},\"throughput_mb_s\":{:.2}}}", s.raw_bytes, s.packed_bytes, s.ratio, s.elapsed_ms, s.throughput_mb_s);
                    } else {
                        println!("BLOOD_BOOST_PACK|raw={}|packed={}|ratio={:.2}x|ms={:.2}|mb_s={:.1}", s.raw_bytes, s.packed_bytes, s.ratio, s.elapsed_ms, s.throughput_mb_s);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "unpack" => {
            let (Some(in_p), Some(out_p)) = (arg1, pos.get(2).copied()) else {
                print_err(json, "Usage: blood_booster unpack <in.pzr1> <out_file>");
                maybe_pause(pause);
                return ExitCode::FAILURE;
            };
            let mask = probe_blood_host().topology.p_core_mask;
            match unpack_pzr1_file(&PathBuf::from(in_p), &PathBuf::from(out_p), mask) {
                Ok(s) => {
                    if json {
                        println!("{{\"ok\":true,\"packed_bytes\":{},\"raw_bytes\":{},\"elapsed_ms\":{:.2},\"throughput_mb_s\":{:.2}}}", s.packed_bytes, s.raw_bytes, s.elapsed_ms, s.throughput_mb_s);
                    } else {
                        println!("BLOOD_BOOST_UNPACK|packed={}|raw={}|ms={:.2}|mb_s={:.1}", s.packed_bytes, s.raw_bytes, s.elapsed_ms, s.throughput_mb_s);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "prewarm" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            let b = cli_opt_value(&args, "--budget-mb").and_then(|s| s.parse::<u64>().ok()).unwrap_or(512);
            let r = prewarm_blood_toolchain_and_cache(&d, b);
            print!("{}", if json { format_blood_prewarm_json(&r) } else { format_blood_prewarm_report(&r) });
            ExitCode::SUCCESS
        }
        "measure" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match measure_blood_ab(&d) {
                Ok(r) => { print!("{}", if json { format_blood_measure_json(&r) } else { format_blood_measure_report(&r) }); ExitCode::SUCCESS }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "bench" => {
            let b = run_rust_boost_bench();
            let (bal_gops, poly_mops, pzr_mb_s, pzr_ratio) = run_blood_ext_bench(probe_blood_host().topology.p_core_mask);
            if json {
                let base = format_bench_json(&b);
                let trimmed = base.trim_end();
                let ext = format!(
                    ",\"blood_ext\":{{\"baltrit_gops\":{bal_gops:.3},\"poly4_mops\":{poly_mops:.2},\"pzr1_mb_s\":{pzr_mb_s:.2},\"pzr1_ratio\":{pzr_ratio:.3}}}}}\n"
                );
                if let Some(stem) = trimmed.strip_suffix('}') {
                    print!("{stem}{ext}");
                } else {
                    print!("{base}");
                }
            } else {
                print!("{}", format_bench_report(&b));
                println!(
                    "BloodBooster Native Extensions: W1.58A8 GEMV={bal_gops:.2} Gops/s | Poly4 SWAR={poly_mops:.1} Mlanes/s | PZR1 32-way rANS={pzr_mb_s:.1} MiB/s ({pzr_ratio:.2}x)"
                );
            }
            ExitCode::SUCCESS
        }
        "run-boosted" => {
            let use_bloodc = args.iter().any(|a| a == "--bloodc");
            let pin_pcores = args.iter().any(|a| a == "--pin-pcores");
            if args.iter().any(|a| a == "--prewarm") {
                let _ = prewarm_blood_toolchain_and_cache(&PathBuf::from("."), 256);
            }
            let pass: Vec<String> = match args.iter().position(|a| a == "--") {
                Some(idx) => args[idx + 1..].to_vec(),
                None => pos.iter().skip(1).map(|s| s.to_string()).collect(),
            };
            ExitCode::from(run_blood_boosted(use_bloodc, pin_pcores, &pass).clamp(0, 255) as u8)
        }
        "export-ffi" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("blood_boost_rt"));
            let with_itsec = args.iter().any(|a| a == "--with-itsec");
            match export_blood_ffi_package(&d, with_itsec) {
                Ok(p) => {
                    if json { println!("{{\"ok\":true,\"path\":\"{}\",\"with_itsec\":{with_itsec}}}", json_escape(&p)); } else { println!("BLOOD_BOOST_FFI_OK|{p}|with_itsec={with_itsec}"); }
                    ExitCode::SUCCESS
                }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "defender-script" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match export_blood_defender_script(&d) {
                Ok(p) => { if json { println!("{{\"ok\":true,\"script_path\":\"{}\"}}", json_escape(&p)); } else { println!("BLOOD_BOOST_DEFENDER_SCRIPT|{p}"); } ExitCode::SUCCESS }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        "toolchain-script" => {
            let d = arg1.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            match export_blood_toolchain_script(&d) {
                Ok(p) => { if json { println!("{{\"ok\":true,\"script_path\":\"{}\"}}", json_escape(&p)); } else { println!("BLOOD_BOOST_TOOLCHAIN_SCRIPT|{p}"); } ExitCode::SUCCESS }
                Err(e) => { print_err(json, &e); ExitCode::FAILURE }
            }
        }
        _ => {
            print_err(json, &format!("Unknown command: {cmd}"));
            if !json { print_help(); }
            ExitCode::FAILURE
        }
    };
    maybe_pause(pause);
    code
}
