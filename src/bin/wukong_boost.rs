//! `wukong_boost.exe` v2.3.0 — Universal Black Myth: Wukong Optimizer (1 TFLOP -> Enthusiast).

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::wukong_boost_core::{
    apply_wb_host_overrides, default_wukong_boost_data_dir, format_scrubbed_diagnostic_report,
    format_wukong_audit, format_wukong_plan, probe_wukong_host_with_options,
    solve_wukong_boost_plan_for, WukongBoostMode, WukongUpscaler, WUKONG_BOOST_VERSION,
};
use stackc::wukong_boost_gui::run_wukong_boost_gui;
use stackc::wukong_boost_hw::{clear_windows_high_perf_gpu_pref, set_windows_high_perf_gpu_pref};
use stackc::wukong_boost_opt::{
    apply_wb_nvapi_drs_isolated, apply_wukong_boost_to_dir, format_wukong_profile_diff,
    guard_wukong_boost_config, repair_wukong_shader_cache, restore_wukong_configs,
    run_d3d11_roofline_bench, run_wukong_doctor, verify_wb_s3_clarity_d3d11,
};
use stackc::wukong_boost_runtime::{
    audit_wukong_storage_efficiency, export_wukong_defender_script, format_wukong_storage_audit,
    is_wukong_running, launch_wukong_boosted, prewarm_wukong_caches,
    stop_other_wukong_boost_instances, watch_wukong_session,
};

fn wb_parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    let mut i = 0usize;
    while i < args.len() {
        if let Some(v) = args[i].strip_prefix(&eq) {
            return Some(v);
        }
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        i += 1;
    }
    None
}

fn wb_parse_u64_opt(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    let Some(raw) = wb_parse_opt(args, flag) else { return Ok(None); };
    raw.parse::<u64>()
        .map(Some)
        .map_err(|_| format!("Invalid numeric value for {flag}: '{raw}'"))
}

fn wb_collect_positional<'a>(args: &'a [String]) -> Vec<&'a str> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode",
        "--upscaler", "--budget-mb", "--ticks", "--interval-ms",
    ];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUE_FLAGS.contains(&a) {
            i += 2; // skip flag + its value
            continue;
        }
        if !a.starts_with('-') || matches!(a, "--gui" | "--version" | "-V" | "--help" | "-h" | "--from-installer" | "--stop-gui") {
            out.push(a);
        }
        i += 1;
    }
    out
}

fn wb_print_help() {
    println!(
        "WukongBoost v{WUKONG_BOOST_VERSION} — Any-PC Wukong Optimizer (1 TFLOP to Enthusiast)\n\
         Usage:\n\
           wukong_boost [--gui]                                    Launch native Win32 dashboard\n\
           wukong_boost roofline | bench-gpu [--gpu=N]             3-sample D3D11 compute+BW Roofline calibration\n\
           wukong_boost doctor [--mode=...]                        10-signal health & safety check\n\
           wukong_boost profile-diff [--mode=...]                  Stock vs Boosted table + 3D Pareto HV gain\n\
           wukong_boost repair-cache [--apply]                     Dry-run/reversible PSO cache backup & reset\n\
           wukong_boost nv-drs [--mode=...]                        Isolated app-only NVIDIA DRS profile (skip non-NV)\n\
           wukong_boost live [--verify]                            Verify SM5.0 S^3 clarity (0 ms on Tier 0/1)\n\
           wukong_boost audit [--gpu=N] [--display=N] [--bench]    Probe GPU, displays, VRAM, CPU, RAM & game\n\
           wukong_boost solve [--mode=...] [--upscaler=tsr|fsr|xess|dlss] [--gpu=N] [--display=N] [--bench]\n\
           wukong_boost apply [--mode=...] [--upscaler=...] [--force]\n\
           wukong_boost guard [--mode=...] [--force]               Check & auto-repair config drift\n\
           wukong_boost restore                                    Restore .pre_wukong_boost.bak originals\n\
           wukong_boost gpu-pref [--set|--clear]                   Pin/clear Windows High-Perf dGPU (Optimus)\n\
           wukong_boost export-report [out_path]                   Write username-redacted diagnostic report\n\
           wukong_boost prewarm [--budget-mb=N]                    QD=6 PrefetchVirtualMemory cache pre-warmer\n\
           wukong_boost watch [--ticks=N] [--interval-ms=M]        Governor + V-Cache + EcoQoS + VRAM watch\n\
           wukong_boost launch [--mode=...]                        Pre-warm caches & launch Wukong\n\
           wukong_boost storage-audit                              Read-only Saved/Logs/PSO & entropy audit\n\
           wukong_boost defender-script                            Export auditable Defender exclusion script\n\
           Global flags: --config-dir=<path>  --game-dir=<path>  --gpu=N  --display=N  --mode=...  --upscaler=...\n\
           wukong_boost --stop-gui | --version | --help"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    let quiet = args.iter().any(|a| a == "--quiet");
    let force = args.iter().any(|a| a == "--force");
    let do_apply = args.iter().any(|a| a == "--apply");
    let run_bench = args.iter().any(|a| a == "--bench");
    let gpu_idx = match wb_parse_u64_opt(&args, "--gpu") {
        Ok(v) => v.map(|n| n as u32),
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let disp_idx = match wb_parse_u64_opt(&args, "--display") {
        Ok(v) => v.map(|n| n as u32),
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let budget_mb_opt = match wb_parse_u64_opt(&args, "--budget-mb") {
        Ok(v) => v,
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let ticks_opt = match wb_parse_u64_opt(&args, "--ticks") {
        Ok(v) => v.map(|n| n as usize),
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let interval_ms_opt = match wb_parse_u64_opt(&args, "--interval-ms") {
        Ok(v) => v,
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let cfg_override = wb_parse_opt(&args, "--config-dir").filter(|s| !s.is_empty()).map(PathBuf::from);
    let game_override = wb_parse_opt(&args, "--game-dir").filter(|s| !s.is_empty()).map(PathBuf::from);
    let probe = |g: Option<u32>, d: Option<u32>, b: bool| {
        let mut h = probe_wukong_host_with_options(g, d, b);
        apply_wb_host_overrides(&mut h, cfg_override.as_deref(), game_override.as_deref());
        h
    };
    let mode = wb_parse_opt(&args, "--mode").map(WukongBoostMode::from_str).unwrap_or(WukongBoostMode::Auto);
    let upscaler = wb_parse_opt(&args, "--upscaler").map(WukongUpscaler::from_str).unwrap_or(WukongUpscaler::Tsr);

    let pos = wb_collect_positional(&args);
    let cmd = pos.first().copied().unwrap_or("--gui");

    let rc = match cmd {
        "--version" | "-V" => { println!("wukong_boost {WUKONG_BOOST_VERSION}"); ExitCode::SUCCESS }
        "--help" | "-h" => { wb_print_help(); ExitCode::SUCCESS }
        "--stop-gui" => {
            let n = stop_other_wukong_boost_instances();
            if !quiet { println!("WUKONG_BOOST_STOPPED|count={n}"); }
            ExitCode::SUCCESS
        }
        "--gui" => if run_wukong_boost_gui() == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE },
        "--from-installer" => {
            let a = probe(None, None, false);
            let p = solve_wukong_boost_plan_for(&a, mode, upscaler);
            let mut summary = format!("{}\n{}", format_wukong_audit(&a), format_wukong_plan(&p));
            if is_wukong_running().is_some() { summary.push_str("\nAPPLY_SKIPPED|wukong_running\n"); }
            else if a.config_dir_exists {
                match apply_wukong_boost_to_dir(&a.config_dir, &p) {
                    Ok(r) => summary.push_str(&format!("\nAPPLY_OK|dir={}|cvars={}|ro_cleared={}\n", r.config_dir, r.settings_written, r.readonly_cleared)),
                    Err(e) => summary.push_str(&format!("\nAPPLY_SKIPPED|{e}\n")),
                }
            }
            let d = default_wukong_boost_data_dir();
            let _ = fs::create_dir_all(&d);
            if let Err(e) = fs::write(d.join("install_summary.txt"), summary) {
                eprintln!("WUKONG_BOOST_WARN|install_summary_write_failed|{e}");
            }
            ExitCode::SUCCESS
        }
        "roofline" | "bench-gpu" => {
            let a = probe(gpu_idx, disp_idx, false);
            let r = run_d3d11_roofline_bench(a.selected_gpu_idx);
            println!("WUKONG_ROOFLINE|idx={}|gpu={}|ok={}|tflops={:.2}|bw_gbs={:.1}|class={}|ms={:.1}|cache={}|note={}", r.adapter_index, r.adapter_name, r.ok, r.tflops_median, r.bw_gbs_median, r.roofline_class.label(), r.elapsed_ms, r.cache_path, r.note);
            if r.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "doctor" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", run_wukong_doctor(&a, &solve_wukong_boost_plan_for(&a, mode, upscaler)));
            ExitCode::SUCCESS
        }
        "profile-diff" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", format_wukong_profile_diff(&a, &solve_wukong_boost_plan_for(&a, mode, upscaler)));
            ExitCode::SUCCESS
        }
        "repair-cache" => {
            if do_apply && is_wukong_running().is_some() && !force {
                eprintln!("WUKONG_CACHE_REPAIR_ERR|wukong_running");
                return ExitCode::FAILURE;
            }
            let a = probe(None, None, false);
            match repair_wukong_shader_cache(&a, do_apply) {
                Ok(s) => { println!("{s}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_CACHE_REPAIR_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "nv-drs" => {
            let a = probe(gpu_idx, disp_idx, false);
            let res = apply_wb_nvapi_drs_isolated(&a, &solve_wukong_boost_plan_for(&a, mode, upscaler));
            println!("{res}");
            if res.starts_with("NV_DRS_ERR|") { ExitCode::FAILURE } else { ExitCode::SUCCESS }
        }
        "live" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_for(&a, mode, upscaler);
            let v = verify_wb_s3_clarity_d3d11(&a, &p);
            println!("WUKONG_LIVE_S3|ok={}|executed={}|skipped_low_tflop={}|compile_ms={:.2}|note={}", v.ok, v.executed, v.skipped_low_tflop, v.compile_ms, v.note);
            if v.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "audit" => { print!("{}", format_wukong_audit(&probe(gpu_idx, disp_idx, run_bench))); ExitCode::SUCCESS }
        "solve" => { let a = probe(gpu_idx, disp_idx, run_bench); print!("{}", format_wukong_plan(&solve_wukong_boost_plan_for(&a, mode, upscaler))); ExitCode::SUCCESS }
        "apply" => {
            if let Some(pid) = is_wukong_running() { if !force { eprintln!("WUKONG_BOOST_LIVE_GUARD|Wukong PID {pid} running"); return ExitCode::FAILURE; } }
            let a = probe(gpu_idx, disp_idx, run_bench);
            let p = solve_wukong_boost_plan_for(&a, mode, upscaler);
            match apply_wukong_boost_to_dir(&a.config_dir, &p) {
                Ok(r) => { println!("WUKONG_BOOST_APPLY_OK|tier={}|mode={}|cvars={}|ro_cleared={}|dir={}", p.tier.code(), p.mode.label(), r.settings_written, r.readonly_cleared, r.config_dir); print!("{}", format_wukong_plan(&p)); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_BOOST_APPLY_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "guard" => {
            if is_wukong_running().is_some() && !force { println!("WUKONG_BOOST_GUARD|skipped=wukong_running"); return ExitCode::SUCCESS; }
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_for(&a, mode, upscaler);
            match guard_wukong_boost_config(&a.config_dir, &p) {
                Ok((d, rep)) => { println!("WUKONG_BOOST_GUARD|files={}|drifted={}|repaired={}|reasons={}", d.files_present, d.drifted, rep, if d.reasons.is_empty() { "none".to_string() } else { d.reasons.join(",") }); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_BOOST_GUARD_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "restore" => {
            if let Some(pid) = is_wukong_running() {
                if !force {
                    if !quiet { eprintln!("WUKONG_BOOST_LIVE_GUARD|Wukong PID {pid} running"); }
                    return ExitCode::FAILURE;
                }
            }
            let a = probe(None, None, false);
            match restore_wukong_configs(&a.config_dir) {
                Ok(s) => { if !quiet { println!("WUKONG_BOOST_RESTORE_OK|{s}"); } ExitCode::SUCCESS }
                Err(e) => { if !quiet { eprintln!("WUKONG_BOOST_RESTORE_ERR|{e}"); } ExitCode::FAILURE }
            }
        }
        "gpu-pref" => {
            let a = probe(None, None, false);
            let Some(exe) = &a.game_exe else { eprintln!("WUKONG_GPU_PREF_ERR|game_exe_not_found"); return ExitCode::FAILURE; };
            if args.iter().any(|x| x == "--clear") {
                match clear_windows_high_perf_gpu_pref(exe) { Ok(()) => { println!("WUKONG_GPU_PREF_CLEARED|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_GPU_PREF_ERR|{e}"); ExitCode::FAILURE } }
            } else if args.iter().any(|x| x == "--set") {
                match set_windows_high_perf_gpu_pref(exe) { Ok(()) => { println!("WUKONG_GPU_PREF_SET|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_GPU_PREF_ERR|{e}"); ExitCode::FAILURE } }
            } else { println!("WUKONG_GPU_PREF|set={}|exe={}", a.high_perf_gpu_pref_set, exe.display()); ExitCode::SUCCESS }
        }
        "export-report" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            let rep = format_scrubbed_diagnostic_report(&a, &solve_wukong_boost_plan_for(&a, mode, upscaler));
            let out_path = pos.get(1).map(PathBuf::from).unwrap_or_else(|| default_wukong_boost_data_dir().join("wukong_boost_diag_scrubbed.txt"));
            if let Some(par) = out_path.parent() { let _ = fs::create_dir_all(par); }
            match fs::write(&out_path, &rep) { Ok(()) => { println!("WUKONG_REPORT_OK|path={}|bytes={}", out_path.display(), rep.len()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_REPORT_ERR|{e}"); ExitCode::FAILURE } }
        }
        "prewarm" => {
            let a = probe(None, None, false);
            let r = prewarm_wukong_caches(&a, budget_mb_opt);
            println!("WUKONG_BOOST_PREWARM|found={}|warmed={}|budget_mb={}|warmed_mb={:.1}|api_hits={}|ms={:.1}|mb_s={:.1}", r.files_found, r.files_warmed, r.budget_mb, r.warmed_mb, r.prefetch_api_hits, r.elapsed_ms, r.throughput_mb_s);
            ExitCode::SUCCESS
        }
        "watch" => {
            let a = probe(gpu_idx, disp_idx, false);
            print!("{}", watch_wukong_session(&a, ticks_opt.unwrap_or(4), interval_ms_opt.unwrap_or(1000)));
            ExitCode::SUCCESS
        }
        "launch" => match launch_wukong_boosted(&probe(None, None, false), mode) {
            Ok(s) => { println!("{s}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("WUKONG_BOOST_LAUNCH_ERR|{e}"); ExitCode::FAILURE }
        },
        "storage-audit" => { print!("{}", format_wukong_storage_audit(&audit_wukong_storage_efficiency(&probe(None, None, false)))); ExitCode::SUCCESS }
        "defender-script" => {
            let a = probe(None, None, false);
            match export_wukong_defender_script(&default_wukong_boost_data_dir(), &a) { Ok(p) => { println!("WUKONG_DEFENDER_SCRIPT|{p}"); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_DEFENDER_ERR|{e}"); ExitCode::FAILURE } }
        }
        other => { eprintln!("Unknown command: {other}"); wb_print_help(); ExitCode::FAILURE }
    };
    if pause {
        use std::io::Write as _;
        print!("\nPress Enter to exit...");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
    rc
}
