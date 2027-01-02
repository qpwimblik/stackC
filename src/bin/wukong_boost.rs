//! `wukong_boost.exe` v3.6.0 — Universal Black Myth: Wukong Optimizer (1 TFLOP -> Enthusiast).

use std::fs;
use std::io::IsTerminal as _;
use std::path::PathBuf;
use std::process::ExitCode;

use stackc::wukong_boost_core::{
    apply_wb_host_overrides, clear_windows_dx_flip_vrr_prefs, clear_windows_high_perf_gpu_pref,
    default_wukong_boost_data_dir, explain_wukong_plan_costs, format_scrubbed_diagnostic_report,
    format_wukong_audit, format_wukong_load_profile, format_wukong_plan,
    format_wukong_vendor_parity, probe_wukong_host_with_options, run_wb_load_bench_full,
    self_test_wukong_boost, set_windows_dx_flip_vrr_prefs, set_windows_high_perf_gpu_pref,
    simulate_wukong_whatif_matrix, solve_wukong_boost_plan_opts, WbChapterScene, WbFeatureToggle,
    WbFrameGenMode, WbFullRtLevel, WbGameplayProfile, WbLumenQuality, WbPhysicsTier,
    WbQualityBias, WbRtMode, WbSolveOpts, WukongBoostMode, WukongUpscaler, WUKONG_BOOST_VERSION,
};
use stackc::wukong_boost_gui::{run_wukong_boost_gui_opts, WbGuiInitOpts};
use stackc::wukong_boost_opt::{
    apply_wb_nvapi_drs_isolated, apply_wukong_boost_to_dir, export_wukong_devkit_hyperpath_plugin,
    format_wukong_live_console_presets, format_wukong_profile_diff, guard_wukong_boost_config,
    preview_wukong_ini_diff, repair_wukong_shader_cache_guarded, restore_wukong_configs,
    run_d3d11_roofline_bench, run_d3d11_roofline_sustained, run_wukong_combined_preflight,
    run_wukong_doctor, run_wukong_multigpu_preflight, run_wukong_physics_preflight,
    verify_wb_s3_clarity_d3d11,
};
use stackc::wukong_boost_runtime::{
    audit_wukong_storage_efficiency, backup_wukong_saves_pzr1, export_wb_sys_hygiene_script,
    export_wb_wof_compression_script, export_wukong_defender_script, format_wukong_storage_audit,
    is_wukong_running, launch_wukong_boosted_parallel_opts, prewarm_wukong_caches,
    resolve_wukong_saves_dir, restore_wukong_saves_pzr1, run_wb_data_preflight,
    scan_wb_storage_entropy, stop_other_wukong_boost_instances, watch_wukong_session_with_etw,
};

fn wb_parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode", "--upscaler",
        "--profile", "--chapter", "--bias", "--lumen", "--physics", "--fg", "--rt", "--rt-mode",
        "--fog", "--hair", "--cloth", "--async-physics", "--preset",
        "--budget-mb", "--ticks", "--interval-ms", "--out", "--archive", "--dest",
    ];
    let eq = format!("{flag}=");
    let mut found: Option<&'a str> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(v) = a.strip_prefix(&eq) {
            found = Some(v);
            i += 1;
            continue;
        }
        if a == flag {
            found = args.get(i + 1).map(String::as_str).filter(|v| !v.starts_with('-') && !v.trim().is_empty());
            i += 2;
            continue;
        }
        if VALUE_FLAGS.contains(&a) {
            i += 2;
            continue;
        }
        i += 1;
    }
    found
}

fn wb_parse_u64_opt(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    let Some(raw) = wb_parse_opt(args, flag) else { return Ok(None); };
    raw.parse::<u64>()
        .map(Some)
        .map_err(|_| format!("Invalid numeric value for {flag}: '{raw}'"))
}

fn wb_collect_positional<'a>(args: &'a [String]) -> Vec<&'a str> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode", "--upscaler",
        "--profile", "--chapter", "--bias", "--lumen", "--physics", "--fg", "--rt", "--rt-mode",
        "--fog", "--hair", "--cloth", "--async-physics", "--preset",
        "--budget-mb", "--ticks", "--interval-ms", "--out", "--archive", "--dest",
    ];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUE_FLAGS.contains(&a) {
            i += 2;
            continue;
        }
        if !a.starts_with('-')
            || matches!(
                a,
                "--gui" | "--version" | "-V" | "--help" | "-h" | "--from-installer" | "--stop-gui"
            )
        {
            out.push(a);
        }
        i += 1;
    }
    out
}

fn wb_validate_cli_args(args: &[String]) -> Result<(), String> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode", "--upscaler",
        "--profile", "--chapter", "--bias", "--lumen", "--physics", "--fg", "--rt", "--rt-mode",
        "--fog", "--hair", "--cloth", "--async-physics", "--preset",
        "--budget-mb", "--ticks", "--interval-ms", "--out", "--archive", "--dest",
    ];
    const BOOL_FLAGS: &[&str] = &[
        "--gui", "--version", "-V", "--help", "-h", "--from-installer", "--stop-gui",
        "--pause", "--quiet", "--force", "--apply", "--bench", "--sustained",
        "--keep-all-on", "--respect-ingame", "--fast-load", "--no-prewarm", "--wait-stage2",
        "--set", "--clear", "--verify", "--tsr-turbo", "--auto-bandit", "--etw", "--overlay",
    ];
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if !a.starts_with('-') { i += 1; continue; }
        if BOOL_FLAGS.contains(&a) { i += 1; continue; }
        let (flag, val) = if let Some((k, v)) = a.split_once('=') {
            if !VALUE_FLAGS.contains(&k) { return Err(format!("Unknown option: '{k}'")); }
            if v.trim().is_empty() { return Err(format!("Option '{k}' requires a value")); }
            (k, v)
        } else if VALUE_FLAGS.contains(&a) {
            let Some(next) = args.get(i + 1) else {
                return Err(format!("Option '{a}' requires a value"));
            };
            if next.starts_with('-') || next.trim().is_empty() {
                return Err(format!("Option '{a}' requires a value (got flag '{next}')"));
            }
            i += 1;
            (a, next.as_str())
        } else {
            return Err(format!("Unknown option: '{a}'"));
        };
        let vl = val.trim().to_ascii_lowercase();
        let ok = match flag {
            "--mode" => matches!(vl.as_str(), "auto" | "1tflop" | "ultra" | "ultra1" | "tier0" | "eco" | "low" | "2tflop" | "budget" | "budget2" | "tier1" | "balanced" | "bal" | "tier2" | "quality" | "q" | "enthusiast" | "tier4" | "4k30" | "4k30hdr" | "hdr4k30" | "tv"),
            "--upscaler" => matches!(vl.as_str(), "tsr" | "fsr" | "fsr3" | "xess" | "dlss"),
            "--profile" => WbGameplayProfile::parse(&vl).is_some(),
            "--chapter" => WbChapterScene::parse(&vl).is_some(),
            "--bias" => WbQualityBias::parse(&vl).is_some(),
            "--lumen" => WbLumenQuality::parse(&vl).is_some(),
            "--physics" => WbPhysicsTier::parse(&vl).is_some(),
            "--fg" => WbFrameGenMode::parse(&vl).is_some(),
            "--rt" => WbFullRtLevel::parse(&vl).is_some(),
            "--rt-mode" => WbRtMode::parse(&vl).is_some(),
            "--fog" | "--hair" | "--cloth" | "--async-physics" => WbFeatureToggle::parse(&vl).is_some(),
            "--preset" => matches!(vl.as_str(), "boss" | "balanced" | "snow_ch3" | "snow" | "chapter_cave" | "cave" | "scenic" | "physics_combat" | "physics" | "physics_ch2_sand" | "physics_ch3_snow" | "physics_ch5_fire" | "physics_boss_parry" | "render_lumen_cinematic" | "render_boss_clarity" | "render_lumen" | "render_clarity" | "all"),
            "--config-dir" | "--game-dir" | "--out" | "--archive" | "--dest" => !val.trim().is_empty(),
            _ => true,
        };
        if !ok {
            let hint = match flag {
                "--mode" => "auto|1tflop|2tflop|balanced|quality|4k30",
                "--upscaler" => "tsr|fsr|xess|dlss",
                "--profile" => "standard|boss-rush|scenic|path-tracing",
                "--chapter" => "auto|ch1|ch2|ch3|ch4|ch5|ch6",
                "--bias" => "balanced|quality|perf",
                "--lumen" => "auto|perf|balanced|quality|ultra",
                "--physics" => "compact|balanced|high",
                "--fg" => "auto|off|dlss-g|fsr3|dual",
                "--rt" => "off|low|medium|high",
                "--rt-mode" => "auto|software-pt|native",
                "--fog" | "--hair" | "--cloth" | "--async-physics" => "auto|on|off",
                "--preset" => "boss|balanced|snow_ch3|chapter_cave|scenic|physics_combat|physics_ch2_sand|physics_ch3_snow|physics_ch5_fire|physics_boss_parry|render_lumen_cinematic|render_boss_clarity|all",
                _ => "valid value",
            };
            return Err(format!("Invalid value '{val}' for {flag} (expected {hint})"));
        }
        i += 1;
    }
    Ok(())
}

fn wb_print_help() {
    println!(
        "WukongBoost v{WUKONG_BOOST_VERSION} — Any-PC Black Myth: Wukong Optimizer (1 TFLOP to Enthusiast)\n\
         Usage:\n\
           wukong_boost [--gui]                                    Launch native Win32 dashboard\n\
           wukong_boost self-test                                  Verify solver/physics/UTOC/VRS invariants\n\
           wukong_boost roofline | bench-gpu [--gpu=N] [--sustained]\n\
           wukong_boost doctor [--mode=...]                        15-signal health & safety check\n\
           wukong_boost profile-diff [--mode=...]                  Stock vs Boosted table + 3D Pareto HV gain\n\
           wukong_boost diff-ini [--mode=...]                      Read-only dry-run INI diff ([Live]/[Restart])\n\
           wukong_boost explain [--mode=...]                       Per-setting Cost X-Ray (Fix+Auto dFPS/dVRAM/dHV)\n\
           wukong_boost simulate [--mode=...]                      9-cell What-If Pareto Matrix\n\
           wukong_boost vendor-parity [--mode=...]                 Cross-vendor driver/FG/RT/physics parity\n\
           wukong_boost live-cvars [--preset=boss|balanced|snow_ch3|chapter_cave|scenic|physics_combat|physics_ch2_sand|physics_ch3_snow|physics_ch5_fire|physics_boss_parry|render_lumen_cinematic|render_boss_clarity|all]\n\
           wukong_boost repair-cache [--apply]                     Guarded dry-run/reversible PSO cache reset\n\
           wukong_boost nv-drs [--mode=...]                        Isolated app-only NVIDIA DRS profile\n\
           wukong_boost live [--verify]                            Verify SM5.0 S^3 clarity (0 ms Tier 0/1)\n\
           wukong_boost physics [--gpu=N]                          SM5.0 3-iter XPBD + Morton-23 + PGA3D\n\
           wukong_boost preflight [--gpu=N]                        Shared-device OptiFlow+HyperLumen+Physics+E-Graph\n\
           wukong_boost multigpu-preflight                         Benchmark all GPUs & verify offload path\n\
           wukong_boost data-bench | data-preflight                BC7/PZR1/PTZ-LZ2/Entropy/SHA-NI pre-flight\n\
           wukong_boost load-profile                               Show IoDispatcher/.utoc/storage profile\n\
           wukong_boost export-devkit [--out=dir]                  Export UE 5.0/5.1 WukongHyperPathMod kit\n\
           wukong_boost audit [--gpu=N] [--display=N] [--bench]    Probe GPU, displays, VRAM, CPU, RAM & game\n\
           wukong_boost solve | apply | guard [--force]            Solve/apply/guard coupled 36-var MaxSAT plan\n\
           wukong_boost restore                                    Restore backups & strip unclosed blocks\n\
           wukong_boost gpu-pref [--set|--clear]                   Pin/clear Windows High-Perf dGPU (Optimus)\n\
           wukong_boost dx-prefs [--set|--clear]                   Set/clear DX Flip/VRR optimization prefs\n\
           wukong_boost load-bench                                 Unbuffered seq+rand read bench & cache\n\
           wukong_boost backup-saves [--out=path]                  Dual-codec FastCDC WBKZ v2 save backup\n\
           wukong_boost restore-saves --archive=p --dest=d         SHA-256 verified atomic save restore\n\
           wukong_boost wof-script                                 Export reversible NTFS WOF compression script\n\
           wukong_boost hygiene-script                             Export reversible Memory/ASPM/MMCSS script\n\
           wukong_boost prewarm [--budget-mb=N]                    RAM-aware storage-QD cache pre-warmer\n\
           wukong_boost watch [--ticks=N] [--interval-ms=M] [--etw]  CPU Sets + EcoQoS + PDH GPU3D telemetry\n\
           wukong_boost fg-companion [--ticks=N] [--verify] [--overlay]  TSR-mode Dual-GPU/Async FG + Compute-RT check\n\
           wukong_boost launch [--no-prewarm] [--wait-stage2]      2-stage parallel pre-warm & launch Wukong\n\
           wukong_boost storage-audit                              Read-only Saved/Logs/PSO & entropy audit\n\
           wukong_boost defender-script                            Export reversible Defender exclusion script\n\
           wukong_boost export-report [out_path]                   Write username-redacted diagnostic report\n\
           Options: --profile=standard|boss-rush|scenic|path-tracing  --chapter=auto|ch1..ch6\n\
                    --bias=balanced|quality|perf  --lumen=auto|perf|balanced|quality|ultra\n\
                    --physics=compact|balanced|high  --fg=auto|off|dlss-g|fsr3|dual  --rt=off|low|medium|high\n\
                    --rt-mode=auto|software-pt|native  --tsr-turbo  --auto-bandit\n\
                    --fog=auto|on|off  --hair=auto|on|off  --cloth=auto|on|off  --async-physics=auto|on|off\n\
                    --fast-load  --keep-all-on  --respect-ingame  --config-dir=<p>  --game-dir=<p>\n\
           wukong_boost --stop-gui | --version | --help"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = wb_validate_cli_args(&args) {
        eprintln!("WUKONG_BOOST_ARG_ERR|{e}");
        return ExitCode::FAILURE;
    }
    let pause = args.iter().any(|a| a == "--pause");
    let quiet = args.iter().any(|a| a == "--quiet");
    let force = args.iter().any(|a| a == "--force");
    let do_apply = args.iter().any(|a| a == "--apply");
    let run_bench = args.iter().any(|a| a == "--bench");
    let sustained = args.iter().any(|a| a == "--sustained");
    let keep_all_on = args.iter().any(|a| a == "--keep-all-on");
    let respect_ingame = args.iter().any(|a| a == "--respect-ingame");
    let fast_load = args.iter().any(|a| a == "--fast-load");
    let no_prewarm = args.iter().any(|a| a == "--no-prewarm");
    let wait_stage2 = args.iter().any(|a| a == "--wait-stage2");

    let gpu_idx = match wb_parse_u64_opt(&args, "--gpu") {
        Ok(Some(n)) => match u32::try_from(n) {
            Ok(v) => Some(v),
            Err(_) => { eprintln!("WUKONG_BOOST_ARG_ERR|--gpu out of range: {n}"); return ExitCode::FAILURE; }
        },
        Ok(None) => None,
        Err(e) => { eprintln!("WUKONG_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let disp_idx = match wb_parse_u64_opt(&args, "--display") {
        Ok(Some(n)) => match u32::try_from(n) {
            Ok(v) => Some(v),
            Err(_) => { eprintln!("WUKONG_BOOST_ARG_ERR|--display out of range: {n}"); return ExitCode::FAILURE; }
        },
        Ok(None) => None,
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
    let upscaler_raw = wb_parse_opt(&args, "--upscaler");
    let upscaler = upscaler_raw.map(WukongUpscaler::from_str).unwrap_or(WukongUpscaler::Tsr);
    let upscaler_explicit = upscaler_raw.is_some();
    let profile = wb_parse_opt(&args, "--profile").and_then(WbGameplayProfile::parse).unwrap_or_default();
    let chapter = wb_parse_opt(&args, "--chapter").and_then(WbChapterScene::parse).unwrap_or_default();
    let bias_raw = wb_parse_opt(&args, "--bias");
    let quality_bias = bias_raw.and_then(WbQualityBias::parse).unwrap_or_default();
    let bias_explicit = bias_raw.is_some();
    let lumen_quality = wb_parse_opt(&args, "--lumen").and_then(WbLumenQuality::parse).unwrap_or_default();
    let physics_override = wb_parse_opt(&args, "--physics").and_then(WbPhysicsTier::parse);
    let frame_gen = wb_parse_opt(&args, "--fg").and_then(WbFrameGenMode::parse).unwrap_or_default();
    let full_rt_override = wb_parse_opt(&args, "--rt").and_then(WbFullRtLevel::parse);
    let rt_mode = wb_parse_opt(&args, "--rt-mode").and_then(WbRtMode::parse).unwrap_or_default();
    let tsr_turbo = args.iter().any(|a| a == "--tsr-turbo");
    let auto_bandit = args.iter().any(|a| a == "--auto-bandit");
    let fog_toggle = wb_parse_opt(&args, "--fog").and_then(WbFeatureToggle::parse).unwrap_or_default();
    let hair_toggle = wb_parse_opt(&args, "--hair").and_then(WbFeatureToggle::parse).unwrap_or_default();
    let cloth_toggle = wb_parse_opt(&args, "--cloth").and_then(WbFeatureToggle::parse).unwrap_or_default();
    let async_physics = wb_parse_opt(&args, "--async-physics").and_then(WbFeatureToggle::parse).unwrap_or_default();
    let opts = WbSolveOpts {
        mode, upscaler, upscaler_explicit, profile, chapter, quality_bias, bias_explicit, lumen_quality,
        physics_override, frame_gen, full_rt_override, rt_mode, tsr_turbo, auto_bandit, fog_toggle, hair_toggle,
        cloth_toggle, async_physics, fast_load, keep_all_on, respect_ingame,
        scale_step_delta: 0, fixed_scale_override: None,
    };

    let pos = wb_collect_positional(&args);
    let cmd = if pos.iter().any(|&a| matches!(a, "--help" | "-h")) {
        "--help"
    } else if pos.iter().any(|&a| matches!(a, "--version" | "-V")) {
        "--version"
    } else {
        pos.first().copied().unwrap_or("--gui")
    };
    let max_pos = match cmd {
        "export-report" => 2,
        "--help" | "-h" | "--version" | "-V" => usize::MAX,
        _ => 1,
    };
    if pos.len() > max_pos {
        eprintln!("WUKONG_BOOST_ARG_ERR|Unexpected extra argument: '{}'", pos[max_pos]);
        return ExitCode::FAILURE;
    }
    if args.iter().any(|x| x == "--set") && args.iter().any(|x| x == "--clear") {
        eprintln!("WUKONG_BOOST_ARG_ERR|Cannot combine --set and --clear");
        return ExitCode::FAILURE;
    }

    let rc = match cmd {
        "--version" | "-V" => { println!("wukong_boost {WUKONG_BOOST_VERSION}"); ExitCode::SUCCESS }
        "--help" | "-h" => { wb_print_help(); ExitCode::SUCCESS }
        "self-test" => {
            let s = self_test_wukong_boost();
            println!("{s}");
            if s.contains("status=PASS") { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "--stop-gui" => {
            let n = stop_other_wukong_boost_instances();
            if !quiet { println!("WUKONG_BOOST_STOPPED|count={n}"); }
            ExitCode::SUCCESS
        }
        "--gui" => {
            let init = WbGuiInitOpts {
                opts: opts.clone(), gpu_idx, disp_idx,
                config_dir: cfg_override.clone(), game_dir: game_override.clone(),
            };
            if run_wukong_boost_gui_opts(init) == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "--from-installer" => {
            let user_name = std::env::var("USERNAME").unwrap_or_default();
            let user_prof = std::env::var("USERPROFILE").unwrap_or_default().to_ascii_lowercase();
            if user_name.eq_ignore_ascii_case("SYSTEM") || user_prof.ends_with("\\systemprofile") {
                if !quiet { println!("WB_INSTALLER_SKIP|system_account"); }
                ExitCode::SUCCESS
            } else {
                let a = probe(None, None, false);
                let p = solve_wukong_boost_plan_opts(&a, &opts);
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
        }
        "roofline" | "bench-gpu" => {
            let a = probe(gpu_idx, disp_idx, false);
            let r = if sustained { run_d3d11_roofline_sustained(a.selected_gpu_idx) } else { run_d3d11_roofline_bench(a.selected_gpu_idx) };
            let thr = r.throttle_ratio.map(|v| format!("{v:.3}")).unwrap_or_else(|| "n/a".into());
            println!("WUKONG_ROOFLINE|idx={}|gpu={}|ok={}|tflops={:.2}|bw_gbs={:.1}|throttle={thr}|class={}|ms={:.1}|cache={}|note={}", r.adapter_index, r.adapter_name, r.ok, r.tflops_median, r.bw_gbs_median, r.roofline_class.label(), r.elapsed_ms, r.cache_path, r.note);
            if r.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "doctor" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", run_wukong_doctor(&a, &solve_wukong_boost_plan_opts(&a, &opts)));
            ExitCode::SUCCESS
        }
        "profile-diff" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", format_wukong_profile_diff(&a, &solve_wukong_boost_plan_opts(&a, &opts)));
            ExitCode::SUCCESS
        }
        "diff-ini" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", preview_wukong_ini_diff(&a.config_dir, &solve_wukong_boost_plan_opts(&a, &opts)));
            ExitCode::SUCCESS
        }
        "explain" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", explain_wukong_plan_costs(&a, &opts));
            ExitCode::SUCCESS
        }
        "simulate" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", simulate_wukong_whatif_matrix(&a, &opts));
            ExitCode::SUCCESS
        }
        "vendor-parity" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            print!("{}", format_wukong_vendor_parity(&a, &solve_wukong_boost_plan_opts(&a, &opts)));
            ExitCode::SUCCESS
        }
        "live-cvars" => {
            let a = probe(gpu_idx, disp_idx, false);
            let preset = wb_parse_opt(&args, "--preset");
            print!("{}", format_wukong_live_console_presets(&solve_wukong_boost_plan_opts(&a, &opts), preset));
            ExitCode::SUCCESS
        }
        "repair-cache" => {
            let a = probe(gpu_idx, disp_idx, false);
            let running = !force && is_wukong_running().is_some();
            match repair_wukong_shader_cache_guarded(&a, do_apply, running) {
                Ok(s) => { println!("{s}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_CACHE_REPAIR_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "nv-drs" => {
            let a = probe(gpu_idx, disp_idx, false);
            let res = apply_wb_nvapi_drs_isolated(&a, &solve_wukong_boost_plan_opts(&a, &opts));
            println!("{res}");
            if res.starts_with("NV_DRS_ERR|") { ExitCode::FAILURE } else { ExitCode::SUCCESS }
        }
        "live" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            let v = verify_wb_s3_clarity_d3d11(&a, &p);
            println!("WUKONG_LIVE_S3|ok={}|executed={}|skipped_low_tflop={}|compile_ms={:.2}|note={}", v.ok, v.executed, v.skipped_low_tflop, v.compile_ms, v.note);
            if v.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "physics" => {
            let mut a = probe(gpu_idx, disp_idx, false);
            if gpu_idx.is_some() { a.secondary_gpu_idx = None; a.secondary_gpu_name = None; }
            let rep = run_wukong_physics_preflight(&a);
            print!("{}", rep.summary);
            if rep.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "preflight" => {
            let mut a = probe(gpu_idx, disp_idx, false);
            if gpu_idx.is_some() { a.secondary_gpu_idx = None; a.secondary_gpu_name = None; }
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            let rep = run_wukong_combined_preflight(&a, &p);
            print!("{}", rep.summary);
            if rep.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "multigpu-preflight" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            let rep = run_wukong_multigpu_preflight(&a, &p);
            print!("{}", rep.summary);
            if rep.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "data-bench" | "data-preflight" => {
            let a = probe(gpu_idx, disp_idx, false);
            let rep = run_wb_data_preflight(&a);
            print!("{}", rep.summary);
            if rep.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "load-profile" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            print!("{}", format_wukong_load_profile(&a, &p));
            ExitCode::SUCCESS
        }
        "export-devkit" => {
            let out_dir = wb_parse_opt(&args, "--out")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(default_wukong_boost_data_dir);
            match export_wukong_devkit_hyperpath_plugin(&out_dir) {
                Ok((root, cnt)) => {
                    println!("WUKONG_DEVKIT_OK|files={cnt}|path={}", root.display());
                    ExitCode::SUCCESS
                }
                Err(e) => { eprintln!("WUKONG_DEVKIT_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "audit" => { print!("{}", format_wukong_audit(&probe(gpu_idx, disp_idx, run_bench))); ExitCode::SUCCESS }
        "solve" => { let a = probe(gpu_idx, disp_idx, run_bench); print!("{}", format_wukong_plan(&solve_wukong_boost_plan_opts(&a, &opts))); ExitCode::SUCCESS }
        "apply" => {
            if let Some(pid) = is_wukong_running().filter(|_| !force) {
                eprintln!("WUKONG_BOOST_LIVE_GUARD|Wukong PID {pid} running");
                ExitCode::FAILURE
            } else {
                let a = probe(gpu_idx, disp_idx, run_bench);
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                match apply_wukong_boost_to_dir(&a.config_dir, &p) {
                    Ok(r) => {
                        if p.bandit_updates > 0 || p.auto_bandit_delta != 0 || opts.auto_bandit {
                            stackc::ue5_boost_stoch::set_ue5_bandit_applied_arm("wukong", p.bandit_arm_idx, p.bandit_lumen_shift);
                        } else if stackc::ue5_boost_stoch::Ue5SessionBandit::load_for_game("wukong").updates > 0 {
                            stackc::ue5_boost_stoch::set_ue5_bandit_applied_arm("wukong", 2, 0);
                        }
                        println!("WUKONG_BOOST_APPLY_OK|tier={}|mode={}|cvars={}|ro_cleared={}|dir={}", p.tier.code(), p.mode.label(), r.settings_written, r.readonly_cleared, r.config_dir);
                        print!("{}", format_wukong_plan(&p));
                        ExitCode::SUCCESS
                    }
                    Err(e) => { eprintln!("WUKONG_BOOST_APPLY_ERR|{e}"); ExitCode::FAILURE }
                }
            }
        }
        "guard" => {
            if is_wukong_running().is_some() && !force {
                println!("WUKONG_BOOST_GUARD|skipped=wukong_running");
                ExitCode::SUCCESS
            } else {
                let a = probe(gpu_idx, disp_idx, false);
                let p = solve_wukong_boost_plan_opts(&a, &opts);
                match guard_wukong_boost_config(&a.config_dir, &p) {
                    Ok((d, rep)) => { println!("WUKONG_BOOST_GUARD|files={}|drifted={}|repaired={}|reasons={}", d.files_present, d.drifted, rep, if d.reasons.is_empty() { "none".to_string() } else { d.reasons.join(",") }); ExitCode::SUCCESS }
                    Err(e) => { eprintln!("WUKONG_BOOST_GUARD_ERR|{e}"); ExitCode::FAILURE }
                }
            }
        }
        "restore" => {
            if let Some(pid) = is_wukong_running().filter(|_| !force) {
                if !quiet { eprintln!("WUKONG_BOOST_LIVE_GUARD|Wukong PID {pid} running"); }
                ExitCode::FAILURE
            } else {
                let a = probe(None, None, false);
                match restore_wukong_configs(&a.config_dir) {
                    Ok(s) => { if !quiet { println!("WUKONG_BOOST_RESTORE_OK|{s}"); } ExitCode::SUCCESS }
                    Err(e) => { if !quiet { eprintln!("WUKONG_BOOST_RESTORE_ERR|{e}"); } ExitCode::FAILURE }
                }
            }
        }
        "gpu-pref" => {
            let a = probe(None, None, false);
            match &a.game_exe {
                None => { eprintln!("WUKONG_GPU_PREF_ERR|game_exe_not_found"); ExitCode::FAILURE }
                Some(exe) if args.iter().any(|x| x == "--clear") => {
                    match clear_windows_high_perf_gpu_pref(exe) { Ok(()) => { println!("WUKONG_GPU_PREF_CLEARED|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_GPU_PREF_ERR|{e}"); ExitCode::FAILURE } }
                }
                Some(exe) if args.iter().any(|x| x == "--set") => {
                    match set_windows_high_perf_gpu_pref(exe) { Ok(()) => { println!("WUKONG_GPU_PREF_SET|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_GPU_PREF_ERR|{e}"); ExitCode::FAILURE } }
                }
                Some(exe) => { println!("WUKONG_GPU_PREF|set={}|exe={}", a.high_perf_gpu_pref_set, exe.display()); ExitCode::SUCCESS }
            }
        }
        "dx-prefs" => {
            let a = probe(None, None, false);
            match &a.game_exe {
                None => { eprintln!("WUKONG_DX_PREFS_ERR|game_exe_not_found"); ExitCode::FAILURE }
                Some(exe) if args.iter().any(|x| x == "--clear") => {
                    match clear_windows_dx_flip_vrr_prefs(exe) { Ok(()) => { println!("WUKONG_DX_PREFS_CLEARED|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_DX_PREFS_ERR|{e}"); ExitCode::FAILURE } }
                }
                Some(exe) if args.iter().any(|x| x == "--set") => {
                    match set_windows_dx_flip_vrr_prefs(exe) { Ok(()) => { println!("WUKONG_DX_PREFS_SET|exe={}", exe.display()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_DX_PREFS_ERR|{e}"); ExitCode::FAILURE } }
                }
                Some(exe) => { println!("WUKONG_DX_PREFS|set={}|exe={}", a.dx_flip_vrr_pref_set, exe.display()); ExitCode::SUCCESS }
            }
        }
        "load-bench" => {
            let a = probe(None, None, false);
            let dir = a.paks_dir.as_deref().or(a.game_root.as_deref()).unwrap_or(&a.config_dir);
            match run_wb_load_bench_full(dir) {
                Ok(r) => { println!("WUKONG_LOAD_BENCH|seq_mb_s={:.1}|rand_mb_s={:.1}|pf_mb_s={:.1}|pf_hit={}|qd={}|buf_kb={}|kind={}|ms={:.1}|dir={}|note={}", r.seq_mb_s, r.rand_mb_s, r.prefetch_mb_s, r.prefetch_hit, r.recommended_qd, r.recommended_io_buf_kb, r.storage_kind.label(), r.elapsed_ms, r.dir, r.note); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_LOAD_BENCH_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "backup-saves" => {
            let a = probe(None, None, false);
            let src = resolve_wukong_saves_dir(&a.config_dir, a.game_root.as_deref());
            let out = wb_parse_opt(&args, "--out")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| default_wukong_boost_data_dir().join("wukong_saves.wbkz"));
            match backup_wukong_saves_pzr1(&src, &out) {
                Ok(r) => { println!("WUKONG_BACKUP_OK|files={}|raw={}|archive={}|chunks={}|dedup={}|sha256={}|ms={:.1}|path={}", r.files_archived, r.raw_bytes, r.archive_bytes, r.unique_chunks, r.dedup_chunks, r.sha256_hex, r.elapsed_ms, r.archive_path.display()); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_BACKUP_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "restore-saves" => {
            let arc_opt = wb_parse_opt(&args, "--archive").filter(|s| !s.is_empty()).map(PathBuf::from);
            let dst_opt = wb_parse_opt(&args, "--dest").filter(|s| !s.is_empty()).map(PathBuf::from);
            match (arc_opt, dst_opt) {
                (None, _) => { eprintln!("WUKONG_RESTORE_SAVES_ERR|missing --archive=<path>"); ExitCode::FAILURE }
                (_, None) => { eprintln!("WUKONG_RESTORE_SAVES_ERR|missing --dest=<dir>"); ExitCode::FAILURE }
                (Some(arc), Some(dst)) => match restore_wukong_saves_pzr1(&arc, &dst) {
                    Ok((cnt, bytes, sha)) => { println!("WUKONG_RESTORE_SAVES_OK|files={cnt}|bytes={bytes}|sha256={sha}"); ExitCode::SUCCESS }
                    Err(e) => { eprintln!("WUKONG_RESTORE_SAVES_ERR|{e}"); ExitCode::FAILURE }
                }
            }
        }
        "wof-script" => {
            let a = probe(None, None, false);
            let scan_root = a.game_root.as_deref().unwrap_or(&a.config_dir);
            let rep = scan_wb_storage_entropy(scan_root, 256);
            match export_wb_wof_compression_script(&default_wukong_boost_data_dir(), &rep) {
                Ok(p) => { println!("WUKONG_WOF_SCRIPT|{p}|candidates={}|mb={:.1}", rep.xpress_files, rep.xpress_mb); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_WOF_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "hygiene-script" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            match export_wb_sys_hygiene_script(&default_wukong_boost_data_dir(), &a, &p) {
                Ok(sp) => { println!("WUKONG_HYGIENE_SCRIPT|{sp}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("WUKONG_HYGIENE_ERR|{e}"); ExitCode::FAILURE }
            }
        }
        "export-report" => {
            let a = probe(gpu_idx, disp_idx, run_bench);
            let rep = format_scrubbed_diagnostic_report(&a, &solve_wukong_boost_plan_opts(&a, &opts));
            let out_path = wb_parse_opt(&args, "--out")
                .filter(|s| !s.is_empty())
                .or_else(|| pos.get(1).copied())
                .map(PathBuf::from)
                .unwrap_or_else(|| default_wukong_boost_data_dir().join("wukong_boost_diag_scrubbed.txt"));
            if let Ok(meta) = fs::symlink_metadata(&out_path) {
                if meta.file_type().is_symlink() || meta.is_dir() {
                    eprintln!("WUKONG_REPORT_ERR|Output path cannot be a symlink or directory: {}", out_path.display());
                    return ExitCode::FAILURE;
                }
            }
            if let Some(par) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) { let _ = fs::create_dir_all(par); }
            match stackc::deep_io::write_atomic_str(&out_path, &rep) { Ok(()) => { println!("WUKONG_REPORT_OK|path={}|bytes={}", out_path.display(), rep.len()); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_REPORT_ERR|{e}"); ExitCode::FAILURE } }
        }
        "prewarm" => {
            let a = probe(gpu_idx, disp_idx, false);
            let r = prewarm_wukong_caches(&a, budget_mb_opt);
            if !quiet {
                println!("WUKONG_BOOST_PREWARM|found={}|warmed={}|budget_mb={}|warmed_mb={:.1}|api_hits={}|ms={:.1}|mb_s={:.1}", r.files_found, r.files_warmed, r.budget_mb, r.warmed_mb, r.prefetch_api_hits, r.elapsed_ms, r.throughput_mb_s);
            }
            ExitCode::SUCCESS
        }
        "watch" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            let use_etw = args.iter().any(|x| x == "--etw");
            print!("{}", watch_wukong_session_with_etw(&a, &p, ticks_opt.unwrap_or(4), interval_ms_opt.unwrap_or(1000), use_etw));
            ExitCode::SUCCESS
        }
        "fg-companion" => {
            let a = probe(gpu_idx, disp_idx, false);
            let p = solve_wukong_boost_plan_opts(&a, &opts);
            let verify_only = args.iter().any(|x| x == "--verify");
            let present_overlay = args.iter().any(|x| x == "--overlay");
            let rep = stackc::ue5_fg_companion::run_ue5_fg_companion_session(
                &stackc::ue5_fg_companion::Ue5FgCompanionConfig {
                    game_name: "wukong".to_string(),
                    target_exe: "b1-win64-shipping.exe".to_string(),
                    base_fps: p.est_base_fps,
                    display_hz: p.display_hz.round() as u32,
                    primary_gpu: a.gpu_name.clone(),
                    secondary_gpu: a.secondary_gpu_name.clone(),
                    ticks: ticks_opt.unwrap_or(6),
                    interval_ms: interval_ms_opt.unwrap_or(33),
                    verify_only,
                    present_overlay,
                },
            );
            print!("{}", rep.summary);
            if rep.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "launch" => match launch_wukong_boosted_parallel_opts(&probe(gpu_idx, disp_idx, false), mode, no_prewarm, wait_stage2, budget_mb_opt) {
            Ok(s) => { println!("{s}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("WUKONG_BOOST_LAUNCH_ERR|{e}"); ExitCode::FAILURE }
        },
        "storage-audit" => { print!("{}", format_wukong_storage_audit(&audit_wukong_storage_efficiency(&probe(None, None, false)))); ExitCode::SUCCESS }
        "defender-script" => {
            let a = probe(gpu_idx, disp_idx, false);
            match export_wukong_defender_script(&default_wukong_boost_data_dir(), &a) { Ok(p) => { println!("WUKONG_DEFENDER_SCRIPT|{p}"); ExitCode::SUCCESS } Err(e) => { eprintln!("WUKONG_DEFENDER_ERR|{e}"); ExitCode::FAILURE } }
        }
        other => { eprintln!("Unknown command: {other}"); wb_print_help(); ExitCode::FAILURE }
    };
    if pause && cmd != "--gui" && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        use std::io::Write as _;
        let _ = write!(std::io::stdout(), "\nPress Enter to exit...");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
    rc
}
