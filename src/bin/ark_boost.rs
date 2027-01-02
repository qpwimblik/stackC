//! `ark_boost.exe` v2.12.1 — BattlEye-Safe Universal ARK: Survival Ascended (UE 5.5) Optimizer.

use std::path::PathBuf;
use std::process::ExitCode;

use stackc::ark_boost_core::{
    apply_ark_fast_load_override, apply_ark_host_overrides, clear_windows_dx_flip_vrr_prefs,
    clear_windows_high_perf_gpu_pref, default_ark_boost_data_dir, detect_active_ark_map_hint,
    explain_ark_plan_costs, format_ark_audit, format_ark_diagnostic_report,
    format_ark_load_profile, format_ark_plan, format_ark_profile_diff,
    probe_ark_host_with_options, resolve_ark_saved_dir, run_ark_doctor, run_ark_roofline_bench,
    run_ark_roofline_bench_sustained, set_windows_dx_flip_vrr_prefs,
    set_windows_high_perf_gpu_pref, simulate_ark_whatif_matrix, solve_ark_boost_plan_opts,
    ArkBoostMode, ArkFeatureToggle, ArkFrameGenMode, ArkGameplayProfile, ArkLumenQuality,
    ArkPhysicsTier, ArkPolicyMode, ArkQualityBias, ArkRtMode, ArkSolveOpts, ArkUpscaler, ARK_BOOST_VERSION,
};
use stackc::ark_boost_gui::{
    run_ark_boost_gui_with_opts, stop_other_ark_boost_instances, ArkGuiInitOpts,
};
use stackc::ark_boost_runtime::{
    apply_ark_boost_to_dir, apply_ark_nvapi_drs_isolated, audit_vendor_driver_parity,
    export_ark_defender_script, format_ark_live_console_presets, guard_ark_boost_config,
    is_ark_running, launch_ark_boosted_opts, launch_ark_boosted_parallel, preview_ark_ini_diff,
    prewarm_ark_caches_for_map, restore_ark_configs, run_ark_load_bench, run_ark_self_test,
    watch_ark_session_with_etw,
};
use stackc::ark_boost_opt::{
    backup_ark_saves_pzr1, export_ark_devkit_hyperpath_plugin, export_ark_sys_hygiene_script,
    export_ark_wof_compression_script, repair_ark_shader_cache, restore_ark_saves_pzr1,
    run_ark_data_preflight, run_ark_multigpu_preflight, run_ark_physics_preflight,
    run_ark_preflight_all, scan_ark_storage_entropy,
};

fn parse_opt<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode",
        "--policy", "--upscaler", "--lumen", "--fg", "--clouds", "--fog",
        "--interactions", "--bias", "--preset", "--profile", "--budget-mb", "--ticks", "--interval-ms", "--map",
        "--physics", "--async-physics", "--rt-mode",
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
            if let Some(v) = args.get(i + 1) {
                if !v.starts_with('-') {
                    found = Some(v.as_str());
                }
                i += 2;
                continue;
            }
        }
        if VALUE_FLAGS.contains(&a) {
            i += 2;
            continue;
        }
        i += 1;
    }
    found
}

fn parse_u64_opt(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    let Some(raw) = parse_opt(args, flag) else { return Ok(None); };
    raw.parse::<u64>()
        .map(Some)
        .map_err(|_| format!("Invalid numeric value for {flag}: '{raw}'"))
}

fn parse_u32_opt(args: &[String], flag: &str) -> Result<Option<u32>, String> {
    let Some(n) = parse_u64_opt(args, flag)? else {
        return Ok(None);
    };
    u32::try_from(n)
        .map(Some)
        .map_err(|_| format!("Value out of u32 range for {flag}: {n}"))
}

fn validate_enum_flag(flag: &str, raw: &str) -> Result<(), String> {
    let val = raw.trim().to_ascii_lowercase();
    let ok = match flag {
        "--mode" => matches!(
            val.as_str(),
            "auto" | "1tf-epic" | "1tf_epic" | "perceived-epic" | "perceived_epic" | "1tflop"
                | "tier0" | "igpu-epic" | "1tf-fps" | "1tf_fps" | "max-fps" | "max_fps"
                | "survival" | "2tflop" | "tier1" | "low" | "eco" | "balanced" | "bal" | "mid"
                | "apu" | "tier2" | "epic" | "high" | "quality" | "ultra" | "enthusiast"
                | "tier4" | "beyond-epic" | "beyond_epic" | "beyond" | "35tf" | "flagship"
                | "tier5" | "4k30" | "4k30hdr" | "hdr4k30" | "tv"
        ),
        "--policy" => matches!(
            val.as_str(),
            "mp" | "multi" | "multiplayer" | "official" | "safe" | "battleye"
                | "sp" | "single" | "singleplayer" | "single-player" | "max" | "offline"
        ),
        "--upscaler" => matches!(val.as_str(), "tsr" | "fsr" | "fsr3" | "xess" | "dlss"),
        "--lumen" => matches!(
            val.as_str(),
            "auto" | "perf" | "performance" | "fast" | "balanced" | "bal" | "med"
                | "cinematic" | "cine" | "ultra" | "high"
        ),
        "--fg" => matches!(
            val.as_str(),
            "auto" | "off" | "none" | "0" | "1x" | "2x" | "ext" | "external" | "optiflow"
                | "sm5" | "engine" | "fsr3" | "dlssg" | "in-engine" | "inengine"
        ),
        "--clouds" | "--fog" | "--interactions" | "--async-physics" => matches!(
            val.as_str(),
            "auto" | "on" | "1" | "true" | "keep" | "enable" | "off" | "0" | "false" | "disable"
        ),
        "--physics" => matches!(
            val.as_str(),
            "auto" | "compact" | "compactuma" | "uma" | "low" | "balanced" | "balancedparallel" | "mid" | "flagship" | "flagshiphighrate" | "high" | "ultra"
        ),
        "--rt-mode" => ArkRtMode::parse(&val).is_some(),
        "--bias" => matches!(
            val.as_str(),
            "balanced" | "bal" | "quality" | "q" | "visual" | "clarity" | "perf" | "performance" | "fps" | "speed"
        ),
        "--preset" => matches!(
            val.as_str(),
            "combat" | "physics_combat" | "physics" | "balanced" | "cave" | "scenic" | "all"
        ),
        "--profile" => matches!(
            val.as_str(),
            "standard" | "default" | "pvp" | "pve-scenic" | "pve_scenic" | "scenic" | "pve"
                | "boss-raid" | "boss_raid" | "boss" | "raid"
                | "modded-heavy" | "modded_heavy" | "modded" | "mods"
        ),
        _ => true,
    };
    if ok {
        Ok(())
    } else {
        let hint = match flag {
            "--mode" => " (expected auto|1tf-epic|1tf-fps|balanced|epic|beyond-epic|4k30)",
            "--policy" => " (expected mp|sp)",
            "--upscaler" => " (expected tsr|fsr|xess|dlss)",
            "--lumen" => " (expected auto|perf|balanced|cinematic)",
            "--fg" => " (expected auto|off|2x|engine)",
            "--clouds" | "--fog" | "--interactions" | "--async-physics" => " (expected auto|on|off)",
            "--physics" => " (expected auto|compact|balanced|flagship)",
            "--rt-mode" => " (expected auto|software-pt|hybrid-hw|native)",
            "--bias" => " (expected balanced|quality|perf)",
            "--preset" => " (expected combat|physics_combat|balanced|cave|scenic|all)",
            "--profile" => " (expected standard|pvp|pve-scenic|boss-raid|modded-heavy)",
            _ => "",
        };
        Err(format!("Invalid {flag} value: '{raw}'{hint}"))
    }
}

fn validate_cli_args(args: &[String]) -> Result<(), String> {
    const BOOL_FLAGS: &[&str] = &[
        "--force", "--apply", "--export-wof", "--bench", "--no-splash", "--fast-load",
        "--parallel-prewarm", "--keep-all-on", "--respect-ingame", "--sustained", "--set", "--clear",
        "--gui", "--stop-gui", "--version", "-V", "--help", "-h", "--tsr-turbo", "--auto-bandit", "--verify", "--etw", "--overlay",
    ];
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode",
        "--policy", "--upscaler", "--lumen", "--fg", "--clouds", "--fog",
        "--interactions", "--bias", "--preset", "--profile", "--budget-mb", "--ticks", "--interval-ms", "--map",
        "--physics", "--async-physics", "--rt-mode",
    ];

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some((flag, val)) = a.split_once('=') {
            if VALUE_FLAGS.contains(&flag) {
                if val.trim().is_empty() {
                    return Err(format!("Missing value for {flag}"));
                }
                validate_enum_flag(flag, val)?;
                i += 1;
                continue;
            }
            if flag.starts_with('-') {
                return Err(format!("Unknown flag: '{flag}'"));
            }
            i += 1;
            continue;
        }
        if VALUE_FLAGS.contains(&a) {
            let Some(next) = args.get(i + 1) else {
                return Err(format!("Missing value for {a}"));
            };
            if next.starts_with('-') || next.trim().is_empty() {
                return Err(format!("Missing value for {a}"));
            }
            validate_enum_flag(a, next)?;
            i += 2;
            continue;
        }
        if BOOL_FLAGS.contains(&a) {
            i += 1;
            continue;
        }
        if a.starts_with('-') {
            return Err(format!("Unknown flag: '{a}'"));
        }
        i += 1;
    }
    if args.iter().any(|x| x == "--set") && args.iter().any(|x| x == "--clear") {
        return Err("Cannot combine --set and --clear".to_string());
    }
    Ok(())
}

fn collect_positional(args: &[String]) -> Vec<&str> {
    const VALUE_FLAGS: &[&str] = &[
        "--gpu", "--display", "--config-dir", "--game-dir", "--mode",
        "--policy", "--upscaler", "--lumen", "--fg", "--clouds", "--fog",
        "--interactions", "--bias", "--preset", "--profile", "--budget-mb", "--ticks", "--interval-ms", "--map",
        "--physics", "--async-physics", "--rt-mode",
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
            || matches!(a, "--gui" | "--version" | "-V" | "--help" | "-h" | "--stop-gui")
        {
            out.push(a);
        }
        i += 1;
    }
    out
}

fn print_help() {
    println!(
        "ArkBoost v{ARK_BOOST_VERSION} — Universal ARK: Survival Ascended (UE 5.5) Optimizer\n\
         Usage:\n\
           ark_boost [--gui]                                    Launch native Win32 dashboard\n\
           ark_boost audit [--gpu=N] [--display=N] [--bench]    Probe GPU, displays, UMA, RAM & ASA\n\
           ark_boost solve [--mode=...] [--policy=mp|sp]        Solve MaxSAT operating point\n\
           ark_boost roofline | bench-gpu [--gpu=N] [--sustained] Live D3D11 Roofline (+thermal)\n\
           ark_boost simulate [--mode=...] [--upscaler=...]     9-cell What-If Pareto matrix\n\
           ark_boost explain [--mode=...] [--upscaler=...]      Per-setting Cost X-Ray & Top 3 ROI\n\
           ark_boost live-cvars [--preset=combat|physics_combat|balanced|cave|scenic|all]\n\
           ark_boost diff-ini [--profile=...]                   Read-only dry-run INI diff preview\n\
           ark_boost vendor-parity [--upscaler=...]             NVIDIA/AMD/Intel driver parity\n\
           ark_boost doctor [--mode=...] [--policy=mp|sp]       16-signal health & safety check\n\
           ark_boost profile-diff [--mode=...] [--fg=...]       Stock ASA Epic vs Boosted + 3D HV\n\
           ark_boost preflight-all                              1-device OptiFlow+XPBD+Data check\n\
           ark_boost optiflow | preflight                       Multi-GPU + SM5.0 S^3 ZCBF bench\n\
           ark_boost physics | phys-preflight                   SM5.0 XPBD + Morton-60 + PGA3D check\n\
           ark_boost data-bench | data-preflight                BC7 + PZR1 + PTZ-LZ2 + SHA-256 check\n\
           ark_boost scan-storage [dir] [--export-wof]          BalTrit64/Shannon WOF entropy scan\n\
           ark_boost backup-saves [src_dir] [out.arkz]          ARKZ v2 FastCDC+LZ2+Dedup backup\n\
           ark_boost restore-saves <in.arkz> <dest_dir>         SHA-256 verified restore (v1/v2)\n\
           ark_boost sys-hygiene-script                         Export reversible MM/ASPM script\n\
           ark_boost repair-cache [--apply]                     Dry-run/reversible PSO cache reset\n\
           ark_boost export-devkit [out_dir]                    Export 17-file HyperPath+Phys+Data mod\n\
           ark_boost apply [--mode=...] [--policy=mp|sp] [--force]\n\
           ark_boost guard [--mode=...] [--force]               Check & repair config drift\n\
           ark_boost restore [--force]                          Restore .pre_ark_boost.bak originals\n\
           ark_boost prewarm [--budget-mb=N] [--map=NAME]       Batched QD/LCN + CurseForge pre-warm\n\
           ark_boost load-bench                                 Physical unbuffered + prefetch + cache bench\n\
           ark_boost load-profile                               .utoc/CurseForge/Cache/log load diagnostics\n\
           ark_boost watch [--ticks=N] [--interval-ms=M] [--etw]  I/O-aware governor + load-burst profiler\n\
           ark_boost fg-companion [--ticks=N] [--verify] [--overlay]  TSR-mode Dual-GPU/Async FG + Compute-RT check\n\
           ark_boost launch [--mode=...] [--map=NAME] [--no-splash] [--parallel-prewarm]\n\
           ark_boost export-report [out.txt]                    Save scrubbed diagnostic report\n\
           ark_boost gpu-pref [--set|--clear]                   Pin/clear Windows High-Perf dGPU\n\
           ark_boost dx-prefs [--set|--clear]                   Cross-vendor Flip-Model + VRR OS opts\n\
           ark_boost nv-drs [--mode=...]                        Isolated app-only NVIDIA DRS profile\n\
           ark_boost defender-script                            Export Defender exclusion script\n\
           ark_boost self-test                                  Verify 14/14 SAT + HyperPath + Physics\n\
           ark_boost --stop-gui | --version | --help\n\
         Modes: auto | 1tf-epic | 1tf-fps | balanced | epic | beyond-epic | 4k30\n\
         Flags: --policy=mp|sp  --upscaler=tsr|fsr|xess|dlss  --lumen=auto|perf|balanced|cinematic\n\
                --fg=auto|off|2x|engine  --keep-all-on  --respect-ingame  --clouds=auto|on|off\n\
                --fog=auto|on|off  --interactions=auto|on|off  --bias=balanced|quality|perf\n\
                --profile=standard|pvp|pve-scenic|boss-raid|modded-heavy  --fast-load  --game-dir=<p>\n\
                --physics=auto|compact|balanced|flagship  --async-physics=auto|on|off\n\
                --rt-mode=auto|software-pt|hybrid-hw|native  --tsr-turbo  --auto-bandit"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("ArkBoost {ARK_BOOST_VERSION}");
        return ExitCode::SUCCESS;
    }
    if let Err(e) = validate_cli_args(&args) {
        eprintln!("ARK_BOOST_ARG_ERR|{e}");
        return ExitCode::FAILURE;
    }
    let force = args.iter().any(|a| a == "--force");
    let do_apply = args.iter().any(|a| a == "--apply");
    let export_wof = args.iter().any(|a| a == "--export-wof");
    let run_bench = args.iter().any(|a| a == "--bench");
    let no_splash = args.iter().any(|a| a == "--no-splash");
    let fast_load = args.iter().any(|a| a == "--fast-load");
    let parallel_prewarm = args.iter().any(|a| a == "--parallel-prewarm");
    let sustained = args.iter().any(|a| a == "--sustained");
    let map_hint = parse_opt(&args, "--map");
    let preset_opt = parse_opt(&args, "--preset");
    let gpu_idx = match parse_u32_opt(&args, "--gpu") {
        Ok(v) => v,
        Err(e) => { eprintln!("ARK_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let disp_idx = match parse_u32_opt(&args, "--display") {
        Ok(v) => v,
        Err(e) => { eprintln!("ARK_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let budget_mb = match parse_u64_opt(&args, "--budget-mb") {
        Ok(v) => v,
        Err(e) => { eprintln!("ARK_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let ticks_opt = match parse_u64_opt(&args, "--ticks") {
        Ok(v) => v.map(|n| n as usize),
        Err(e) => { eprintln!("ARK_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let interval_ms_opt = match parse_u64_opt(&args, "--interval-ms") {
        Ok(v) => v,
        Err(e) => { eprintln!("ARK_BOOST_ARG_ERR|{e}"); return ExitCode::FAILURE; }
    };
    let mode = parse_opt(&args, "--mode").map(ArkBoostMode::from_str).unwrap_or(ArkBoostMode::Auto);
    let policy = parse_opt(&args, "--policy").map(ArkPolicyMode::from_str).unwrap_or(ArkPolicyMode::MultiplayerSafe);
    let upscaler = parse_opt(&args, "--upscaler").map(ArkUpscaler::from_str).unwrap_or(ArkUpscaler::Tsr);
    let lumen_q = parse_opt(&args, "--lumen").map(ArkLumenQuality::parse).unwrap_or(ArkLumenQuality::Auto);
    let fg_mode = parse_opt(&args, "--fg").map(ArkFrameGenMode::from_str).unwrap_or(ArkFrameGenMode::Auto);
    let keep_all_on = args.iter().any(|a| a == "--keep-all-on");
    let respect_ingame = args.iter().any(|a| a == "--respect-ingame");
    let clouds = parse_opt(&args, "--clouds").map(ArkFeatureToggle::parse).unwrap_or(ArkFeatureToggle::Auto);
    let fog = parse_opt(&args, "--fog").map(ArkFeatureToggle::parse).unwrap_or(ArkFeatureToggle::Auto);
    let interactions = parse_opt(&args, "--interactions").map(ArkFeatureToggle::parse).unwrap_or(ArkFeatureToggle::Auto);
    let physics_override = parse_opt(&args, "--physics").and_then(ArkPhysicsTier::parse);
    let async_physics_override = parse_opt(&args, "--async-physics").map(ArkFeatureToggle::parse);
    let rt_mode = parse_opt(&args, "--rt-mode").and_then(ArkRtMode::parse).unwrap_or_default();
    let tsr_turbo = args.iter().any(|a| a == "--tsr-turbo");
    let auto_bandit = args.iter().any(|a| a == "--auto-bandit");
    let raw_bias = parse_opt(&args, "--bias");
    let bias_explicit = raw_bias.is_some();
    let quality_bias = raw_bias.map(ArkQualityBias::parse).unwrap_or(ArkQualityBias::Balanced);
    let profile = parse_opt(&args, "--profile").map(ArkGameplayProfile::parse).unwrap_or(ArkGameplayProfile::Standard);
    let game_dir = parse_opt(&args, "--game-dir").map(PathBuf::from);
    let cfg_dir = parse_opt(&args, "--config-dir").map(PathBuf::from);

    let pos = collect_positional(&args);
    let cmd = pos.first().copied().unwrap_or("--gui");
    let max_pos = match cmd {
        "scan-storage" | "export-devkit" | "export-report" => 2,
        "backup-saves" | "restore-saves" => 3,
        "--help" | "-h" | "--version" | "-V" => usize::MAX,
        _ => 1,
    };
    if pos.len() > max_pos {
        eprintln!("ARK_BOOST_ARG_ERR|Unexpected extra argument: '{}'", pos[max_pos]);
        return ExitCode::FAILURE;
    }
    match cmd {
        "--version" | "-V" => {
            println!("ArkBoost {ARK_BOOST_VERSION}");
            ExitCode::SUCCESS
        }
        "--help" | "-h" => {
            print_help();
            ExitCode::SUCCESS
        }
        "--stop-gui" => {
            let n = stop_other_ark_boost_instances();
            println!("ARK_BOOST_STOP_GUI|closed={n}");
            ExitCode::SUCCESS
        }
        "--gui" | "gui" => match run_ark_boost_gui_with_opts(ArkGuiInitOpts {
            mode,
            policy,
            upscaler,
            fg_mode,
            lumen_q,
            gpu_idx,
            disp_idx,
            game_dir,
            config_dir: cfg_dir,
            fast_load,
            keep_all_on,
            respect_ingame,
            clouds,
            fog,
            interactions,
            quality_bias,
            profile,
            map_hint: map_hint.map(str::to_string),
            physics_override,
            async_physics_override,
            rt_mode,
            tsr_turbo,
            auto_bandit,
            bias_explicit,
        }) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => { eprintln!("ARK_BOOST_GUI_ERR|{e}"); ExitCode::FAILURE }
        },
        "self-test" | "selftest" => match run_ark_self_test() {
            Ok(msg) => { println!("{msg}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("ARK_BOOST_SELF_TEST_FAIL|{e}"); ExitCode::FAILURE }
        },
        "roofline" | "bench-gpu" => {
            let a = probe_ark_host_with_options(gpu_idx, disp_idx, false);
            let br = if sustained {
                run_ark_roofline_bench_sustained(a.selected_gpu_idx)
            } else {
                run_ark_roofline_bench(a.selected_gpu_idx)
            };
            println!(
                "ARK_ROOFLINE|ok={}|gpu={}|tflops={:.3}|bw_gbs={:.2}|throttle={:.3}|class={}|elapsed_ms={:.1}|cache={}|note={}",
                br.ok, br.adapter_name, br.tflops_median, br.bw_gbs_median, br.throttle_ratio,
                br.roofline_class.label(), br.elapsed_ms, br.cache_path, br.note
            );
            if br.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        other => {
            let mut a = probe_ark_host_with_options(gpu_idx, disp_idx, run_bench);
            apply_ark_host_overrides(&mut a, game_dir.as_deref(), cfg_dir.as_deref());
            let resolved_map = map_hint
                .map(str::to_string)
                .or_else(|| detect_active_ark_map_hint(&a.config_dir, a.game_root.as_deref()));
            let solve_opts = ArkSolveOpts {
                mode,
                policy,
                upscaler,
                fg_mode,
                lumen_quality: lumen_q,
                keep_all_on,
                respect_ingame,
                clouds,
                fog,
                interactions,
                quality_bias,
                ingame_prefs: None,
                map_hint: resolved_map,
                profile,
                bias_explicit,
                scale_step_delta: 0,
                physics_override,
                async_physics_override,
                rt_mode,
                tsr_turbo,
                auto_bandit,
            };
            let mut plan = solve_ark_boost_plan_opts(&a, &solve_opts);
            apply_ark_fast_load_override(&mut plan, fast_load);
            match other {
                "simulate" | "whatif" | "matrix" => {
                    print!("{}", simulate_ark_whatif_matrix(&a, &solve_opts));
                    ExitCode::SUCCESS
                }
                "explain" | "xray" => {
                    print!("{}", explain_ark_plan_costs(&a, &solve_opts));
                    ExitCode::SUCCESS
                }
                "live-cvars" | "live" => {
                    print!("{}", format_ark_live_console_presets(&plan, preset_opt));
                    ExitCode::SUCCESS
                }
                "diff-ini" | "ini-diff" => {
                    print!("{}", preview_ark_ini_diff(&a.config_dir, &plan));
                    ExitCode::SUCCESS
                }
                "vendor-parity" | "parity" => {
                    print!("{}", audit_vendor_driver_parity(&a, &plan));
                    ExitCode::SUCCESS
                }
                "preflight-all" => {
                    let pf = run_ark_preflight_all(&a);
                    print!("{}", pf.summary);
                    if pf.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                "sys-hygiene-script" => {
                    match export_ark_sys_hygiene_script(&default_ark_boost_data_dir(), &a, &plan) {
                        Ok(p) => { println!("SYS_HYGIENE_SCRIPT_OK|path={p}"); ExitCode::SUCCESS }
                        Err(e) => { eprintln!("SYS_HYGIENE_SCRIPT_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                "optiflow" | "preflight" => {
                    let pf = run_ark_multigpu_preflight(&a);
                    print!("{}", pf.summary);
                    if pf.optiflow_verify.ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                "physics" | "phys-preflight" => {
                    let pf = run_ark_physics_preflight(&a);
                    print!("{}", pf.summary);
                    if pf.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                "data-bench" | "data-preflight" => {
                    let pf = run_ark_data_preflight(&a);
                    print!("{}", pf.summary);
                    if pf.all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                "scan-storage" => {
                    let target = pos
                        .get(1)
                        .map(PathBuf::from)
                        .or_else(|| a.game_root.clone())
                        .unwrap_or_else(|| a.config_dir.clone());
                    if !target.is_dir() {
                        eprintln!("SCAN_STORAGE_ERR|Directory not found: {}", target.display());
                        return ExitCode::FAILURE;
                    }
                    let rep = scan_ark_storage_entropy(&target, 2_000);
                    print!("{}", rep.summary);
                    if export_wof {
                        match export_ark_wof_compression_script(&default_ark_boost_data_dir(), &rep) {
                            Ok(p) => println!("WOF_SCRIPT_OK|path={p}"),
                            Err(e) => { eprintln!("WOF_SCRIPT_ERR|{e}"); return ExitCode::FAILURE; }
                        }
                    }
                    ExitCode::SUCCESS
                }
                "backup-saves" => {
                    let src = pos
                        .get(1)
                        .map(PathBuf::from)
                        .unwrap_or_else(|| {
                            resolve_ark_saved_dir(&a.config_dir, a.game_root.as_deref())
                                .map(|s| s.join("SavedArksLocal"))
                                .unwrap_or_else(|| a.config_dir.clone())
                        });
                    let out = pos
                        .get(2)
                        .map(PathBuf::from)
                        .unwrap_or_else(|| default_ark_boost_data_dir().join("ark_saves_backup.arkz"));
                    match backup_ark_saves_pzr1(&src, &out) {
                        Ok(r) => {
                            println!(
                                "SAVE_BACKUP_OK|codec={}|files={}|unique={}|dedup={}|raw={}|packed={}|ratio={:.2}x|sha256={}|ms={:.1}|out={}",
                                r.codec, r.files_packed, r.unique_chunks, r.dedup_chunks,
                                r.raw_bytes, r.compressed_bytes, r.ratio, r.sha256_hex, r.elapsed_ms, r.archive_path
                            );
                            ExitCode::SUCCESS
                        }
                        Err(e) => { eprintln!("SAVE_BACKUP_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                "restore-saves" => {
                    let (Some(arc), Some(dst)) = (pos.get(1).map(PathBuf::from), pos.get(2).map(PathBuf::from)) else {
                        eprintln!("SAVE_RESTORE_ERR|Usage: ark_boost restore-saves <in.arkz> <dest_dir>");
                        return ExitCode::FAILURE;
                    };
                    match restore_ark_saves_pzr1(&arc, &dst) {
                        Ok((cnt, bytes, sha)) => {
                            println!("SAVE_RESTORE_OK|files={cnt}|bytes={bytes}|sha256={sha}|dir={}", dst.display());
                            ExitCode::SUCCESS
                        }
                        Err(e) => { eprintln!("SAVE_RESTORE_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                "repair-cache" => match repair_ark_shader_cache(&a, do_apply, is_ark_running()) {
                    Ok(msg) => { println!("{msg}"); ExitCode::SUCCESS }
                    Err(e) => { eprintln!("CACHE_REPAIR_ERR|{e}"); ExitCode::FAILURE }
                },
                "export-devkit" => {
                    let out_dir = pos.get(1).map(PathBuf::from).unwrap_or_else(default_ark_boost_data_dir);
                    match export_ark_devkit_hyperpath_plugin(&out_dir) {
                        Ok((root, n)) => {
                            println!("DEVKIT_EXPORT_OK|files={n}|path={}", root.display());
                            ExitCode::SUCCESS
                        }
                        Err(e) => { eprintln!("DEVKIT_EXPORT_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                "audit" => {
                    print!("{}", format_ark_audit(&a));
                    ExitCode::SUCCESS
                }
                "solve" => {
                    print!("{}", format_ark_plan(&plan));
                    ExitCode::SUCCESS
                }
                "profile-diff" | "diff" => {
                    print!("{}", format_ark_profile_diff(&plan));
                    ExitCode::SUCCESS
                }
                "doctor" => {
                    for c in run_ark_doctor(&a, &plan) {
                        println!("[{}] {:<18} {}", c.status, c.id, c.detail);
                    }
                    ExitCode::SUCCESS
                }
                "export-report" => {
                    let report = format_ark_diagnostic_report(&a, &plan);
                    let out = pos.get(1).map(PathBuf::from).unwrap_or_else(|| {
                        default_ark_boost_data_dir().join("ark_boost_report.txt")
                    });
                    if let Ok(meta) = std::fs::symlink_metadata(&out) {
                        if meta.file_type().is_symlink() || meta.is_dir() {
                            eprintln!("REPORT_ERR|Output path cannot be a symlink or directory: {}", out.display());
                            return ExitCode::FAILURE;
                        }
                    }
                    if let Some(par) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                        let _ = std::fs::create_dir_all(par);
                    }
                    match stackc::deep_io::write_atomic_str(&out, &report) {
                        Ok(()) => { println!("REPORT_OK|path={}", out.display()); ExitCode::SUCCESS }
                        Err(e) => { eprintln!("REPORT_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                "apply" => match apply_ark_boost_to_dir(&a.config_dir, &plan, force) {
                    Ok(rep) => {
                        if plan.bandit_updates > 0 || plan.auto_bandit_delta != 0 || auto_bandit {
                            stackc::ue5_boost_stoch::set_ue5_bandit_applied_arm("ark", plan.bandit_arm_idx, plan.bandit_lumen_shift);
                        } else if stackc::ue5_boost_stoch::Ue5SessionBandit::load_for_game("ark").updates > 0 {
                            stackc::ue5_boost_stoch::set_ue5_bandit_applied_arm("ark", 2, 0);
                        }
                        println!(
                            "APPLY_OK|dir={}|settings={}|ro_cleared={}|backups=(E:{},G:{},S:{})",
                            rep.config_dir, rep.settings_written, rep.readonly_cleared,
                            rep.engine_backup, rep.gus_backup, rep.scalability_backup
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => { eprintln!("APPLY_ERR|{e}"); ExitCode::FAILURE }
                },
                "guard" => match guard_ark_boost_config(&a.config_dir, &plan, force) {
                    Ok((dr, repaired)) => {
                        println!("GUARD_OK|files={}|drifted={}|repaired={repaired}|reasons={:?}", dr.files_present, dr.drifted, dr.reasons);
                        ExitCode::SUCCESS
                    }
                    Err(e) => { eprintln!("GUARD_ERR|{e}"); ExitCode::FAILURE }
                },
                "restore" => match restore_ark_configs(&a.config_dir, force) {
                    Ok(msg) => { println!("{msg}"); ExitCode::SUCCESS }
                    Err(e) => { eprintln!("RESTORE_ERR|{e}"); ExitCode::FAILURE }
                },
                "prewarm" => {
                    let pw = prewarm_ark_caches_for_map(&a, budget_mb, map_hint);
                    println!(
                        "PREWARM_OK|found={}|warmed={}|mb={:.1}|budget_mb={}|qd={}|map={}|api_hits={}|ms={:.1}|mb_s={:.1}",
                        pw.files_found, pw.files_warmed, pw.warmed_mb, pw.budget_mb,
                        pw.storage_qd, pw.active_map, pw.prefetch_api_hits, pw.elapsed_ms, pw.throughput_mb_s
                    );
                    ExitCode::SUCCESS
                }
                "load-bench" => {
                    let lb = run_ark_load_bench(&a);
                    if lb.seq_read_mb_s <= 0.0 {
                        eprintln!("LOAD_BENCH_ERR|storage={}|note=benchmark_failed", lb.storage_kind);
                        return ExitCode::FAILURE;
                    }
                    println!(
                        "LOAD_BENCH_OK|storage={}|qd={}|fixture_mb={}|phys_ok={}|phys_seq_mb_s={:.1}|phys_rand_mb_s={:.1}|rec_qd={}|rec_io_kb={}|prefetch_mb_s={:.1}|api_hit={}|seq_mb_s={:.1}|rand_mb_s={:.1}|ms={:.1}",
                        lb.storage_kind, lb.storage_qd, lb.fixture_mb,
                        lb.phys_unbuffered_ok, lb.phys_seq_mb_s, lb.phys_rand_mb_s,
                        lb.recommended_qd, lb.recommended_io_buf_kb,
                        lb.prefetch_mb_s, lb.prefetch_api_hit,
                        lb.seq_read_mb_s, lb.rand_read_mb_s, lb.elapsed_ms
                    );
                    ExitCode::SUCCESS
                }
                "load-profile" => {
                    print!("{}", format_ark_load_profile(&a, &plan));
                    ExitCode::SUCCESS
                }
                "watch" => {
                    let use_etw = args.iter().any(|x| x == "--etw");
                    print!("{}", watch_ark_session_with_etw(&a, ticks_opt.unwrap_or(4), interval_ms_opt.unwrap_or(2_000), use_etw));
                    ExitCode::SUCCESS
                }
                "fg-companion" => {
                    let verify_only = args.iter().any(|x| x == "--verify");
                    let present_overlay = args.iter().any(|x| x == "--overlay");
                    let rep = stackc::ue5_fg_companion::run_ue5_fg_companion_session(
                        &stackc::ue5_fg_companion::Ue5FgCompanionConfig {
                            game_name: "ark".to_string(),
                            target_exe: "arkascended.exe".to_string(),
                            base_fps: plan.est_base_fps,
                            display_hz: plan.display_hz.round() as u32,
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
                "launch" => {
                    let res = if parallel_prewarm {
                        launch_ark_boosted_parallel(&a, &plan, no_splash, map_hint, true)
                    } else {
                        launch_ark_boosted_opts(&a, &plan, no_splash, map_hint)
                    };
                    match res {
                        Ok(msg) => { println!("{msg}"); ExitCode::SUCCESS }
                        Err(e) => { eprintln!("LAUNCH_ERR|{e}"); ExitCode::FAILURE }
                    }
                },
                "gpu-pref" => {
                    let Some(exe) = &a.game_exe else {
                        eprintln!("GPU_PREF_ERR|ArkAscended.exe not found — pass --game-dir=<path>");
                        return ExitCode::FAILURE;
                    };
                    if args.iter().any(|x| x == "--clear") {
                        match clear_windows_high_perf_gpu_pref(exe) {
                            Ok(()) => { println!("GPU_PREF_CLEARED|{}", exe.display()); ExitCode::SUCCESS }
                            Err(e) => { eprintln!("GPU_PREF_ERR|{e}"); ExitCode::FAILURE }
                        }
                    } else if args.iter().any(|x| x == "--set") {
                        match set_windows_high_perf_gpu_pref(exe) {
                            Ok(()) => { println!("GPU_PREF_SET|{}", exe.display()); ExitCode::SUCCESS }
                            Err(e) => { eprintln!("GPU_PREF_ERR|{e}"); ExitCode::FAILURE }
                        }
                    } else {
                        println!("GPU_PREF|set={}|exe={}", a.high_perf_gpu_pref_set, exe.display());
                        ExitCode::SUCCESS
                    }
                }
                "dx-prefs" => {
                    let Some(exe) = &a.game_exe else {
                        eprintln!("DX_PREFS_ERR|ArkAscended.exe not found — pass --game-dir=<path>");
                        return ExitCode::FAILURE;
                    };
                    if args.iter().any(|x| x == "--clear") {
                        match clear_windows_dx_flip_vrr_prefs(exe) {
                            Ok(()) => { println!("DX_PREFS_CLEARED|{}", exe.display()); ExitCode::SUCCESS }
                            Err(e) => { eprintln!("DX_PREFS_ERR|{e}"); ExitCode::FAILURE }
                        }
                    } else if args.iter().any(|x| x == "--set") {
                        match set_windows_dx_flip_vrr_prefs(exe) {
                            Ok(()) => { println!("DX_PREFS_SET|{}", exe.display()); ExitCode::SUCCESS }
                            Err(e) => { eprintln!("DX_PREFS_ERR|{e}"); ExitCode::FAILURE }
                        }
                    } else {
                        println!("DX_PREFS|set={}|exe={}", a.dx_flip_vrr_pref_set, exe.display());
                        ExitCode::SUCCESS
                    }
                }
                "nv-drs" => {
                    let out = apply_ark_nvapi_drs_isolated(&a, &plan);
                    println!("{out}");
                    if out.starts_with("NV_DRS_ERR|") {
                        ExitCode::FAILURE
                    } else {
                        ExitCode::SUCCESS
                    }
                }
                "defender-script" => {
                    match export_ark_defender_script(&default_ark_boost_data_dir(), &a) {
                        Ok(p) => { println!("DEFENDER_SCRIPT_OK|path={p}"); ExitCode::SUCCESS }
                        Err(e) => { eprintln!("DEFENDER_SCRIPT_ERR|{e}"); ExitCode::FAILURE }
                    }
                }
                _ => {
                    eprintln!("Unknown command: {other}");
                    print_help();
                    ExitCode::FAILURE
                }
            }
        }
    }
}
