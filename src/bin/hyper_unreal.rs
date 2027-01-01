//! `hyper_unreal.exe` — Cross-Vendor AMD & NVIDIA Unreal Engine 5.0–5.7+ TSR, HyperLumen,
//! HyperOptiFlow, UBT Compiler, Live Hybrid Governor, PSO Kit, C++ Auditor, E-Graph Superoptimizer,
//! UE5 Plugin Exporter, CsvProfiler Classifier, Output Size Suite & Native Win32 GUI Dashboard.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use stackc::deep_hw::cli_opt_value;
use stackc::hyper_unreal_compat::{
    apply_zen_ddc_config, audit_vcs_and_precook, export_uat_shipping_script, format_vcs_precook,
};
use stackc::hyper_unreal_core::{
    apply_ubt_boost, default_hyper_unreal_data_dir, default_ubt_config_path,
    export_ue_defender_script, export_ue_pgo_script, format_hu_audit, prewarm_unreal_workspace,
    probe_hyper_unreal_host, restore_ubt_config, run_hyper_unreal_doctor, HYPER_UNREAL_VERSION,
};
use stackc::hyper_unreal_dev::{
    analyze_ue_perf_csv, apply_pso_kit, audit_cpp_project, format_cpp_audit, format_perf_csv,
    format_tree_opt, opt_project_tree, watch_ue_processes,
};
use stackc::hyper_unreal_gui::run_hyper_unreal_gui;
use stackc::hyper_unreal_lumen::{
    apply_lumen_to_project, format_lumen_plan, solve_ue_lumen_plan,
};
use stackc::hyper_unreal_path::{
    apply_hyperpath_to_project, format_hyperpath_plan, solve_hyperpath_plan,
};
use stackc::hyper_unreal_pkg::{
    apply_pkg_size_config, audit_ue_package_dir, compact_dev_workspace, format_pkg_audit,
    pack_release_ptz,
};
use stackc::hyper_unreal_tsr::{
    apply_tsr_to_project, export_ue5_plugin, format_hlsl_opt_report, format_tsr_plan,
    install_plugin_to_project, opt_hlsl_or_cpp_file, restore_project_configs, solve_ue_tsr_plan,
    TsrPreset,
};

fn print_hu_help() {
    println!(
        "HyperUnreal v{HYPER_UNREAL_VERSION} — AMD & NVIDIA UE5 TSR, Compiler & Size Optimizer\n\
         Usage:\n\
           hyper_unreal --gui                                    Launch native Win32 dashboard GUI\n\
           hyper_unreal [audit]                                  Probe GPU vendor, CPU topology, RAM & UE5 installs\n\
           hyper_unreal doctor [project_dir]                     Check UBT, LLD, TSR, IoStore & Defender status\n\
           hyper_unreal watch [--ticks=N] [--interval-ms=M]      Live 2-phase Compile-vs-PIE hybrid governor\n\
           hyper_unreal boost-ubt [--jobs=N] [--uba] [--ubt-config=<p>]  Write schema-valid BuildConfiguration.xml\n\
           hyper_unreal restore-ubt [--ubt-config=<p>]           Restore backup or remove managed XML\n\
           hyper_unreal tsr-solve [--preset=quality|balanced|perf|ultra]\n\
           hyper_unreal apply-tsr <project_dir> [--preset=...]   Apply reversible UE5 TSR tuning to DefaultEngine.ini\n\
           hyper_unreal lumen-solve [--preset=...] [--hw-rt|--sw-lumen]\n\
           hyper_unreal apply-lumen <project_dir> [--preset=...] [--hw-rt|--sw-lumen]  Apply HyperLumen + OptiFlow CVars\n\
           hyper_unreal hyperpath-solve [--preset=...] [--hw-rt|--sw-lumen]\n\
           hyper_unreal apply-hyperpath <project_dir> [--preset=...] [--hw-rt|--sw-lumen]  Apply HyperPath Pareto CVars\n\
           hyper_unreal pso-kit <project_dir>                    Apply PSO precaching CVars + bundler script\n\
           hyper_unreal restore-project <project_dir>            Restore project DefaultEngine/DefaultGame.ini\n\
           hyper_unreal export-plugin <out_dir>                  Export HyperUnrealBoost v{HYPER_UNREAL_VERSION} plugin (22 files)\n\
           hyper_unreal install-plugin <project_dir>             Install plugin & register in *.uproject\n\
           hyper_unreal export-uat <project_dir> [--gold]        Write turnkey RunUAT.bat Shipping script\n\
           hyper_unreal zen-tune <project_dir> [--ddc-dir=<p>]   Configure Local/Zen DDC relocation\n\
           hyper_unreal audit-vcs <project_dir> [--init]         Audit Git LFS/.gitignore & pre-cook hygiene\n\
           hyper_unreal audit-cpp <project_dir>                  Audit headers, unaligned atomics & module cycles\n\
           hyper_unreal opt-hlsl <file.usf|.ush|.cpp> [--cost=fma|latency|size]\n\
           hyper_unreal opt-tree <project_dir> [--cost=...]      Parallel whole-project certified E-Graph scan\n\
           hyper_unreal analyze-perf <csv_path>                  Parse UE5 CsvProfiler & classify stutters\n\
           hyper_unreal prewarm [dir] [--budget-mb=N]            QD=6 Win32 PrefetchVirtualMemory pre-warmer\n\
           hyper_unreal audit-pkg <dir>                          Audit package size, .pdb bloat & entropy savings\n\
           hyper_unreal optimize-pkg <project_dir> [--gold]      Apply IoStore + Oodle Kraken + shared shaders\n\
           hyper_unreal compact-dev <dir> [--apply]              Entropy-gated WOF dev-SSD compactor (dry-run default)\n\
           hyper_unreal pack-ptz <dir> <out.ptz> [--max]         Pack & verify release build with PTZ2\n\
           hyper_unreal defender-script [dir]                    Write auditable UE5 Defender exclusion script\n\
           hyper_unreal pgo-script [dir]                         Write portable UE5 Shipping PGO workflow script\n\
           hyper_unreal --version | --help"
    );
}

fn collect_hu_positionals(args: &[String]) -> Vec<&str> {
    let value_flags = [
        "--ubt-config",
        "--jobs",
        "--ticks",
        "--interval-ms",
        "--preset",
        "--ddc-dir",
        "--cost",
        "--budget-mb",
    ];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        out.push(a);
        i += 1;
    }
    out
}

fn maybe_hu_pause(should_pause: bool) {
    if should_pause {
        use std::io::Write as _;
        print!("\nPress Enter to exit...");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
}

fn handle_hu_installer_mode(ubt_cfg: &Path) {
    let audit = probe_hyper_unreal_host(Some(ubt_cfg));
    let mut summary = format_hu_audit(&audit);
    match apply_ubt_boost(ubt_cfg, None, false) {
        Ok(r) => {
            summary.push_str(&format!(
                "\nUBT_APPLY_OK|cfg={}|jobs={}|mem_mb={}|uba={}\n",
                r.config_path, r.jobs, r.memory_per_action_mb, r.enable_uba
            ));
        }
        Err(e) => summary.push_str(&format!("\nUBT_APPLY_SKIPPED|{e}\n")),
    }
    let d = default_hyper_unreal_data_dir();
    let _ = fs::create_dir_all(&d);
    if let Err(e) = fs::write(d.join("install_summary.txt"), summary) {
        eprintln!("HYPER_UNREAL_WARN|install_summary_write_failed|{e}");
    }
}

fn dispatch_hu_core_and_tsr_cmd(
    cmd: &str,
    pos: &[&str],
    args: &[String],
    ubt_override: Option<&PathBuf>,
    ubt_cfg: &Path,
) -> Option<ExitCode> {
    let arg1 = pos.get(1).copied();
    let code = match cmd {
        "audit" => {
            print!("{}", format_hu_audit(&probe_hyper_unreal_host(ubt_override.map(|p| p.as_path()))));
            ExitCode::SUCCESS
        }
        "doctor" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            print!("{}", run_hyper_unreal_doctor(&dir, ubt_override.map(|p| p.as_path())));
            ExitCode::SUCCESS
        }
        "watch" => {
            let ticks = cli_opt_value(args, "--ticks").and_then(|s| s.parse::<u32>().ok());
            let interval = cli_opt_value(args, "--interval-ms")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1000);
            let _ = watch_ue_processes(ticks, interval);
            ExitCode::SUCCESS
        }
        "boost-ubt" => {
            let jobs = cli_opt_value(args, "--jobs").and_then(|s| s.parse::<usize>().ok());
            let enable_uba = args.iter().any(|a| a == "--uba");
            match apply_ubt_boost(ubt_cfg, jobs, enable_uba) {
                Ok(r) => {
                    println!(
                        "HU_UBT_APPLIED|cfg={}|backup={}|jobs={}|mem_per_action_mb={}|uba={}",
                        r.config_path, r.backup_created, r.jobs, r.memory_per_action_mb, r.enable_uba
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "restore-ubt" => {
            let quiet = args.iter().any(|a| a == "--quiet");
            match restore_ubt_config(ubt_cfg) {
                Ok(m) => {
                    if !quiet {
                        println!("HU_UBT_RESTORE|{m}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if !quiet {
                        eprintln!("HU_ERR|{e}");
                    }
                    ExitCode::FAILURE
                }
            }
        }
        "tsr-solve" => {
            let p = cli_opt_value(args, "--preset")
                .map(|s| TsrPreset::from_str(&s))
                .unwrap_or(TsrPreset::Balanced);
            print!("{}", format_tsr_plan(&solve_ue_tsr_plan(p)));
            ExitCode::SUCCESS
        }
        "apply-tsr" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal apply-tsr <project_dir> [--preset=quality|balanced|perf|ultra]");
                return Some(ExitCode::FAILURE);
            };
            let p = cli_opt_value(args, "--preset")
                .map(|s| TsrPreset::from_str(&s))
                .unwrap_or(TsrPreset::Balanced);
            let plan = solve_ue_tsr_plan(p);
            match apply_tsr_to_project(&PathBuf::from(dir), &plan) {
                Ok(ini) => {
                    println!(
                        "HU_TSR_APPLIED|ini={}|preset={}|vendor={}|scale={}%|lod_bias={:.3}",
                        ini,
                        plan.preset.label(),
                        plan.vendor.label(),
                        plan.screen_pct,
                        plan.mip_lod_bias
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "lumen-solve" => {
            let p = cli_opt_value(args, "--preset").unwrap_or_else(|| "balanced".to_string());
            let hw_ovr = if args.iter().any(|a| a == "--hw-rt") {
                Some(true)
            } else if args.iter().any(|a| a == "--sw-lumen") {
                Some(false)
            } else {
                None
            };
            print!("{}", format_lumen_plan(&solve_ue_lumen_plan(&p, hw_ovr)));
            ExitCode::SUCCESS
        }
        "apply-lumen" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal apply-lumen <project_dir> [--preset=quality|balanced|perf|ultra] [--hw-rt|--sw-lumen]");
                return Some(ExitCode::FAILURE);
            };
            let p = cli_opt_value(args, "--preset").unwrap_or_else(|| "balanced".to_string());
            let hw_ovr = if args.iter().any(|a| a == "--hw-rt") {
                Some(true)
            } else if args.iter().any(|a| a == "--sw-lumen") {
                Some(false)
            } else {
                None
            };
            let plan = solve_ue_lumen_plan(&p, hw_ovr);
            match apply_lumen_to_project(&PathBuf::from(dir), &plan) {
                Ok(ini) => {
                    println!(
                        "HU_LUMEN_APPLIED|ini={ini}|preset={}|vendor={}|hw_rt={}|atlas={}|async={}",
                        plan.preset,
                        plan.vendor.label(),
                        plan.hw_ray_tracing,
                        plan.surface_cache_atlas,
                        plan.async_compute
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "hyperpath-solve" => {
            let p = cli_opt_value(args, "--preset").unwrap_or_else(|| "balanced".to_string());
            let hw_ovr = if args.iter().any(|a| a == "--hw-rt") {
                Some(true)
            } else if args.iter().any(|a| a == "--sw-lumen") {
                Some(false)
            } else {
                None
            };
            print!("{}", format_hyperpath_plan(&solve_hyperpath_plan(&p, hw_ovr)));
            ExitCode::SUCCESS
        }
        "apply-hyperpath" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal apply-hyperpath <project_dir> [--preset=quality|balanced|perf|ultra] [--hw-rt|--sw-lumen]");
                return Some(ExitCode::FAILURE);
            };
            let p = cli_opt_value(args, "--preset").unwrap_or_else(|| "balanced".to_string());
            let hw_ovr = if args.iter().any(|a| a == "--hw-rt") {
                Some(true)
            } else if args.iter().any(|a| a == "--sw-lumen") {
                Some(false)
            } else {
                None
            };
            let plan = solve_hyperpath_plan(&p, hw_ovr);
            match apply_hyperpath_to_project(&PathBuf::from(dir), &plan) {
                Ok(ini) => {
                    println!(
                        "HU_HYPERPATH_APPLIED|ini={ini}|preset={}|vendor={}|scale={}%|hw_rt={}|lm={}|pyr={}|resv={}|ibp={:.2}|vrrt2x={}",
                        plan.preset,
                        plan.vendor.label(),
                        plan.internal_scale_pct,
                        plan.hw_ray_tracing,
                        plan.hw_lighting_mode,
                        plan.pyramid_levels,
                        plan.reservoir_temporal_cap,
                        plan.ibp_strength,
                        plan.vrrt_adaptive_2x
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "pso-kit" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal pso-kit <project_dir>");
                return Some(ExitCode::FAILURE);
            };
            match apply_pso_kit(&PathBuf::from(dir)) {
                Ok((ini, ps1)) => {
                    println!("HU_PSO_KIT_OK|ini={ini}|script={ps1}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "restore-project" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal restore-project <project_dir>");
                return Some(ExitCode::FAILURE);
            };
            match restore_project_configs(&PathBuf::from(dir)) {
                Ok(m) => {
                    println!("HU_PROJ_RESTORE|{m}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "export-plugin" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match export_ue5_plugin(&dir) {
                Ok(p) => {
                    println!("HU_PLUGIN_OK|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "install-plugin" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal install-plugin <project_dir>");
                return Some(ExitCode::FAILURE);
            };
            match install_plugin_to_project(&PathBuf::from(dir)) {
                Ok(p) => {
                    println!("HU_PLUGIN_INSTALLED|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => return None,
    };
    Some(code)
}

fn dispatch_hu_dev_and_pkg_cmd(cmd: &str, pos: &[&str], args: &[String]) -> Option<ExitCode> {
    let arg1 = pos.get(1).copied();
    let arg2 = pos.get(2).copied();
    let code = match cmd {
        "export-uat" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal export-uat <project_dir> [--gold]");
                return Some(ExitCode::FAILURE);
            };
            let gold = args.iter().any(|a| a == "--gold");
            match export_uat_shipping_script(&PathBuf::from(dir), gold) {
                Ok(p) => {
                    println!("HU_UAT_SCRIPT|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "zen-tune" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal zen-tune <project_dir> [--ddc-dir=<path>]");
                return Some(ExitCode::FAILURE);
            };
            let ddc = cli_opt_value(args, "--ddc-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(dir).join("DerivedDataCache"));
            match apply_zen_ddc_config(&PathBuf::from(dir), &ddc) {
                Ok(ini) => {
                    println!("HU_ZEN_DDC_OK|ini={ini}|ddc={}", ddc.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "audit-vcs" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let init = args.iter().any(|a| a == "--init");
            match audit_vcs_and_precook(&dir, init) {
                Ok(rep) => {
                    print!("{}", format_vcs_precook(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "audit-cpp" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match audit_cpp_project(&dir) {
                Ok(rep) => {
                    print!("{}", format_cpp_audit(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "opt-hlsl" => {
            let Some(file) = arg1 else {
                eprintln!("Usage: hyper_unreal opt-hlsl <file.usf|.ush|.cpp> [--cost=fma|latency|size]");
                return Some(ExitCode::FAILURE);
            };
            let cost = cli_opt_value(args, "--cost").unwrap_or_else(|| "fma".to_string());
            match opt_hlsl_or_cpp_file(&PathBuf::from(file), &cost) {
                Ok(rep) => {
                    print!("{}", format_hlsl_opt_report(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "opt-tree" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let cost = cli_opt_value(args, "--cost").unwrap_or_else(|| "fma".to_string());
            match opt_project_tree(&dir, &cost) {
                Ok(rep) => {
                    print!("{}", format_tree_opt(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "analyze-perf" => {
            let Some(csv) = arg1 else {
                eprintln!("Usage: hyper_unreal analyze-perf <csv_path>");
                return Some(ExitCode::FAILURE);
            };
            match analyze_ue_perf_csv(&PathBuf::from(csv)) {
                Ok(rep) => {
                    print!("{}", format_perf_csv(&rep));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "prewarm" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let budget = cli_opt_value(args, "--budget-mb")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(512);
            let r = prewarm_unreal_workspace(&dir, budget);
            println!(
                "=== HyperUnreal v{HYPER_UNREAL_VERSION} Standby Pre-Warmer (QD={}) ===\n\
                 Files warmed     : {} / {} (budget={} MiB)\n\
                 Standby loaded   : {:.2} MiB in {:.2} ms ({:.1} MiB/s)\n\
                 PrefetchVM hits  : {}",
                r.worker_threads, r.files_warmed, r.files_found, r.budget_mb, r.warmed_mb, r.elapsed_ms, r.throughput_mb_s, r.prefetch_api_hits
            );
            ExitCode::SUCCESS
        }
        "audit-pkg" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match audit_ue_package_dir(&dir) {
                Ok(r) => {
                    print!("{}", format_pkg_audit(&r));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "optimize-pkg" => {
            let Some(dir) = arg1 else {
                eprintln!("Usage: hyper_unreal optimize-pkg <project_dir> [--gold]");
                return Some(ExitCode::FAILURE);
            };
            let gold = args.iter().any(|a| a == "--gold");
            match apply_pkg_size_config(&PathBuf::from(dir), gold) {
                Ok(ini) => {
                    println!("HU_PKG_OPTIMIZED|ini={ini}|gold={gold}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "compact-dev" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let apply = args.iter().any(|a| a == "--apply");
            match compact_dev_workspace(&dir, apply) {
                Ok(r) => {
                    println!(
                        "HU_COMPACT_DEV|applied={}|scanned={}|lzx={}|xpress8k={}|skipped={}|compacted={}|est_save_mb={:.2}",
                        r.applied, r.scanned, r.selected_lzx, r.selected_xpress, r.skipped_packed, r.compacted, r.est_savings_mb
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "pack-ptz" => {
            let (Some(in_dir), Some(out_ptz)) = (arg1, arg2) else {
                eprintln!("Usage: hyper_unreal pack-ptz <dir> <out.ptz> [--max]");
                return Some(ExitCode::FAILURE);
            };
            let max_r = args.iter().any(|a| a == "--max");
            match pack_release_ptz(&PathBuf::from(in_dir), &PathBuf::from(out_ptz), max_r) {
                Ok(s) => {
                    println!(
                        "HU_PACK_PTZ_OK|out={}|files={}|raw={}|archive={}|ratio={:.2}x|saved={:.1}%|verified={}",
                        s.out_path, s.files, s.raw_bytes, s.archive_bytes, s.ratio, s.saved_pct, s.verified_ok
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "defender-script" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match export_ue_defender_script(&dir) {
                Ok(p) => {
                    println!("HU_DEFENDER_SCRIPT|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        "pgo-script" => {
            let dir = arg1
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            match export_ue_pgo_script(&dir) {
                Ok(p) => {
                    println!("HU_PGO_SCRIPT|{p}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("HU_ERR|{e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => return None,
    };
    Some(code)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pause = args.iter().any(|a| a == "--pause");
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        print_hu_help();
        maybe_hu_pause(pause);
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("hyper_unreal {HYPER_UNREAL_VERSION}");
        maybe_hu_pause(pause);
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--gui" || a == "gui") {
        let rc = run_hyper_unreal_gui();
        return ExitCode::from(rc.clamp(0, 255) as u8);
    }

    let ubt_override = cli_opt_value(&args, "--ubt-config").map(PathBuf::from);
    let ubt_cfg = ubt_override.clone().unwrap_or_else(default_ubt_config_path);

    if args.iter().any(|a| a == "--from-installer") {
        let is_sys = std::env::var("USERNAME").map(|u| u.eq_ignore_ascii_case("SYSTEM")).unwrap_or(false)
            || std::env::var("USERPROFILE").map(|p| p.to_ascii_lowercase().ends_with("\\systemprofile")).unwrap_or(false);
        if is_sys {
            eprintln!("HYPER_UNREAL_SKIPPED|system_account");
            return ExitCode::SUCCESS;
        }
        handle_hu_installer_mode(&ubt_cfg);
        return ExitCode::SUCCESS;
    }

    let pos = collect_hu_positionals(&args);
    let cmd = pos.first().copied().unwrap_or("audit");
    let res = if let Some(rc) =
        dispatch_hu_core_and_tsr_cmd(cmd, &pos, &args, ubt_override.as_ref(), &ubt_cfg)
    {
        rc
    } else if let Some(rc) = dispatch_hu_dev_and_pkg_cmd(cmd, &pos, &args) {
        rc
    } else {
        eprintln!("Unknown command: {cmd}");
        print_hu_help();
        ExitCode::FAILURE
    };
    maybe_hu_pause(pause);
    res
}
