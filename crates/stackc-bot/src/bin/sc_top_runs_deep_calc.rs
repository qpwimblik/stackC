#![cfg_attr(windows, windows_subsystem = "windows")]
//! sc_top_runs_deep_calc.exe — Offline Hardware-Aware Background Deep-Calculation Companion
//! Runs silently with a native Win32 System Tray icon when `--daemon` is active, yields when
//! foreground `sc_top_runs` executes, runs high-medium laptop sweeps offline when idle, and
//! auto-updates via offline SHA-256 PE verification and atomic binary swap.

#[cfg(windows)]
#[no_mangle]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(windows)]
#[no_mangle]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use stackc_ai::deep_lm_facade::deep_ai_router::{
    format_ai_router_status, plan_sc_top_runs_batch, run_sc_top_runs_ai_workflow,
};
use stackc_ai::deep_batch_pruner::assess_and_prune_batch;
use stackc_ai::deep_calc::{
    apply_update_atomic, benchmark_simd_dot_vs_scalar, check_update, ensure_windows_autostart,
    format_gpu_wake_hint, format_hw_audit_compact, format_rolling_status, is_daemon_running,
    is_sc_top_runs_active, load_config, now_epoch_secs, probe_hardware_adaptive, read_deep_calc_kb,
    resolve_installed_daemon_exe, run_deep_cycle, simd_dot_f32,
    start_or_restart_installed_daemon, stop_running_daemon_cleanly, DeepCalcConfig, ParallelPool,
};
use stackc_bot::deep_calc_stats_ui::{
    run_standalone_stats_dashboard, run_stats_ui_smoke, verify_stats_ui_assets,
};
use stackc_bot::deep_calc_tray::{
    is_tray_active, run_tray_daemon, signal_running_daemon_open_stats, verify_tray_assets,
};
use stackc_ai::deep_docs_facade::daemon_common::attach_parent_console_if_needed;
use stackc_ai::deep_docs_facade::deep_checkpoint::{
    format_checkpoint_compact, load_checkpoint, verify_checkpoint_roundtrip_assets,
};
use stackc_ai::deep_docs_facade::deep_codebase_guide::{
    format_codebase_guide_compact, read_codebase_guide_summary, refresh_codebase_guide_now,
    CODEBASE_GUIDE_FILE,
};
use stackc_ai::deep_docs_facade::deep_hf_conic_research::{
    format_hf_conic_compact, read_hf_conic_summary, run_hf_conic_research_step,
};
use stackc_ai::deep_docs_facade::deep_log_pruner::{
    format_log_prune_compact, prune_all_logs, total_deep_calc_storage_bytes, STORAGE_BUDGET_BYTES,
};
use stackc_ai::deep_docs_facade::deep_sota_research::{
    format_sota_research_compact, read_sota_research_summary, run_daily_sota_research,
    SOTA_RESEARCH_LOG_FILE,
};
use stackc_ai::deep_docs_facade::deep_weekly_digest::{
    format_weekly_digest_compact, read_weekly_digest_summary, refresh_weekly_digest_now,
    WEEKLY_UPDATE_FILE,
};
use stackc_ai::deep_facade::{
    add_or_upsert_custom_work, append_journal_entry,
    benchmark_coworkers_32bit, benchmark_o1_and_16mb_brains, build_track_sc_probe_ops,
    enqueue_pipe_request, explore_eccentricities, force_roll_alpha_evolve_week,
    format_alpha_evolve_compact, format_arch_audit_compact, format_brains_compact,
    format_bug_hunt_compact, format_campaign_compact, format_coworkers_compact,
    format_eccentricity_lines, format_missions_compact, format_neural_status, format_pipe_status,
    format_rolling_work_compact, load_arch_audit_state, load_bug_hunt_state,
    load_or_seed_alpha_evolve, load_or_seed_campaign, load_or_seed_opt_missions,
    load_or_seed_rolling_work, probe_desktop_ai, promote_pipe_tasks,
    prune_alpha_evolve_demand_cmd, prune_stagnant_missions, query_desktop_ai,
    query_rwkv_assist_brief_res, read_alpha_evolve_summary, read_brains_summary, read_coworkers_summary, read_good_results,
    read_good_results_summary, read_journal_summary, reset_rolling_work,
    resolve_sc_top_runs_exe, roll_work_now,
    run_alpha_evolve_step, run_brains_cycle, run_codebase_arch_audit, run_codebase_bug_hunt,
    run_coworkers_cycle, sc_top_runs_ai_cheatsheet, seed_campaign, seed_opt_missions,
    select_next_pipe_tasks, sync_and_score_neural_pipe, sync_and_score_neural_quests,
    unprune_alpha_evolve_tracks, unprune_missions, update_work_item_kv, ALPHA_EVOLVE_FILE,
    ALPHA_EVOLVE_SUBPROC_ENV, ARCH_UPGRADES_FILE, BRAINS_REPORT_FILE, BUG_FIXES_FILE,
    COWORKERS_REPORT_FILE, ROLLING_WORK_FILE,
};
use stackc_bot::sc_bot_chat::{
    create_conversation, load_bot_chat_store, process_bot_chat_turn, verify_bot_chat_assets,
    MAX_OPEN_CONVERSATIONS,
};

struct DeepCalcCliArgs {
    mode: String,
    post_update: bool,
    cfg_path: Option<PathBuf>,
    batch_arg: String,
    pipe_add_arg: String,
    work_arg: String,
    work_roll_target: String,
    evolve_track_arg: String,
    ai_goal_arg: String,
    chat_arg: String,
    help: bool,
}

fn print_deep_calc_usage() {
    println!("SC Bot (sc_top_runs_deep_calc) — Consolidated Stats, SAE Installs & Updates, and Web-Assisted Bot");
    println!("Usage:");
    println!("  sc_top_runs_deep_calc.exe --daemon [--post-update] [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --start-daemon | --restart-daemon [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --once | --cycle [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --status [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --check-update [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --apply-update [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --proof [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --stop-daemon [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --eccentricity [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --journal [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --campaign-status | --campaign-seed [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --results | --missions-status | --missions-seed [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --bug-hunt | --bugs | --bug-fixes [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --arch | --arch-audit | --arch-scan [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --brains | --brains-train | --brains-bench [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --coworkers | --coworkers-evolve | --coworkers-bench [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --prune-logs | --prune-logs-dry | --log-prune-status [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --work-status | --rolling-work | --work-roll [id|all] | --work-reset [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --work-update \"<id|k=v|...>\" | --work-add \"<id|dsl|k=v|...>\" [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --assess-batch \"<op1>;; <op2>\" [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --prune-missions | --prune-missions-dry | --unprune-missions | --rolling-status [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --pipe-status | --pipe-sync | --pipe-next | --pipe-promote | --pipe-add \"<sub|op|note>\" | --neural-status [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --evolve | --evolve-status | --ai-status | --ai-coop-test | --ai-plan \"<goal>\" | --ai-run \"<goal>\" | --prompt \"<text>\" | --lm4-status | --lm4-evolve | --lm4-merge | --lm4-curate | --lm4-bench | --lm4-harness | --hw-audit | --hw-bench | --evolve-tools | --evolve-demand | --evolve-prune | --evolve-unprune [id|all] | --evolve-track <id> | --evolve-roll [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --weekly-digest | --weekly-update [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --dashboard | --stats-ui | --sc-bot | --smoke-ui | --daily-chores [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --chat \"<msg>\" | --bot-chat-test [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --sota-research | --sota-status | --codebase-guide [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --hf-conic-research | --hf-conic-status | --storage-audit [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --egraph | --egraph-bench | --memory | --memory-consolidate | --foundry | --foundry-bench | --foundry-patch [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --checkpoint-status | --ensure-autostart [--config <path>]");
    println!("  sc_top_runs_deep_calc.exe --self-check [--config <path>]");
}

fn parse_deep_calc_args(args: &[String]) -> DeepCalcCliArgs {
    let mut parsed = DeepCalcCliArgs {
        mode: if args.is_empty() {
            "dashboard".into()
        } else {
            "status".into()
        },
        post_update: false,
        cfg_path: None,
        batch_arg: String::new(),
        pipe_add_arg: String::new(),
        work_arg: String::new(),
        work_roll_target: "all".into(),
        evolve_track_arg: String::new(),
        ai_goal_arg: String::new(),
        chat_arg: String::new(),
        help: args.iter().any(|a| a == "-h" || a == "--help"),
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--daemon" | "--tray" => parsed.mode = "daemon".into(),
            "--post-update" => parsed.post_update = true,
            "--once" | "--cycle" => parsed.mode = "once".into(),
            "--status" => parsed.mode = "status".into(),
            "--check-update" => parsed.mode = "check_update".into(),
            "--apply-update" => parsed.mode = "apply_update".into(),
            "--proof" | "--verify" => parsed.mode = "proof".into(),
            "--start-daemon" => parsed.mode = "start_daemon".into(),
            "--restart-daemon" => parsed.mode = "restart_daemon".into(),
            "--stop-daemon" => parsed.mode = "stop".into(),
            "--eccentricity" => parsed.mode = "eccentricity".into(),
            "--journal" => parsed.mode = "journal".into(),
            "--campaign-status" => parsed.mode = "campaign_status".into(),
            "--campaign-seed" => parsed.mode = "campaign_seed".into(),
            "--results" => parsed.mode = "results".into(),
            "--bug-hunt" => parsed.mode = "bug_hunt".into(),
            "--bugs" | "--bug-fixes" => parsed.mode = "bugs_status".into(),
            "--arch" | "--arch-status" => parsed.mode = "arch_status".into(),
            "--arch-audit" | "--arch-scan" => parsed.mode = "arch_scan".into(),
            "--brains" | "--brains-status" => parsed.mode = "brains_status".into(),
            "--brains-train" | "--brains-evolve" => parsed.mode = "brains_train".into(),
            "--brains-bench" => parsed.mode = "brains_bench".into(),
            "--coworkers" | "--coworkers-status" => parsed.mode = "coworkers_status".into(),
            "--coworkers-evolve" | "--coworkers-train" => parsed.mode = "coworkers_evolve".into(),
            "--coworkers-bench" => parsed.mode = "coworkers_bench".into(),
            "--prune-logs" => parsed.mode = "prune_logs".into(),
            "--prune-logs-dry" => parsed.mode = "prune_logs_dry".into(),
            "--log-prune-status" | "--logs-status" => parsed.mode = "log_prune_status".into(),
            "--work-status" | "--rolling-work" => parsed.mode = "work_status".into(),
            "--work-reset" => parsed.mode = "work_reset".into(),
            "--work-roll" => {
                parsed.mode = "work_roll".into();
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    i += 1;
                    parsed.work_roll_target = args[i].clone();
                }
            }
            "--work-update" if i + 1 < args.len() => {
                parsed.mode = "work_update".into();
                i += 1;
                parsed.work_arg = args[i].clone();
            }
            "--work-add" if i + 1 < args.len() => {
                parsed.mode = "work_add".into();
                i += 1;
                parsed.work_arg = args[i].clone();
            }
            "--missions-status" => parsed.mode = "missions_status".into(),
            "--missions-seed" => parsed.mode = "missions_seed".into(),
            "--prune-missions" => parsed.mode = "prune_missions".into(),
            "--prune-missions-dry" => parsed.mode = "prune_missions_dry".into(),
            "--unprune-missions" => parsed.mode = "unprune_missions".into(),
            "--rolling-status" => parsed.mode = "rolling_status".into(),
            "--pipe-status" | "--pipe-sync" => parsed.mode = "pipe_status".into(),
            "--pipe-next" => parsed.mode = "pipe_next".into(),
            "--pipe-promote" => parsed.mode = "pipe_promote".into(),
            "--neural-status" => parsed.mode = "neural_status".into(),
            "--pipe-add" if i + 1 < args.len() => {
                parsed.mode = "pipe_add".into();
                i += 1;
                parsed.pipe_add_arg = args[i].clone();
            }
            "--assess-batch" if i + 1 < args.len() => {
                parsed.mode = "assess_batch".into();
                i += 1;
                parsed.batch_arg = args[i].clone();
            }
            "--self-check" => parsed.mode = "self_check".into(),
            "--evolve" | "--alpha-evolve" => parsed.mode = "evolve".into(),
            "--evolve-status" | "--alpha-evolve-status" => parsed.mode = "evolve_status".into(),
            "--evolve-tools" => parsed.mode = "evolve_tools".into(),
            "--evolve-demand" => parsed.mode = "evolve_demand".into(),
            "--evolve-prune" => parsed.mode = "evolve_prune".into(),
            "--evolve-unprune" => {
                parsed.mode = "evolve_unprune".into();
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    i += 1;
                    parsed.evolve_track_arg = args[i].clone();
                } else {
                    parsed.evolve_track_arg = "all".into();
                }
            }
            "--ai-status" => parsed.mode = "ai_status".into(),
            "--ai-coop-test" => parsed.mode = "ai_coop_test".into(),
            "--lm4-status" => parsed.mode = "lm4_status".into(),
            "--lm4-evolve" | "--lm4-merge" => parsed.mode = "lm4_evolve".into(),
            "--lm4-curate" => parsed.mode = "lm4_curate".into(),
            "--lm4-bench" => parsed.mode = "lm4_bench".into(),
            "--lm4-harness" => parsed.mode = "lm4_harness".into(),
            "--hw-audit" | "--hw-status" | "--gpu-status" => parsed.mode = "hw_audit".into(),
            "--hw-bench" => parsed.mode = "hw_bench".into(),
            "--prompt" if i + 1 < args.len() => {
                parsed.mode = "lm4_prompt".into();
                i += 1;
                parsed.ai_goal_arg = args[i].clone();
            }
            "--ai-plan" if i + 1 < args.len() => {
                parsed.mode = "ai_plan".into();
                i += 1;
                parsed.ai_goal_arg = args[i].clone();
            }
            "--ai-run" if i + 1 < args.len() => {
                parsed.mode = "ai_run".into();
                i += 1;
                parsed.ai_goal_arg = args[i].clone();
            }
            "--evolve-roll" => parsed.mode = "evolve_roll".into(),
            "--weekly-digest" | "--weekly-update" => parsed.mode = "weekly_digest".into(),
            "--dashboard" | "--stats-ui" | "--sc-bot" => parsed.mode = "dashboard".into(),
            "--daily-chores" | "--chores" => parsed.mode = "daily_chores".into(),
            "--smoke-ui" => parsed.mode = "smoke_ui".into(),
            "--bot-chat-test" => parsed.mode = "bot_chat_test".into(),
            "--chat" if i + 1 < args.len() => {
                parsed.mode = "chat".into();
                i += 1;
                parsed.chat_arg = args[i].clone();
            }
            "--sota-research" => parsed.mode = "sota_research".into(),
            "--sota-status" => parsed.mode = "sota_status".into(),
            "--hf-conic-research" => parsed.mode = "hf_conic_research".into(),
            "--hf-conic-status" => parsed.mode = "hf_conic_status".into(),
            "--storage-audit" => parsed.mode = "storage_audit".into(),
            "--codebase-guide" => parsed.mode = "codebase_guide".into(),
            "--checkpoint-status" => parsed.mode = "checkpoint_status".into(),
            "--egraph" => parsed.mode = "egraph".into(),
            "--egraph-bench" => parsed.mode = "egraph_bench".into(),
            "--memory" => parsed.mode = "memory".into(),
            "--memory-consolidate" => parsed.mode = "memory_consolidate".into(),
            "--foundry" => parsed.mode = "foundry".into(),
            "--foundry-bench" => parsed.mode = "foundry_bench".into(),
            "--foundry-patch" => parsed.mode = "foundry_patch".into(),
            "--ensure-autostart" => parsed.mode = "ensure_autostart".into(),
            "--evolve-track" if i + 1 < args.len() => {
                parsed.mode = "evolve_track".into();
                i += 1;
                parsed.evolve_track_arg = args[i].clone();
            }
            "--config" if i + 1 < args.len() => {
                i += 1;
                parsed.cfg_path = Some(PathBuf::from(&args[i]));
            }
            _ => {}
        }
        i += 1;
    }
    parsed
}

fn run_core_and_campaign_cmd(
    cli: &DeepCalcCliArgs,
    cfg: &DeepCalcConfig,
    cur_exe: &Path,
) -> Option<ExitCode> {
    match cli.mode.as_str() {
        "self_check" => {
            let hw = probe_hardware_adaptive(cfg);
            let tray_ok = verify_tray_assets();
            let stats_ui_ok = verify_stats_ui_assets();
            let ckpt = load_checkpoint(&cfg.workspace);
            let checkpoint_ok = verify_checkpoint_roundtrip_assets(&ckpt);
            let tier = if hw.ac_idle_boost {
                "AC_IDLE_TURBO"
            } else if hw.on_ac_power {
                "AC_ACTIVE"
            } else {
                "BATTERY"
            };
            println!(
                "DEEP_CALC_SELF_CHECK_OK|cpus={}|simd={}|target_threads={}|power={}|idle_s={}|tier={}|offline_only={}|tray_ok={}|stats_ui_ok={}|checkpoint_ok={}",
                hw.logical_cpus, hw.simd_isa, hw.target_threads,
                if hw.on_ac_power { "AC" } else { "BATTERY" },
                hw.user_idle_secs, tier, cfg.offline_only, tray_ok, stats_ui_ok, checkpoint_ok
            );
            Some(if tray_ok && stats_ui_ok && checkpoint_ok { ExitCode::SUCCESS } else { ExitCode::from(1) })
        }
        "once" => Some(match run_deep_cycle(cfg, false) {
            Ok(rep) => {
                println!(
                    "DEEP_CALC_CYCLE_OK|cycle={}|status={}|elapsed_ms={:.1}|threads={}|msop_health={}|kb={}",
                    rep.cycle_id, rep.status, rep.elapsed_ms, rep.hw.target_threads, rep.msop_health, cfg.kb_path.display()
                );
                println!(
                    "  HW: cpus={} simd={} power={} busy={:.1}% duty={}%",
                    rep.hw.logical_cpus, rep.hw.simd_isa,
                    if rep.hw.on_ac_power { "AC" } else { "BATTERY" },
                    rep.hw.cpu_busy_pct, rep.hw.duty_cycle_pct
                );
                for (lbl, txt) in [
                    ("FIBER", &rep.fiber_summary), ("HYPERFOCAL", &rep.hyperfocal_summary),
                    ("ENGINE", &rep.engine_summary), ("SAE", &rep.sae_summary),
                    ("SOLVER", &rep.solver_summary), ("ECCENTRICITY", &rep.eccentricity_summary),
                    ("CAMPAIGN", &rep.campaign_summary), ("OPT_MISSIONS", &rep.opt_missions_summary),
                    ("BUG_HUNT", &rep.bug_hunt_summary), ("ARCH", &rep.arch_summary),
                    ("BRAINS", &rep.brains_summary), ("NEURAL_PIPE", &rep.neural_pipe_summary),
                    ("LOG_PRUNE", &rep.log_prune_summary), ("ROLLING_WORK", &rep.rolling_work_summary),
                    ("ALPHA_EVOLVE", &rep.alpha_evolve_summary), ("LM4_256M", &rep.lm4_summary),
                ] {
                    println!("  {}: {}", lbl, txt);
                }
                if let Some(ref gr) = rep.new_good_result {
                    println!("  NEW_GOOD_RESULT: {}", gr);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_CYCLE_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "status" => {
            let hw = probe_hardware_adaptive(cfg);
            let running = is_daemon_running();
            let tray_active = is_tray_active(&cfg.install_dir);
            let sc_active = is_sc_top_runs_active(&cfg.workspace);
            let fg_active = sc_active || stackc_ai::deep_calc::should_yield_to_work_or_build(&cfg.workspace).is_some();
            let chk = check_update(cur_exe, &cfg.update_source);
            let kb = read_deep_calc_kb(cfg);
            println!(
                "DEEP_CALC_STATUS|daemon={}|tray={}|fg_active={}|power={}|batt={}%|cpus={}|simd={}|target_threads={}|duty={}%|update={}|kb_exists={}|cycle={}|age_s={}",
                if running { "RUNNING" } else { "STOPPED" },
                if tray_active { "ACTIVE" } else { "INACTIVE" },
                fg_active, if hw.on_ac_power { "AC" } else { "BATTERY" },
                hw.battery_pct, hw.logical_cpus, hw.simd_isa, hw.target_threads, hw.duty_cycle_pct,
                chk.reason, kb.exists, kb.cycle_id, kb.age_secs
            );
            println!("  workspace={}", cfg.workspace.display());
            println!("  update_source={}", cfg.update_source.display());
            println!("  kb_path={}", cfg.kb_path.display());
            if kb.exists {
                println!("  MSOP: {}", kb.msop_line);
                println!("  ENGINE: {}", kb.engine_line);
                println!("  FIBER: {}", kb.fiber_line);
                println!("  HYPERFOCAL: {}", kb.hyperfocal_line);
                if !kb.hf_conic_line.is_empty() {
                    println!("  HF_CONIC: {}", kb.hf_conic_line);
                }
                let (txt_b, bin_b, tot_b) = total_deep_calc_storage_bytes(&cfg.workspace);
                println!(
                    "  STORAGE: text={:.1}KB|bin={:.1}KB|total={:.1}KB|budget={:.0}KB|within_budget={}",
                    txt_b as f64 / 1024.0,
                    bin_b as f64 / 1024.0,
                    tot_b as f64 / 1024.0,
                    STORAGE_BUDGET_BYTES as f64 / 1024.0,
                    tot_b <= STORAGE_BUDGET_BYTES
                );
                println!("  SAE: {}", kb.sae_line);
                println!("  SOLVER: {}", kb.solver_line);
                for (lbl, txt) in [
                    ("ECCENTRICITY", &kb.eccentricity_line), ("CAMPAIGN", &kb.campaign_line),
                    ("OPT_MISSIONS", &kb.opt_missions_line), ("BUG_HUNT", &kb.bug_hunt_line),
                    ("ARCH", &kb.arch_line), ("BRAINS", &kb.brains_line),
                    ("COWORKERS32", &kb.coworkers_line),
                    ("NEURAL_PIPE", &kb.neural_pipe_line), ("LOG_PRUNE", &kb.log_prune_line),
                    ("ROLLING_WORK", &kb.rolling_work_line), ("ALPHA_EVOLVE", &kb.alpha_evolve_line),
                    ("LM4_256M", &kb.lm4_line),
                ] {
                    if !txt.is_empty() {
                        println!("  {}: {}", lbl, txt);
                    }
                }
                let wb_live = stackc_ai::deep_calc::deep_lm_facade::format_work_brew_compact(&cfg.workspace, sc_active);
                println!("  WORK_BREW: {}", wb_live);
                let net_snap = stackc_ai::deep_docs_facade::deep_net::snapshot_unified_net(&cfg.workspace);
                println!("  UNIFIED_NET: {}", stackc_ai::deep_docs_facade::deep_net::format_unified_net_compact(&net_snap));
                for pl in kb.plan_lines.iter().take(4) {
                    println!("  {}", pl);
                }
            }
            Some(ExitCode::SUCCESS)
        }
        "check_update" => {
            let target_exe = resolve_installed_daemon_exe(cfg, cur_exe);
            let chk = check_update(&target_exe, &cfg.update_source);
            println!(
                "DEEP_CALC_UPDATE_CHECK|available={}|valid_pe={}|reason={}|cur_sha={}|src_sha={}|target={}|src={}",
                chk.available, chk.source_valid_pe, chk.reason, chk.current_sha256, chk.source_sha256, target_exe.display(), cfg.update_source.display()
            );
            Some(ExitCode::SUCCESS)
        }
        "apply_update" => {
            let target_exe = resolve_installed_daemon_exe(cfg, cur_exe);
            let updating_installed = target_exe != cur_exe;
            let was_running = is_daemon_running();
            if updating_installed || was_running {
                let _ = stop_running_daemon_cleanly(cfg, Some(&target_exe), 35);
            }
            let restart = was_running || updating_installed;
            Some(match apply_update_atomic(&target_exe, &cfg.update_source, restart, cli.cfg_path.as_deref()) {
                Ok((updated, sha)) => {
                    println!(
                        "DEEP_CALC_UPDATE_APPLIED|updated={}|restarted={}|target={}|sha256={}",
                        updated, updated && restart, target_exe.display(), sha
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_UPDATE_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "start_daemon" | "restart_daemon" => {
            let restart = cli.mode == "restart_daemon";
            Some(match start_or_restart_installed_daemon(cfg, cur_exe, restart) {
                Ok((started, pid, target)) => {
                    println!(
                        "DEEP_CALC_DAEMON_STARTED|started={}|pid={}|running={}|exe={}",
                        started,
                        pid,
                        is_daemon_running(),
                        target.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_DAEMON_START_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "stop" => {
            let _ = stackc_bot::sc_bot_chat::stop_managed_sidecar(&cfg.workspace);
            let stopped = stop_running_daemon_cleanly(cfg, None, 28);
            println!("DEEP_CALC_STOP_OK|running={}", !stopped);
            Some(ExitCode::SUCCESS)
        }
        "eccentricity" => {
            let rep = explore_eccentricities(&cfg.workspace);
            println!("{}", format_eccentricity_lines(&rep, 8, 0));
            Some(ExitCode::SUCCESS)
        }
        "journal" => {
            let rep = explore_eccentricities(&cfg.workspace);
            Some(match append_journal_entry(&cfg.workspace, &rep, "deep_calc_cli", "CLI eccentricity & creativity journal snapshot", &[]) {
                Ok((id, de, da)) => {
                    let sum = read_journal_summary(&cfg.workspace);
                    println!(
                        "DEEP_CALC_JOURNAL_OK|entry={}|mean_ecc={:.2}|delta_ecc={:+.2}|phil_align={:.1}|delta_align={:+.2}|trend={}|path={}",
                        id, rep.mean_eccentricity, de, rep.philosophy_alignment, da, sum.trend, sum.path
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_JOURNAL_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "campaign_status" => {
            let st = load_or_seed_campaign(&cfg.workspace);
            println!("DEEP_CALC_CAMPAIGN_OK|{}", format_campaign_compact(&st));
            for (si, s) in st.stages.iter().enumerate() {
                println!("  STAGE[{}]|day={}|id={}|done={}/{}|best={:.2}|disc={}|status={}", si + 1, s.day, s.id, s.units_done, s.units_total, s.best_score, s.discoveries, s.status);
            }
            Some(ExitCode::SUCCESS)
        }
        "campaign_seed" => Some(match seed_campaign(&cfg.workspace, false) {
            Ok(st) => {
                println!("DEEP_CALC_CAMPAIGN_SEEDED|{}", format_campaign_compact(&st));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_CAMPAIGN_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "results" => {
            let sum = read_good_results_summary(&cfg.workspace);
            let rows = read_good_results(&cfg.workspace, false, 15);
            println!("DEEP_CALC_RESULTS_OK|total={}|new={}|harvested={}|path={}", sum.total, sum.new_count, sum.harvested_count, sum.path);
            for r in rows {
                println!("  GOOD[{}]|{}|{}|imp=+{:.1}%|{}|{} -> {}", r.id, r.status, r.subsystem, r.improvement_pct, r.target, r.finding, r.action);
            }
            Some(ExitCode::SUCCESS)
        }
        "missions_status" => {
            let st = load_or_seed_opt_missions(&cfg.workspace);
            println!("DEEP_CALC_MISSIONS_OK|{}", format_missions_compact(&st));
            for m in &st.missions {
                println!("  MISS|id={}|wk={}|sub={}|done={}/{}|best={:.2}|good={}|status={}|{}", m.id, m.week_focus, m.subsystem, m.units_done, m.units_total, m.best_score, m.good_results_found, m.status, m.best_summary);
            }
            Some(ExitCode::SUCCESS)
        }
        "missions_seed" => Some(match seed_opt_missions(&cfg.workspace, false) {
            Ok(st) => {
                println!("DEEP_CALC_MISSIONS_SEEDED|{}", format_missions_compact(&st));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_MISSIONS_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        _ => None,
    }
}

fn run_work_and_pipe_cmd(cli: &DeepCalcCliArgs, cfg: &DeepCalcConfig) -> Option<ExitCode> {
    match cli.mode.as_str() {
        "assess_batch" => {
            let a = assess_and_prune_batch(&cfg.workspace, &cli.batch_arg);
            println!(
                "DEEP_CALC_BATCH_ASSESS|kb_cycle={}|kb_fresh={}|orig={}|kept={}|pruned={}",
                a.kb_cycle, a.kb_fresh, a.original_count, a.kept_ops.len(), a.pruned_ops.len()
            );
            println!("  KEPT_DSL: {}", if a.pruned_dsl.is_empty() { "NONE" } else { &a.pruned_dsl });
            for (op, why) in &a.pruned_ops {
                println!("  PRUNED: {} ({})", op, why);
            }
            Some(ExitCode::SUCCESS)
        }
        "prune_missions" | "prune_missions_dry" => {
            let dry = cli.mode == "prune_missions_dry";
            Some(match prune_stagnant_missions(&cfg.workspace, 120, dry) {
                Ok(rep) => {
                    println!(
                        "DEEP_CALC_PRUNE_MISSIONS_OK|dry={}|checked={}|pruned_now={}|already_pruned={}|active={}|active_ids=[{}]",
                        dry, rep.checked, rep.pruned_now.len(), rep.already_pruned, rep.active_ids.len(), rep.active_ids.join(",")
                    );
                    for (id, why) in rep.pruned_now {
                        println!("  PRUNED: {} ({})", id, why);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_PRUNE_MISSIONS_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "unprune_missions" => Some(match unprune_missions(&cfg.workspace, "all") {
            Ok(ids) => {
                println!("DEEP_CALC_UNPRUNE_OK|restored={}|ids=[{}]", ids.len(), ids.join(","));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_UNPRUNE_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "rolling_status" => {
            println!("DEEP_CALC_ROLLING_OK|{}", format_rolling_status(&cfg.workspace));
            Some(ExitCode::SUCCESS)
        }
        "work_status" => {
            let st = load_or_seed_rolling_work(&cfg.workspace);
            println!("DEEP_CALC_WORK_OK|{}|file={}", format_rolling_work_compact(&st), ROLLING_WORK_FILE);
            for it in &st.items {
                println!(
                    "  WORK_ITEM|id={}|kind={}|enabled={}|prio={}|cad_cyc={}|cad_s={}|win_h={:.1}|units={}|gen={}|runs_ep={}/{}|tot_runs={}|rolls={}|status={}|params={}",
                    it.id, it.kind, it.enabled, it.priority, it.cadence_cycles, it.cadence_secs, (it.roll_window_secs as f64) / 3600.0,
                    it.units_per_run, it.epoch_gen, it.runs_in_epoch, it.target_runs_per_epoch, it.total_runs, it.total_rolls, it.last_status, it.params
                );
            }
            Some(ExitCode::SUCCESS)
        }
        "work_update" => {
            let Some((id, kv)) = cli.work_arg.split_once('|') else {
                eprintln!("DEEP_CALC_WORK_ERR|expected \"<id|k=v|...>\"");
                return Some(ExitCode::from(1));
            };
            Some(match update_work_item_kv(&cfg.workspace, id.trim(), kv) {
                Ok(it) => {
                    println!(
                        "DEEP_CALC_WORK_UPDATE_OK|id={}|enabled={}|prio={}|cad_cyc={}|cad_s={}|win_h={:.1}|units={}|params={}",
                        it.id, it.enabled, it.priority, it.cadence_cycles, it.cadence_secs, (it.roll_window_secs as f64) / 3600.0, it.units_per_run, it.params
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_WORK_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "work_add" => {
            let parts: Vec<&str> = cli.work_arg.splitn(3, '|').collect();
            if parts.len() < 2 {
                eprintln!("DEEP_CALC_WORK_ERR|expected \"<id|dsl|k=v|...>\"");
                return Some(ExitCode::from(1));
            }
            let kv = parts.get(2).copied().unwrap_or("");
            Some(match add_or_upsert_custom_work(&cfg.workspace, parts[0].trim(), parts[1].trim(), kv) {
                Ok(it) => {
                    println!(
                        "DEEP_CALC_WORK_ADD_OK|id={}|kind={}|enabled={}|cad_cyc={}|win_h={:.1}|params={}",
                        it.id, it.kind, it.enabled, it.cadence_cycles, (it.roll_window_secs as f64) / 3600.0, it.params
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_WORK_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "work_roll" => Some(match roll_work_now(&cfg.workspace, &cli.work_roll_target) {
            Ok((rolled, compact)) => {
                println!("DEEP_CALC_WORK_ROLL_OK|target={}|rolled={}|{}", cli.work_roll_target, rolled, compact);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_WORK_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "work_reset" => Some(match reset_rolling_work(&cfg.workspace) {
            Ok(st) => {
                println!("DEEP_CALC_WORK_RESET_OK|{}", format_rolling_work_compact(&st));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_WORK_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "pipe_status" => Some(match sync_and_score_neural_pipe(&cfg.workspace) {
            Ok(st) => {
                println!("DEEP_CALC_PIPE_OK|{}", format_pipe_status(&st));
                for t in st.tasks.iter().take(10) {
                    println!("  PIPE_T|id={}|src={}|sub={}|status={}|p_admit={:.3}|verdict={}|op={}|note={}", t.id, t.source, t.subsystem, t.status, t.p_admit, t.verdict, t.dsl_op, t.note);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_PIPE_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "pipe_next" => Some(match select_next_pipe_tasks(&cfg.workspace, 5) {
            Ok((tasks, ready_dsl)) => {
                println!("DEEP_CALC_PIPE_NEXT_OK|count={}|ready_dsl={}", tasks.len(), if ready_dsl.is_empty() { "NONE" } else { ready_dsl.as_str() });
                for t in &tasks {
                    println!("  NEXT|id={}|sub={}|status={}|p_admit={:.3}|op={}", t.id, t.subsystem, t.status, t.p_admit, t.dsl_op);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_PIPE_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "pipe_promote" => Some(match promote_pipe_tasks(&cfg.workspace, 2) {
            Ok(rep) => {
                let plist: Vec<String> = rep.promoted.iter().map(|(id, sub_n, p)| format!("{}({}:{:.2})", id, sub_n, p)).collect();
                println!(
                    "DEEP_CALC_PIPE_PROMOTE_OK|promoted=[{}]|unpruned=[{}]|ready_dsl={}",
                    plist.join(","), rep.unpruned_missions.join(","), if rep.ready_dsl.is_empty() { "NONE" } else { rep.ready_dsl.as_str() }
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_PIPE_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "pipe_add" => {
            let parts: Vec<&str> = cli.pipe_add_arg.split('|').map(str::trim).collect();
            if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
                eprintln!("DEEP_CALC_PIPE_ADD_ERR|expected \"<sub|dsl_op|note>\"");
                return Some(ExitCode::from(1));
            }
            let note = parts.get(2).copied().unwrap_or("cli_pipe_add");
            Some(match enqueue_pipe_request(&cfg.workspace, "user_req", parts[0], parts[1], 3.5, note) {
                Ok(t) => {
                    println!("DEEP_CALC_PIPE_ADD_OK|id={}|sub={}|mission={}|req_cnt={}|p_admit={:.3}|verdict={}", t.id, t.subsystem, t.mission_id, t.req_cnt, t.p_admit, t.verdict);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_PIPE_ADD_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        _ => None,
    }
}

fn run_audit_and_brains_cmd(cli: &DeepCalcCliArgs, cfg: &DeepCalcConfig) -> Option<ExitCode> {
    match cli.mode.as_str() {
        "bug_hunt" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            Some(match run_codebase_bug_hunt(&cfg.workspace, &pool, true) {
                Ok((st, new_open, newly_fixed)) => {
                    println!("DEEP_CALC_BUG_HUNT_OK|{}|new_open={}|newly_fixed={}|file={}", format_bug_hunt_compact(&st), new_open, newly_fixed, BUG_FIXES_FILE);
                    for f in st.findings.iter().filter(|x| x.status == "OPEN").take(15) {
                        println!("  BUG[{}]|{}|{}|{}:{}|{} -> FIX: {} (oracle: {})", f.id, f.severity, f.category, f.file, f.line, f.symptom, f.fix_proposal, f.verify_oracle);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_BUG_HUNT_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "bugs_status" => {
            let mut st = load_bug_hunt_state(&cfg.workspace);
            if st.scans_total == 0 {
                let hw = probe_hardware_adaptive(cfg);
                let pool = ParallelPool::new(Some(hw.target_threads));
                if let Ok((fresh, _, _)) = run_codebase_bug_hunt(&cfg.workspace, &pool, true) {
                    st = fresh;
                }
            }
            println!("DEEP_CALC_BUGS_OK|{}|file={}", format_bug_hunt_compact(&st), BUG_FIXES_FILE);
            for f in st.findings.iter().filter(|x| x.status == "OPEN").take(15) {
                println!("  BUG[{}]|{}|{}|{}:{}|{} -> FIX: {} (oracle: {})", f.id, f.severity, f.category, f.file, f.line, f.symptom, f.fix_proposal, f.verify_oracle);
            }
            Some(ExitCode::SUCCESS)
        }
        "arch_scan" => Some(match run_codebase_arch_audit(&cfg.workspace, true) {
            Ok((st, new_open, newly_upg)) => {
                println!("DEEP_CALC_ARCH_OK|{}|new_open={}|newly_upgraded={}|file={}", format_arch_audit_compact(&st), new_open, newly_upg, ARCH_UPGRADES_FILE);
                for f in st.findings.iter().filter(|x| x.status == "OPEN").take(15) {
                    println!("  ARCH[{}]|{}|{}|{}|roi={:.2}|{} -> BLUEPRINT: {} (oracle: {})", f.id, f.priority, f.category, f.target, f.impact_roi, f.metric, f.blueprint, f.verify_oracle);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_ARCH_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        "arch_status" => {
            let mut st = load_arch_audit_state(&cfg.workspace);
            if st.scans_total == 0 {
                if let Ok((fresh, _, _)) = run_codebase_arch_audit(&cfg.workspace, true) {
                    st = fresh;
                }
            }
            println!("DEEP_CALC_ARCH_OK|{}|file={}", format_arch_audit_compact(&st), ARCH_UPGRADES_FILE);
            for f in st.findings.iter().filter(|x| x.status == "OPEN").take(15) {
                println!("  ARCH[{}]|{}|{}|{}|roi={:.2}|{} -> BLUEPRINT: {} (oracle: {})", f.id, f.priority, f.category, f.target, f.impact_roi, f.metric, f.blueprint, f.verify_oracle);
            }
            Some(ExitCode::SUCCESS)
        }
        "prune_logs" | "prune_logs_dry" | "log_prune_status" => {
            let dry = cli.mode != "prune_logs";
            let lp = prune_all_logs(&cfg.workspace, dry);
            println!("DEEP_CALC_LOG_PRUNE_OK|{}|{}", format_log_prune_compact(&lp), lp.summary_line);
            for f in &lp.files {
                println!(
                    "  LOG_FILE|file={}|kind={}|exists={}|before_b={}|after_b={}|before_rec={}|after_rec={}|dropped={}|bursts={}|pruned={}",
                    f.file, f.kind, f.exists, f.before_bytes, f.after_bytes, f.before_records, f.after_records, f.dropped_records, f.collapsed_bursts, f.pruned
                );
            }
            Some(ExitCode::SUCCESS)
        }
        "brains_status" => {
            let mut sum = read_brains_summary(&cfg.workspace);
            if !sum.exists {
                let hw = probe_hardware_adaptive(cfg);
                let pool = ParallelPool::new(Some(hw.target_threads));
                let _ = run_brains_cycle(&cfg.workspace, &pool, 0);
                sum = read_brains_summary(&cfg.workspace);
            }
            println!("DEEP_CALC_BRAINS_OK|{}|file={}", sum.compact_line, BRAINS_REPORT_FILE);
            for bl in &sum.brain_lines {
                println!("  {}", bl);
            }
            for (role, action, conf, val, dsl) in &sum.directives {
                println!("  DIR[{}]|action={}|conf={:.3}|val={:.3}|dsl={}", role, action, conf, val, dsl);
            }
            Some(ExitCode::SUCCESS)
        }
        "brains_train" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            Some(match run_brains_cycle(&cfg.workspace, &pool, 0) {
                Ok(rep) => {
                    println!("DEEP_CALC_BRAINS_EVOLVE_OK|{}|file={}", format_brains_compact(&rep), BRAINS_REPORT_FILE);
                    for a in &rep.arena_outcomes {
                        println!("  ARENA[{:?}]|win_rate={:.2}|u_delta={:+.4}|w_loss={:.4}|c_loss={:.4}|beneficial={}", a.role, a.win_rate, a.utility_delta, a.loss_working, a.loss_convergent, a.beneficial);
                    }
                    for d in &rep.directives {
                        println!("  DIR[{}]|action={}|conf={:.3}|val={:.3}|dsl={}", d.role.working_name(), d.action_name, d.confidence, d.expected_value, d.recommended_dsl);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_BRAINS_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "brains_bench" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            let b = benchmark_o1_and_16mb_brains(&pool);
            println!(
                "DEEP_CALC_BRAINS_BENCH_OK|bank_bytes={}|total_8brain_mb={:.2}|mat_bytes={}|sparse_infer_us={:.2}|full16mb_infer_us={:.2}|parity_diff={:.2e}|train_samples={}|train_sps={:.0}|loss={:.4}->{:.4}|tl3_b={}|w158_ok={}|gpu={}",
                b.bank_bytes_per_brain, b.total_8brain_mb, b.materialized_bytes, b.sparse_infer_us, b.full16mb_infer_us, b.parity_max_diff, b.train_samples, b.train_samples_per_sec, b.loss_before, b.loss_after, b.w158_tl3_bytes, b.w158_parity_exact, b.gpu_active
            );
            Some(ExitCode::SUCCESS)
        }
        "coworkers_status" => {
            let mut sum = read_coworkers_summary(&cfg.workspace);
            if !sum.exists {
                let hw = probe_hardware_adaptive(cfg);
                let pool = ParallelPool::new(Some(hw.target_threads));
                let _ = run_coworkers_cycle(&cfg.workspace, &pool, 0);
                sum = read_coworkers_summary(&cfg.workspace);
            }
            println!("DEEP_CALC_COWORKERS32_OK|{}|file={}", sum.compact_line, COWORKERS_REPORT_FILE);
            for (role, action, conf, val, dsl, _rt, stage) in &sum.directives {
                println!(
                    "  DIR[{}]|stage={}|action={}|conf={:.3}|val={:.3}|dsl={}",
                    role, stage, action, conf, val, dsl
                );
            }
            Some(ExitCode::SUCCESS)
        }
        "coworkers_evolve" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            Some(match run_coworkers_cycle(&cfg.workspace, &pool, 0) {
                Ok(rep) => {
                    println!(
                        "DEEP_CALC_COWORKERS32_EVOLVE_OK|{}|file={}",
                        format_coworkers_compact(&rep),
                        COWORKERS_REPORT_FILE
                    );
                    for rr in &rep.role_reports {
                        println!(
                            "  PAIR[{}]|gen={}|stage={}|glicko={:.1}|rd={:.1}|plast={:.2}|win={:.2}|distilled={}|tau={:.2}",
                            rr.role.active_name(), rr.active_gen, rr.active_stage, rr.active_rating, rr.active_rd, rr.backend_plasticity, rr.arena_win_rate, rr.distilled, rr.polyak_tau
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_COWORKERS32_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "coworkers_bench" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            let b = benchmark_coworkers_32bit(&pool);
            println!(
                "DEEP_CALC_COWORKERS32_BENCH_OK|bank_bytes={}|total_4worker_mb={:.2}|mat_bytes={}|sparse_infer_us={:.2}|full32mb_infer_us={:.2}|parity_diff={:.2e}|train_sps={:.0}|loss={:.4}->{:.4}|shift_plasticity_ratio={:.2}x|lorentz8d_gain={:.4}x|tl3_b={}|w158_ok={}|gpu={}",
                b.bank_bytes_per_worker, b.total_4worker_mb, b.materialized_bytes, b.sparse_infer_us, b.full32mb_infer_us, b.parity_max_diff, b.train_samples_per_sec, b.loss_before, b.loss_after, b.shift_plasticity_ratio, b.lorentz_cap_gain_8d, b.w158_tl3_bytes, b.w158_parity_exact, b.gpu_active
            );
            Some(ExitCode::SUCCESS)
        }
        "neural_status" => Some(match sync_and_score_neural_quests(&cfg.workspace) {
            Ok(st) => {
                println!("DEEP_CALC_NEURAL_OK|{}", format_neural_status(&st));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_NEURAL_ERR|{}", e);
                ExitCode::from(1)
            }
        }),
        _ => None,
    }
}

fn run_ai_router_cli_cmd(cli: &DeepCalcCliArgs, cfg: &DeepCalcConfig) -> Option<ExitCode> {
    match cli.mode.as_str() {
        "hw_audit" => {
            let hw = probe_hardware_adaptive(cfg);
            println!(
                "DEEP_CALC_HW_OK|{}|ac={}|busy={:.1}%|target_t={}|p_mask=0x{:x}|gpu_hint={}",
                format_hw_audit_compact(&hw),
                hw.on_ac_power,
                hw.cpu_busy_pct,
                hw.target_threads,
                hw.p_core_mask,
                format_gpu_wake_hint(&hw.gpu)
            );
            Some(ExitCode::SUCCESS)
        }
        "hw_bench" => {
            let hw = probe_hardware_adaptive(cfg);
            let (simd_gf, scalar_gf, speedup, diff) = benchmark_simd_dot_vs_scalar(256, 200_000);
            let p_thr = hw.p_core_threads.max(1);
            let p_pool = ParallelPool::new_with_affinity(Some(p_thr), hw.p_core_mask);
            let all_pool = ParallelPool::new(Some(hw.logical_cpus.max(1)));
            let a = vec![0.37_f32; 256];
            let b = vec![0.63_f32; 256];
            let t0 = std::time::Instant::now();
            p_pool.par_for(4096, 64, |s, e| {
                let mut acc = 0.0_f32;
                for _ in s..e {
                    acc += simd_dot_f32(&a, &b);
                }
                let _ = std::hint::black_box(acc);
            });
            let p_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            all_pool.par_for(4096, 64, |s, e| {
                let mut acc = 0.0_f32;
                for _ in s..e {
                    acc += simd_dot_f32(&a, &b);
                }
                let _ = std::hint::black_box(acc);
            });
            let all_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!(
                "DEEP_CALC_HW_BENCH_OK|simd_gf={:.2}|scalar_gf={:.2}|speedup={:.2}x|diff={:.2e}|pcore_pool={}ms({}T)|full_pool={}ms({}T)|gpu={}",
                simd_gf,
                scalar_gf,
                speedup,
                diff,
                format!("{:.2}", p_ms),
                p_thr,
                format!("{:.2}", all_ms),
                hw.logical_cpus,
                hw.gpu.nvidia_state
            );
            Some(ExitCode::SUCCESS)
        }
        "ai_status" => {
            let ai = probe_desktop_ai();
            let r_str = format_ai_router_status(&cfg.workspace, &ai);
            let h = stackc_ai::deep_lm_facade::load_or_seed_harness_state(&cfg.workspace);
            println!(
                "DEEP_CALC_AI_OK|reachable={}|provider={}|endpoint={}|fast_model={}|heavy_model={}|rwkv_model={}|coop={}|prompt_only_connect={}|lm4_main=4x256MiB|harness_gen={}|{}|models=[{}]|detail={}",
                ai.reachable,
                ai.provider,
                ai.endpoint,
                ai.fast_model,
                ai.heavy_model,
                ai.rwkv_model.as_deref().unwrap_or("none"),
                ai.coop_active,
                h.prompt_only_connect,
                h.harness_gen,
                r_str,
                ai.installed_models.join(","),
                ai.detail
            );
            Some(ExitCode::SUCCESS)
        }
        "lm4_prompt" => {
            let br = stackc_ai::deep_lm_facade::connect_prompt_through_deep_calc(&cfg.workspace, &cli.ai_goal_arg, true);
            println!(
                "DEEP_CALC_PROMPT_OK|tier={}|cached={}|o1_us={:.1}|pcalls={}|ops=[{}]|{}|total_ms={:.0}|priors=[{}]|diag={}",
                br.tier_label,
                br.cached,
                br.o1_infer_total_us,
                br.prompt_calls_served,
                br.ops.join(";; "),
                br.batch_summary,
                br.total_ms,
                br.lm4_priors,
                br.diagnosis_or_answer
            );
            Some(ExitCode::SUCCESS)
        }
        "lm4_status" => {
            let lm = stackc_ai::deep_lm_facade::read_lm4_summary(&cfg.workspace);
            let h = stackc_ai::deep_lm_facade::load_or_seed_harness_state(&cfg.workspace);
            let v = stackc_ai::deep_lm_facade::load_vault_state(&cfg.workspace);
            println!(
                "DEEP_CALC_LM4_OK|{}|harness({})|vault={:.2}MB/4096MB(shards={},net_cap=10MB/s,qwen_dir={},rwkv_syn={})",
                lm.compact_line,
                stackc_ai::deep_lm_facade::format_harness_compact(&h),
                (v.total_bytes as f64) / (1024.0 * 1024.0),
                v.shards.len(),
                v.qwen_directives_run,
                v.rwkv_samples_synth
            );
            Some(ExitCode::SUCCESS)
        }
        "lm4_bench" => {
            let b = stackc_ai::deep_lm_facade::benchmark_lm4_256m(&cfg.workspace);
            println!(
                "DEEP_CALC_LM4_BENCH_OK|per_model_mib={:.1}|total_8model_mib={:.1}|infer_o1_us={:.2}|train_sps={:.0}|parity_diff={:.2e}|hot_slots={}|merges={}|ckpt_b={}",
                b.per_model_mib,
                b.total_8model_mib,
                b.infer_o1_us,
                b.train_samples_per_sec,
                b.parity_max_diff,
                b.hot_slots_total,
                b.merges_accepted,
                b.checkpoint_bytes
            );
            Some(ExitCode::SUCCESS)
        }
        "lm4_curate" => {
            let hw = probe_hardware_adaptive(cfg);
            Some(match stackc_ai::deep_lm_facade::curate_training_corpus(
                &cfg.workspace,
                cfg.daily_research_enabled,
                hw.on_ac_power && !hw.paused_low_battery,
                None,
                3,
            ) {
                Ok(cr) => {
                    println!("DEEP_CALC_LM4_CURATE_OK|{}|focus={}", cr.compact_line, cr.qwen_focus);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_LM4_CURATE_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "lm4_evolve" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads.clamp(2, 8)));
            Some(match stackc_ai::deep_lm_facade::run_secondary_harness_step(&cfg.workspace, cfg.unified_net_enabled, false, &pool) {
                Ok(hr) => {
                    println!(
                        "DEEP_CALC_LM4_EVOLVE_OK|gen={}|prom={}|fit={:.2}|acc={}|rej={}|ms={:.1}|{}",
                        hr.harness_gen, hr.promoted, hr.fitness, hr.merges_accepted_step, hr.merges_rejected_step, hr.elapsed_ms, hr.compact_line
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_LM4_EVOLVE_ERR|{}", e);
                    ExitCode::from(1)
                }
            })
        }
        "lm4_harness" => {
            let h = stackc_ai::deep_lm_facade::load_or_seed_harness_state(&cfg.workspace);
            println!(
                "DEEP_CALC_LM4_HARNESS_OK|{}|genome=[{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}]",
                stackc_ai::deep_lm_facade::format_harness_compact(&h),
                h.genome[0], h.genome[1], h.genome[2], h.genome[3], h.genome[4], h.genome[5]
            );
            Some(ExitCode::SUCCESS)
        }
        "ai_plan" => {
            let p = plan_sc_top_runs_batch(&cfg.workspace, &cli.ai_goal_arg);
            println!(
                "DEEP_CALC_AI_PLAN_OK|tier={}|cached={}|threads={}|rwkv_ms={:.0}|qwen_ms={:.0}|ops=[{}]|rejected=[{}]|brief={}|rationale={}",
                p.tier_label,
                p.cached,
                p.num_threads,
                p.rwkv_ms,
                p.qwen_ms,
                p.ops.join(";; "),
                p.rejected_ops.join(","),
                p.rwkv_brief.replace('\n', " / ").replace('|', ";"),
                p.rationale
            );
            Some(ExitCode::SUCCESS)
        }
        "ai_run" => {
            let wf = run_sc_top_runs_ai_workflow(&cfg.workspace, &cli.ai_goal_arg);
            println!(
                "DEEP_CALC_AI_RUN_OK|tier={}|cached={}|ops=[{}]|{}|total_ms={:.0}|diagnosis={}",
                wf.plan.tier_label,
                wf.plan.cached,
                wf.plan.ops.join(";; "),
                wf.batch_res.compact_summary,
                wf.total_ms,
                wf.diagnosis
            );
            for ln in &wf.batch_res.lines {
                println!("  PROBE: {}", ln);
            }
            Some(ExitCode::SUCCESS)
        }
        "ai_coop_test" => {
            let ai = probe_desktop_ai();
            if !ai.reachable {
                eprintln!("DEEP_CALC_AI_COOP_ERR|offline|detail={}", ai.detail);
                return Some(ExitCode::from(1));
            }
            let arch = format_arch_audit_compact(&load_arch_audit_state(&cfg.workspace));
            let hf = read_hf_conic_summary(&cfg.workspace);
            let ae = read_alpha_evolve_summary(&cfg.workspace);
            let raw_ctx = format!(
                "Arch: {}\nHFConic: regime={} best={:.2} cull={:.1}% ({})\nAlphaEvolve: top={} ({:.2}) gains={}",
                arch, hf.regime, hf.best_score, hf.best_cone_cull_pct, hf.guidance, ae.top_track_id, ae.top_best_score, ae.verified_gains
            );
            let (brief, rwkv_ms) = match query_rwkv_assist_brief_res(
                &ai,
                "live sc_top_runs_deep_calc context distiller",
                &raw_ctx,
                96,
                50,
                false,
            ) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!(
                        "DEEP_CALC_AI_COOP_ERR|rwkv_failed|rwkv={}|err={}|detail={}",
                        ai.rwkv_model.as_deref().unwrap_or("none"),
                        err,
                        ai.detail
                    );
                    return Some(ExitCode::from(1));
                }
            };
            let t_q = std::time::Instant::now();
            let q_prompt = format!(
                "You are Qwen assisted by RWKV-3B inside sc_top_runs_deep_calc.\n\
                 RWKV-3B Distilled Brief:\n{}\n\
                 Reply in <= 2 concise technical sentences with concrete Rust optimization action:",
                brief
            );
            Some(match query_desktop_ai(&ai.fast_model, &q_prompt, 96, 45) {
                Ok(reply) => {
                    let qwen_ms = t_q.elapsed().as_secs_f64() * 1000.0;
                    let clean_brief = brief.replace('\n', " / ").replace('|', ";");
                    let clean_reply = reply.replace('\n', " ").replace('|', ";");
                    println!(
                        "DEEP_CALC_AI_COOP_OK|rwkv={}|qwen={}|rwkv_ms={:.0}|qwen_ms={:.0}|brief={}|qwen_reply={}",
                        ai.rwkv_model.as_deref().unwrap_or("none"),
                        ai.fast_model,
                        rwkv_ms,
                        qwen_ms,
                        clean_brief,
                        clean_reply
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_AI_COOP_ERR|qwen_failed|rwkv_ms={:.0}|err={}", rwkv_ms, e);
                    ExitCode::from(1)
                }
            })
        }
        _ => None,
    }
}

fn run_evolve_and_docs_cmd(cli: &DeepCalcCliArgs, cfg: &DeepCalcConfig, cur_exe: &Path) -> ExitCode {
    if let Some(rc) = run_ai_router_cli_cmd(cli, cfg) {
        return rc;
    }
    match cli.mode.as_str() {
        "evolve_status" => {
            let ai = probe_desktop_ai();
            let mut st = load_or_seed_alpha_evolve(&cfg.workspace);
            st.last_ai_reachable = ai.reachable;
            if ai.reachable {
                st.fast_model = ai.fast_model.clone();
                st.heavy_model = ai.heavy_model.clone();
                st.rwkv_model = ai.rwkv_model.clone().unwrap_or_else(|| "none".to_string());
            }
            println!("DEEP_CALC_EVOLVE_OK|{}|file={}", format_alpha_evolve_compact(&st), ALPHA_EVOLVE_FILE);
            for t in &st.tracks {
                println!(
                    "  EVO[{}]|domain={}|prio={}|share={}%|week={}/{}({})|best={:.2}|proposals={}|gains={}|model={}|{}",
                    t.id, t.domain, t.priority, t.load_share_pct, t.runs_this_week, t.weekly_target_units, t.pace_label, t.best_score, t.proposals_saved, t.verified_gains, t.last_ai_model, t.best_summary
                );
            }
            ExitCode::SUCCESS
        }
        "evolve_demand" | "evolve_prune" => {
            let dry_run = cli.mode == "evolve_demand";
            match prune_alpha_evolve_demand_cmd(&cfg.workspace, dry_run) {
                Ok(rep) => {
                    let st = load_or_seed_alpha_evolve(&cfg.workspace);
                    println!(
                        "DEEP_CALC_EVOLVE_DEMAND_OK|dry={}|ws_changed={}|active={}|pruned={}|props_pruned={}|reclaimed_b={}|{}",
                        dry_run, rep.ws_changed, rep.active_ids.len(), rep.pruned_ids.len(), rep.proposals_pruned, rep.reclaimed_bytes, format_alpha_evolve_compact(&st)
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_EVOLVE_DEMAND_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "evolve_unprune" => {
            let target = if cli.evolve_track_arg.is_empty() { "all" } else { cli.evolve_track_arg.as_str() };
            match unprune_alpha_evolve_tracks(&cfg.workspace, target) {
                Ok(restored) => {
                    println!("DEEP_CALC_EVOLVE_UNPRUNE_OK|restored={}|ids=[{}]", restored.len(), restored.join(","));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_EVOLVE_UNPRUNE_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "evolve_tools" => {
            let exe = resolve_sc_top_runs_exe(&cfg.workspace).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "not_found".to_string());
            let st = load_or_seed_alpha_evolve(&cfg.workspace);
            println!("DEEP_CALC_EVOLVE_TOOLS_OK|sc_top_runs={}|prune=true|subproc_guard={}|tracks={}", exe, ALPHA_EVOLVE_SUBPROC_ENV, st.tracks.len());
            for t in &st.tracks {
                let ops = build_track_sc_probe_ops(&t.id, &t.domain, true, None);
                println!("  TOOL[{}]|probe=[{}]", t.id, ops.join(";; "));
            }
            println!("{}", sc_top_runs_ai_cheatsheet());
            ExitCode::SUCCESS
        }
        "evolve" | "evolve_track" => {
            let hw = probe_hardware_adaptive(cfg);
            let pool = ParallelPool::new(Some(hw.target_threads));
            let forced = if cli.evolve_track_arg.is_empty() { None } else { Some(cli.evolve_track_arg.as_str()) };
            match run_alpha_evolve_step(&cfg.workspace, &pool, forced, 3, true) {
                Ok((st, step)) => {
                    println!(
                        "DEEP_CALC_EVOLVE_STEP_OK|track={}|domain={}|cands={}|score={:.2}|best={:.2}|delta={:+.2}|promoted={}|ai_used={}|model={}|rwkv_used={}|rwkv_ms={:.0}|safety_ok={}|sc_ops={}|sc_pruned={}|ai_tool_ops={}|pipe_q={}|ms={:.1}|proposal={}|{}",
                        step.track_id, step.domain, step.candidates_eval, step.new_score, step.best_score, step.delta_score, step.promoted, step.ai_used, step.ai_model,
                        step.rwkv_used, step.rwkv_ms, step.safety_ok, step.sc_ops_run, step.sc_ops_pruned, step.ai_tool_ops_run, step.pipe_enqueued, step.elapsed_ms, step.proposal_path, format_alpha_evolve_compact(&st)
                    );
                    let sum = read_alpha_evolve_summary(&cfg.workspace);
                    println!("  WEEKLY: {} | verify_batch=[{}] | sc_probe=[{}] | finding={}", sum.compact_line, step.sc_verify_batch, step.sc_telemetry, step.finding);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_EVOLVE_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "evolve_roll" => match force_roll_alpha_evolve_week(&cfg.workspace) {
            Ok((week_gen, compact)) => {
                println!("DEEP_CALC_EVOLVE_ROLL_OK|week={}|{}", week_gen, compact);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_EVOLVE_ROLL_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        "weekly_digest" => match refresh_weekly_digest_now(&cfg.workspace, None) {
            Ok(sum) => {
                println!("DEEP_CALC_WEEKLY_DIGEST_OK|{}|headline={}|path={}|sae_lib={}", format_weekly_digest_compact(&sum), sum.headline, sum.path, sum.sae_lib_path);
                ExitCode::SUCCESS
            }
            Err(e) => {
                let sum = read_weekly_digest_summary(&cfg.workspace);
                eprintln!("DEEP_CALC_WEEKLY_DIGEST_ERR|{}|file={}|err={}", format_weekly_digest_compact(&sum), WEEKLY_UPDATE_FILE, e);
                ExitCode::from(1)
            }
        },
        "dashboard" => {
            if signal_running_daemon_open_stats() {
                ExitCode::SUCCESS
            } else {
                let rc = run_standalone_stats_dashboard(cfg.clone());
                ExitCode::from(rc as u8)
            }
        }
        "smoke_ui" => match run_stats_ui_smoke(&cfg.workspace) {
            Ok(()) => {
                println!("DEEP_CALC_STATS_UI_SMOKE_OK|workspace={}", cfg.workspace.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_STATS_UI_SMOKE_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        "bot_chat_test" => {
            if verify_bot_chat_assets() {
                println!("SC_BOT_CHAT_TEST_OK|max_convs={}", MAX_OPEN_CONVERSATIONS);
                ExitCode::SUCCESS
            } else {
                eprintln!("SC_BOT_CHAT_TEST_ERR|verify_bot_chat_assets_failed");
                ExitCode::from(1)
            }
        }
        "chat" => {
            let mut store = load_bot_chat_store(&cfg.workspace);
            let conv_idx = if store.conversations.is_empty() {
                match create_conversation(&mut store, Some("CLI Chat")) {
                    Ok(idx) => idx,
                    Err(e) => {
                        eprintln!("SC_BOT_CHAT_ERR|create_conv={}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                store.active_idx.min(store.conversations.len() - 1)
            };
            store.conversations[conv_idx].web_enabled = true;
            let conv_id = store.conversations[conv_idx].id;
            match process_bot_chat_turn(&cfg.workspace, &mut store, conv_idx, &cli.chat_arg) {
                Ok(reply) => {
                    println!(
                        "SC_BOT_CHAT_OK|CONVERSATION_ID={}|OPEN_CONVS={}/{}|WORK_STATUS={}|WEB_SOURCES={}",
                        conv_id,
                        store.conversations.len(),
                        MAX_OPEN_CONVERSATIONS,
                        reply.work_status,
                        reply.web_sources
                    );
                    println!("REPLY: {}", reply.text);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("SC_BOT_CHAT_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "sota_research" => {
            let hw = probe_hardware_adaptive(cfg);
            match run_daily_sota_research(&cfg.workspace, None, now_epoch_secs(), cfg.daily_research_enabled, hw.on_ac_power && !hw.paused_low_battery, true) {
                Ok((sum, _)) => {
                    println!("DEEP_CALC_SOTA_RESEARCH_OK|{}|guidance={}|path={}|sae_lib={}", format_sota_research_compact(&sum), sum.latest_guidance, sum.path, sum.sae_lib_path);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("DEEP_CALC_SOTA_RESEARCH_ERR|{}|{}", SOTA_RESEARCH_LOG_FILE, e);
                    ExitCode::from(1)
                }
            }
        }
        "sota_status" => {
            let sum = read_sota_research_summary(&cfg.workspace);
            println!("DEEP_CALC_SOTA_STATUS_OK|exists={}|{}|guidance={}|path={}|sae_lib={}", sum.exists, format_sota_research_compact(&sum), sum.latest_guidance, sum.path, sum.sae_lib_path);
            ExitCode::SUCCESS
        }
        "daily_chores" => {
            let hw = probe_hardware_adaptive(cfg);
            let allow_ai = hw.on_ac_power && !hw.paused_low_battery;
            let st = stackc_ai::deep_calc::daily_chores::ensure_daily_chores(&cfg.workspace, now_epoch_secs(), allow_ai, false);
            println!("DEEP_CALC_DAILY_CHORES_OK|{}", stackc_ai::deep_calc::daily_chores::format_daily_chores_compact(&st));
            for ch in &st.chores {
                println!("  #{} [{}] {} :: {}", ch.id, ch.category, ch.title, ch.prompt);
            }
            ExitCode::SUCCESS
        }
        "hf_conic_research" => match run_hf_conic_research_step(&cfg.workspace, 24) {
            Ok(sum) => {
                println!("DEEP_CALC_HF_CONIC_OK|{}|guidance={}", format_hf_conic_compact(&sum), sum.guidance);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_HF_CONIC_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        "hf_conic_status" => {
            let sum = read_hf_conic_summary(&cfg.workspace);
            println!("DEEP_CALC_HF_CONIC_STATUS_OK|exists={}|{}|guidance={}", sum.exists, format_hf_conic_compact(&sum), sum.guidance);
            ExitCode::SUCCESS
        }
        "storage_audit" => {
            let (txt_b, bin_b, tot_b) = total_deep_calc_storage_bytes(&cfg.workspace);
            println!(
                "DEEP_CALC_STORAGE_OK|text_bytes={}|bin_bytes={}|total_bytes={}|total_kb={:.1}|budget_kb={:.0}|within_budget={}",
                txt_b,
                bin_b,
                tot_b,
                tot_b as f64 / 1024.0,
                STORAGE_BUDGET_BYTES as f64 / 1024.0,
                tot_b <= STORAGE_BUDGET_BYTES
            );
            ExitCode::SUCCESS
        }
        "codebase_guide" => match refresh_codebase_guide_now(&cfg.workspace, None) {
            Ok(sum) => {
                println!("DEEP_CALC_CODEBASE_GUIDE_OK|{}|headline={}|path={}|sae_lib={}", format_codebase_guide_compact(&sum), sum.headline, sum.path, sum.sae_lib_path);
                ExitCode::SUCCESS
            }
            Err(e) => {
                let sum = read_codebase_guide_summary(&cfg.workspace);
                eprintln!("DEEP_CALC_CODEBASE_GUIDE_ERR|{}|file={}|err={}", format_codebase_guide_compact(&sum), CODEBASE_GUIDE_FILE, e);
                ExitCode::from(1)
            }
        },
        "proof" => {
            let rep = stackc_bot::deep_proof::run_deep_calc_proof(cfg, cur_exe);
            let tag = if rep.passed == rep.total { "OK" } else { "WARN" };
            println!(
                "DEEP_CALC_PROOF_{}|{}|file={}|sae_lib={}",
                tag,
                stackc_bot::deep_proof::format_proof_compact(&rep),
                rep.ledger_path,
                if rep.sae_lib_path.is_empty() { "none" } else { rep.sae_lib_path.as_str() }
            );
            for g in &rep.gates {
                println!("  PROOF_GATE|id={}|pass={}|detail={}", g.id, g.passed, g.detail);
            }
            if rep.passed == rep.total {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "checkpoint_status" => {
            let ckpt = load_checkpoint(&cfg.workspace);
            println!("DEEP_CALC_CHECKPOINT_OK|{}|used_backup={}", format_checkpoint_compact(&ckpt), ckpt.used_backup);
            ExitCode::SUCCESS
        }
        "ensure_autostart" => match ensure_windows_autostart(cur_exe) {
            Ok(ok) => {
                println!("DEEP_CALC_AUTOSTART_OK|registered={}|exe={}", ok, cur_exe.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("DEEP_CALC_AUTOSTART_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        "daemon" => {
            let rc = run_tray_daemon(cfg.clone(), cur_exe.to_path_buf(), cli.cfg_path.clone(), cli.post_update);
            ExitCode::from(rc as u8)
        }
        _ => ExitCode::SUCCESS,
    }
}

fn run_foundry_mem_cmd(cli: &DeepCalcCliArgs, cfg: &DeepCalcConfig) -> Option<ExitCode> {
    let nf = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::read_foundry_summary;
    let nf_run = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::nf_run_foundry_cycle;
    let eg = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_egraph::read_egraph_summary;
    let eg_bench = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_egraph::egraph_benchmark_suite;
    let cm = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_causal_memory::read_causal_memory_summary;
    let cm_con = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::deep_causal_memory::cm_sleep_consolidate;
    match cli.mode.as_str() {
        "egraph" => {
            let s = eg(&cfg.workspace);
            println!("DEEP_CALC_EGRAPH_OK|{}|exists={}", s.compact_line, s.exists);
            Some(ExitCode::SUCCESS)
        }
        "egraph_bench" => {
            let r = eg_bench(&cfg.workspace);
            println!("DEEP_CALC_EGRAPH_BENCH_OK|{}", r.summary);
            Some(ExitCode::SUCCESS)
        }
        "memory" => {
            let s = cm(&cfg.workspace);
            println!("DEEP_CALC_MEMORY_OK|{}|exists={}", s.compact_line, s.exists);
            Some(ExitCode::SUCCESS)
        }
        "memory_consolidate" => {
            let r = cm_con(&cfg.workspace);
            println!("DEEP_CALC_MEMORY_CONSOLIDATE_OK|{}", r.compact_line);
            Some(ExitCode::SUCCESS)
        }
        "foundry" => {
            let s = nf(&cfg.workspace);
            println!("DEEP_CALC_FOUNDRY_OK|{}|exists={}", s.compact_line, s.exists);
            Some(ExitCode::SUCCESS)
        }
        "foundry_bench" => {
            let r = nf_run(&cfg.workspace, false, 12);
            println!("DEEP_CALC_FOUNDRY_BENCH_OK|{}", r.summary);
            Some(ExitCode::SUCCESS)
        }
        "foundry_patch" => {
            let r = stackc_ai::deep_lm_facade::deep_ai_harness::deep_neuro_foundry::nf_run_verified_patch_foundry(&cfg.workspace);
            println!("DEEP_CALC_FOUNDRY_PATCH_OK|{}", r.summary);
            Some(ExitCode::SUCCESS)
        }
        _ => None,
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let cli = parse_deep_calc_args(&raw_args);
    if cli.help {
        attach_parent_console_if_needed();
        print_deep_calc_usage();
        return ExitCode::SUCCESS;
    }

    let cfg = load_config(cli.cfg_path.as_deref());
    stackc_lm::deep_rwkv7_bt2r_runner::ensure_rwkv7_native_hook_registered(&cfg.workspace);
    let cur_exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("sc_top_runs_deep_calc.exe"));

    if cli.mode != "daemon" && cli.mode != "dashboard" {
        attach_parent_console_if_needed();
    }

    if let Some(rc) = run_core_and_campaign_cmd(&cli, &cfg, &cur_exe) {
        return rc;
    }
    if let Some(rc) = run_work_and_pipe_cmd(&cli, &cfg) {
        return rc;
    }
    if let Some(rc) = run_audit_and_brains_cmd(&cli, &cfg) {
        return rc;
    }
    if let Some(rc) = run_foundry_mem_cmd(&cli, &cfg) {
        return rc;
    }
    run_evolve_and_docs_cmd(&cli, &cfg, &cur_exe)
}
