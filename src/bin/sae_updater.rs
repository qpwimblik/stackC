#![cfg_attr(windows, windows_subsystem = "windows")]
//! sae_updater.exe — Offline Auto-Updater & Win32 System Tray Companion for SAE/SAI
//! Automatically updates both SAE runner binaries (`sae_runner.exe`, `sae_runner_front_end.exe`,
//! `sc_top_runs.exe`, and `sae_updater.exe`) and all games & demos (`games/*.sai`, `examples/*.sai`)
//! whenever new versions appear in the linked workspace. Zero network access.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use stackc::daemon_common::attach_parent_console_if_needed;
use stackc::sae_library_ui::{
    run_library_smoke_test, run_standalone_library, verify_library_ui_assets,
};
use stackc::sae_updater::{
    check_pending_updates, clear_deleted_apps, delete_sae_program, is_daemon_running,
    load_config, read_status_summary, request_daemon_stop, sync_all, unmark_app_deleted,
};
use stackc::sae_updater_tray::{
    is_updater_tray_active, run_sae_tray_daemon, signal_running_daemon_open_ui,
    verify_updater_tray_assets,
};

fn print_sae_updater_usage() {
    println!("sae_updater — Consolidated SAE Library Front-End & Offline Auto-Updater");
    println!("Usage:");
    println!("  sae_updater.exe                                   Open SAE Library & Auto-Updater UI");
    println!("  sae_updater.exe --open | --library [--lib-dir <d>] Open Library UI (focus tray if running)");
    println!("  sae_updater.exe --daemon [--open-ui] [--post-update] [--config <path>]");
    println!("  sae_updater.exe --sync-now | --once [--no-self-update] [--config <path>]");
    println!("  sae_updater.exe --status [--config <path>]");
    println!("  sae_updater.exe --check [--config <path>]");
    println!("  sae_updater.exe --smoke-test [--lib-dir <dir>]");
    println!("  sae_updater.exe --delete <slug> [--lib-dir <dir>]");
    println!("  sae_updater.exe --restore-deleted [slug|all] [--lib-dir <dir>]");
    println!("  sae_updater.exe --stop-daemon [--config <path>]");
    println!("  sae_updater.exe --self-check");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        attach_parent_console_if_needed();
        print_sae_updater_usage();
        return ExitCode::SUCCESS;
    }

    let mut mode = "open".to_string();
    let mut post_update = false;
    let mut no_self_update = false;
    let mut open_ui = false;
    let mut cfg_path: Option<PathBuf> = None;
    let mut lib_dir_override: Option<PathBuf> = None;
    let mut profile = "balanced".to_string();
    let mut delete_target = String::new();
    let mut restore_target = "all".to_string();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--daemon" | "--tray" => mode = "daemon".into(),
            "--open" | "--library" => mode = "open".into(),
            "--open-ui" => open_ui = true,
            "--post-update" => post_update = true,
            "--no-self-update" => no_self_update = true,
            "--sync-now" | "--once" => mode = "sync_now".into(),
            "--status" => mode = "status".into(),
            "--check" | "--check-update" => mode = "check".into(),
            "--stop-daemon" => mode = "stop".into(),
            "--smoke-test" => mode = "smoke_test".into(),
            "--self-check" => mode = "self_check".into(),
            "--budget" => profile = "budget".into(),
            "--balanced" => profile = "balanced".into(),
            "--high" => profile = "high".into(),
            "--delete" if i + 1 < args.len() => {
                i += 1;
                mode = "delete".into();
                delete_target = args[i].clone();
            }
            "--restore-deleted" => {
                mode = "restore_deleted".into();
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    i += 1;
                    restore_target = args[i].clone();
                } else {
                    restore_target = "all".into();
                }
            }
            "--lib-dir" if i + 1 < args.len() => {
                i += 1;
                lib_dir_override = Some(PathBuf::from(&args[i]));
            }
            "--config" if i + 1 < args.len() => {
                i += 1;
                cfg_path = Some(PathBuf::from(&args[i]));
            }
            _ => {}
        }
        i += 1;
    }

    if mode != "daemon" && mode != "open" {
        attach_parent_console_if_needed();
    }

    if mode == "self_check" {
        let tray_ok = verify_updater_tray_assets();
        let ui_ok = verify_library_ui_assets();
        println!(
            "SAE_UPDATER_SELF_CHECK_OK|offline_only=true|tray_ok={}|ui_ok={}",
            tray_ok, ui_ok
        );
        return if tray_ok && ui_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    let mut cfg = load_config(cfg_path.as_deref());
    if let Some(ref lib_ovr) = lib_dir_override {
        cfg.sae_lib_dir = lib_ovr.clone();
    }

    match mode.as_str() {
        "open" => {
            if lib_dir_override.is_none() && is_daemon_running() && signal_running_daemon_open_ui()
            {
                return ExitCode::SUCCESS;
            }
            if lib_dir_override.is_some() || is_daemon_running() {
                let rc = run_standalone_library(cfg, &profile);
                return ExitCode::from(rc as u8);
            }
            match run_sae_tray_daemon(cfg, false, cfg_path, true) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("SAE_UPDATER_DAEMON_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "smoke_test" => match run_library_smoke_test(&cfg.sae_lib_dir, &cfg.workspace) {
            Ok(()) => {
                println!("SAE FRONT END SMOKE TEST OK");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("SAE FRONT END SMOKE FAIL: {}", e);
                ExitCode::from(1)
            }
        },
        "delete" => {
            let p = PathBuf::from(&delete_target);
            let target_sae = if delete_target.to_ascii_lowercase().ends_with(".sae") && p.is_file() {
                p
            } else {
                let stem = delete_target
                    .strip_suffix(".sae")
                    .or_else(|| delete_target.strip_suffix(".SAE"))
                    .unwrap_or(&delete_target);
                cfg.sae_lib_dir.join(format!("{}.sae", stem))
            };
            match delete_sae_program(&cfg.sae_lib_dir, &target_sae) {
                Ok(stem) => {
                    println!(
                        "SAE_UPDATER_DELETE_OK|slug={}|sae_lib={}|excluded=true",
                        stem,
                        cfg.sae_lib_dir.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("SAE_UPDATER_DELETE_ERR|{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "restore_deleted" => {
            let clean = restore_target.trim();
            if clean.is_empty() || clean.eq_ignore_ascii_case("all") {
                match clear_deleted_apps(&cfg.sae_lib_dir) {
                    Ok(n) => {
                        println!(
                            "SAE_UPDATER_RESTORE_OK|scope=all|restored_count={}|sae_lib={}",
                            n,
                            cfg.sae_lib_dir.display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("SAE_UPDATER_RESTORE_ERR|{}", e);
                        ExitCode::from(1)
                    }
                }
            } else {
                let stem = clean
                    .strip_suffix(".sae")
                    .or_else(|| clean.strip_suffix(".SAE"))
                    .unwrap_or(clean);
                match unmark_app_deleted(&cfg.sae_lib_dir, stem) {
                    Ok(()) => {
                        println!(
                            "SAE_UPDATER_RESTORE_OK|scope=slug|slug={}|sae_lib={}",
                            stem,
                            cfg.sae_lib_dir.display()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("SAE_UPDATER_RESTORE_ERR|{}", e);
                        ExitCode::from(1)
                    }
                }
            }
        }
        "daemon" => match run_sae_tray_daemon(cfg, post_update, cfg_path, open_ui) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("SAE_UPDATER_DAEMON_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        "sync_now" => {
            let sum = sync_all(&cfg, true, !no_self_update, false);
            println!(
                "SAE_UPDATER_SYNC_NOW|runners={}/{}|runners_updated={}|apps={}/{}|apps_updated={}|self_update_available={}|offline_only={}|errors={}|elapsed_ms={:.1}",
                sum.runners_ready,
                sum.runners_total,
                sum.runners_updated,
                sum.apps_ready,
                sum.apps_total,
                sum.apps_updated,
                sum.self_update_available,
                cfg.offline_only,
                sum.errors.len(),
                sum.elapsed_ms
            );
            for item in &sum.updated_items {
                println!("  UPDATED: {}", item);
            }
            for err in &sum.errors {
                eprintln!("  ERR: {}", err);
            }
            if sum.errors.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "check" => {
            let (pr, pa, details) = check_pending_updates(&cfg);
            println!(
                "SAE_UPDATER_CHECK|pending_runners={}|pending_apps={}|offline_only={}|workspace={}|sae_lib={}",
                pr,
                pa,
                cfg.offline_only,
                cfg.workspace.display(),
                cfg.sae_lib_dir.display()
            );
            for d in details {
                println!("  PENDING: {}", d);
            }
            ExitCode::SUCCESS
        }
        "status" => {
            let running = is_daemon_running();
            let tray = is_updater_tray_active(&cfg.install_dir);
            let snap = read_status_summary(&cfg);
            let (pr, pa, _) = check_pending_updates(&cfg);
            println!(
                "SAE_UPDATER_STATUS|daemon={}|tray={}|offline_only={}|pending_runners={}|pending_apps={}|tracked_runners={}|tracked_apps={}|age_s={}",
                if running { "RUNNING" } else { "STOPPED" },
                if tray { "ACTIVE" } else { "INACTIVE" },
                cfg.offline_only,
                pr,
                pa,
                snap.tracked_runners,
                snap.tracked_apps,
                snap.age_secs
            );
            println!("  install_dir={}", cfg.install_dir.display());
            println!("  workspace={}", cfg.workspace.display());
            println!("  sae_lib={}", cfg.sae_lib_dir.display());
            if snap.exists {
                println!("  last_sync={}", snap.last_line);
            }
            ExitCode::SUCCESS
        }
        "stop" => match request_daemon_stop(&cfg.install_dir) {
            Ok(()) => {
                for _ in 0..25 {
                    if !is_daemon_running() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(200));
                }
                println!(
                    "SAE_UPDATER_STOP_OK|daemon_still_running={}",
                    is_daemon_running()
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("SAE_UPDATER_STOP_ERR|{}", e);
                ExitCode::from(1)
            }
        },
        _ => ExitCode::SUCCESS,
    }
}
