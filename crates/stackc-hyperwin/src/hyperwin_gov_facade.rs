//! Thin facade boundary decoupling `bin/hyperwin_governor.rs` from internal crate submodules.
//!
//! Keeps `bin/hyperwin_governor.rs` `fan_out <= 10` (`U:arch(scan) = 100/100`), `cycles = 0`,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::process::ExitCode;

pub use crate::hyperwin_cli_status::{handle_v41_cli_flags, print_hyperwin_cli_status};
pub use crate::hyperwin_core::{
    apply_governor_plan, archive_folder_to_ptz, clean_safe_temp_hygiene, save_hyperwin_config,
    scan_safe_temp_hygiene, yield_background_ai_vram, GovernorProfile, HyperWinLocalIndex,
    ProcessClass,
};
use crate::hyperwin_gui_core::{
    export_aaa_gaming_kit, export_cam_encoder_social_kit, export_device_fs_web_kit,
    format_aaa_gaming_cli_report, format_cam_encoder_cli_report, format_creator_web_cli_report,
    format_device_fs_web_cli_report, format_dlss_doctor_cli_report, format_game_compat_cli_report,
    format_hifi_audio_cli_report, format_hypermidi_cli_report, format_hyperspeech_cli_report,
    format_math_compiler_cli_report, format_nv12_multires_cli_report,
    format_portrait_tiktok_cli_report, format_rtx_vsr_cli_report, format_ultra_fps_cli_report,
    format_universal_opt_cli_report, format_video_fps_cli_report, format_video_sync_cli_report,
    hypermidi_export_bridge_kit, run_dlss_upscaling_doctor_and_fix, run_hypermidi_audit_and_bench,
    run_pc_game_compat_audit_and_fix, HyperWinGuiState,
};
pub use crate::hyperwin_net_gpu::{
    apply_dns_server_on_wifi, audit_nvme_and_shader_caches, benchmark_dns_resolvers_pareto,
    clean_browser_crashpads, list_user_gpu_preferences, probe_wifi_and_gateway,
    reset_dns_dhcp_on_wifi, restore_browser_gpu_prefs, route_browsers_to_igpu,
    set_user_gpu_preference, set_wifi_background_scan_enabled, GameBoostGuard, GpuPrefMode,
    WifiNetTelemetry,
};
pub use crate::hyperwin_rtx_vsr::vlc_opt_apply_auto_summary;
pub use crate::hyperwin_security::{
    arm_or_check_canary_watch, block_exe_outbound_firewall, clear_windows_clipboard_now,
    format_hyperdroid_cli_report, format_itsec_cli_report, format_security_shield_cli_report,
    run_full_security_shield_scan, run_hyperdroid_audit_and_optimize,
    run_itsec_demo_vault_verification, run_itsec_suite_audit_and_bench,
    run_netshield_full_cli_report, save_persistence_baseline, trust_current_wifi_network,
};

fn emit_kit_result(ok_tag: &str, err_tag: &str, res: Result<String, String>) -> ExitCode {
    match res {
        Ok(msg) => {
            println!("{}|{}", ok_tag, msg);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{}|{}", err_tag, e);
            ExitCode::FAILURE
        }
    }
}

/// Dispatches CLI audit, benchmark, export, and status flags for `hyperwin_governor.exe`.
pub fn dispatch_governor_cli_subcommands(args: &[String]) -> Option<ExitCode> {
    if args.iter().any(|a| a == "--nv12-25to60-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_nv12_multires_cli_report(&gui.ultra_fps.nv12_multires));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--portrait-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_portrait_tiktok_cli_report(&gui.ultra_fps.portrait_tiktok));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--audio-hifi-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_hifi_audio_cli_report(&gui.hifi_audio));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--audit-speech") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_hyperspeech_cli_report(&gui.speech_suite));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--audit-midi") {
        let rep = run_hypermidi_audit_and_bench();
        println!("{}", format_hypermidi_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-midi-bridge") {
        return Some(emit_kit_result(
            "HYPERMIDI_BRIDGE_OK",
            "HYPERMIDI_BRIDGE_ERR",
            hypermidi_export_bridge_kit(),
        ));
    }
    if args.iter().any(|a| a == "--universal-opt-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_universal_opt_cli_report(&gui.universal_opt));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--creator-web-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_creator_web_cli_report(&gui.creator_web));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--math-compiler-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_math_compiler_cli_report(&gui.math_compiler));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--aaa-gaming-bench" || a == "--nextgen-3d-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_aaa_gaming_cli_report(&gui.aaa_gaming));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-aaa-kit") {
        return Some(emit_kit_result(
            "HYPERWIN_AAA_KIT_OK",
            "HYPERWIN_AAA_KIT_ERR",
            export_aaa_gaming_kit(),
        ));
    }
    if args.iter().any(|a| a == "--fix-dlss") {
        let rep = run_dlss_upscaling_doctor_and_fix(true);
        println!("{}", format_dlss_doctor_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--game-compat-audit" || a == "--apply-game-compat") {
        let apply = args.iter().any(|a| a == "--apply-game-compat");
        let rep = run_pc_game_compat_audit_and_fix(apply);
        println!("{}", format_game_compat_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--security-audit") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_security_shield_cli_report(&gui.security));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--netshield-audit") {
        println!("{}", run_netshield_full_cli_report());
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--itsec-audit") {
        let rep = run_itsec_suite_audit_and_bench();
        println!("{}", format_itsec_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--itsec-demo-vault") {
        return Some(match run_itsec_demo_vault_verification() {
            Ok(msg) => {
                println!("{}", msg);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("HYPERWIN_ITSEC_ERR|{}", e);
                ExitCode::FAILURE
            }
        });
    }
    if args.iter().any(|a| a == "--hyperdroid" || a == "--hyperdroid-apply") {
        let apply = args.iter().any(|a| a == "--hyperdroid-apply");
        let rep = run_hyperdroid_audit_and_optimize(apply);
        println!("{}", format_hyperdroid_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--cam-encoder-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_cam_encoder_cli_report(&gui.cam_encoder));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-studio-kit") {
        return Some(emit_kit_result(
            "HYPERWIN_STUDIO_KIT_OK",
            "HYPERWIN_STUDIO_KIT_ERR",
            export_cam_encoder_social_kit(),
        ));
    }
    if args.iter().any(|a| a == "--device-fs-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_device_fs_web_cli_report(&gui.dev_fs_web));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-device-fs-kit") {
        return Some(emit_kit_result(
            "HYPERWIN_DEVFS_KIT_OK",
            "HYPERWIN_DEVFS_KIT_ERR",
            export_device_fs_web_kit(),
        ));
    }
    if args.iter().any(|a| a == "--ultra-fps-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_ultra_fps_cli_report(&gui.ultra_fps));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--video-sync-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_video_sync_cli_report(&gui.video_sync));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--video-fps-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_video_fps_cli_report(&gui.video_fps));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--rtx-vsr") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_rtx_vsr_cli_report(&gui.rtx_vsr));
        return Some(ExitCode::SUCCESS);
    }
    if let Some(rc) = handle_v41_cli_flags(args) {
        return Some(rc);
    }
    if args.iter().any(|a| a == "--status" || a == "--apply-once") {
        let dry = args.iter().any(|a| a == "--dry-run");
        return Some(print_hyperwin_cli_status(args.iter().any(|a| a == "--apply-once") && !dry));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_dispatch_empty_args_returns_none() {
        assert!(dispatch_governor_cli_subcommands(&[]).is_none());
    }
}
