//! Thin facade handling Wukong DLSS/TSR-Ultra, Ada OFA v5 Live FrameGen, SFB-J, and AV-Sync CLI flags.
//!
//! Keeps `hyperwin_aaa_v41.rs` and `hyperwin_cli_status.rs` strictly `fan_out <= 10`
//! (`U:arch(scan) = 100/100`), `cycles = 0`, zero `.unwrap()`/`.expect()`.

use std::process::ExitCode;

use crate::hyperwin_av_sync::handle_av_sync_cli_flags;
use crate::hyperwin_core::yield_background_ai_vram;
use crate::hyperwin_dlss_opt::{apply_wukong_rt_optimal_profile, reset_wukong_dlss_to_pure_native};
use crate::hyperwin_live_fg::LiveFrameGenHandle;
use crate::hyperwin_tsr_ultra::{
    apply_wukong_tsr_optimal_profile, format_tsr_ultra_cli_report,
    run_tsr_ultra_4stage_audit_and_bench,
};
use stackc_lm::deep_sfb_jspace::{format_sfb_jspace_cli_report, run_sfb_jspace_audit_and_bench};

pub fn handle_wukong_and_av_cli_flags(args: &[String]) -> Option<ExitCode> {
    if let Some(rc) = handle_av_sync_cli_flags(args) {
        return Some(rc);
    }
    if args.iter().any(|a| a == "--sfb-j-bench") {
        let ws = std::env::current_dir().unwrap_or_default();
        let rep = run_sfb_jspace_audit_and_bench(&ws);
        println!("HYPERWIN_SFB_JSPACE|{}", format_sfb_jspace_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--tsr-ultra-bench") {
        let rep = run_tsr_ultra_4stage_audit_and_bench();
        println!("{}", format_tsr_ultra_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-wukong-tsr-optimal") {
        let scale = args.iter().find_map(|a| a.strip_prefix("--tsr-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let cap = args.iter().find_map(|a| a.strip_prefix("--base-cap=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let yld = yield_background_ai_vram();
        let sum = apply_wukong_tsr_optimal_profile(scale, cap);
        println!(
            "WUKONG_TSR_OPT_APPLY|yield={}|ini_ok={}|eng_bak={}|gus_bak={}|ini_note={}|drs_ok={}/{}|saved={}|needs_admin={}|drs_note={}|kit={}",
            yld, sum.ini_updated, sum.engine_backup_created, sum.gus_backup_created, sum.ini_note,
            sum.nv.settings_ok, sum.nv.settings_attempted, sum.nv.saved, sum.nv.needs_admin, sum.nv.note, sum.kit_note
        );
        let a = &sum.app_audit;
        println!(
            "WUKONG_DRS_READBACK|loaded={}|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|frl_v3={:?}|vsync={:?}|pstate={:?}|rbar={:?}|aniso={:?}|neg_lod={:?}|err={}",
            a.nvapi_loaded, a.sr_override, a.sr_preset, a.rr_override, a.rr_preset, a.fg_override,
            a.frl_v3, a.vsync_mode, a.power_mgmt_mode, a.rbar_enable, a.aniso_level, a.neg_lod_bias_clamp, a.err_msg
        );
        let b = &sum.base_audit;
        println!(
            "BASE_DRS_ISOLATION|pstate={:?}|vsync={:?}|rbar={:?}|err={}",
            b.power_mgmt_mode, b.vsync_mode, b.rbar_enable, b.err_msg
        );
        println!("{}", format_tsr_ultra_cli_report(&sum.report));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--start-wukong-tsr-fg") {
        let mult = args.iter().find_map(|a| a.strip_prefix("--mult=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(2);
        let dur_s = args.iter().find_map(|a| a.strip_prefix("--duration-s=")).and_then(|s| s.parse::<u64>().ok());
        return match LiveFrameGenHandle::start(mult) {
            Ok(mut h) => {
                h.set_tsr_s3_enhance(true);
                println!("WUKONG_TSR_FG_STARTED|mult={}|s3_enhance=true|hotkey=Ctrl+Alt+F", mult);
                let t0 = std::time::Instant::now();
                while h.is_running() {
                    if let Some(lim) = dur_s {
                        if t0.elapsed().as_secs() >= lim { break; }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                let st = h.stats_snapshot();
                h.stop();
                println!(
                    "WUKONG_TSR_FG_STOPPED|dxgi={}|src_fps={:.1}|out_fps={:.1}|ofa_us={}|warp_us={}|cuts={}|note={}",
                    st.dxgi_dup_ok, st.unique_src_fps_x10 as f32 * 0.1, st.output_fps_x10 as f32 * 0.1,
                    st.last_ofa_us, st.last_warp_us, st.cut_fallbacks, st.status_note
                );
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("WUKONG_TSR_FG_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--reset-wukong-dlss-clean") {
        let (base_rep, app_rep, app_a, base_a) = reset_wukong_dlss_to_pure_native();
        println!(
            "WUKONG_DLSS_RESET|base_ok={}/{}|base_saved={}|base_note={}|app_ok={}/{}|app_saved={}|app_note={}",
            base_rep.settings_ok, base_rep.settings_attempted, base_rep.saved, base_rep.note,
            app_rep.settings_ok, app_rep.settings_attempted, app_rep.saved, app_rep.note
        );
        println!(
            "WUKONG_DRS_READBACK|loaded={}|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|frl_v3={:?}|vsync={:?}|pstate={:?}|rbar={:?}|aniso={:?}|neg_lod={:?}|err={}",
            app_a.nvapi_loaded, app_a.sr_override, app_a.sr_preset, app_a.rr_override, app_a.rr_preset,
            app_a.fg_override, app_a.sr_mode, app_a.sr_scaling_ratio, app_a.frl_v3, app_a.vsync_mode,
            app_a.power_mgmt_mode, app_a.rbar_enable, app_a.aniso_level, app_a.neg_lod_bias_clamp, app_a.err_msg
        );
        println!(
            "BASE_DRS_ISOLATION|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|pstate={:?}|vsync={:?}|rbar={:?}|err={}",
            base_a.sr_override, base_a.sr_preset, base_a.rr_override, base_a.rr_preset, base_a.fg_override,
            base_a.sr_mode, base_a.sr_scaling_ratio, base_a.power_mgmt_mode, base_a.vsync_mode, base_a.rbar_enable, base_a.err_msg
        );
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-wukong-rt-optimal") {
        let scale = args.iter().find_map(|a| a.strip_prefix("--dlss-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(67);
        let yld = yield_background_ai_vram();
        let (nv, app_a, base_a, kit) = apply_wukong_rt_optimal_profile(scale);
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "WUKONG_RT_OPT_APPLY|yield={}|scope={}|ok={}/{}|saved={}|needs_admin={}|note={}|kit={}",
            yld, nv.target_scope, nv.settings_ok, nv.settings_attempted, nv.saved, nv.needs_admin, nv.note, kit_msg
        );
        println!(
            "WUKONG_DRS_READBACK|loaded={}|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|frl_v3={:?}|vsync={:?}|pstate={:?}|rbar={:?}|aniso={:?}|neg_lod={:?}|err={}",
            app_a.nvapi_loaded, app_a.sr_override, app_a.sr_preset, app_a.rr_override, app_a.rr_preset,
            app_a.fg_override, app_a.sr_mode, app_a.sr_scaling_ratio, app_a.frl_v3, app_a.vsync_mode,
            app_a.power_mgmt_mode, app_a.rbar_enable, app_a.aniso_level, app_a.neg_lod_bias_clamp, app_a.err_msg
        );
        println!(
            "BASE_DRS_ISOLATION|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|pstate={:?}|vsync={:?}|rbar={:?}|err={}",
            base_a.sr_override, base_a.sr_preset, base_a.rr_override, base_a.rr_preset, base_a.fg_override,
            base_a.sr_mode, base_a.sr_scaling_ratio, base_a.power_mgmt_mode, base_a.vsync_mode, base_a.rbar_enable, base_a.err_msg
        );
        return Some(ExitCode::SUCCESS);
    }
    None
}
