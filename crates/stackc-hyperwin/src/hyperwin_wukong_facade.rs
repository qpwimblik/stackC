//! Thin facade handling Wukong DLSS/TSR-Ultra, Ada OFA v5 Live FrameGen, SFB-J, and AV-Sync CLI flags.
//!
//! Keeps `hyperwin_aaa_v41.rs` and `hyperwin_cli_status.rs` strictly `fan_out <= 10`
//! (`U:arch(scan) = 100/100`), `cycles = 0`, zero `.unwrap()`/`.expect()`.

use std::process::ExitCode;

use crate::hyperwin_av_sync::handle_av_sync_cli_flags;
use crate::hyperwin_core::yield_background_ai_vram;
use crate::hyperwin_dlss_opt::{apply_wukong_rt_optimal_profile, reset_wukong_dlss_to_pure_native};
use crate::hyper_conv_nvenc_direct::NvEncCodec;
use crate::hyperwin_live_fg::LiveFrameGenHandle;
use crate::hyperwin_rec_60hz::{
    audit_ms_screen_recorder_60hz, format_ms_recorder_audit, format_rec_60hz_report,
    format_rec_bench_report, optimize_ms_screen_recorder_60hz, record_wukong_60hz_session,
    run_wukong_rec_60hz_benchmark, WukongRec60HzConfig,
};
use crate::hyperwin_tsr_session::{
    boost_and_pin_wukong_phase_aware, format_wukong_tsr_session_cli, handle_shader_load_cli_flags,
    prepare_wukong_tsr_session,
};
use crate::hyperwin_tsr_ultra::{
    apply_wukong_cinematic_lumen_profile, apply_wukong_tsr_optimal_profile_for_mode,
    format_tsr_ultra_cli_report, guard_wukong_tsr_config_if_drifted,
    run_tsr_ultra_4stage_audit_and_bench,
};
use stackc_lm::deep_sfb_jspace::{format_sfb_jspace_cli_report, run_sfb_jspace_audit_and_bench};

pub fn handle_wukong_and_av_cli_flags(args: &[String]) -> Option<ExitCode> {
    if args.iter().any(|a| a == "--wukong-boost-audit") {
        let s = stackc::wukong_boost_core::self_test_wukong_boost();
        println!("{s}");
        return Some(if s.contains("status=PASS") { ExitCode::SUCCESS } else { ExitCode::FAILURE });
    }
    if args.iter().any(|a| a == "--ark-boost-audit") {
        return Some(match stackc::ark_boost_runtime::run_ark_self_test() {
            Ok(s) => { println!("{s}"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
        });
    }
    if let Some(rc) = handle_av_sync_cli_flags(args) {
        return Some(rc);
    }
    if let Some(rc) = handle_shader_load_cli_flags(args) {
        return Some(rc);
    }
    if args.iter().any(|a| a == "--audit-ms-recorder") {
        let a = audit_ms_screen_recorder_60hz();
        println!("MS_RECORDER_AUDIT|{}", format_ms_recorder_audit(&a));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--optimize-ms-recorder") {
        let r = optimize_ms_screen_recorder_60hz();
        println!(
            "MS_RECORDER_OPT|ok={}/{}|errs_cleared={}|e_mask=0x{:x}|pinned={}|note={}|{}",
            r.applied_ok, r.applied_total, r.errors_cleared, r.e_core_mask, r.pinned_helpers,
            r.note, format_ms_recorder_audit(&r.audit_after)
        );
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--bench-wukong-rec-60hz") {
        let rep = run_wukong_rec_60hz_benchmark();
        println!("{}", format_rec_bench_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--record-wukong-60hz") {
        let mut cfg = WukongRec60HzConfig::default();
        if let Some(c) = args.iter().find_map(|a| a.strip_prefix("--codec=")) {
            cfg.codec = if c.eq_ignore_ascii_case("hevc") { NvEncCodec::Hevc } else { NvEncCodec::Av1 };
        }
        if let Some(v) = args.iter().find_map(|a| a.strip_prefix("--cq=")).and_then(|s| s.parse::<u8>().ok()) {
            cfg.cq = v;
        }
        if let Some(f) = args.iter().find_map(|a| a.strip_prefix("--fps=")).and_then(|s| s.parse::<u32>().ok()) {
            cfg.fps = f.clamp(24, 120);
            cfg.explicit_fps = true;
        }
        if let Some(d) = args.iter().find_map(|a| a.strip_prefix("--duration-s=")).and_then(|s| s.parse::<u64>().ok()) {
            cfg.duration_secs = Some(d);
        }
        if let Some(o) = args.iter().find_map(|a| a.strip_prefix("--out=")) {
            cfg.out_dir = std::path::PathBuf::from(o);
        }
        if args.iter().any(|a| a == "--no-audio") {
            cfg.record_audio = false;
        }
        if args.iter().any(|a| a == "--8bit") {
            cfg.is_10bit = false;
        }
        println!("WUKONG_REC60_STARTING|codec={}|10b={}|cq={}|audio={}|hotkey=Ctrl+Alt+R|out_dir={}",
            cfg.codec.name(), cfg.is_10bit, cfg.cq, cfg.record_audio, cfg.out_dir.display());
        return match record_wukong_60hz_session(&cfg) {
            Ok(rep) => {
                println!("{}", format_rec_60hz_report(&rep));
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("WUKONG_REC60_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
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
    if args.iter().any(|a| a == "--prepare-wukong-tsr-session") {
        let scale = args.iter().find_map(|a| a.strip_prefix("--tsr-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let cap = args.iter().find_map(|a| a.strip_prefix("--base-cap=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let rep = prepare_wukong_tsr_session(scale, cap);
        println!("{}", format_wukong_tsr_session_cli(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--guard-wukong-tsr") {
        let scale = args.iter().find_map(|a| a.strip_prefix("--tsr-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let cap = args.iter().find_map(|a| a.strip_prefix("--base-cap=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(60);
        let yld = yield_background_ai_vram();
        let (audit, repaired) = guard_wukong_tsr_config_if_drifted(scale, cap);
        println!(
            "WUKONG_TSR_GUARD|yield={}|files={}|drifted={}|repaired={}|reasons={}",
            yld,
            audit.files_present,
            audit.drifted,
            repaired,
            if audit.reasons.is_empty() { "none".to_string() } else { audit.reasons.join(",") }
        );
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-wukong-cinematic-lumen") {
        let force_4k30 = args.iter().any(|a| a == "--4k30-hdr");
        let default_scale = 65;
        let default_cap = if force_4k30 { 30 } else { 60 };
        let scale = args.iter().find_map(|a| a.strip_prefix("--tsr-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(default_scale);
        let cap = args.iter().find_map(|a| a.strip_prefix("--base-cap=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(default_cap);
        let yld = yield_background_ai_vram();
        let sum = apply_wukong_cinematic_lumen_profile(scale, cap, force_4k30);
        println!(
            "WUKONG_CINE_LUMEN_APPLY|mode={}|yield={}|ini_ok={}|eng_bak={}|gus_bak={}|ini_note={}|drs_ok={}/{}|saved={}|kit={}",
            if sum.report.plan.hdr_4k30_mode { "4K30_HDR10_CINE_LUMEN" } else { "CINE_AALOW_SW_LUMEN" },
            yld, sum.ini_updated, sum.engine_backup_created, sum.gus_backup_created, sum.ini_note,
            sum.nv.settings_ok, sum.nv.settings_attempted, sum.nv.saved, sum.kit_note
        );
        println!("{}", format_tsr_ultra_cli_report(&sum.report));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-wukong-tsr-optimal" || a == "--apply-wukong-tsr-4k30-hdr") {
        let force_4k30 = args.iter().any(|a| a == "--4k30-hdr" || a == "--apply-wukong-tsr-4k30-hdr");
        let default_scale = if force_4k30 { 65 } else { 60 };
        let default_cap = if force_4k30 { 30 } else { 60 };
        let scale = args.iter().find_map(|a| a.strip_prefix("--tsr-scale=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(default_scale);
        let cap = args.iter().find_map(|a| a.strip_prefix("--base-cap=")).and_then(|s| s.parse::<u32>().ok()).unwrap_or(default_cap);
        let yld = yield_background_ai_vram();
        let sum = apply_wukong_tsr_optimal_profile_for_mode(scale, cap, force_4k30);
        println!(
            "WUKONG_TSR_OPT_APPLY|mode={}|yield={}|ini_ok={}|eng_bak={}|gus_bak={}|ini_note={}|drs_ok={}/{}|saved={}|needs_admin={}|drs_note={}|kit={}",
            if sum.report.plan.hdr_4k30_mode { "4K30_HDR10" } else { "STD" },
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
                let mut last_pin_check = std::time::Instant::now()
                    .checked_sub(std::time::Duration::from_secs(10))
                    .unwrap_or_else(std::time::Instant::now);
                let mut pinned_pid: Option<u32> = None;
                let mut prev_io_bytes: Option<u64> = None;
                let mut last_phase: Option<crate::hyperwin_tsr_session::LoadPhase> = None;
                while h.is_running() {
                    if let Some(lim) = dur_s {
                        if t0.elapsed().as_secs() >= lim { break; }
                    }
                    let dt = last_pin_check.elapsed().as_secs_f32();
                    if dt >= 5.0 {
                        let (wpid, phase, thr, aff_ok) = boost_and_pin_wukong_phase_aware(&mut prev_io_bytes, dt);
                        if wpid != pinned_pid || last_phase != Some(phase) {
                            pinned_pid = wpid;
                            last_phase = Some(phase);
                            if let Some(p) = wpid {
                                println!("WUKONG_TSR_FG_PHASE|pid={}|phase={}|pinned_pcores={}|aff_ok={}", p, phase.label(), thr, aff_ok);
                            }
                        }
                        last_pin_check = std::time::Instant::now();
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
