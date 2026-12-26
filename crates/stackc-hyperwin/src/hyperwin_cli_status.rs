//! HyperWin Governor CLI `--status` / `--apply-once` Snapshot Printer.
//!
//! Extracted from `bin/hyperwin_governor.rs` to keep the binary entrypoint modular
//! and well below the monolith LOC threshold.

use std::process::ExitCode;

use stackc::deep_lm_infer_opt::format_deep_lm_infer_opt_cli;
use stackc::hf_game_ultra_engine::{format_game_ultra_cli_report, run_game_ultra_engine_bench};
use crate::hyperwin_aaa_v41::{
    apply_aaa_render_4stage_optimizations, apply_dlss_4stage_optimizations,
    apply_fg_4stage_optimizations, apply_rt_aaa_optimizations, apply_wukong_rt_optimal_profile,
    apply_wukong_tsr_optimal_profile, export_aaa_render_ultra_kit, export_aaa_v41_kit,
    export_dlss_ultra_kit, export_fg_ultra_kit, export_rt_aaa_kit,
    format_aaa_render_4stage_cli_report, format_aaa_v41_cli_report, format_dlss_4stage_cli_report,
    format_fg_4stage_cli_report, format_rt_aaa_cli_report, format_tsr_ultra_cli_report,
    reset_wukong_dlss_to_pure_native, run_aaa_render_4stage_audit_and_bench,
    run_aaa_v41_ultra_audit_and_bench, run_dlss_4stage_audit_and_bench,
    run_fg_4stage_audit_and_bench, run_rt_aaa_4stage_audit_and_bench,
    run_tsr_ultra_4stage_audit_and_bench,
};
use crate::hyperwin_core::{apply_governor_plan, yield_background_ai_vram, GovernorProfile};
use crate::hyperwin_gui_core::HyperWinGuiState;
use crate::hyperwin_net_gpu::{benchmark_dns_resolvers_pareto, set_wifi_background_scan_enabled, GpuPrefMode};
use crate::hyperwin_render_stats::{enable_win11_windowed_vrr_global, pin_audiodg_to_pcores};
use crate::hyperwin_av_sync::handle_av_sync_cli_flags;
use crate::hyperwin_rtx_vsr::{
    apply_dual_browser_vsr_split, export_stream4k60_kit, format_stream4k60_cli_report,
    run_stream4k60_audit_and_bench,
};
use stackc::ptz_parallel_rans::{format_parallel_rans_cli_report, run_parallel_rans_bench};

pub fn handle_v41_cli_flags(args: &[String]) -> Option<ExitCode> {
    if let Some(rc) = handle_av_sync_cli_flags(args) {
        return Some(rc);
    }
    if args.iter().any(|a| a == "--rt-aaa-bench") {
        let rep = run_rt_aaa_4stage_audit_and_bench();
        println!("{}", format_rt_aaa_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--fg-ultra-bench") {
        let rep = run_fg_4stage_audit_and_bench();
        println!("{}", format_fg_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-fg-kit") {
        return match export_fg_ultra_kit() {
            Ok(msg) => {
                println!("HYPERWIN_FG_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_FG_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--apply-fg-ultra") {
        let cap_opt = args
            .iter()
            .find_map(|a| a.strip_prefix("--fg-cap="))
            .and_then(|s| s.parse::<u32>().ok());
        let exe_opt = args.iter().find_map(|a| a.strip_prefix("--fg-exe="));
        let yld = yield_background_ai_vram();
        let (nv, kit) = apply_fg_4stage_optimizations(cap_opt, exe_opt);
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "HYPERWIN_FG_APPLY|yield={}|scope={}|ok={}/{}|saved={}|needs_admin={}|note={}|kit={}",
            yld,
            nv.target_scope,
            nv.settings_ok,
            nv.settings_attempted,
            nv.saved,
            nv.needs_admin,
            nv.note,
            kit_msg
        );
        let rep = run_fg_4stage_audit_and_bench();
        println!("{}", format_fg_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--aaa-render-bench") {
        let rep = run_aaa_render_4stage_audit_and_bench();
        println!("{}", format_aaa_render_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-aaa-render-kit") {
        return match export_aaa_render_ultra_kit() {
            Ok(msg) => {
                println!("HYPERWIN_AAA_RENDER_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_AAA_RENDER_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--apply-aaa-render-ultra") {
        let yld = yield_background_ai_vram();
        let vrr = enable_win11_windowed_vrr_global().unwrap_or_else(|e| e);
        let (sc_saved, sc_note, pso_files, kit) = apply_aaa_render_4stage_optimizations();
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "HYPERWIN_AAA_RENDER_APPLY|yield={}|vrr={}|shader_cache_saved={}|note={}|pso_prewarmed={}|kit={}",
            yld, vrr, sc_saved, sc_note, pso_files, kit_msg
        );
        let rep = run_aaa_render_4stage_audit_and_bench();
        println!("{}", format_aaa_render_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--dlss-opt-bench") {
        let rep = run_dlss_4stage_audit_and_bench();
        println!("{}", format_dlss_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-dlss-kit") {
        return match export_dlss_ultra_kit() {
            Ok(msg) => {
                println!("HYPERWIN_DLSS_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_DLSS_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--tsr-ultra-bench") {
        let rep = run_tsr_ultra_4stage_audit_and_bench();
        println!("{}", format_tsr_ultra_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-wukong-tsr-optimal") {
        let scale = args
            .iter()
            .find_map(|a| a.strip_prefix("--tsr-scale="))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(60);
        let cap = args
            .iter()
            .find_map(|a| a.strip_prefix("--base-cap="))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(60);
        let yld = yield_background_ai_vram();
        let sum = apply_wukong_tsr_optimal_profile(scale, cap);
        println!(
            "WUKONG_TSR_OPT_APPLY|yield={}|ini_ok={}|eng_bak={}|gus_bak={}|ini_note={}|drs_ok={}/{}|saved={}|needs_admin={}|drs_note={}|kit={}",
            yld,
            sum.ini_updated,
            sum.engine_backup_created,
            sum.gus_backup_created,
            sum.ini_note,
            sum.nv.settings_ok,
            sum.nv.settings_attempted,
            sum.nv.saved,
            sum.nv.needs_admin,
            sum.nv.note,
            sum.kit_note
        );
        let a = &sum.app_audit;
        println!(
            "WUKONG_DRS_READBACK|loaded={}|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|frl_v3={:?}|vsync={:?}|pstate={:?}|rbar={:?}|aniso={:?}|neg_lod={:?}|err={}",
            a.nvapi_loaded, a.sr_override, a.sr_preset, a.rr_override, a.rr_preset,
            a.fg_override, a.frl_v3, a.vsync_mode, a.power_mgmt_mode, a.rbar_enable,
            a.aniso_level, a.neg_lod_bias_clamp, a.err_msg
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
        let mult = args
            .iter()
            .find_map(|a| a.strip_prefix("--mult="))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(2);
        let dur_s = args
            .iter()
            .find_map(|a| a.strip_prefix("--duration-s="))
            .and_then(|s| s.parse::<u64>().ok());
        match crate::hyperwin_live_fg::LiveFrameGenHandle::start(mult) {
            Ok(mut h) => {
                h.set_tsr_s3_enhance(true);
                println!("WUKONG_TSR_FG_STARTED|mult={}|s3_enhance=true|hotkey=Ctrl+Alt+F", mult);
                let t0 = std::time::Instant::now();
                while h.is_running() {
                    if let Some(lim) = dur_s {
                        if t0.elapsed().as_secs() >= lim {
                            break;
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                let st = h.stats_snapshot();
                h.stop();
                println!(
                    "WUKONG_TSR_FG_STOPPED|dxgi={}|src_fps={:.1}|out_fps={:.1}|ofa_us={}|warp_us={}|cuts={}|note={}",
                    st.dxgi_dup_ok, st.unique_src_fps_x10 as f32 * 0.1,
                    st.output_fps_x10 as f32 * 0.1, st.last_ofa_us, st.last_warp_us,
                    st.cut_fallbacks, st.status_note
                );
                return Some(ExitCode::SUCCESS);
            }
            Err(e) => {
                eprintln!("WUKONG_TSR_FG_ERR|{}", e);
                return Some(ExitCode::FAILURE);
            }
        }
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
        let scale = args
            .iter()
            .find_map(|a| a.strip_prefix("--dlss-scale="))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(67);
        let yld = yield_background_ai_vram();
        let (nv, app_a, base_a, kit) = apply_wukong_rt_optimal_profile(scale);
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "WUKONG_RT_OPT_APPLY|yield={}|scope={}|ok={}/{}|saved={}|needs_admin={}|note={}|kit={}",
            yld,
            nv.target_scope,
            nv.settings_ok,
            nv.settings_attempted,
            nv.saved,
            nv.needs_admin,
            nv.note,
            kit_msg
        );
        println!(
            "WUKONG_DRS_READBACK|loaded={}|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|frl_v3={:?}|vsync={:?}|pstate={:?}|rbar={:?}|aniso={:?}|neg_lod={:?}|err={}",
            app_a.nvapi_loaded,
            app_a.sr_override,
            app_a.sr_preset,
            app_a.rr_override,
            app_a.rr_preset,
            app_a.fg_override,
            app_a.sr_mode,
            app_a.sr_scaling_ratio,
            app_a.frl_v3,
            app_a.vsync_mode,
            app_a.power_mgmt_mode,
            app_a.rbar_enable,
            app_a.aniso_level,
            app_a.neg_lod_bias_clamp,
            app_a.err_msg
        );
        println!(
            "BASE_DRS_ISOLATION|sr_ovr={:?}|sr_preset={:?}|rr_ovr={:?}|rr_preset={:?}|fg_ovr={:?}|sr_mode={:?}|sr_ratio={:?}|pstate={:?}|vsync={:?}|rbar={:?}|err={}",
            base_a.sr_override, base_a.sr_preset, base_a.rr_override, base_a.rr_preset, base_a.fg_override,
            base_a.sr_mode, base_a.sr_scaling_ratio, base_a.power_mgmt_mode, base_a.vsync_mode, base_a.rbar_enable, base_a.err_msg
        );
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-dlss-opt") {
        let scale_opt = args
            .iter()
            .find_map(|a| a.strip_prefix("--dlss-scale="))
            .and_then(|s| s.parse::<u32>().ok());
        let yld = yield_background_ai_vram();
        let (nv, kit) = apply_dlss_4stage_optimizations(scale_opt, None);
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "HYPERWIN_DLSS_APPLY|yield={}|scope={}|ok={}/{}|saved={}|needs_admin={}|note={}|kit={}",
            yld, nv.target_scope, nv.settings_ok, nv.settings_attempted, nv.saved, nv.needs_admin, nv.note, kit_msg
        );
        let rep = run_dlss_4stage_audit_and_bench();
        println!("{}", format_dlss_4stage_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-rt-aaa-kit") {
        return match export_rt_aaa_kit() {
            Ok(msg) => {
                println!("HYPERWIN_RT_AAA_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_RT_AAA_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--apply-rt-aaa") {
        let yld = yield_background_ai_vram();
        let (nv, kit) = apply_rt_aaa_optimizations(false);
        let kit_msg = kit.unwrap_or_else(|e| format!("err={e}"));
        println!(
            "HYPERWIN_RT_AAA_APPLY|yield={}|scope={}|ok={}/{}|saved={}|needs_admin={}|note={}|kit={}",
            yld, nv.target_scope, nv.settings_ok, nv.settings_attempted, nv.saved, nv.needs_admin, nv.note, kit_msg
        );
        let rep = run_rt_aaa_4stage_audit_and_bench();
        println!("{}", format_rt_aaa_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--aaa-v41-bench") {
        let rep = run_aaa_v41_ultra_audit_and_bench();
        println!("{}", format_aaa_v41_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-aaa-v41-kit") {
        return match export_aaa_v41_kit() {
            Ok(msg) => {
                println!("HYPERWIN_AAA_V41_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_AAA_V41_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--game-ultra-bench") {
        let rep = run_game_ultra_engine_bench();
        println!("{}", format_game_ultra_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--rans32-bench") {
        let rep = run_parallel_rans_bench();
        println!("{}", format_parallel_rans_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--stream4k60-bench") {
        let gui = HyperWinGuiState::new(true);
        println!("{}", format_stream4k60_cli_report(&gui.stream4k60));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--export-stream4k60-kit") {
        return match export_stream4k60_kit() {
            Ok(msg) => {
                println!("HYPERWIN_STREAM4K60_KIT_OK|{}", msg);
                Some(ExitCode::SUCCESS)
            }
            Err(e) => {
                eprintln!("HYPERWIN_STREAM4K60_KIT_ERR|{}", e);
                Some(ExitCode::FAILURE)
            }
        };
    }
    if args.iter().any(|a| a == "--apply-stream4k60-lock") {
        let mut gui = HyperWinGuiState::new(true);
        let yld = yield_background_ai_vram();
        let vrr = enable_win11_windowed_vrr_global().unwrap_or_else(|e| e);
        let _ = set_wifi_background_scan_enabled(false);
        let aud = pin_audiodg_to_pcores(gui.report.p_core_mask as u64);
        apply_governor_plan(&mut gui.report, true);
        let kit = export_stream4k60_kit().unwrap_or_else(|e| e);
        let rep = run_stream4k60_audit_and_bench(
            gui.display_audit.current_hz, true, gui.display_audit.hags_enabled,
            gui.ultra_fps.dxgi_dup.wgc_shared_ok, gui.deep_gpu.temp_c,
            gui.report.hw.gpu.nvidia_vram_total_mb.saturating_sub(gui.thermal_forecast.vram_used_mb),
            gui.universal_opt.sys_opt.bar1_used_mb, gui.universal_opt.sys_opt.bar1_total_mb, gui.wifi.gateway_jitter_ms as f32,
        );
        println!("STREAM4K60_LOCK_APPLIED|yield={}|vrr={}|audio={}|kit={}", yld, vrr, aud, kit);
        println!("{}", format_stream4k60_cli_report(&rep));
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--apply-dual-vsr-split") {
        let msg = apply_dual_browser_vsr_split(&[]);
        println!("DUAL_VSR_SPLIT_OK|{}", msg);
        return Some(ExitCode::SUCCESS);
    }
    if args.iter().any(|a| a == "--deep-ai-opt") {
        println!("{}", format_deep_lm_infer_opt_cli(0));
        return Some(ExitCode::SUCCESS);
    }
    None
}

pub fn print_hyperwin_cli_status(apply_now: bool) -> ExitCode {
    let mut gui = HyperWinGuiState::new(true);
    if apply_now {
        if gui.cfg.profile == GovernorProfile::Observe {
            gui.cfg.profile = GovernorProfile::Balanced;
        }
        apply_governor_plan(&mut gui.report, true);
    }
    let dns = benchmark_dns_resolvers_pareto();
    let best_dns = dns
        .first()
        .map(|d| format!("{}({:.1}ms)", d.ip, d.median_ms))
        .unwrap_or_else(|| "none".to_string());
    let igpu_cnt = gui.gpu_prefs.iter().filter(|e| e.mode == GpuPrefMode::PowerSavingIgpu).count();
    let r = &gui.report;
    let sec = &gui.security;
    let wifi_auth = if gui.wifi.wifi_auth_label.is_empty() {
        "none"
    } else {
        gui.wifi.wifi_auth_label.as_str()
    };
    let nv12_1080_fps = gui
        .ultra_fps
        .nv12_multires
        .rows
        .iter()
        .find(|x| x.label == "1080p")
        .map(|x| x.kernel_fps)
        .unwrap_or(0.0);
    let nv12_4k_row = gui
        .ultra_fps
        .nv12_multires
        .rows
        .iter()
        .find(|x| x.label == "4K");
    let nv12_4k_fps = nv12_4k_row.map(|x| x.kernel_fps).unwrap_or(0.0);
    let nv12_4k_pp_fps = nv12_4k_row.map(|x| x.pingpong_e2e_fps).unwrap_or(0.0);
    let p1080_fps = gui
        .ultra_fps
        .portrait_tiktok
        .rows
        .iter()
        .find(|x| x.label == "FHD_9x16")
        .map(|x| x.pingpong_e2e_fps)
        .unwrap_or(0.0);
    let p4k_fps = gui
        .ultra_fps
        .portrait_tiktok
        .rows
        .iter()
        .find(|x| x.label == "4K_9x16")
        .map(|x| x.pingpong_e2e_fps)
        .unwrap_or(0.0);
    let ep_def = gui
        .hifi_audio
        .default_endpoint_idx
        .and_then(|idx| gui.hifi_audio.endpoints.get(idx));
    let (wasapi_hz, wasapi_bits, hifi_96k, hifi_192k) = ep_def
        .map(|ep| (ep.mix_rate_hz, ep.mix_bits, ep.supports_24b_96k, ep.supports_24b_192k))
        .unwrap_or((0, 0, false, false));
    println!(
        "HYPERWIN_STATUS|ok=true|ver=4.3|profile={}|p_mask=0x{:x}|e_mask=0x{:x}|smooth={:.3}|pareto={}|procs={}|boost={}|park={}|prot={}|applied={}|mem_prio={}|sat={}|vram_contention={}|wakelock={}|s3_sim={:.3}|igpu_prefs={}|wifi_sig={}|wifi_auth={}|gw_ms={:.1}|gw_jit={:.1}|dns_best={}|nvme_free_pct={:.1}|dx_cache_mb={:.1}|sec_sat={}|sec_pass={}/{}|masq={}|persist={}|persist_new={}|tcp_ext={}|hosts_redir={}|hz={}/{}|hags={}|vrr={}|gpu_clk={}|gpu_w={:.1}|render_idx={}|vsr_mode={}|vsr_lvl={}|nvdec={}|vid_clk={}|p0_leak={}|cad24={}|mmcss_pb={}|skip_x={:.2}|rans_x={:.2}|cuda_ok={}|dwm_hz={:.4}|dwm_drop={}|cuda_1080p_fps={:.1}|avx2_1080p_fps={:.1}|cuda2d_nv12_fps={:.1}|w158_sr_fps={:.1}|mcfi_fps={:.1}|fovea_gain_x={:.2}|tspline_reproj_x={:.2}|mpo_ready={}|nvof_ver={}|ofa_hw_ms={:.2}|ofa_2x_fps={:.1}|ofa_6x_fps={:.1}|dxgi_dup_ok={}|cap_backend={}|nv12_cuda={}|nv12_1080p_fps={:.1}|nv12_4k_fps={:.1}|nv12_4k_pp_fps={:.1}|p1080_fps={:.1}|p4k_fps={:.1}|roi_gain_x={:.2}|ofa_roi_ok={}|pal096_lock={}|search_shards={}|search_us={:.1}|wasapi_hz={}|wasapi_bits={}|hifi_96k={}|hifi_192k={}|aud_avx2_x={:.2}|aud_snr_db={:.2}|audiodg_pid={}|qsv_422={}|zc_d3d11_cu={}|p010_1080p_fps={:.1}|p010_4k_fps={:.1}|ada_l2_mb={:.1}|bar1_used_mb={}|bar1_total_mb={}|timer_ms={:.3}|ivtc_ok={}|soa_x={:.2}|db_bw_save={:.1}|chrome_pol={}|tcp_ecn={}|blender_ok={}|tdr_s={}|pagefile_mb={}|pf_reclaim_mb={}|asinh_8x={:.2}|rsqrt_8x={:.2}|exp_8x={:.2}|avxvnni={}|gfni={}|rust_lld={}|large_pages={}|s4k60_fps={:.1}|s4k60_30to60_fps={:.1}|s4k60_ms={:.2}|s4k60_tier={}|s4k60_sat={}|wgc_zc={}|amz_h265={}",
        r.profile.profile_id(),
        r.p_core_mask,
        r.e_core_mask,
        r.smooth_score,
        r.pareto_frontier_count,
        r.processes.len(),
        r.pcore_boosted,
        r.ecore_parked,
        r.protected_skipped,
        r.actions_applied,
        r.mem_prio_applied,
        r.hypersat_sat,
        r.vram_contention,
        r.battery_dgpu_wakelock,
        r.drift_sim,
        igpu_cnt,
        gui.wifi.signal_pct,
        wifi_auth,
        gui.wifi.gateway_rtt_ms,
        gui.wifi.gateway_jitter_ms,
        best_dns,
        gui.storage_audit.sys_drive_free_pct,
        gui.storage_audit.nvidia_dxcache_mb,
        sec.posture.hypersat_sat,
        sec.posture.passed_count,
        sec.posture.total_count,
        sec.masquerade_count,
        sec.persistence.entries.len(),
        sec.persistence.added.len(),
        sec.outbound_tcp.len(),
        sec.posture.hosts_redirects,
        gui.display_audit.current_hz,
        gui.display_audit.max_hz,
        gui.display_audit.hags_enabled,
        gui.display_audit.vrr_enabled,
        gui.deep_gpu.gr_clock_mhz,
        gui.deep_gpu.power_draw_w,
        gui.display_audit.render_stability_index,
        gui.rtx_vsr.policy_mode.short_code(),
        gui.rtx_vsr.recommended_vsr_level,
        gui.rtx_vsr.engine.decoder_util_pct,
        gui.rtx_vsr.engine.video_clock_mhz,
        gui.rtx_vsr.idle_p0_leak,
        gui.video_fps.cadence.strategy_24p.cadence_label(),
        gui.video_fps.cadence.mmcss_playback_gpu_prio,
        gui.video_fps.bench.baltrit_skip_speedup,
        gui.video_fps.bench.rans_frame_cache_ratio,
        gui.video_fps.cadence.cuda_nvrtc_ready,
        gui.video_sync.dwm.exact_hz,
        gui.video_sync.dwm.frames_dropped,
        gui.video_sync.accel_1080p.cuda_1080p_fps,
        gui.video_sync.accel_1080p.avx2_1080p_fps,
        gui.ultra_fps.cuda_2d.cuda_2d_nv12_fps,
        gui.ultra_fps.cuda_2d.w158_sr_1080p_fps,
        gui.ultra_fps.mcfi.mcfi_1080p_est_fps,
        gui.ultra_fps.fovea_plan.fovea_alu_speedup_x,
        gui.ultra_fps.tspline_3d.reproj_speedup_x,
        gui.ultra_fps.mpo_directflip_ready,
        gui.ultra_fps.nvof_fg.silicon.nvof_api_ver,
        gui.ultra_fps.nvof_fg.ofa_hw_ms,
        gui.ultra_fps.nvof_fg.total_2x_fps,
        gui.ultra_fps.nvof_fg.amortized_6x_fps,
        gui.ultra_fps.dxgi_dup.ok,
        gui.ultra_fps.dxgi_dup.capture_backend,
        gui.ultra_fps.nv12_multires.cuda_active,
        nv12_1080_fps,
        nv12_4k_fps,
        nv12_4k_pp_fps,
        p1080_fps,
        p4k_fps,
        gui.ultra_fps.portrait_tiktok.auto_roi.roi_speedup_x,
        gui.ultra_fps.nvof_fg.roi_hw_supported,
        gui.ultra_fps.nv12_multires.cadence_25_to_144_purist.pal_purist_096_active,
        gui.local_index.entries.len(),
        gui.search_us,
        wasapi_hz,
        wasapi_bits,
        hifi_96k,
        hifi_192k,
        gui.hifi_audio.dsp_bench.avx2_speedup_x,
        gui.hifi_audio.dsp_bench.ultrasonic_24b_snr_db,
        gui.hifi_audio.scheduler.audiodg_pid,
        gui.universal_opt.qsv_hevc_422_ok,
        gui.universal_opt.zero_copy_p010.zero_copy_d3d11_cuda_live_ok,
        gui.universal_opt.zero_copy_p010.p010_1080p_fps,
        gui.universal_opt.zero_copy_p010.p010_4k_fps,
        gui.universal_opt.zero_copy_p010.ada_l2_mb,
        gui.universal_opt.sys_opt.bar1_used_mb,
        gui.universal_opt.sys_opt.bar1_total_mb,
        gui.universal_opt.sys_opt.timer_current_ms,
        gui.universal_opt.ivtc.baltrit_ivtc_detected,
        gui.creator_web.db_bench.soa_vs_aos_speedup_x,
        gui.creator_web.db_bench.mem_footprint_saved_pct,
        gui.creator_web.web.chrome_mem_saver_policy,
        gui.creator_web.web.tcp_ecn_enabled,
        gui.creator_web.creator.blender_installed,
        gui.creator_web.creator.tdr_delay_secs,
        gui.creator_web.mem_pf.pagefile_disk_mb,
        gui.creator_web.mem_pf.reclaimable_pagefile_mb,
        gui.math_compiler.math.asinh_8x_speedup_x,
        gui.math_compiler.math.rsqrt_8x_speedup_x,
        gui.math_compiler.math.exp_8x_speedup_x,
        gui.math_compiler.isa.avxvnni,
        gui.math_compiler.isa.gfni,
        gui.math_compiler.compiler.rust_lld_available,
        gui.math_compiler.compiler.large_pages_priv_ok,
        gui.stream4k60.cuda_bench.pass60_fps,
        gui.stream4k60.cuda_bench.gen30to60_fps,
        gui.stream4k60.cuda_bench.e2e_4k60_est_ms,
        gui.stream4k60.budget.active_tier.tier_code(),
        gui.stream4k60.budget.hypersat_sat,
        gui.ultra_fps.dxgi_dup.wgc_shared_ok,
        gui.stream4k60.amazon_dash_hevc.ready
    );
    ExitCode::SUCCESS
}
