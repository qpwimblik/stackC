//! HyperWin Governor 1.0 Native Software-Rendered Dashboard (`1120x720` RGBA).
//!
//! Pure Rust `std` + `win_gdi_hud`, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.
//! Provides 5 interactive tabs:
//! 1. `Overview` — CPU P/E topology, RTX 4050 VRAM/temps, `hf_smooth_route_score`, `SWAR21` Pareto, `S^3` drift
//! 2. `Processes` — Live P-Core boost / E-Core EcoQoS / Protected-OS table with one-click Pin/Park rules
//! 3. `GPU/RAM Guard` — `HyperSAT` VRAM contention verifier, battery wake-lock radar & `[YIELD AI VRAM]`
//! 4. `BalTrit64 Search` — Sub-ms 2.0 bpw local file search (`< 2 MB` RAM) with `[OPEN]` & `[REVEAL]`
//! 5. `Cold .ptz & Hygiene` — Solid `.ptz` cold-folder archival + safe >24h `%TEMP%` scan & cleanup

use stackc::deep_hw::probe_hardware_with_policy;
use stackc::deep_neuro_math::SqrtRlsLinUcb;
use crate::hyperwin_gov_opt::{load_or_init_gov_rls, plan_boot_audit_waves, save_gov_rls};
use crate::hyperwin_core::{
    apply_governor_plan, enumerate_system_processes, load_hyperwin_config, plan_governor_tick,
    scan_safe_temp_hygiene, GovernorProfile, GovernorTickReport, HyperWinConfig, HyperWinLocalIndex,
    LocalSearchHit, ProcessClass, SystemDriftWatchdog, TempHygieneReport,
};
use crate::hyperwin_net_gpu::{
    format_sniffnet_watch_summary_rows, load_sniffnet_watch, SniffnetWatchSnapshot,
    audit_nvme_and_shader_caches, default_dns_resolvers_placeholder, list_user_gpu_preferences,
    probe_wifi_and_gateway, DnsResolverBench, GpuPrefEntry, GpuPrefMode, StorageShaderAudit,
    ThermalSlopeTracker, ThermalVramForecast, WifiNetTelemetry,
};
pub use crate::hyperwin_render_stats::{
    audit_and_prewarm_pso_caches, clean_safe_web_fs_caches, export_aaa_gaming_kit,
    export_creator_db_web_kit, export_device_fs_web_kit, export_hifi_audio_kit,
    export_hyperspeech_kit, export_math_compiler_pgo_kit, export_universal_opt_kit,
    format_aaa_gaming_cli_report, format_creator_web_cli_report, format_device_fs_web_cli_report,
    format_hifi_audio_cli_report, format_hyperwin_full_stats, format_hyperspeech_cli_report,
    format_math_compiler_cli_report, format_universal_opt_cli_report, pin_audiodg_to_pcores,
    pin_creator_apps_to_rtx, probe_deep_gpu_telemetry, probe_display_and_render_pipeline,
    probe_net_total_octets, prune_stale_gpu_shader_caches, render_aaa_gaming_tab_cards,
    render_device_fs_web_tab_cards, render_hyperspeech_tab_cards, request_apply_browser_web_turbo_uac,
    request_apply_device_fs_mem_uac, request_optimize_compiler_dev_runtime_uac,
    request_optimize_creator_tdr_pagefile_uac, request_optimize_pro_audio_mmcss_uac,
    request_optimize_win11_pipeline_and_nvme_uac, request_unlock_onecore_sapi5_voices_uac,
    run_aaa_gaming_opt_audit_and_bench, run_creator_web_opt_audit_and_bench,
    run_device_fs_web_suite_audit_and_bench, run_hifi_audio_audit_and_bench,
    run_hyperspeech_audit_and_bench, run_math_compiler_opt_audit_and_bench,
    run_universal_opt_audit_and_bench, scan_installed_dlss_summary, speak_text_mastered_blocking,
    trim_idle_background_working_sets, AaaGamingSuiteReport, CreatorWebOptSuiteReport,
    DeepGpuTelemetry, DeviceFsWebSuiteReport, DisplayRenderAudit, HiFiAudioSuiteReport,
    MathCompilerOptSuiteReport, SpeechEngineSuiteReport, StatsHistoryRing,
    UniversalOptSuiteReport, VoiceOutputMode, enable_win11_windowed_vrr_global,
    format_dlss_doctor_cli_report, format_game_compat_cli_report, format_hypermidi_cli_report,
    hypermidi_export_bridge_kit, run_dlss_upscaling_doctor_and_fix,
    run_hypermidi_audit_and_bench, run_pc_game_compat_audit_and_fix,
    set_hyperwin_app_user_model_id,
};
pub use crate::hyperwin_rtx_vsr::{
    apply_dual_browser_vsr_split, apply_pin_video_apps_to_rtx, apply_video_chat_boost_now,
    export_cam_encoder_social_kit, export_stream4k60_kit, format_cam_encoder_cli_report,
    format_rtx_vsr_cli_report, format_stream4k60_cli_report, probe_rtx_video_engine,
    render_cam_encoder_tab_cards, render_stream4k60_tab_cards, request_stream4k60_system_uac,
    run_cam_encoder_suite_audit_and_bench, run_stream4k60_audit_and_bench, CamEncoderSuiteReport,
    Stream4k60SuiteReport, Stream4k60Tier, VideoEngineTelemetry,
};
use crate::hyperwin_rtx_vsr::{
    evaluate_rtx_vsr_report, RtxVsrReport, VideoPipelineWatchdog, VsrTargetOverride,
    VsrThermalHysteresis,
};
use crate::hyperwin_security::{run_full_security_shield_scan, SecurityShieldSnapshot};
pub use crate::hyperwin_video_fps::{
    export_hyperwin_v24_render_suite, format_video_fps_cli_report, probe_video_fps_pipeline,
    run_video_upscaler_quality_fps_bench, VideoFpsSuiteReport,
};
use crate::hyperwin_video_fps::VideoFpsRlsController;
pub use crate::hyperwin_ultra_fps::{
    apply_display_hz_safe, format_nv12_multires_cli_report, format_nvof_fg_cli_report,
    format_portrait_tiktok_cli_report, format_ultra_fps_cli_report,
    format_video_sync_cli_report, probe_ultra_fps_suite, probe_video_sync_suite,
    request_enable_hags_admin, select_exact_cadence_hz, send_mpv_ipc_tier_update, DwmVblankPll,
    LiveFrameGenHandle, LiveFrameGenStats, LiveMpvTierGovernor, UltraFpsSuiteReport,
    VideoSyncSuiteReport,
};
use stackc::win_gdi_hud::{compute_viewport_rect, draw_text_rgba, fill_rect_rgba, stroke_rect_rgba};

pub const HW_W: usize = 1120;
pub const HW_H: usize = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RectI32 {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl RectI32 {
    #[inline]
    pub fn contains(self, x: i32, y: i32) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperWinTab {
    Overview,
    FullStats,
    Processes,
    GpuRamGuard,
    Search,
    StorageHygiene,
    NetGpuGaming,
    SecurityShield,
    RtxVideoVsr,
    HiFiAudio,
    UniversalOpt,
    CreatorWebOpt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HyperWinAction {
    None,
    SwitchTab(HyperWinTab),
    SetProfile(GovernorProfile),
    ToggleActiveGovern,
    ApplyOnceNow,
    YieldAiVram,
    OpenSniffnet,
    OpenNetShield,
    OpenHyperConverter,
    OpenRwkvChat,
    PinProcessPCore(String),
    ParkProcessECore(String),
    ResetProcessRule(String),
    FocusSearchInput,
    ReindexSearch,
    RunSearch,
    OpenFile(String),
    RevealFile(String),
    PickColdFolder,
    CompressColdFolder,
    ScanTempHygiene,
    CleanTempHygiene,
    RouteBrowsersIgpu,
    RestoreBrowserGpuPrefs,
    PinFgAppToDgpu,
    ToggleWifiScanLock,
    BenchDnsPareto,
    ApplyBestDns,
    ResetDhcpDns,
    CleanBrowserCrashpads,
    ToggleGameTimer1ms,
    ToggleWifiLockOnGame,
    RunSecurityScan,
    AcceptPersistenceBaseline,
    TrustCurrentWifi,
    ArmOrCheckCanary,
    ClearClipboardNow,
    BlockTopSuspectFirewall,
    CopyFullStats,
    EnableWin11FlipVrr,
    RefreshFullStats,
    AuditRtxVsr,
    ApplyDualBrowserVsrSplit,
    PinVideoAppsToRtxVsr,
    CycleVsrTargetMode,
    RunVideoFpsQualityBench,
    ExportV24RenderSuite,
    OptimizeAllVideoSync,
    ToggleLiveFrameGen,
    UnlockHagsAdmin,
    AuditHiFiAudio,
    PinAudiodgPCore,
    OptimizeProAudioMmcss,
    ExportHiFiAudioKit,
    AuditUniversalOpt,
    PruneStaleGpuCaches,
    TrimIdleWorkingSets,
    UnlockWin11PipelineTrim,
    ExportUniversalOptKit,
    AuditCreatorWebOpt,
    ApplyBrowserWebTurbo,
    PinCreatorAppsRtx,
    OptimizeCreatorTdrPagefile,
    ExportCreatorDbWebKit,
    SetDevTabView(bool),
    AuditMathCompilerOpt,
    OptimizeCompilerDevRuntime,
    ExportMathCompilerPgoKit,
    SetAudioTabSpeechView(bool),
    AuditHyperSpeech,
    UnlockOneCoreVoices,
    TestHyperSpeechVoice,
    ExportHyperSpeechKit,
    SetNetTabAaaView(bool),
    AuditAaaGaming,
    PrewarmPsoCaches,
    ExportAaaGamingKit,
    SetVideoTabStudioView(bool),
    SetVideoTabStream4k60View,
    AuditStream4k60,
    ToggleStream4k60Lock,
    ExportStream4k60Kit,
    ApplyStream4k60SystemUac,
    AuditCamEncoder,
    CycleStudioProfile,
    ApplyVideoChatBoost,
    ExportCamEncoderKit,
    SetUniTabDevFsView(bool),
    AuditDeviceFsWeb,
    CleanSafeWebCaches,
    OptimizeDeviceFsUac,
    ExportDeviceFsWebKit,
    SaveConfig,
    MinimizeToTray,
}

pub fn hyperwin_map_client(cx: i32, cy: i32, win_w: i32, win_h: i32) -> Option<(i32, i32)> {
    let (dx, dy, dw, dh) = compute_viewport_rect(win_w, win_h, HW_W, HW_H, "aspect");
    if dw <= 0 || dh <= 0 || cx < dx || cx >= dx + dw || cy < dy || cy >= dy + dh {
        return None;
    }
    let sx = ((cx - dx) * (HW_W as i32)) / dw;
    let sy = ((cy - dy) * (HW_H as i32)) / dh;
    Some((sx.clamp(0, (HW_W as i32) - 1), sy.clamp(0, (HW_H as i32) - 1)))
}

pub struct HyperWinGuiState {
    pub cfg: HyperWinConfig,
    pub tab: HyperWinTab,
    pub report: GovernorTickReport,
    pub watchdog: SystemDriftWatchdog,
    pub rls: SqrtRlsLinUcb<8>,
    pub tick_counter: u64,
    pub local_index: HyperWinLocalIndex,
    pub search_query: String,
    pub search_focused: bool,
    pub search_hits: Vec<LocalSearchHit>,
    pub search_us: f64,
    pub proc_scroll: usize,
    pub temp_report: TempHygieneReport,
    pub cold_folder: String,
    pub wifi: WifiNetTelemetry,
    pub dns_results: Vec<DnsResolverBench>,
    pub gpu_prefs: Vec<GpuPrefEntry>,
    pub thermal_tracker: ThermalSlopeTracker,
    pub thermal_forecast: ThermalVramForecast,
    pub storage_audit: StorageShaderAudit,
    pub security: SecurityShieldSnapshot,
    pub sniffnet_watch: SniffnetWatchSnapshot,
    pub deep_gpu: DeepGpuTelemetry,
    pub display_audit: DisplayRenderAudit,
    pub stats_history: StatsHistoryRing,
    pub dlss_count: usize,
    pub dlss_summary: String,
    pub rtx_vsr: RtxVsrReport,
    pub vsr_watchdog: VideoPipelineWatchdog,
    pub vsr_hysteresis: VsrThermalHysteresis,
    pub vsr_override: VsrTargetOverride,
    pub video_fps: VideoFpsSuiteReport,
    pub fps_rls: VideoFpsRlsController,
    pub video_sync: VideoSyncSuiteReport,
    pub dwm_pll: DwmVblankPll,
    pub ultra_fps: UltraFpsSuiteReport,
    pub mpv_tier_gov: LiveMpvTierGovernor,
    pub live_fg_stats: LiveFrameGenStats,
    pub hifi_audio: HiFiAudioSuiteReport,
    pub speech_suite: SpeechEngineSuiteReport,
    pub hifi_tab_speech_view: bool,
    pub universal_opt: UniversalOptSuiteReport,
    pub creator_web: CreatorWebOptSuiteReport,
    pub math_compiler: MathCompilerOptSuiteReport,
    pub creator_tab_math_view: bool,
    pub aaa_gaming: AaaGamingSuiteReport,
    pub net_tab_aaa_view: bool,
    pub video_tab_studio_view: bool,
    pub video_tab_stream4k60_view: bool,
    pub stream4k60_lock_active: bool,
    pub stream4k60: Stream4k60SuiteReport,
    pub cam_encoder: CamEncoderSuiteReport,
    pub studio_profile_idx: usize,
    pub uni_tab_devfs_view: bool,
    pub dev_fs_web: DeviceFsWebSuiteReport,
    pub game_boost_status: String,
    pub status_banner: String,
    pub hover_pos: Option<(i32, i32)>,
    pub hit_boxes: Vec<(RectI32, HyperWinAction)>,
    pub rgba: Vec<u8>,
}

impl HyperWinGuiState {
    pub fn new(index_on_boot: bool) -> Self {
        let cfg = load_hyperwin_config();
        let mut rls = load_or_init_gov_rls("core_proc", [0.2; 8], 0.0, 0.5, 0.96);
        let mut watchdog = SystemDriftWatchdog::new();
        let mut thermal_tracker = ThermalSlopeTracker::new();
        let hw = probe_hardware_with_policy(90, 95, 45, 72);
        let procs = enumerate_system_processes(&cfg);
        let (sim, conflicts, alert) = watchdog.observe(&hw, &procs);
        let thermal_forecast = thermal_tracker.observe_thermal_vram(&hw);
        let mut report = plan_governor_tick(hw, procs, &cfg, &mut rls);
        report.drift_sim = sim;
        report.drift_conflicts = conflicts;
        report.leak_alert = alert;

        let local_index = if index_on_boot {
            HyperWinLocalIndex::build_from_roots(&cfg.search_roots, 800)
        } else {
            HyperWinLocalIndex::from_in_memory_docs(&[
                ("C:\\Program Files\\HyperWin Governor\\README_HYPERWIN.txt", "HyperWin Governor Windows 11 P-Core E-Core EcoQoS RTX 4050 Guard."),
            ])
        };
        let (temp_report, wifi, gpu_prefs, storage_audit, security, deep_gpu, display_audit, dlss_info, net_oct, rtx_engine) =
            if index_on_boot {
                let wf = probe_wifi_and_gateway(false);
                let dg = probe_deep_gpu_telemetry();
                let sec = run_full_security_shield_scan(
                    &report.processes,
                    &wf,
                    dg.gpu_util_pct.max(report.hw.gpu.nvidia_util_pct),
                    report.hw.user_idle_secs,
                );
                let disp = probe_display_and_render_pipeline(
                    report.smooth_score,
                    if dg.temp_c > 0.0 { dg.temp_c } else { report.hw.gpu.nvidia_temp_c as f32 },
                    thermal_forecast.vram_used_pct,
                );
                (
                    scan_safe_temp_hygiene(),
                    wf,
                    list_user_gpu_preferences(),
                    audit_nvme_and_shader_caches(),
                    sec,
                    dg,
                    disp,
                    scan_installed_dlss_summary(),
                    probe_net_total_octets(),
                    probe_rtx_video_engine(),
                )
            } else {
                (
                    TempHygieneReport::default(),
                    WifiNetTelemetry::default(),
                    Vec::new(),
                    StorageShaderAudit::default(),
                    SecurityShieldSnapshot::default(),
                    DeepGpuTelemetry::default(),
                    DisplayRenderAudit::default(),
                    (0usize, "0 DLSS titles".to_string()),
                    (0u64, 0u64),
                    VideoEngineTelemetry::default(),
                )
            };
        let mut stats_history = StatsHistoryRing::new();
        let temp_now = if deep_gpu.temp_c > 0.0 {
            deep_gpu.temp_c
        } else {
            report.hw.gpu.nvidia_temp_c as f32
        };
        stats_history.push_sample(
            report.hw.cpu_busy_pct as f32,
            temp_now,
            thermal_forecast.vram_used_pct as f32,
            &wifi,
            &report,
            net_oct.0,
            net_oct.1,
        );
        let dns_results = default_dns_resolvers_placeholder();
        let hifi_audio = run_hifi_audio_audit_and_bench(report.p_core_mask as u64);
        let cold_folder = cfg
            .search_roots
            .first()
            .cloned()
            .unwrap_or_else(|| "C:\\Users\\Public".to_string());

        let mut st = Self {
            cfg,
            tab: HyperWinTab::Overview,
            report,
            watchdog,
            rls,
            tick_counter: 0,
            local_index,
            search_query: "ecstatica".to_string(),
            search_focused: false,
            search_hits: Vec::new(),
            search_us: 0.0,
            proc_scroll: 0,
            temp_report,
            cold_folder,
            wifi,
            dns_results,
            gpu_prefs,
            thermal_tracker,
            thermal_forecast,
            storage_audit,
            security,
            sniffnet_watch: load_sniffnet_watch(),
            deep_gpu,
            display_audit,
            stats_history,
            dlss_count: dlss_info.0,
            dlss_summary: dlss_info.1,
            rtx_vsr: RtxVsrReport::default(),
            vsr_watchdog: VideoPipelineWatchdog::new(),
            vsr_hysteresis: VsrThermalHysteresis::new(),
            vsr_override: VsrTargetOverride::AutoHyperSat,
            video_fps: VideoFpsSuiteReport::default(),
            fps_rls: VideoFpsRlsController::new(),
            video_sync: VideoSyncSuiteReport::default(),
            dwm_pll: DwmVblankPll::new(),
            ultra_fps: UltraFpsSuiteReport::default(),
            mpv_tier_gov: LiveMpvTierGovernor::new(),
            live_fg_stats: LiveFrameGenStats::default(),
            hifi_audio,
            speech_suite: SpeechEngineSuiteReport::default(),
            hifi_tab_speech_view: false,
            universal_opt: UniversalOptSuiteReport::default(),
            creator_web: CreatorWebOptSuiteReport::default(),
            math_compiler: MathCompilerOptSuiteReport::default(),
            creator_tab_math_view: false,
            aaa_gaming: AaaGamingSuiteReport::default(),
            net_tab_aaa_view: false,
            video_tab_studio_view: false,
            video_tab_stream4k60_view: false,
            stream4k60_lock_active: false,
            stream4k60: Stream4k60SuiteReport::default(),
            cam_encoder: CamEncoderSuiteReport::default(),
            studio_profile_idx: 0,
            uni_tab_devfs_view: false,
            dev_fs_web: DeviceFsWebSuiteReport::default(),
            game_boost_status: "Idle (OS defaults preserved)".to_string(),
            status_banner: "HyperWin Governor 3.3 ready (AVX2+FMA Math + rust-lld + Creator/DB + Browser Turbo)".to_string(),
            hover_pos: None,
            hit_boxes: Vec::with_capacity(64),
            rgba: vec![0u8; HW_W * HW_H * 4],
        };
        st.refresh_rtx_vsr_state(Some(rtx_engine), true);
        if index_on_boot {
            let vrr_en = st.display_audit.vrr_enabled;
            let hags_en = st.display_audit.hags_enabled;
            let win_opt_en = st.display_audit.windowed_opt_enabled;
            let exact_hz = st.video_sync.dwm.exact_hz;
            let vram_tot = st.report.hw.gpu.nvidia_vram_total_mb as u64;
            let ram_tot = st.report.hw.ram_total_mb as u64;
            let vram_used = st.thermal_forecast.vram_used_mb;
            let max_hz = st.display_audit.max_hz;
            let gpu_util = st.deep_gpu.gpu_util_pct.max(st.report.hw.gpu.nvidia_util_pct);
            let cur_hz = st.display_audit.current_hz;
            let wgc_ok = st.ultra_fps.dxgi_dup.wgc_shared_ok;
            let temp_c = st.deep_gpu.temp_c;
            let vram_free = st.report.hw.gpu.nvidia_vram_total_mb.saturating_sub(vram_used) as u64;
            let gw_jit = st.wifi.gateway_jitter_ms as f32;

            let wave_plan = plan_boot_audit_waves(8);
            if wave_plan.color_verified && wave_plan.wave_count == 1 {
                let (uni, cr, mc, sp, aaa, cam, devfs) = std::thread::scope(|scope| {
                    let j1 = scope.spawn(move || run_universal_opt_audit_and_bench(vrr_en, hags_en, win_opt_en, exact_hz));
                    let j2 = scope.spawn(move || run_creator_web_opt_audit_and_bench(vram_tot, ram_tot));
                    let j3 = scope.spawn(run_math_compiler_opt_audit_and_bench);
                    let j4 = scope.spawn(run_hyperspeech_audit_and_bench);
                    let j5 = scope.spawn(move || run_aaa_gaming_opt_audit_and_bench(vram_used, vram_tot, max_hz, gpu_util, hags_en, vrr_en, false));
                    let j6 = scope.spawn(run_cam_encoder_suite_audit_and_bench);
                    let j7 = scope.spawn(run_device_fs_web_suite_audit_and_bench);
                    (
                        j1.join().ok(),
                        j2.join().ok(),
                        j3.join().ok(),
                        j4.join().ok(),
                        j5.join().ok(),
                        j6.join().ok(),
                        j7.join().ok(),
                    )
                });
                st.universal_opt = uni.unwrap_or_else(|| run_universal_opt_audit_and_bench(vrr_en, hags_en, win_opt_en, exact_hz));
                st.creator_web = cr.unwrap_or_else(|| run_creator_web_opt_audit_and_bench(vram_tot, ram_tot));
                st.math_compiler = mc.unwrap_or_else(run_math_compiler_opt_audit_and_bench);
                st.speech_suite = sp.unwrap_or_else(run_hyperspeech_audit_and_bench);
                st.aaa_gaming = aaa.unwrap_or_else(|| run_aaa_gaming_opt_audit_and_bench(vram_used, vram_tot, max_hz, gpu_util, hags_en, vrr_en, false));
                st.cam_encoder = cam.unwrap_or_else(run_cam_encoder_suite_audit_and_bench);
                st.dev_fs_web = devfs.unwrap_or_else(run_device_fs_web_suite_audit_and_bench);
            } else {
                st.universal_opt = run_universal_opt_audit_and_bench(vrr_en, hags_en, win_opt_en, exact_hz);
                st.creator_web = run_creator_web_opt_audit_and_bench(vram_tot, ram_tot);
                st.math_compiler = run_math_compiler_opt_audit_and_bench();
                st.speech_suite = run_hyperspeech_audit_and_bench();
                st.aaa_gaming = run_aaa_gaming_opt_audit_and_bench(vram_used, vram_tot, max_hz, gpu_util, hags_en, vrr_en, false);
                st.cam_encoder = run_cam_encoder_suite_audit_and_bench();
                st.dev_fs_web = run_device_fs_web_suite_audit_and_bench();
            }
            st.stream4k60 = run_stream4k60_audit_and_bench(
                cur_hz,
                vrr_en,
                hags_en,
                wgc_ok,
                temp_c,
                vram_free,
                st.universal_opt.sys_opt.bar1_used_mb,
                st.universal_opt.sys_opt.bar1_total_mb,
                gw_jit,
            );
        }
        st.run_search_now();
        st.render();
        st
    }

    pub fn refresh_rtx_vsr_state(&mut self, engine_override: Option<VideoEngineTelemetry>, run_bench: bool) {
        let eng = engine_override.unwrap_or_else(|| self.rtx_vsr.engine.clone());
        let local_ai_active = self.report.processes.iter().any(|p| {
            let lo = p.name.to_ascii_lowercase();
            lo.contains("ollama") || lo.contains("llama") || lo.contains("kobold")
        });
        let vram_free_mb = self
            .report
            .hw
            .gpu
            .nvidia_vram_total_mb
            .saturating_sub(self.thermal_forecast.vram_used_mb);
        let temp_now = if self.deep_gpu.temp_c > 0.0 {
            self.deep_gpu.temp_c
        } else {
            self.report.hw.gpu.nvidia_temp_c as f32
        };
        let nvdec_pct = eng.decoder_util_pct;
        self.rtx_vsr = evaluate_rtx_vsr_report(
            eng,
            self.report.hw.on_ac_power,
            self.report.has_active_game,
            local_ai_active,
            vram_free_mb,
            temp_now,
            self.thermal_forecast.temp_slope_c_per_10s,
            self.display_audit.current_hz,
            &self.report.processes,
            &self.gpu_prefs,
            &self.wifi,
            self.vsr_override,
            &mut self.vsr_watchdog,
            &mut self.vsr_hysteresis,
        );
        let prev_bench = self.video_fps.bench.clone();
        self.video_fps = probe_video_fps_pipeline(
            run_bench,
            self.display_audit.vrr_enabled,
            temp_now,
            vram_free_mb,
            nvdec_pct,
            self.wifi.gateway_jitter_ms,
            &mut self.fps_rls,
            if prev_bench.rows.is_empty() { None } else { Some(&prev_bench) },
        );
        let prev_accel = self.video_sync.accel_1080p.clone();
        self.video_sync = probe_video_sync_suite(
            run_bench,
            nvdec_pct,
            self.display_audit.vrr_enabled,
            &mut self.dwm_pll,
            if prev_accel.width == 0 { None } else { Some(&prev_accel) },
        );
        let prev_ultra = self.ultra_fps.clone();
        self.ultra_fps = probe_ultra_fps_suite(
            run_bench,
            &self.video_fps.cadence.avail_hz_modes,
            self.video_fps.cadence.current_hz,
            self.video_sync.delta_late,
            self.video_sync.delta_drop,
            self.thermal_forecast.temp_slope_c_per_10s,
            self.video_fps.mpv_ipc.connected,
            &mut self.mpv_tier_gov,
            if prev_ultra.cuda_2d.width == 0 { None } else { Some(&prev_ultra) },
        );
    }

    pub fn format_full_stats_text(&self) -> String {
        let mut s = format_hyperwin_full_stats(
            &self.report,
            &self.deep_gpu,
            &self.display_audit,
            &self.thermal_forecast,
            &self.wifi,
            &self.dns_results,
            &self.gpu_prefs,
            &self.storage_audit,
            &self.security,
            &self.stats_history,
            &self.dlss_summary,
        );
        s.push_str(&format!(
            "RTX Video/VSR : Policy={} (SAT={}) | Target=L{} | NVAPI={} | NGX={} | NVDEC={}% | VidClk={}MHz | IdleP0Leak={} | 24pCadence=x{}\n",
            self.rtx_vsr.policy_mode.short_code(),
            self.rtx_vsr.hypersat_sat,
            self.rtx_vsr.recommended_vsr_level,
            self.rtx_vsr.engine.nvapi_initialized,
            self.rtx_vsr.engine.ngx_core_installed,
            self.rtx_vsr.engine.decoder_util_pct,
            self.rtx_vsr.engine.video_clock_mhz,
            self.rtx_vsr.idle_p0_leak,
            self.rtx_vsr.cadence_mult
        ));
        s.push_str(&format!(
            "Video FPS/Lab : SwapQ={} ({}) | BalTritSkip={:.1}% ({:.2}x) | Poly4+rANS={:.2}x ({:.0}MB/s) | Best={}\n",
            self.video_fps.rls_swapchain_depth,
            self.video_fps.rls_preset_label,
            self.video_fps.bench.static_tile_skip_pct,
            self.video_fps.bench.baltrit_skip_speedup,
            self.video_fps.bench.rans_frame_cache_ratio,
            self.video_fps.bench.rans_encode_mbs,
            self.video_fps.bench.best_mode_name
        ));
        s.push_str(&format!("Video Sync/PLL: {}\n", self.video_sync.sync_summary));
        s.push_str(&format!("Ultra-FPS 2.9 : {}\n", self.ultra_fps.summary_line));
        s.push_str(&format!("NV12 MultiRes : {}\n", self.ultra_fps.nv12_multires.summary));
        s.push_str(&format!("Portrait 9:16 : {}\n", self.ultra_fps.portrait_tiktok.summary));
        s.push_str(&format!(
            "Ada NVOF FG   : OFA_v{}={} ({:.2}ms+{:.2}ms={:.1}FPS 2x/{:.1}FPS 6x) | MV={:+.1}px | DXGI={} | LiveFG={} ({:.1}->{:.1}fps)\n",
            self.ultra_fps.nvof_fg.silicon.nvof_api_ver,
            self.ultra_fps.nvof_fg.ofa_hw_ran,
            self.ultra_fps.nvof_fg.ofa_hw_ms,
            self.ultra_fps.nvof_fg.warp_s3_ms,
            self.ultra_fps.nvof_fg.total_2x_fps,
            self.ultra_fps.nvof_fg.amortized_6x_fps,
            self.ultra_fps.nvof_fg.tracked_mv_x_px,
            self.ultra_fps.dxgi_dup.ok,
            self.live_fg_stats.running,
            (self.live_fg_stats.unique_src_fps_x10 as f32) / 10.0,
            (self.live_fg_stats.output_fps_x10 as f32) / 10.0
        ));
        s.push_str(&format!("Hi-Fi Audio   : {}\n", self.hifi_audio.summary));
        s.push_str(&format!("Universal 3.1 : {}\n", self.universal_opt.summary));
        s.push_str(&format!("Creator/Web   : {}\n", self.creator_web.summary));
        s.push_str(&format!("Math/Compiler : {}\n", self.math_compiler.summary));
        s
    }

    pub fn refresh_live_tick(&mut self) {
        self.refresh_live_tick_opt(true);
    }

    pub fn refresh_live_tick_opt(&mut self, render_now: bool) {
        let hw = probe_hardware_with_policy(90, 95, 45, 72);
        let procs = enumerate_system_processes(&self.cfg);
        let (sim, conflicts, alert) = self.watchdog.observe(&hw, &procs);
        self.thermal_forecast = self.thermal_tracker.observe_thermal_vram(&hw);
        let mut rep = plan_governor_tick(hw, procs, &self.cfg, &mut self.rls);
        self.tick_counter = self.tick_counter.saturating_add(1);
        if self.tick_counter.is_multiple_of(16) {
            let _ = save_gov_rls("core_proc", &self.rls);
        }
        rep.drift_sim = sim;
        rep.drift_conflicts = conflicts;
        rep.leak_alert = alert;
        if self.cfg.active_govern && self.cfg.profile != GovernorProfile::Observe {
            apply_governor_plan(&mut rep, true);
        }
        let net_oct = probe_net_total_octets();
        let temp_now = if self.deep_gpu.temp_c > 0.0 {
            self.deep_gpu.temp_c
        } else {
            rep.hw.gpu.nvidia_temp_c as f32
        };
        self.stats_history.push_sample(
            rep.hw.cpu_busy_pct as f32,
            temp_now,
            self.thermal_forecast.vram_used_pct as f32,
            &self.wifi,
            &rep,
            net_oct.0,
            net_oct.1,
        );
        self.report = rep;
        self.sniffnet_watch = load_sniffnet_watch();
        self.refresh_rtx_vsr_state(None, false);
        if render_now {
            self.render();
        }
    }

    /// Updates `hover_pos` and returns `true` only when the hovered hit-box index changed.
    pub fn update_hover_pos(&mut self, pos: Option<(i32, i32)>) -> bool {
        let prev_idx = self.hover_pos.and_then(|(px, py)| {
            self.hit_boxes.iter().rposition(|(r, _)| r.contains(px, py))
        });
        let next_idx = pos.and_then(|(nx, ny)| {
            self.hit_boxes.iter().rposition(|(r, _)| r.contains(nx, ny))
        });
        self.hover_pos = pos;
        prev_idx != next_idx
    }

    pub fn run_search_now(&mut self) {
        let (hits, us) = self.local_index.query(&self.search_query, 10);
        self.search_hits = hits;
        self.search_us = us;
    }

    pub fn hit_test_governor(&self, sx: i32, sy: i32) -> HyperWinAction {
        for (rect, act) in self.hit_boxes.iter().rev() {
            if rect.contains(sx, sy) {
                return act.clone();
            }
        }
        HyperWinAction::None
    }

    fn push_button(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        label: &str,
        active: bool,
        accent: [u8; 4],
        action: HyperWinAction,
    ) {
        let hovered = self
            .hover_pos
            .map_or(false, |(hx, hy)| hx >= x0 && hx <= x1 && hy >= y0 && hy <= y1);
        let fill = if active {
            accent
        } else if hovered {
            [42, 60, 86, 255]
        } else {
            [24, 34, 52, 255]
        };
        let border = if active {
            [140, 245, 210, 255]
        } else if hovered {
            [108, 175, 225, 255]
        } else {
            [58, 80, 110, 255]
        };
        let text_col = if active {
            [12, 20, 28, 255]
        } else {
            [228, 238, 250, 255]
        };
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, y0, x1, y1, fill, false);
        stroke_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, y0, x1, y1, 1, border, false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, x0 + 10, y0 + ((y1 - y0 - 7) / 2), 1, label, text_col, true, true, false);
        self.hit_boxes.push((RectI32 { x0, y0, x1, y1 }, action));
    }

    fn draw_card(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, title: &str, border: [u8; 4]) {
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, y0, x1, y1, [16, 24, 38, 255], false);
        stroke_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, y0, x1, y1, 1, border, false);
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, x0 + 1, y0 + 1, x1 - 1, y0 + 26, [22, 34, 54, 255], false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, x0 + 10, y0 + 7, 1, title, [130, 225, 210, 255], true, true, false);
    }

    pub fn render(&mut self) {
        self.hit_boxes.clear();
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 0, 0, HW_W as i32, HW_H as i32, [10, 15, 24, 255], false);

        // Top Header Bar
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 0, 0, HW_W as i32, 56, [15, 23, 38, 255], false);
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 0, 55, HW_W as i32, 56, [48, 86, 120, 255], false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 16, 12, 2, "HYPERWIN GOVERNOR 3.3", [110, 240, 200, 255], true, true, false);
        let pwr = if self.report.hw.on_ac_power { "AC" } else { "BATT" };
        let hdr_tag = if self.display_audit.hdr_active {
            " | HDR10"
        } else if self.display_audit.has_4k30_hdr_tv {
            " | TV 4K30 HDR"
        } else {
            ""
        };
        let hdr_sub = format!(
            "{} | {}% RAM {}MB FREE | GPU {} @ {}MHz | {}x{} {}Hz{} | P=0X{:X} E=0X{:X}",
            pwr,
            self.report.hw.ram_used_pct,
            self.report.hw.ram_avail_mb,
            self.report.hw.gpu.nvidia_state,
            self.deep_gpu.gr_clock_mhz,
            self.display_audit.width,
            self.display_audit.height,
            self.display_audit.current_hz,
            hdr_tag,
            self.report.p_core_mask,
            self.report.e_core_mask
        );
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 16, 36, 1, &hdr_sub, [168, 195, 225, 255], true, true, false);

        let gov_lbl = if self.cfg.active_govern && self.cfg.profile != GovernorProfile::Observe {
            "LIVE: ON"
        } else {
            "LIVE: DRY"
        };
        let gov_col = if self.cfg.active_govern && self.cfg.profile != GovernorProfile::Observe {
            [82, 230, 155, 255]
        } else {
            [238, 186, 82, 255]
        };
        self.push_button(676, 12, 776, 44, gov_lbl, true, gov_col, HyperWinAction::ToggleActiveGovern);
        self.push_button(784, 12, 892, 44, "APPLY NOW", false, [80, 180, 235, 255], HyperWinAction::ApplyOnceNow);
        self.push_button(900, 12, 998, 44, "SAVE CFG", false, [120, 200, 150, 255], HyperWinAction::SaveConfig);
        self.push_button(1006, 12, 1104, 44, "TRAY HIDE", false, [80, 140, 200, 255], HyperWinAction::MinimizeToTray);

        // Tab Strip (12 tabs evenly across 16..1104)
        let tabs = [
            (HyperWinTab::Overview, "1 OVERVIEW", 16, 103),
            (HyperWinTab::FullStats, "2 STATS", 107, 194),
            (HyperWinTab::Processes, "3 PROCS", 198, 285),
            (HyperWinTab::GpuRamGuard, "4 GPU/RAM", 289, 376),
            (HyperWinTab::Search, "5 SEARCH", 380, 467),
            (HyperWinTab::StorageHygiene, "6 .PTZ", 471, 558),
            (HyperWinTab::NetGpuGaming, "7 NET/GPU", 562, 649),
            (HyperWinTab::SecurityShield, "8 SECUR", 653, 740),
            (HyperWinTab::RtxVideoVsr, "9 RTX VSR", 744, 831),
            (HyperWinTab::HiFiAudio, "10 HI-FI", 835, 922),
            (HyperWinTab::UniversalOpt, "11 OPT 3.1", 926, 1013),
            (HyperWinTab::CreatorWebOpt, "12 DEV/3D", 1017, 1104),
        ];
        for (tb, lbl, x0, x1) in tabs {
            self.push_button(
                x0,
                66,
                x1,
                96,
                lbl,
                self.tab == tb,
                [96, 226, 200, 255],
                HyperWinAction::SwitchTab(tb),
            );
        }

        // Profile Switcher Row
        let profs = [
            (GovernorProfile::Observe, "OBSERVE", 16, 146),
            (GovernorProfile::Balanced, "BALANCED", 154, 294),
            (GovernorProfile::GamingPerf, "GAMING/BUILD", 302, 468),
            (GovernorProfile::QuietBattery, "QUIET BATT", 476, 620),
        ];
        for (p, lbl, x0, x1) in profs {
            self.push_button(
                x0,
                104,
                x1,
                130,
                lbl,
                self.cfg.profile == p,
                [120, 210, 255, 255],
                HyperWinAction::SetProfile(p),
            );
        }
        let prof_note = if matches!(self.tab, HyperWinTab::CreatorWebOpt | HyperWinTab::HiFiAudio | HyperWinTab::RtxVideoVsr) {
            format!(
                "HR={:.2}  P={}  {}  S3={:.2}",
                self.report.smooth_score,
                self.report.pareto_frontier_count,
                if self.report.hypersat_sat { "SAT" } else { "CONFLICT" },
                self.report.drift_sim
            )
        } else {
            format!(
                "HEADROOM={:.2}  PARETO={}  HYPERSAT={}  S3_SIM={:.2}",
                self.report.smooth_score,
                self.report.pareto_frontier_count,
                if self.report.hypersat_sat { "SAT" } else { "CONFLICT" },
                self.report.drift_sim
            )
        };
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 636, 113, 1, &prof_note, [185, 220, 240, 255], true, true, false);
        if self.tab == HyperWinTab::CreatorWebOpt {
            self.push_button(896, 104, 998, 130, "CREATOR/WEB", !self.creator_tab_math_view, [110, 225, 190, 255], HyperWinAction::SetDevTabView(false));
            self.push_button(1004, 104, 1104, 130, "MATH/COMP 3.3", self.creator_tab_math_view, [135, 205, 255, 255], HyperWinAction::SetDevTabView(true));
        } else if self.tab == HyperWinTab::HiFiAudio {
            self.push_button(896, 104, 998, 130, "HI-FI AUDIO", !self.hifi_tab_speech_view, [110, 225, 190, 255], HyperWinAction::SetAudioTabSpeechView(false));
            self.push_button(1004, 104, 1104, 130, "SPEECH 3.4", self.hifi_tab_speech_view, [135, 205, 255, 255], HyperWinAction::SetAudioTabSpeechView(true));
        } else if self.tab == HyperWinTab::NetGpuGaming {
            self.push_button(896, 104, 998, 130, "NET / GPU", !self.net_tab_aaa_view, [110, 225, 190, 255], HyperWinAction::SetNetTabAaaView(false));
            self.push_button(1004, 104, 1104, 130, "AAA/RT/PHY", self.net_tab_aaa_view, [245, 205, 115, 255], HyperWinAction::SetNetTabAaaView(true));
        } else if self.tab == HyperWinTab::RtxVideoVsr {
            self.push_button(820, 104, 908, 130, "VSR / OFA", !self.video_tab_studio_view && !self.video_tab_stream4k60_view, [110, 225, 190, 255], HyperWinAction::SetVideoTabStudioView(false));
            self.push_button(914, 104, 1006, 130, "4K60 LOCK", self.video_tab_stream4k60_view, [105, 240, 210, 255], HyperWinAction::SetVideoTabStream4k60View);
            self.push_button(1012, 104, 1104, 130, "CAM / ENC", self.video_tab_studio_view, [140, 215, 255, 255], HyperWinAction::SetVideoTabStudioView(true));
        } else if self.tab == HyperWinTab::UniversalOpt {
            self.push_button(896, 104, 998, 130, "OPT 3.1", !self.uni_tab_devfs_view, [110, 225, 190, 255], HyperWinAction::SetUniTabDevFsView(false));
            self.push_button(1004, 104, 1104, 130, "DEV/FS 3.8", self.uni_tab_devfs_view, [140, 215, 255, 255], HyperWinAction::SetUniTabDevFsView(true));
        }

        match self.tab {
            HyperWinTab::Overview => self.render_overview(),
            HyperWinTab::FullStats => self.render_full_stats(),
            HyperWinTab::Processes => self.render_processes(),
            HyperWinTab::GpuRamGuard => self.render_gpu_guard(),
            HyperWinTab::Search => self.render_search(),
            HyperWinTab::StorageHygiene => self.render_storage_hygiene(),
            HyperWinTab::NetGpuGaming => {
                if self.net_tab_aaa_view {
                    render_aaa_gaming_tab_cards(&mut self.rgba, HW_W, HW_H, &self.aaa_gaming, &self.status_banner);
                    self.push_button(578, 540, 828, 586, "RE-RUN AAA BENCH", false, [95, 225, 175, 255], HyperWinAction::AuditAaaGaming);
                    self.push_button(840, 540, 1092, 586, "PREWARM PSO CACHE", false, [95, 185, 235, 255], HyperWinAction::PrewarmPsoCaches);
                    self.push_button(578, 600, 828, 646, "EXPORT 6GB AAA KIT", false, [235, 185, 95, 255], HyperWinAction::ExportAaaGamingKit);
                    self.push_button(840, 600, 1092, 646, "VIEW: NET/GPU", false, [135, 240, 185, 255], HyperWinAction::SetNetTabAaaView(false));
                } else {
                    self.render_net_gpu_gaming();
                }
            }
            HyperWinTab::SecurityShield => self.render_security_shield(),
            HyperWinTab::RtxVideoVsr => {
                if self.video_tab_stream4k60_view {
                    let cap_lbl = self.ultra_fps.dxgi_dup.capture_backend.clone();
                    let lock_on = self.stream4k60_lock_active;
                    let rep = self.stream4k60.clone();
                    render_stream4k60_tab_cards(&mut self.rgba, HW_W, HW_H, &rep, lock_on, &cap_lbl);
                    let lk = if lock_on { "4K60 LOCK: ACTIVE" } else { "LOCK 4K60 STREAM" };
                    self.push_button(578, 558, 828, 598, lk, lock_on, [95, 240, 185, 255], HyperWinAction::ToggleStream4k60Lock);
                    self.push_button(840, 558, 1092, 598, "RUN 4K60 BENCH", false, [95, 185, 235, 255], HyperWinAction::AuditStream4k60);
                    self.push_button(578, 610, 828, 650, "EXPORT 4K60 KIT", false, [235, 185, 95, 255], HyperWinAction::ExportStream4k60Kit);
                    self.push_button(840, 610, 1092, 650, "UNLOCK HAGS+WEB", false, [135, 225, 245, 255], HyperWinAction::ApplyStream4k60SystemUac);
                } else if self.video_tab_studio_view {
                    render_cam_encoder_tab_cards(&mut self.rgba, HW_W, HW_H, &self.cam_encoder, self.studio_profile_idx, &self.status_banner);
                    self.push_button(578, 540, 828, 586, "RE-RUN CAM/ENC BENCH", false, [95, 225, 175, 255], HyperWinAction::AuditCamEncoder);
                    self.push_button(840, 540, 1092, 586, "CYCLE PROFILE", false, [95, 185, 235, 255], HyperWinAction::CycleStudioProfile);
                    self.push_button(578, 600, 828, 646, "BOOST VIDEO CHAT", false, [235, 185, 95, 255], HyperWinAction::ApplyVideoChatBoost);
                    self.push_button(840, 600, 1092, 646, "EXPORT STUDIO KIT", false, [135, 240, 185, 255], HyperWinAction::ExportCamEncoderKit);
                } else {
                    self.render_rtx_video_vsr();
                }
            }
            HyperWinTab::HiFiAudio => self.render_hifi_audio(),
            HyperWinTab::UniversalOpt => {
                if self.uni_tab_devfs_view {
                    render_device_fs_web_tab_cards(&mut self.rgba, HW_W, HW_H, &self.dev_fs_web, &self.status_banner);
                    self.push_button(578, 540, 828, 586, "RE-RUN DEV/FS AUDIT", false, [95, 225, 175, 255], HyperWinAction::AuditDeviceFsWeb);
                    self.push_button(840, 540, 1092, 586, "CLEAN WEB CACHES", false, [95, 185, 235, 255], HyperWinAction::CleanSafeWebCaches);
                    self.push_button(578, 600, 828, 646, "OPT NTFS+PF (UAC)", false, [235, 185, 95, 255], HyperWinAction::OptimizeDeviceFsUac);
                    self.push_button(840, 600, 1092, 646, "EXPORT V3.8 KIT", false, [135, 240, 185, 255], HyperWinAction::ExportDeviceFsWebKit);
                } else {
                    self.render_universal_opt();
                }
            }
            HyperWinTab::CreatorWebOpt => {
                if self.creator_tab_math_view {
                    self.render_math_compiler_opt();
                } else {
                    self.render_creator_web_opt();
                }
            }
        }

        // Bottom Status Bar
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 0, 686, HW_W as i32, HW_H as i32, [15, 23, 38, 255], false);
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 0, 686, HW_W as i32, 687, [48, 86, 120, 255], false);
        let clip_status = trim_str(&self.status_banner, 128);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 14, 698, 1, &clip_status, [145, 235, 195, 255], true, true, false);
    }

    fn render_overview(&mut self) {
        self.draw_card(16, 142, 548, 398, "HYBRID P/E-CORE & ECOQOS GOVERNOR", [62, 118, 152, 255]);
        let cpu_l1 = format!("CPU: {}", trim_str(&self.report.hw.cpu_brand, 54));
        let cpu_l2 = format!(
            "CORES: {} LOGICAL (P={} MASK 0X{:X} | E={} MASK 0X{:X})",
            self.report.hw.logical_cpus,
            self.report.hw.p_core_threads,
            self.report.p_core_mask,
            self.report.hw.e_core_threads,
            self.report.e_core_mask
        );
        let cpu_l3 = format!(
            "CPU LOAD: {:.1}% | RAM USED: {}% ({} MB FREE / {} MB)",
            self.report.hw.cpu_busy_pct,
            self.report.hw.ram_used_pct,
            self.report.hw.ram_avail_mb,
            self.report.hw.ram_total_mb
        );
        let cpu_l4 = format!(
            "C2 SMOOTH SCORE: {:.3} (ZERO FLAPPING) | SWAR21 PARETO FRONTIER: {}",
            self.report.smooth_score, self.report.pareto_frontier_count
        );
        let cpu_l5 = format!(
            "BOOST P-CORE: {} | PARK E-CORE+ECO: {} | OS PROTECTED: {} | APPLIED: {}",
            self.report.pcore_boosted,
            self.report.ecore_parked,
            self.report.protected_skipped,
            self.report.actions_applied
        );
        for (i, ln) in [cpu_l1, cpu_l2, cpu_l3, cpu_l4, cpu_l5].iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 182 + (i as i32) * 26, 1, ln, [225, 238, 250, 255], true, true, false);
        }
        let bar_w = ((self.report.smooth_score.clamp(0.0, 1.0)) * 490.0) as i32;
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 28, 332, 518, 354, [24, 36, 54, 255], false);
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 28, 332, 28 + bar_w, 354, [78, 220, 165, 255], false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 34, 339, 1, "SYSTEM THERMAL/RAM/CPU HEADROOM BAR", [10, 18, 26, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 370, 1, "NO FAKE STANDBY-RAM PURGES — PURE WIN32 AFFINITY + ECOQOS", [145, 190, 215, 255], true, true, false);

        self.draw_card(566, 142, 1104, 398, "RTX 4050 OPTIMUS, HYPERSAT & S^3 DRIFT", [72, 130, 118, 255]);
        let g1 = format!("GPU: {}", trim_str(&self.report.hw.gpu.nvidia_name, 52));
        let g2 = format!("DGPU STATUS: {}", trim_str(&self.report.wakelock_detail, 56));
        let g3 = format!("HYPERSAT GUARD: {}", trim_str(&self.report.contention_detail, 54));
        let g4 = format!(
            "S3 GLOME SIMILARITY: {:.3} | BALTRIT64 CONFLICTS: {}",
            self.report.drift_sim, self.report.drift_conflicts
        );
        let g5 = format!("WATCHDOG: {}", trim_str(&self.report.leak_alert, 56));
        for (i, ln) in [g1, g2, g3, g4, g5].iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 182 + (i as i32) * 26, 1, ln, [225, 240, 240, 255], true, true, false);
        }
        self.push_button(578, 332, 676, 370, "YIELD VRAM", false, [235, 130, 95, 255], HyperWinAction::YieldAiVram);
        self.push_button(682, 332, 778, 370, "RE-INDEX", false, [95, 200, 235, 255], HyperWinAction::ReindexSearch);
        self.push_button(784, 332, 878, 370, "SNIFFNET", false, [110, 235, 175, 255], HyperWinAction::OpenSniffnet);
        self.push_button(884, 332, 984, 370, "CONVERTER", false, [110, 210, 255, 255], HyperWinAction::OpenHyperConverter);
        self.push_button(990, 332, 1090, 370, "RWKV CHAT", false, [185, 130, 255, 255], HyperWinAction::OpenRwkvChat);

        self.draw_card(16, 412, 1104, 674, "TOP LIVE PROCESSES (RLSLINUCB INTERACTION SCORE)", [62, 92, 132, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 448, 1, "PROCESS                 PID    RAM_MB  CLASS      PLACEMENT       UCB", [145, 210, 235, 255], true, true, false);
        for (row, p) in self.report.processes.iter().take(9).enumerate() {
            let y = 470 + (row as i32) * 21;
            let row_line = format!(
                "{:<23} {:<6} {:<7} {:<10} {:<15} {:.2}",
                trim_str(&p.name, 22),
                p.pid,
                p.ram_mb,
                p.class.label(),
                p.applied_note,
                p.interaction_ucb
            );
            let col = match p.class {
                ProcessClass::GameOrIde | ProcessClass::ForegroundBoost => [120, 245, 185, 255],
                ProcessClass::BrowserActive => [115, 225, 250, 255],
                ProcessClass::BackgroundNoise | ProcessClass::BrowserBackground => [245, 195, 110, 255],
                ProcessClass::ProtectedOs => [145, 170, 195, 255],
                _ => [225, 232, 242, 255],
            };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &row_line, col, true, true, false);
        }
    }

    fn render_processes(&mut self) {
        self.draw_card(16, 142, 1104, 674, "PROCESS AFFINITY, ECOQOS & PINNING", [62, 118, 152, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178, 1, "PROCESS                PID    RAM(MB)  CLASS      POLICY", [145, 215, 235, 255], true, true, false);
        let start = self.proc_scroll.min(self.report.processes.len().saturating_sub(1));
        let rows: Vec<_> = self.report.processes.iter().skip(start).take(13).cloned().collect();
        for (i, p) in rows.iter().enumerate() {
            let y = 202 + (i as i32) * 34;
            let line = format!(
                "{:<22} {:<6} {:<8} {:<10} {}",
                trim_str(&p.name, 21),
                p.pid,
                p.ram_mb,
                p.class.label(),
                p.applied_note
            );
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y + 7, 1, &line, [225, 235, 248, 255], true, true, false);
            if p.class != ProcessClass::ProtectedOs {
                self.push_button(690, y, 810, y + 26, "PIN P-CORE", false, [95, 225, 175, 255], HyperWinAction::PinProcessPCore(p.name.clone()));
                self.push_button(820, y, 955, y + 26, "PARK E+ECO", false, [235, 190, 95, 255], HyperWinAction::ParkProcessECore(p.name.clone()));
                self.push_button(965, y, 1085, y + 26, "AUTO RULE", false, [120, 165, 215, 255], HyperWinAction::ResetProcessRule(p.name.clone()));
            } else {
                draw_text_rgba(&mut self.rgba, HW_W, HW_H, 740, y + 7, 1, "WINDOWS PROTECTED (LOCKED SAFE)", [135, 165, 195, 255], true, true, false);
            }
        }
    }

    fn render_gpu_guard(&mut self) {
        self.draw_card(16, 142, 1104, 410, "RTX 4050 OPTIMUS WAKE-LOCK & HYPERSAT ADMISSION GUARD", [72, 130, 118, 255]);
        let lines = [
            format!("CONTENTION GUARD: {}", self.report.contention_detail),
            format!("BATTERY WAKELOCK RADAR: {}", self.report.wakelock_detail),
            format!("RAM: {} MB AVAILABLE OUT OF {} MB TOTAL ({}% USED)", self.report.hw.ram_avail_mb, self.report.hw.ram_total_mb, self.report.hw.ram_used_pct),
            format!("GPU DRIVER: {} | SM={} | TEMP={}C | UTIL={}%", self.report.hw.gpu.nvidia_driver, self.report.hw.gpu.nvidia_sm, self.report.hw.gpu.nvidia_temp_c, self.report.hw.gpu.nvidia_util_pct),
            format!("S3 GLOME SYSTEM DRIFT: {:.3} (CONFLICTS={}) | {}", self.report.drift_sim, self.report.drift_conflicts, self.report.leak_alert),
        ];
        for (i, ln) in lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 186 + (i as i32) * 32, 1, &trim_str(ln, 118), [230, 240, 248, 255], true, true, false);
        }
        self.push_button(28, 358, 320, 396, "UNLOAD IDLE OLLAMA VRAM", false, [235, 130, 95, 255], HyperWinAction::YieldAiVram);

        self.draw_card(16, 426, 1104, 674, "ACTIVE HEAVY RAM / GPU CONSUMERS", [62, 92, 132, 255]);
        for (i, p) in self.report.processes.iter().filter(|x| x.ram_mb >= 120).take(9).enumerate() {
            let y = 466 + (i as i32) * 22;
            let row = format!("{:<26} PID={:<6} RAM={} MB   THREADS={}   CLASS={}", trim_str(&p.name, 25), p.pid, p.ram_mb, p.threads, p.class.label());
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &row, [215, 232, 245, 255], true, true, false);
        }
    }

    fn render_search(&mut self) {
        self.draw_card(16, 142, 1104, 240, "BALTRIT64 SUB-MILLISECOND DESKTOP SEARCH (2.0 BPW POPCNT + LEXICAL)", [90, 150, 210, 255]);
        let box_border = if self.search_focused { [110, 245, 200, 255] } else { [70, 115, 165, 255] };
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, 28, 182, 740, 218, [12, 18, 30, 255], false);
        stroke_rect_rgba(&mut self.rgba, HW_W, HW_H, 28, 182, 740, 218, 1, box_border, false);
        let q_show = if self.search_query.is_empty() { "TYPE QUERY..." } else { self.search_query.as_str() };
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 38, 196, 1, &trim_str(q_show, 74), [240, 248, 255, 255], false, true, false);
        self.hit_boxes.push((RectI32 { x0: 28, y0: 182, x1: 740, y1: 218 }, HyperWinAction::FocusSearchInput));
        self.push_button(754, 182, 894, 218, "SEARCH NOW", false, [95, 225, 185, 255], HyperWinAction::RunSearch);
        self.push_button(906, 182, 1088, 218, "RE-INDEX FOLDERS", false, [95, 180, 235, 255], HyperWinAction::ReindexSearch);

        self.draw_card(16, 254, 1104, 674, "SEARCH RESULTS", [62, 118, 152, 255]);
        let stat = format!(
            "INDEXED SHARDS: {} | INDEX TIME: {:.1} MS | QUERY LATENCY: {:.1} US | HITS: {}",
            self.local_index.entries.len(), self.local_index.index_ms, self.search_us, self.search_hits.len()
        );
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 288, 1, &stat, [145, 225, 205, 255], true, true, false);
        let hits: Vec<_> = self.search_hits.iter().take(9).cloned().collect();
        for (i, h) in hits.iter().enumerate() {
            let y = 314 + (i as i32) * 38;
            let l1 = format!("[{:.2}] {}", h.score, trim_str(&h.path, 76));
            let l2 = format!("      {}", trim_str(&h.snippet, 82));
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &l1, [230, 242, 252, 255], false, true, false);
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y + 14, 1, &l2, [155, 185, 210, 255], false, true, false);
            self.push_button(896, y, 984, y + 26, "OPEN", false, [95, 220, 165, 255], HyperWinAction::OpenFile(h.path.clone()));
            self.push_button(994, y, 1090, y + 26, "REVEAL", false, [95, 180, 235, 255], HyperWinAction::RevealFile(h.path.clone()));
        }
    }

    fn render_storage_hygiene(&mut self) {
        self.draw_card(16, 142, 1104, 398, "COLD FOLDER .PTZ SOLID ARCHIVER (POLY4 SNAKE + RANS + DEDUP)", [90, 150, 140, 255]);
        let fl = format!("TARGET FOLDER: {}", trim_str(&self.cold_folder, 88));
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 190, 1, &fl, [225, 240, 245, 255], false, true, false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 222, 1, "Compresses cold backups, old builds, logs or media folders cleanly into solid .ptz archive next to folder.", [170, 205, 225, 255], false, true, false);
        self.push_button(28, 266, 250, 306, "PICK COLD FOLDER", false, [95, 180, 235, 255], HyperWinAction::PickColdFolder);
        self.push_button(268, 266, 560, 306, "ARCHIVE FOLDER TO .PTZ", false, [95, 225, 175, 255], HyperWinAction::CompressColdFolder);

        self.draw_card(16, 414, 1104, 674, "SAFE >24H TEMP HYGIENE (NO AGGRESSIVE REGISTRY OR STANDBY-RAM HACKS)", [125, 110, 82, 255]);
        let tline = format!(
            "SAFE STALE TEMP CANDIDATES (>24H .TMP/.LOG/.DMP/.BAK): {} FILES ({:.2} MB RECLAIMABLE)",
            self.temp_report.files.len(),
            (self.temp_report.total_bytes as f64) / (1024.0 * 1024.0)
        );
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 460, 1, &tline, [235, 225, 195, 255], true, true, false);
        self.push_button(28, 504, 240, 542, "SCAN SAFE %TEMP%", false, [95, 180, 235, 255], HyperWinAction::ScanTempHygiene);
        self.push_button(258, 504, 520, 542, "CLEAN SAFE >24H TEMP", false, [235, 155, 90, 255], HyperWinAction::CleanTempHygiene);
    }

    fn render_net_gpu_gaming(&mut self) {
        let igpu_cnt = self.gpu_prefs.iter().filter(|e| e.mode == GpuPrefMode::PowerSavingIgpu).count();
        let dgpu_cnt = self.gpu_prefs.iter().filter(|e| e.mode == GpuPrefMode::HighPerfDgpu).count();

        self.draw_card(16, 142, 548, 410, "IGPU ROUTING, THERMAL SLOPE & GAME BOOST", [72, 138, 128, 255]);
        let g_lines = [
            format!("DIRECTX PREFS: {} IGPU SAVED | {} RTX 4050 PINNED", igpu_cnt, dgpu_cnt),
            format!("SLOPE: {}", trim_str(&self.thermal_forecast.forecast_note, 52)),
            format!(
                "GAME DETECT: {} | BOOST: {}",
                if self.report.has_active_game { "ACTIVE" } else { "IDLE" },
                trim_str(&self.game_boost_status, 30)
            ),
            format!(
                "1MS TIMER={} | MEM PRIO={} | ROLE BROWSER={}",
                if self.cfg.game_timer_1ms { "ON" } else { "OFF" },
                if self.cfg.memory_priority_govern { "ON" } else { "OFF" },
                if self.cfg.browser_role_govern { "ON" } else { "OFF" }
            ),
            "ANTI-CHEAT GUARD: ZERO DLL HOOKS / VGK & EAC LOCKED SAFE".to_string(),
        ];
        for (i, ln) in g_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178 + (i as i32) * 26, 1, ln, [225, 238, 248, 255], true, true, false);
        }
        self.push_button(28, 316, 278, 352, "ROUTE BROWSERS->IGPU", false, [95, 225, 175, 255], HyperWinAction::RouteBrowsersIgpu);
        self.push_button(288, 316, 536, 352, "RESTORE GPU PREFS", false, [120, 170, 225, 255], HyperWinAction::RestoreBrowserGpuPrefs);
        self.push_button(28, 362, 202, 398, "PIN FG->RTX4050", false, [235, 145, 95, 255], HyperWinAction::PinFgAppToDgpu);
        self.push_button(212, 362, 372, 398, "1MS GAME TIMER", self.cfg.game_timer_1ms, [110, 220, 235, 255], HyperWinAction::ToggleGameTimer1ms);
        self.push_button(382, 362, 536, 398, "WIFI/GAME LOCK", self.cfg.wifi_scan_lock_on_game, [110, 220, 235, 255], HyperWinAction::ToggleWifiLockOnGame);

        self.draw_card(566, 142, 1104, 410, "WI-FI LINK, GATEWAY RTT & SCAN LOCK", [70, 125, 185, 255]);
        let ssid_s = if self.wifi.connected && !self.wifi.ssid.is_empty() {
            self.wifi.ssid.as_str()
        } else {
            "DISCONNECTED / ETHERNET"
        };
        let w_lines = [
            format!("WIFI SSID: {} | BAND: {}", trim_str(ssid_s, 22), self.wifi.band_label),
            format!("SIGNAL: {}% | RX: {} MBPS | TX: {} MBPS", self.wifi.signal_pct, self.wifi.rx_mbps, self.wifi.tx_mbps),
            format!(
                "GATEWAY ({}): RTT {:.1} MS | JITTER {:.1} MS",
                self.wifi.gateway_ip, self.wifi.gateway_rtt_ms, self.wifi.gateway_jitter_ms
            ),
            format!("BUFFERBLOAT: {}", trim_str(&self.wifi.bufferbloat_detail, 46)),
            format!(
                "BG SSID SCAN: {}",
                if self.wifi.scan_locked { "LOCKED (ANTI-STUTTER)" } else { "WINDOWS AUTO" }
            ),
        ];
        for (i, ln) in w_lines.iter().enumerate() {
            let col = if i == 3 && self.wifi.bufferbloat_detected {
                [245, 175, 95, 255]
            } else {
                [225, 238, 250, 255]
            };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 178 + (i as i32) * 26, 1, ln, col, true, true, false);
        }
        self.push_button(
            578,
            340,
            846,
            386,
            if self.wifi.scan_locked { "UNLOCK WIFI SCAN" } else { "LOCK WIFI BG SCAN" },
            self.wifi.scan_locked,
            [95, 230, 185, 255],
            HyperWinAction::ToggleWifiScanLock,
        );
        self.push_button(860, 340, 1090, 386, "PROBE LINK & DNS", false, [95, 180, 235, 255], HyperWinAction::BenchDnsPareto);

        self.draw_card(16, 424, 548, 674, "SWAR21 PARETO DNS LATENCY BENCHMARK", [62, 118, 152, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 458, 1, "RESOLVER        IP               MED     JIT     PARETO", [145, 210, 235, 255], true, true, false);
        let top_dns: Vec<_> = self.dns_results.iter().take(5).cloned().collect();
        for (i, d) in top_dns.iter().enumerate() {
            let y = 482 + (i as i32) * 23;
            let row = if d.median_ms > 0.0 || d.loss_pct > 0.0 {
                format!(
                    "{:<15} {:<16} {:>5.1}ms {:>5.1}ms {}",
                    trim_str(&d.name, 14),
                    d.ip,
                    d.median_ms,
                    d.jitter_ms,
                    if d.pareto_optimal { "BEST*" } else if d.loss_pct >= 100.0 { "TIMEOUT" } else { "DOM" }
                )
            } else {
                format!("{:<15} {:<16}   --      --    READY", trim_str(&d.name, 14), d.ip)
            };
            let col = if d.pareto_optimal {
                [115, 245, 180, 255]
            } else if d.loss_pct >= 100.0 {
                [235, 130, 120, 255]
            } else {
                [220, 232, 245, 255]
            };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &row, col, true, true, false);
        }
        self.push_button(28, 616, 178, 656, "BENCH DNS", false, [95, 220, 185, 255], HyperWinAction::BenchDnsPareto);
        self.push_button(188, 616, 386, 656, "APPLY BEST DNS", false, [235, 190, 95, 255], HyperWinAction::ApplyBestDns);
        self.push_button(396, 616, 536, 656, "DHCP DNS", false, [120, 165, 215, 255], HyperWinAction::ResetDhcpDns);

        self.draw_card(566, 424, 1104, 674, "NVME SLC HEADROOM, SHADERS & CRASHPADS", [120, 112, 82, 255]);
        let slc_tag = if self.storage_audit.nvme_slc_warn { "LOW <15% WARN!" } else { "SLC OK" };
        let s_lines = [
            format!(
                "C: FREE: {:.1} / {:.1} GB ({:.1}% - {})",
                self.storage_audit.sys_drive_free_gb,
                self.storage_audit.sys_drive_total_gb,
                self.storage_audit.sys_drive_free_pct,
                slc_tag
            ),
            format!("NVIDIA DXCACHE/GLCACHE: {:.1} MB (PRESERVED)", self.storage_audit.nvidia_dxcache_mb),
            format!("WINDOWS D3DSCACHE: {:.1} MB (PRESERVED)", self.storage_audit.d3d_scache_mb),
            format!(
                "BROWSER CRASHPADS: {} FILES ({:.2} MB SAFE CLEANABLE)",
                self.storage_audit.crashpad_files, self.storage_audit.browser_crashpad_mb
            ),
        ];
        for (i, ln) in s_lines.iter().enumerate() {
            let col = if i == 0 && self.storage_audit.nvme_slc_warn {
                [245, 175, 95, 255]
            } else {
                [235, 228, 200, 255]
            };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 466 + (i as i32) * 32, 1, ln, col, true, true, false);
        }
        self.push_button(578, 616, 868, 656, "CLEAN >1H CRASHPADS", false, [235, 155, 90, 255], HyperWinAction::CleanBrowserCrashpads);
    }

    fn render_security_shield(&mut self) {
        self.draw_card(16, 142, 548, 410, "WIN11 POSTURE (HYPERSAT FORMAL VERIFY)", [72, 145, 118, 255]);
        let post_hdr = format!(
            "{} | HOSTS REDIRECTS: {}",
            trim_str(&self.security.posture.unsat_summary, 42),
            self.security.posture.hosts_redirects
        );
        let post_col = if self.security.posture.hypersat_sat {
            [115, 245, 180, 255]
        } else {
            [245, 185, 95, 255]
        };
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178, 1, &post_hdr, post_col, true, true, false);
        let items: Vec<_> = self.security.posture.items.iter().take(6).cloned().collect();
        for (i, it) in items.iter().enumerate() {
            let y = 204 + (i as i32) * 24;
            let row = format!(
                "{:<4} {:<24} {}",
                if it.passed { "OK" } else { "WARN" },
                trim_str(&it.label, 23),
                trim_str(&it.detail, 24)
            );
            let col = if it.passed { [220, 238, 248, 255] } else { [245, 165, 95, 255] };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &row, col, true, true, false);
        }
        self.push_button(28, 362, 276, 398, "RUN SECURITY SCAN", false, [95, 225, 175, 255], HyperWinAction::RunSecurityScan);
        self.push_button(288, 362, 536, 398, "CLEAR CLIPBOARD", false, [95, 180, 235, 255], HyperWinAction::ClearClipboardNow);

        self.draw_card(566, 142, 1104, 410, "MASQUERADE, WIFI EVIL-TWIN & CANARY", [135, 110, 82, 255]);
        let top_alert = self
            .security
            .process_alerts
            .first()
            .map(|a| format!("{} [{}] {}", a.name, a.trust.trust_label(), a.reason))
            .unwrap_or_else(|| "Zero masquerade or unsigned Temp/Download threats".to_string());
        let ns = &self.security.netshield;
        let ns_line = if ns.max_score > 0 {
            format!(
                "NETSHIELD: {}/{} | LHL RNG {}/{} | DOH {} | TS {}",
                ns.score,
                ns.max_score,
                ns.rng_passed,
                ns.rng_total,
                if ns.auto_doh_ok { "ON" } else { "WARN" },
                if ns.tcp_ts_privacy_ok { "PRIV" } else { "LEAK" }
            )
        } else {
            "NETSHIELD: CLICK RUN SECURITY SCAN FOR LIVE AUDIT".to_string()
        };
        let ns_col = if ns.max_score > 0 && ns.score == ns.max_score {
            [125, 240, 180, 255]
        } else {
            [245, 185, 95, 255]
        };
        let sec_lines = [
            (
                format!("PROCESS RADAR: {} ALERTS ({} HIGH)", self.security.process_alerts.len(), self.security.masquerade_count),
                if self.security.masquerade_count > 0 { [245, 125, 115, 255] } else { [125, 240, 180, 255] },
            ),
            (
                format!("TOP FINDING: {}", trim_str(&top_alert, 46)),
                [225, 238, 250, 255],
            ),
            (
                format!("WIFI GUARD: {}", trim_str(&self.security.wifi_trust.detail, 46)),
                if self.security.wifi_trust.warning { [245, 165, 95, 255] } else { [180, 235, 220, 255] },
            ),
            (
                format!("CANARY SENTINEL: {}", trim_str(&self.security.canary.detail, 42)),
                if self.security.canary.intact { [220, 235, 245, 255] } else { [245, 110, 110, 255] },
            ),
            (ns_line, ns_col),
        ];
        for (i, (ln, col)) in sec_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 178 + (i as i32) * 32, 1, ln, *col, true, true, false);
        }
        self.push_button(578, 362, 826, 398, "TRUST CURRENT WIFI", false, [95, 225, 185, 255], HyperWinAction::TrustCurrentWifi);
        self.push_button(838, 362, 1090, 398, "ARM/CHECK CANARY", false, [235, 185, 95, 255], HyperWinAction::ArmOrCheckCanary);

        self.draw_card(16, 424, 548, 674, "PERSISTENCE & STARTUP BASELINE DIFF", [62, 118, 152, 255]);
        let p_sum = format!(
            "ENTRIES: {} | NEW: {} | REMOVED: {} | IFEO HIJACKS: {}",
            self.security.persistence.entries.len(),
            self.security.persistence.added.len(),
            self.security.persistence.removed.len(),
            self.security.persistence.ifeo_hijacks.len()
        );
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 458, 1, &p_sum, [145, 220, 240, 255], true, true, false);
        let p_show: Vec<_> = if !self.security.persistence.added.is_empty() {
            self.security
                .persistence
                .added
                .iter()
                .take(5)
                .map(|e| (format!("+ [{}] {}: {}", e.source, e.name, e.command), [245, 185, 95, 255]))
                .collect()
        } else {
            self.security
                .persistence
                .entries
                .iter()
                .take(5)
                .map(|e| (format!("[{}] {}: {}", e.source, e.name, e.command), [220, 232, 245, 255]))
                .collect()
        };
        for (i, (ln, col)) in p_show.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 484 + (i as i32) * 23, 1, &trim_str(ln, 58), *col, true, true, false);
        }
        self.push_button(28, 616, 300, 656, "ACCEPT STARTUP BASELINE", false, [95, 220, 185, 255], HyperWinAction::AcceptPersistenceBaseline);
        self.push_button(312, 616, 536, 656, "NETSHIELD BOOST", false, [105, 230, 210, 255], HyperWinAction::OpenNetShield);

        self.draw_card(566, 424, 1104, 674, "OUTBOUND TCP RADAR & FIREWALL GUARD", [75, 115, 170, 255]);
        let (sn_hdr, sn_rows) = format_sniffnet_watch_summary_rows(&self.sniffnet_watch, 3);
        let tcp_sum = format!("TCP: {} | SUSPECT: {} | {}", self.security.outbound_tcp.len(), self.security.suspect_tcp_count, sn_hdr);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 458, 1, &trim_str(&tcp_sum, 66), [145, 220, 240, 255], true, true, false);
        let mut draw_y = 484i32;
        for (ln, alert) in sn_rows {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, draw_y, 1, &trim_str(&ln, 58), if alert { [250, 145, 100, 255] } else { [230, 210, 130, 255] }, true, true, false);
            draw_y += 23;
        }
        let rem_tcp = ((600 - draw_y) / 23).max(0) as usize;
        for c in self.security.outbound_tcp.iter().take(rem_tcp) {
            let row = format!("{:<16} -> {:<15}:{:<5} {} {}", trim_str(&c.proc_name, 15), c.remote_ip, c.remote_port, c.state_label, if c.suspicious { "SUSPECT!" } else { "OK" });
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, draw_y, 1, &trim_str(&row, 58), if c.suspicious { [245, 150, 95, 255] } else { [220, 232, 245, 255] }, true, true, false);
            draw_y += 23;
        }
        self.push_button(578, 616, 898, 656, "BLOCK TOP SUSPECT (FIREWALL)", false, [235, 125, 110, 255], HyperWinAction::BlockTopSuspectFirewall);
        self.push_button(910, 616, 1090, 656, "OPEN SNIFFNET", false, [110, 235, 175, 255], HyperWinAction::OpenSniffnet);
    }

    fn draw_sparkline_rgba(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        title: &str,
        samples: &std::collections::VecDeque<f32>,
        max_scale: f32,
        bar_col: [u8; 4],
    ) {
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, x0, y0, 1, title, [185, 225, 240, 255], true, true, false);
        let gy0 = y0 + 14;
        fill_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, gy0, x1, y1, [12, 18, 30, 255], false);
        stroke_rect_rgba(&mut self.rgba, HW_W, HW_H, x0, gy0, x1, y1, 1, [46, 70, 96, 255], false);
        let gh = (y1 - gy0 - 2).max(4);
        let gw = (x1 - x0 - 4).max(10);
        let n = samples.len().min(60);
        if n > 0 {
            let slot = (gw as f32) / 60.0;
            let start_x = x1 - 2 - ((n as f32) * slot) as i32;
            for (idx, &val) in samples.iter().enumerate() {
                let norm = (val / max_scale.max(1.0)).clamp(0.03, 1.0);
                let bh = ((norm * (gh as f32)) as i32).max(2);
                let bx0 = start_x + ((idx as f32) * slot) as i32;
                let bx1 = (bx0 + (slot as i32).max(2) - 1).min(x1 - 2);
                fill_rect_rgba(&mut self.rgba, HW_W, HW_H, bx0, y1 - 1 - bh, bx1, y1 - 1, bar_col, false);
            }
        }
    }

    fn render_full_stats(&mut self) {
        let d = self.display_audit.clone();
        let g = self.deep_gpu.clone();
        self.draw_card(16, 142, 548, 410, "GPU CLOCKS, DISPLAY HZ, VRR, HAGS & MMCSS", [72, 145, 132, 255]);
        let hz_warn = if d.hz_suboptimal { "SUBOPTIMAL!" } else { "NATIVE MAX" };
        let g_lines = [
            format!(
                "RTX CLOCKS: CORE {} MHZ | MEM {} MHZ | PWR {:.1}W | {}",
                g.gr_clock_mhz,
                g.mem_clock_mhz,
                g.power_draw_w,
                if g.pstate.is_empty() { "P?" } else { g.pstate.as_str() }
            ),
            format!(
                "GPU LOAD: {}% CORE | {}% MEM CTRL | VRAM {}/{} MB ({}C)",
                g.gpu_util_pct.max(self.report.hw.gpu.nvidia_util_pct),
                g.mem_ctrl_util_pct,
                self.thermal_forecast.vram_used_mb,
                self.report.hw.gpu.nvidia_vram_total_mb,
                self.report.hw.gpu.nvidia_temp_c
            ),
            format!(
                "DISPLAY: {}X{} @ {} HZ (MAX {} HZ - {}) | CAP={} FPS",
                d.width, d.height, d.current_hz, d.max_hz, hz_warn, d.recommended_fps_cap
            ),
            format!(
                "PIPELINE: HAGS={} | FLIP-OPT={} | VRR={} | IDX={}/100",
                if d.hags_enabled { "ON" } else { "OFF" },
                if d.windowed_opt_enabled { "ON" } else { "OFF" },
                if d.vrr_enabled { "ON" } else { "OFF" },
                d.render_stability_index
            ),
            format!(
                "MMCSS GAMES: GPU_PRIO={} PRIO={} CAT={} | {}",
                d.mmcss_gpu_priority,
                d.mmcss_priority,
                trim_str(&d.mmcss_sched_cat, 10),
                trim_str(&self.dlss_summary, 20)
            ),
        ];
        for (i, ln) in g_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178 + (i as i32) * 28, 1, ln, [225, 240, 248, 255], true, true, false);
        }
        self.push_button(28, 358, 290, 396, "ENABLE WIN11 FLIP+VRR", d.windowed_opt_enabled && d.vrr_enabled, [95, 225, 185, 255], HyperWinAction::EnableWin11FlipVrr);
        self.push_button(302, 358, 534, 396, "COPY FULL STATS", false, [95, 185, 235, 255], HyperWinAction::CopyFullStats);

        self.draw_card(566, 142, 1104, 410, "60-SAMPLE LIVE TELEMETRY SPARKLINES", [70, 125, 185, 255]);
        let cpu_s = self.stats_history.cpu_pct.clone();
        let tmp_s = self.stats_history.gpu_temp_c.clone();
        let vrm_s = self.stats_history.vram_pct.clone();
        let rtt_s = self.stats_history.gw_rtt_ms.clone();
        let (gw_min, gw_p95) = self.stats_history.gw_rtt_min_p95();
        self.draw_sparkline_rgba(578, 176, 828, 282, &format!("CPU BUSY {:.1}%", self.report.hw.cpu_busy_pct), &cpu_s, 100.0, [95, 225, 175, 255]);
        self.draw_sparkline_rgba(842, 176, 1092, 282, &format!("GPU TEMP {}C", self.report.hw.gpu.nvidia_temp_c), &tmp_s, 95.0, [245, 175, 95, 255]);
        self.draw_sparkline_rgba(578, 294, 828, 400, &format!("RTX VRAM {}%", self.thermal_forecast.vram_used_pct), &vrm_s, 100.0, [110, 210, 245, 255]);
        self.draw_sparkline_rgba(842, 294, 1092, 400, &format!("GW RTT {:.1}MS (P95 {:.1})", self.wifi.gateway_rtt_ms, gw_p95), &rtt_s, 40.0, [185, 145, 245, 255]);

        self.draw_card(16, 424, 548, 674, "HYBRID SCHEDULER, RAM, NVME & SESSION IMPACT", [62, 118, 152, 255]);
        let threads_tot: u32 = self.report.processes.iter().map(|p| p.threads).sum();
        let s_lines = [
            format!(
                "DAEMON: HYPERWIN GOVERNOR 2.5 (PID {}) | UPTIME {}S | TICKS {}",
                std::process::id(),
                self.stats_history.uptime_secs(),
                self.stats_history.ticks_total
            ),
            format!(
                "THREADS: {} ACROSS {} PROCS | SMOOTH={:.3} | PARETO={}",
                threads_tot,
                self.report.processes.len(),
                self.report.smooth_score,
                self.report.pareto_frontier_count
            ),
            format!(
                "CUMULATIVE: P-BOOST={} | E-PARK={} | MEM-PRIO={} | YIELDS={}",
                self.stats_history.total_pcore_boosts,
                self.stats_history.total_ecore_parks,
                self.stats_history.total_mem_prio_applied,
                self.stats_history.total_vram_yields
            ),
            format!(
                "RAM & STORAGE: FREE {}/{}MB ({}%) | C: {:.1}% FREE | DX={:.0}MB",
                self.report.hw.ram_avail_mb,
                self.report.hw.ram_total_mb,
                self.report.hw.ram_used_pct,
                self.storage_audit.sys_drive_free_pct,
                self.storage_audit.nvidia_dxcache_mb
            ),
        ];
        for (i, ln) in s_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 462 + (i as i32) * 32, 1, ln, [225, 236, 248, 255], true, true, false);
        }
        self.push_button(28, 616, 268, 656, "REFRESH ALL STATS", false, [95, 220, 185, 255], HyperWinAction::RefreshFullStats);

        self.draw_card(566, 424, 1104, 674, "NETWORK THROUGHPUT, WI-FI, DNS & SECURITY SUMMARY", [95, 115, 155, 255]);
        let best_dns = self
            .dns_results
            .first()
            .map(|x| format!("{} ({:.1}ms)", x.ip, x.median_ms))
            .unwrap_or_else(|| "none".into());
        let n_lines = [
            format!(
                "WIFI: {} | {} | SIG {}% | {}/{}",
                trim_str(&self.wifi.ssid, 12),
                trim_str(&self.wifi.band_label, 14),
                self.wifi.signal_pct,
                self.wifi.wifi_auth_label,
                self.wifi.wifi_cipher_label
            ),
            format!(
                "THROUGHPUT: LINK {}/{} MBPS | LIVE RX {:.1} TX {:.1} KB/S",
                self.wifi.rx_mbps,
                self.wifi.tx_mbps,
                self.stats_history.last_rx_kbps,
                self.stats_history.last_tx_kbps
            ),
            format!(
                "LATENCY: GW MIN {:.1} / P95 {:.1} / JIT {:.1} MS | BLOAT={}",
                gw_min, gw_p95, self.wifi.gateway_jitter_ms, self.stats_history.bufferbloat_events
            ),
            format!(
                "SEC: SAT {}/{} | NS {}/{} | MASQ={} | TCP={} | DNS {}",
                self.security.posture.passed_count,
                self.security.posture.total_count,
                self.security.netshield.score,
                self.security.netshield.max_score,
                self.security.masquerade_count,
                self.security.outbound_tcp.len(),
                best_dns
            ),
        ];
        for (i, ln) in n_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 462 + (i as i32) * 32, 1, ln, [225, 238, 248, 255], true, true, false);
        }
    }

    fn render_rtx_video_vsr(&mut self) {
        let r = self.rtx_vsr.clone();
        let v = self.video_fps.clone();
        let sy = self.video_sync.clone();
        let e = &r.engine;
        self.draw_card(16, 142, 548, 410, "DWM VBLANK PLL, VIDEO ENGINE & MMCSS PLAYBACK", [72, 145, 132, 255]);
        let eng_lines = [
            format!(
                "NVAPI={} VER={} | NGX={} | CUVID={} | CUDA={}",
                if e.nvapi_initialized { "OK" } else { "NO" },
                e.nvapi_driver_ver,
                if e.ngx_core_installed { "OK" } else { "NO" },
                if e.nvcuvid_present { "OK" } else { "NO" },
                if v.cadence.cuda_nvrtc_ready { "OK" } else { "NO" }
            ),
            format!(
                "SILICON: NVOF={} NVENC={} AV1={} HAGS={}",
                if self.ultra_fps.nvof_fg.silicon.nvof_api_ver.is_empty() { "?" } else { self.ultra_fps.nvof_fg.silicon.nvof_api_ver.as_str() },
                if self.ultra_fps.nvof_fg.silicon.nvenc_api_ver.is_empty() { "?" } else { self.ultra_fps.nvof_fg.silicon.nvenc_api_ver.as_str() },
                if self.ultra_fps.nvof_fg.silicon.nvdec_av1_ok { "OK" } else { "NO" },
                if self.display_audit.hags_enabled { "ON" } else { "OFF" }
            ),
            format!(
                "CLOCKS: {} | GR={} MEM={} VID={}MHZ | {:.1}W NVDEC={}%",
                if e.pstate.is_empty() { "P?" } else { e.pstate.as_str() },
                e.gr_clock_mhz,
                e.mem_clock_mhz,
                e.video_clock_mhz,
                e.power_draw_w,
                e.decoder_util_pct
            ),
            format!(
                "MMCSS PB: GPU={} CAT={} | MPO={} VRR={}",
                v.cadence.mmcss_playback_gpu_prio,
                trim_str(&v.cadence.mmcss_playback_cat, 6),
                if self.ultra_fps.mpo_directflip_ready { "ON" } else { "OFF" },
                if self.display_audit.vrr_enabled { "ON" } else { "OFF" }
            ),
            format!(
                "DWM PLL: {:.4}HZ ({:+.0}PPM 24P) | LATE={} DROP={}",
                sy.dwm.exact_hz, sy.dwm.ppm_vs_24p, sy.dwm.frames_late, sy.dwm.frames_dropped
            ),
        ];
        for (i, ln) in eng_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178 + (i as i32) * 28, 1, ln, [225, 240, 248, 255], true, true, false);
        }
        self.push_button(28, 356, 268, 396, "AUDIT VSR + DWM PLL", false, [95, 225, 185, 255], HyperWinAction::AuditRtxVsr);
        self.push_button(280, 356, 534, 396, &format!("MODE: {}", trim_str(self.vsr_override.label(), 20)), false, [95, 185, 235, 255], HyperWinAction::CycleVsrTargetMode);

        self.draw_card(566, 142, 1104, 410, "NV12 PINNED 3-STREAM, 9:16 PORTRAIT & ADA NVOF", [70, 125, 185, 255]);
        let uf = &self.ultra_fps;
        let nf = &uf.nvof_fg;
        let nm = &uf.nv12_multires;
        let pt = &uf.portrait_tiktok;
        let k1080 = nm.rows.iter().find(|row| row.label == "1080p");
        let k4 = nm.rows.iter().find(|row| row.label == "4K");
        let p1080 = pt.rows.iter().find(|row| row.label == "FHD_9x16");
        let p4k = pt.rows.iter().find(|row| row.label == "4K_9x16");
        let lfg_running = self.live_fg_stats.running;
        let lfg_src_fps = (self.live_fg_stats.unique_src_fps_x10 as f32) / 10.0;
        let lfg_out_fps = (self.live_fg_stats.output_fps_x10 as f32) / 10.0;
        let cap_label = if uf.dxgi_dup.capture_backend.is_empty() {
            if uf.dxgi_dup.ok { "OK" } else { "NO" }
        } else {
            uf.dxgi_dup.capture_backend.as_str()
        };
        let sat_col = if r.hypersat_sat { [125, 242, 185, 255] } else { [245, 175, 95, 255] };
        let wd_lines = [
            (
                format!(
                    "NV12 4K={:.0}FPS PP3S={:.0}FPS | 1080P={:.0}FPS",
                    k4.map(|x| x.kernel_fps).unwrap_or(0.0),
                    k4.map(|x| x.pingpong_e2e_fps).unwrap_or(0.0),
                    k1080.map(|x| x.kernel_fps).unwrap_or(0.0),
                ),
                [145, 242, 195, 255],
            ),
            (
                format!(
                    "9:16 TIKTOK 1080P={:.0}FPS 4K={:.0}FPS (-81% H2D)",
                    p1080.map(|x| x.pingpong_e2e_fps).unwrap_or(0.0),
                    p4k.map(|x| x.pingpong_e2e_fps).unwrap_or(0.0),
                ),
                [205, 240, 225, 255],
            ),
            (
                format!(
                    "ROI={:.2}X HUD_GUARD={:.1}% | OFA_ROI={} ({:.0}FPS)",
                    pt.auto_roi.roi_speedup_x,
                    pt.hud_protected_pct,
                    nf.roi_hw_supported,
                    nf.total_2x_fps
                ),
                sat_col,
            ),
            (
                format!(
                    "CAP: {} | 25->60=5/12 | -4%PAL=6:1",
                    trim_str(cap_label, 18),
                ),
                [225, 240, 250, 255],
            ),
            (
                format!(
                    "LIVE FG: {} | SRC={:.0}FPS -> OUT={:.0}FPS",
                    if lfg_running { "ON (CTRL+ALT+F)" } else { "STANDBY" },
                    lfg_src_fps,
                    lfg_out_fps
                ),
                if lfg_running { [125, 245, 180, 255] } else { [175, 225, 245, 255] },
            ),
        ];
        for (i, (ln, col)) in wd_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 178 + (i as i32) * 28, 1, ln, *col, true, true, false);
        }
        self.push_button(578, 356, 828, 396, "RUN OFA+ULTRA BENCH", false, [95, 225, 175, 255], HyperWinAction::RunVideoFpsQualityBench);
        self.push_button(840, 356, 1092, 396, "EXPORT V2.9 ULTRA KIT", false, [235, 185, 95, 255], HyperWinAction::ExportV24RenderSuite);

        self.draw_card(16, 424, 548, 674, "SWAR21 PARETO & SEAM_TRIT64 QUALITY BENCH", [62, 118, 152, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 458, 1, "UPSCALER MODE               FPS   SEAM_FREE TRIT STATE", [145, 215, 238, 255], true, true, false);
        for (i, row_b) in v.bench.rows.iter().take(4).enumerate() {
            let y = 484 + (i as i32) * 28;
            let state = if row_b.recommended { "BEST*" } else if row_b.pareto_optimal { "PARETO" } else { "DOM" };
            let line = format!(
                "{:<27} {:>5.1}  {:>5.1}%   {:>2}   {}",
                trim_str(&row_b.mode_name, 26),
                row_b.effective_fps,
                row_b.seam_free_pct,
                row_b.seam_trit_bits,
                state
            );
            let col = if row_b.recommended { [115, 245, 180, 255] } else if row_b.pareto_optimal { [160, 225, 245, 255] } else { [180, 195, 215, 255] };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, y, 1, &line, col, true, true, false);
        }
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 616, 1, &trim_str(&r.policy_reason, 60), [160, 205, 225, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 642, 1, &format!("DUAL ENGINE: {}", trim_str(&v.dual_engine_note, 48)), [145, 225, 195, 255], true, true, false);

        self.draw_card(566, 424, 1104, 674, "OPTIMUS APP ROUTING, LIVE 144FPS FG & HAGS", [120, 112, 82, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 458, 1, "APP              STATE    DIRECTX GPU ROUTE       VSR", [225, 215, 175, 255], true, true, false);
        let installed_apps: Vec<_> = r.app_routes.iter().filter(|a| a.installed).take(3).cloned().collect();
        for (i, a) in installed_apps.iter().enumerate() {
            let y = 482 + (i as i32) * 26;
            let row = format!(
                "{:<16} {:<8} {:<23} {}",
                trim_str(&a.app_name, 15),
                if a.running { "RUNNING" } else { "IDLE" },
                trim_str(a.gpu_mode.gpu_pref_label(), 22),
                if a.rtx_vsr_ready { "READY" } else { "OFF" }
            );
            let col = if a.rtx_vsr_ready { [125, 242, 185, 255] } else { [225, 232, 245, 255] };
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, y, 1, &row, col, true, true, false);
        }
        let fg_lbl = if lfg_running { "LIVE 144FPS FG: ON" } else { "LIVE 144FPS FG: OFF" };
        self.push_button(578, 568, 834, 606, fg_lbl, lfg_running, [110, 240, 180, 255], HyperWinAction::ToggleLiveFrameGen);
        let hags_lbl = if self.display_audit.hags_enabled { "WIN11 HAGS: ACTIVE" } else { "UNLOCK WIN11 HAGS" };
        self.push_button(844, 568, 1092, 606, hags_lbl, self.display_audit.hags_enabled, [120, 200, 245, 255], HyperWinAction::UnlockHagsAdmin);
        self.push_button(578, 616, 770, 656, "OPTIMIZE ALL ULTRA", false, [95, 235, 185, 255], HyperWinAction::OptimizeAllVideoSync);
        self.push_button(778, 616, 946, 656, "DUAL VSR SPLIT", false, [95, 195, 235, 255], HyperWinAction::ApplyDualBrowserVsrSplit);
        self.push_button(954, 616, 1092, 656, "PIN VIDEO->RTX", false, [235, 165, 95, 255], HyperWinAction::PinVideoAppsToRtxVsr);
    }

    fn render_hifi_audio(&mut self) {
        if self.hifi_tab_speech_view {
            let s = self.speech_suite.clone();
            render_hyperspeech_tab_cards(&mut self.rgba, HW_W, HW_H, &s);
            self.push_button(578, 534, 828, 580, "RE-AUDIT SPEECH", false, [95, 225, 175, 255], HyperWinAction::AuditHyperSpeech);
            self.push_button(840, 534, 1092, 580, "UNLOCK ONECORE", false, [235, 185, 95, 255], HyperWinAction::UnlockOneCoreVoices);
            self.push_button(578, 594, 828, 640, "TEST HIFI VOICE", false, [95, 185, 235, 255], HyperWinAction::TestHyperSpeechVoice);
            self.push_button(840, 594, 1092, 640, "EXPORT SPEECH KIT", false, [135, 240, 185, 255], HyperWinAction::ExportHyperSpeechKit);
            return;
        }
        let a = self.hifi_audio.clone();
        let def_ep = a
            .default_endpoint_idx
            .and_then(|i| a.endpoints.get(i))
            .or_else(|| a.endpoints.first());

        self.draw_card(16, 142, 548, 410, "WASAPI HARDWARE ENDPOINTS & 24-BIT MATRIX", [62, 118, 152, 255]);
        let mut ep_lines = Vec::new();
        ep_lines.push((
            format!("WASAPI: {}", trim_str(&a.wasapi_note, 48)),
            if a.wasapi_ok { [135, 242, 185, 255] } else { [245, 175, 95, 255] },
        ));
        if let Some(ep) = def_ep {
            ep_lines.push((format!("DEFAULT: {}", trim_str(&ep.name, 48)), [225, 242, 250, 255]));
            ep_lines.push((
                format!(
                    "MIX: {}B / {}HZ / {}CH {} | PERIOD={:.2}MS (MIN {:.2})",
                    ep.mix_bits,
                    ep.mix_rate_hz,
                    ep.mix_channels,
                    if ep.mix_is_float { "FLT" } else { "PCM" },
                    ep.default_period_ms,
                    ep.min_period_ms
                ),
                [185, 230, 248, 255],
            ));
            ep_lines.push((
                format!(
                    "IAUDIOCLIENT3 ENGINE: MIN={:.2}MS | DEF={:.2}MS",
                    ep.shared_engine_min_ms, ep.shared_engine_def_ms
                ),
                [185, 230, 248, 255],
            ));
            ep_lines.push((
                format!(
                    "24B EXCL: 48K={} 88.2K={} 96K={} 192K={}",
                    ep.supports_24b_48k, ep.supports_24b_88k, ep.supports_24b_96k, ep.supports_24b_192k
                ),
                [145, 242, 195, 255],
            ));
        } else {
            ep_lines.push(("NO ACTIVE WASAPI RENDER ENDPOINT DETECTED".to_string(), [245, 175, 95, 255]));
        }
        let others: Vec<String> = a
            .endpoints
            .iter()
            .filter(|e| !e.is_default)
            .take(2)
            .map(|e| trim_str(&e.name, 22))
            .collect();
        let other_txt = if others.is_empty() {
            "NONE".to_string()
        } else {
            others.join(" | ")
        };
        ep_lines.push((format!("OTHER: {}", trim_str(&other_txt, 48)), [175, 205, 225, 255]));
        ep_lines.push(("96/192KHZ = EXACT 2X/4X OF 48K (0 FRAC JITTER VS 68K)".to_string(), [160, 215, 235, 255]));
        for (i, (ln, col)) in ep_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178 + (i as i32) * 30, 1, ln, *col, true, true, false);
        }

        self.draw_card(566, 142, 1104, 410, "AVX2 24-BIT / 96KHZ HI-FI DSP ENGINE", [70, 125, 185, 255]);
        let d = &a.dsp_bench;
        let dsp_lines = [
            (
                format!(
                    "HALFBAND 2X: {} | SCORE={:.3}",
                    if d.avx2_fma_used { "AVX2+FMA ACTIVE" } else { "SCALAR" },
                    a.hifi_score
                ),
                [145, 242, 195, 255],
            ),
            (
                format!(
                    "48->96KHZ 10MS: {:.1}US VS {:.1}US ({:.2}X | {:.0}X RT)",
                    d.block_10ms_us, d.scalar_10ms_us, d.avx2_speedup_x, d.realtime_headroom_x
                ),
                [205, 240, 225, 255],
            ),
            (
                format!(
                    "AVX2 PARITY DIFF: {:.2E} | BALTRIT SKIP={:.1}%",
                    d.avx2_vs_scalar_max_diff, d.silence_skip_pct
                ),
                [225, 240, 250, 255],
            ),
            (
                format!("ASINH PEAK GUARD: {:.2}DBFS (ANTI-CAUDIOLIMITER)", d.true_peak_ceiling_dbfs),
                [185, 235, 250, 255],
            ),
            (
                format!("24-BIT ULTRASONIC POLY4 DITHER SNR: {:.1} DB", d.ultrasonic_24b_snr_db),
                [135, 245, 185, 255],
            ),
            ("S^3 GLOME AIR: PHASE-COHERENT 12-20KHZ RECOVERY READY".to_string(), [175, 220, 245, 255]),
        ];
        for (i, (ln, col)) in dsp_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 178 + (i as i32) * 32, 1, ln, *col, true, true, false);
        }

        self.draw_card(16, 424, 548, 674, "REAL-TIME AUDIO SCHEDULER & DPC GUARD", [78, 128, 112, 255]);
        let sc = &a.scheduler;
        let sch_lines = [
            (
                format!("AUDIODG.EXE: {} (PIN={})", trim_str(&sc.audiodg_access_note, 34), sc.audiodg_pcore_pinned),
                [220, 240, 248, 255],
            ),
            (
                format!(
                    "MMCSS PRO AUDIO: PRIO={} CAT={} SFIO={}",
                    sc.pro_audio_priority, trim_str(&sc.pro_audio_category, 10), trim_str(&sc.pro_audio_sfio, 8)
                ),
                [185, 230, 245, 255],
            ),
            (
                format!(
                    "LATENCY SENSITIVE: {} | MMCSS OPTIMAL={}",
                    sc.pro_audio_latency_sensitive, sc.mmcss_optimal
                ),
                if sc.mmcss_optimal { [135, 242, 185, 255] } else { [245, 185, 95, 255] },
            ),
            (
                format!(
                    "MMCSS AUDIO: PRIO={} CAT={} SFIO={}",
                    sc.audio_priority, trim_str(&sc.audio_category, 10), trim_str(&sc.audio_sfio, 8)
                ),
                [185, 225, 240, 255],
            ),
            (
                format!(
                    "DPC GUARD: WIFI_SCAN_LOCK={} | GPU_P0_LEAK={}",
                    self.wifi.scan_locked, self.rtx_vsr.idle_p0_leak
                ),
                [175, 225, 240, 255],
            ),
            ("BYPASS WINDOWS CAUDIOLIMITER VIA EXCLUSIVE 24B/96K".to_string(), [160, 215, 235, 255]),
        ];
        for (i, (ln, col)) in sch_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 460 + (i as i32) * 32, 1, ln, *col, true, true, false);
        }

        self.draw_card(566, 424, 1104, 674, "HI-FI 24-BIT / 96-192 KHZ CONTROLS & KIT", [120, 112, 82, 255]);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 462, 1, "INTEGER 96/192KHZ LOCK + MMCSS PRO AUDIO + MPV WASAPI", [225, 215, 175, 255], true, true, false);
        draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 492, 1, "EXPORTS MPV_HIFI_WASAPI_24BIT_96KHZ.CONF & -0.5DB GUARD", [175, 220, 240, 255], true, true, false);
        self.push_button(578, 534, 828, 580, "AUDIT WASAPI + AVX2", false, [95, 225, 175, 255], HyperWinAction::AuditHiFiAudio);
        self.push_button(840, 534, 1092, 580, "PIN AUDIODG P-CORE", false, [95, 185, 235, 255], HyperWinAction::PinAudiodgPCore);
        self.push_button(578, 594, 828, 640, "OPTIMIZE PRO AUDIO", false, [235, 185, 95, 255], HyperWinAction::OptimizeProAudioMmcss);
        self.push_button(840, 594, 1092, 640, "EXPORT 24B/96K KIT", false, [135, 240, 185, 255], HyperWinAction::ExportHiFiAudioKit);
    }

    fn render_universal_opt(&mut self) {
        let u = self.universal_opt.clone();
        self.draw_card(16, 142, 548, 410, "DUAL-SILICON CODECS & ZERO-COPY D3D11-CUDA", [62, 124, 160, 255]);
        let mut dec_lines = Vec::new();
        dec_lines.push((
            format!("ROUTER: {}", trim_str(&u.decode_router_note, 54)),
            if u.dual_silicon_ok { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
        ));
        for d in u.decoders.iter().take(2) {
            dec_lines.push((
                format!(
                    "{}: H264={} HEVC(8={} 10={} 422={}) VP9(8={} 10={}) AV1={}",
                    d.vendor_tag,
                    d.h264,
                    d.hevc_8b,
                    d.hevc_10b,
                    d.hevc_10b_422,
                    d.vp9_8b,
                    d.vp9_10b,
                    d.av1_8b_10b
                ),
                [210, 238, 250, 255],
            ));
        }
        let z = &u.zero_copy_p010;
        dec_lines.push((
            format!(
                "D3D11<->CUDA: EXPORTS={} | LIVE={}",
                z.zero_copy_exports_ok, z.zero_copy_d3d11_cuda_live_ok
            ),
            if z.zero_copy_d3d11_cuda_live_ok { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
        ));
        dec_lines.push((
            trim_str(&z.zero_copy_note, 56),
            [175, 225, 242, 255],
        ));
        dec_lines.push((
            "RULE: FOREGROUND 4K/VSR->RTX | 4:2:2 & PIP/BG->INTEL QSV".to_string(),
            [165, 215, 235, 255],
        ));
        for (i, (ln, col)) in dec_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 178 + (i as i32) * 36, 1, ln, *col, true, true, false);
        }

        self.draw_card(566, 142, 1104, 410, "P010 10-BIT HDR ASINH & ADA L2 ENGINE", [70, 128, 190, 255]);
        let p010_lines = [
            (
                format!(
                    "P010 HDR->BGRA CUDA: RAN={} | PARITY MAX={} U8 (SCORE={:.3})",
                    z.p010_cuda_ran, z.p010_parity_max_u8, u.universal_score
                ),
                if z.p010_cuda_ran { [135, 242, 185, 255] } else { [245, 185, 95, 255] },
            ),
            (
                format!(
                    "THROUGHPUT: 1080P={:.0} FPS | 4K UHD={:.0} FPS",
                    z.p010_1080p_fps, z.p010_4k_fps
                ),
                [235, 245, 255, 255],
            ),
            (
                format!(
                    "DATA EFFICIENCY: -{:.1}% VRAM BW (3B P010 VS 8B FP16 RGBA)",
                    z.p010_bw_saved_vs_fp16_pct
                ),
                [135, 242, 185, 255],
            ),
            (
                format!(
                    "ADA L2 CACHE: {:.1} MB | PERSIST={:.1}/{:.1} MB",
                    z.ada_l2_mb, z.l2_persist_active_mb, z.l2_persist_max_mb
                ),
                [185, 230, 245, 255],
            ),
            (
                format!(
                    "BALTRIT64 3:2 IVTC: OK={} | DROP={:.1}% | EVAL={:.2} US/FRM",
                    u.ivtc.baltrit_ivtc_detected, u.ivtc.dup_drop_rate_pct, u.ivtc.eval_us_per_frame
                ),
                [185, 230, 245, 255],
            ),
            ("BT.2020 + PQ PROXY + ASINH TONE-MAP IN SINGLE PTX PASS".to_string(), [170, 220, 240, 255]),
        ];
        for (i, (ln, col)) in p010_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 178 + (i as i32) * 36, 1, ln, *col, true, true, false);
        }

        self.draw_card(16, 424, 548, 674, "UNIVERSAL FPS PLL (23.976-120 & VFR)", [80, 130, 114, 255]);
        let key_rates = ["23.976", "25.000", "29.970", "59.940", "60.000", "VFR"];
        let mut r_idx = 0i32;
        for row in &u.fps_matrix {
            if key_rates.iter().any(|&k| row.src_label.starts_with(k)) && r_idx < 6 {
                let ln = format!(
                    "{:13} -> {:5.1}HZ | {}:{} | {}",
                    trim_str(&row.src_label, 13),
                    row.dst_hz,
                    row.p,
                    row.q,
                    trim_str(&row.strategy, 24)
                );
                let col = if row.audio_clock_ppm != 0 { [135, 242, 185, 255] } else { [205, 235, 248, 255] };
                draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 460 + r_idx * 32, 1, &ln, col, true, true, false);
                r_idx += 1;
            }
        }

        let s = &u.sys_opt;
        self.draw_card(566, 424, 1104, 674, "SYSTEM OPTIMALITY (BAR1 / NVME / RAM / WIN11)", [125, 112, 82, 255]);
        let sys_lines = [
            (
                format!(
                    "VRAM={}/{}MB | BAR1={}/{}MB (SPILL={})",
                    s.vram_used_mb, s.vram_total_mb, s.bar1_used_mb, s.bar1_total_mb, s.bar1_spill_risk
                ),
                if s.bar1_spill_risk { [245, 175, 95, 255] } else { [135, 242, 185, 255] },
            ),
            (
                format!(
                    "C: FREE={:.1}% (SLC_RISK={}) | STALE GPU CACHE={:.1}MB",
                    s.nvme_free_pct, s.nvme_slc_cliff_risk, s.reclaimable_stale_cache_mb
                ),
                if s.nvme_slc_cliff_risk { [245, 195, 105, 255] } else { [185, 232, 245, 255] },
            ),
            (
                format!(
                    "TIMER={:.3}MS | IDLE BLOAT={} PROCS ({}MB) | HAGS={} FLIP={}",
                    s.timer_current_ms, s.idle_bloat_procs, s.idle_bloat_ws_mb, s.hags_enabled, s.windowed_flip_enabled
                ),
                [185, 228, 242, 255],
            ),
        ];
        for (i, (ln, col)) in sys_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 458 + (i as i32) * 26, 1, ln, *col, true, true, false);
        }
        self.push_button(578, 540, 828, 586, "PRUNE STALE CACHE", false, [95, 225, 175, 255], HyperWinAction::PruneStaleGpuCaches);
        self.push_button(840, 540, 1092, 586, "TRIM IDLE RAM WS", false, [95, 185, 235, 255], HyperWinAction::TrimIdleWorkingSets);
        self.push_button(578, 600, 828, 646, "UNLOCK WIN11+TRIM", false, [235, 185, 95, 255], HyperWinAction::UnlockWin11PipelineTrim);
        self.push_button(840, 600, 1092, 646, "EXPORT OPT 3.1 KIT", false, [135, 240, 185, 255], HyperWinAction::ExportUniversalOptKit);
    }

    fn render_creator_web_opt(&mut self) {
        let c = self.creator_web.clone();
        let d = &c.db_bench;
        self.draw_card(16, 142, 548, 410, "DATA TYPES, SOA/BALTRIT64 & DB EFFICIENCY", [62, 126, 162, 255]);
        let db_lines = [
            (
                format!("MEMORY SAVINGS: -{:.1}% ({}B COMPACT VS {}B AOS)", d.mem_footprint_saved_pct, d.compact_bytes_per_row, d.aos_bytes_per_row),
                [135, 242, 185, 255],
            ),
            (
                format!("SCAN SPEED: {:.1}X ({:.0}US SOA+BALTRIT VS {:.0}US AOS)", d.soa_vs_aos_speedup_x, d.soa_baltrit_scan_us, d.aos_scan_us),
                [230, 244, 255, 255],
            ),
            (
                format!("BALTRIT64 PRE-FILTER: REJECTS {:.1}% IN 1 POPCNT CYCLE", d.baltrit_prefilter_reject_pct),
                [185, 232, 245, 255],
            ),
            (
                format!("SQLITE OPTIMAL: WAL + NORMAL + {}MB MMAP + {}MB CACHE", d.sqlite_mmap_mb, d.sqlite_cache_mb),
                [185, 232, 245, 255],
            ),
            (
                format!("TESTED BATCH: {} RECORDS | OVERALL SCORE={:.3}", d.records_tested, c.overall_score),
                [170, 222, 240, 255],
            ),
        ];
        for (i, (ln, col)) in db_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 180 + (i as i32) * 38, 1, ln, *col, true, true, false);
        }

        let w = &c.web;
        self.draw_card(566, 142, 1104, 410, "WEB & BROWSER TURBO (CHROME / EDGE / TCP)", [72, 130, 190, 255]);
        let web_lines = [
            (
                format!("INSTALLED: CHROME={} | EDGE={} | SCORE={:.2}", w.chrome_installed, w.edge_installed, w.web_opt_score),
                [225, 242, 252, 255],
            ),
            (
                format!("POLICIES: MEM_SAVER={} | SLEEP_TABS={}", w.chrome_mem_saver_policy, w.edge_sleeping_tabs_policy),
                if w.chrome_mem_saver_policy && w.edge_sleeping_tabs_policy { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
            ),
            (
                format!("BLOAT GUARD: CACHE_512MB={} | NO_BG_CLOSE={}", w.disk_cache_capped_policy, w.bg_mode_disabled_policy),
                [185, 230, 245, 255],
            ),
            (
                format!("GPU PARTITION: BROWSERS_ON_IGPU={}", w.browsers_on_igpu),
                if w.browsers_on_igpu { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
            ),
            (
                format!("TCP STACK: ECN={} | PACING={} | CC={}", w.tcp_ecn_enabled, trim_str(&w.tcp_pacing_profile, 8), trim_str(&w.tcp_congestion_provider, 10)),
                if w.tcp_ecn_enabled { [135, 242, 185, 255] } else { [245, 185, 95, 255] },
            ),
        ];
        for (i, (ln, col)) in web_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 180 + (i as i32) * 38, 1, ln, *col, true, true, false);
        }

        let cr = &c.creator;
        self.draw_card(16, 424, 548, 674, "CREATOR ENGINE (BLENDER OPTIX & UNREAL 5)", [82, 134, 114, 255]);
        let cr_lines = [
            (
                format!("BLENDER: {} ({})", trim_str(&cr.blender_version, 18), if cr.blender_installed { "READY" } else { "ABSENT" }),
                [135, 242, 185, 255],
            ),
            (
                format!("BLENDER OPTIX: TILE={}PX | SIMPLIFY TEX={}PX", cr.blender_optix_tile, cr.blender_tex_limit_px),
                [215, 240, 252, 255],
            ),
            (
                format!("UNREAL 5: {}", trim_str(&cr.ue5_version, 34)),
                [185, 232, 245, 255],
            ),
            (
                format!("UE5 6GB BUDGET: POOL={}MB | VSM={} | UNUSED_THD={}", cr.ue5_streaming_pool_mb, cr.ue5_vsm_max_pages, cr.ue5_unused_shader_threads),
                [185, 232, 245, 255],
            ),
            (
                format!("GPU TDR & ROUTE: TDRDELAY={}S (SAFE={}) | RTX_PIN={}", cr.tdr_delay_secs, cr.tdr_safe, cr.creator_pinned_rtx),
                if cr.tdr_safe && cr.creator_pinned_rtx { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
            ),
        ];
        for (i, (ln, col)) in cr_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 462 + (i as i32) * 36, 1, ln, *col, true, true, false);
        }

        let pf = &c.mem_pf;
        self.draw_card(566, 424, 1104, 674, "MEMORY / PAGEFILE & CREATOR CONTROLS", [128, 112, 82, 255]);
        let pf_lines = [
            (
                format!("RAM FREE: {}/{}MB | COMMIT: {}/{}MB", pf.ram_avail_mb, pf.ram_total_mb, pf.commit_total_mb, pf.commit_limit_mb),
                [195, 238, 250, 255],
            ),
            (
                format!("PAGEFILE.SYS: {}MB (BLOATED={}, REC=FIXED {}MB)", pf.pagefile_disk_mb, pf.pagefile_bloated, pf.recommended_fixed_pagefile_mb),
                if pf.pagefile_bloated { [245, 175, 95, 255] } else { [135, 242, 185, 255] },
            ),
            (
                format!("RECLAIMABLE NVME VIA FIXED 8GB PAGEFILE: ~{}MB", pf.reclaimable_pagefile_mb),
                [185, 230, 242, 255],
            ),
        ];
        for (i, (ln, col)) in pf_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 458 + (i as i32) * 26, 1, ln, *col, true, true, false);
        }
        self.push_button(578, 540, 828, 586, "WEB+BROWSER TURBO", false, [95, 225, 175, 255], HyperWinAction::ApplyBrowserWebTurbo);
        self.push_button(840, 540, 1092, 586, "PIN BLENDER/UE5 RTX", false, [95, 185, 235, 255], HyperWinAction::PinCreatorAppsRtx);
        self.push_button(578, 600, 828, 646, "TDR+8GB PAGEFILE", false, [235, 185, 95, 255], HyperWinAction::OptimizeCreatorTdrPagefile);
        self.push_button(840, 600, 1092, 646, "EXPORT 3.2 KIT", false, [135, 240, 185, 255], HyperWinAction::ExportCreatorDbWebKit);
    }

    fn render_math_compiler_opt(&mut self) {
        let mc = self.math_compiler.clone();
        let isa = &mc.isa;
        let m = &mc.math;
        self.draw_card(16, 142, 548, 410, "ALDER LAKE CPU ISA & VECTOR SIMD MATH", [62, 126, 162, 255]);
        let math_lines = [
            (
                format!(
                    "ISA: AVX2={} FMA={} BMI2={} POP={} ADX={} SHA={}",
                    isa.avx2, isa.fma, isa.bmi2, isa.popcnt, isa.adx, isa.sha
                ),
                if isa.avx2 && isa.fma && isa.bmi2 { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
            ),
            (
                format!(
                    "AI/VEC ISA: AVX_VNNI={} | GFNI={} | AES={} | ALIGN64={}",
                    isa.avxvnni, isa.gfni, isa.aes, m.zero_false_sharing_align64
                ),
                if isa.avxvnni && isa.gfni { [135, 242, 185, 255] } else { [220, 240, 252, 255] },
            ),
            (
                format!(
                    "8X SIMD: RSQRT={:.2}X | ASINH={:.2}X | EXP={:.2}X",
                    m.rsqrt_8x_speedup_x, m.asinh_8x_speedup_x, m.exp_8x_speedup_x
                ),
                [230, 244, 255, 255],
            ),
            (
                format!(
                    "ERR BOUNDS: RSQRT={:.1E} | ASINH={:.1E} | EXP={:.1E}",
                    m.rsqrt_max_rel_err, m.asinh_max_abs_err, m.exp_max_rel_err
                ),
                [185, 232, 245, 255],
            ),
            (
                format!(
                    "SCORE={:.3} | VECTOR MATH THROUGHPUT={:.1} MOPS/S",
                    mc.opt_score, m.math_throughput_mops
                ),
                [170, 222, 240, 255],
            ),
        ];
        for (i, (ln, col)) in math_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 180 + (i as i32) * 38, 1, ln, *col, true, true, false);
        }

        self.draw_card(566, 142, 1104, 410, "BMI2 MORTON, BARRETT FASTMOD & P-CORE POOL", [72, 130, 190, 255]);
        let kernel_lines = [
            (
                format!("BMI2 PDEP/PEXT MORTON: {:.2}X VS SHIFT-MASK", m.bmi2_morton_speedup_x),
                [135, 242, 185, 255],
            ),
            (
                format!("BARRETT DIV-FREE FASTMOD: {:.2}X | EXACT={}", m.fastmod_div_free_speedup_x, m.fastmod_exact_ok),
                if m.fastmod_exact_ok { [230, 244, 255, 255] } else { [245, 165, 95, 255] },
            ),
            (
                format!("P-CORE THREAD POOL: {} THREADS IN {:.2} MS", m.pcore_threads_used, m.pcore_pool_ms),
                [185, 232, 245, 255],
            ),
            (
                format!("CACHE LINE ISOLATION: #[REPR(ALIGN(64))]={}", m.zero_false_sharing_align64),
                [185, 230, 245, 255],
            ),
            (
                "OPTIMIZER PASS: POW->X*X/SQRT/RSQRT + BALTRIT64".to_string(),
                [170, 222, 240, 255],
            ),
        ];
        for (i, (ln, col)) in kernel_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 180 + (i as i32) * 38, 1, ln, *col, true, true, false);
        }

        let co = &mc.compiler;
        self.draw_card(16, 424, 548, 674, "RUSTC / LLVM 22 / RUST-LLD & WIN11 RUNTIME", [82, 134, 114, 255]);
        let comp_lines = [
            (
                format!("RUSTC: {}", trim_str(&co.rustc_version, 44)),
                [135, 242, 185, 255],
            ),
            (
                format!(
                    "RUST-LLD: AVAIL={} ACTIVE={} | CPU={}",
                    co.rust_lld_available,
                    co.lld_linker_active,
                    trim_str(&co.cargo_target_cpu, 14)
                ),
                if co.lld_linker_active { [135, 242, 185, 255] } else { [245, 195, 105, 255] },
            ),
            (
                format!(
                    "CARGO JOBS={} (REC P-CORES={}) | 2MB LARGE_PAGES={}",
                    co.cargo_build_jobs, co.p_core_jobs_recommended, co.large_pages_priv_ok
                ),
                if co.large_pages_priv_ok { [135, 242, 185, 255] } else { [215, 240, 252, 255] },
            ),
            (
                format!("TARGET/ DEFENDER RISK: {} (EXCLUSION HELPS I/O)", co.target_dir_defender_risk),
                if co.target_dir_defender_risk { [245, 195, 105, 255] } else { [135, 242, 185, 255] },
            ),
            (
                format!("STACKC PIPELINE: {}", trim_str(&co.stackc_opt_note, 36)),
                [185, 232, 245, 255],
            ),
        ];
        for (i, (ln, col)) in comp_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 28, 460 + (i as i32) * 36, 1, ln, *col, true, true, false);
        }

        self.draw_card(566, 424, 1104, 674, "MATH, COMPILER & RUNTIME ACTIONS (3.3)", [140, 110, 62, 255]);
        let act_lines = [
            (
                "RUNS AVX2+FMA TRIG/EXP/RSQRT, BMI2 MORTON & BARRETT BENCH".to_string(),
                [215, 240, 252, 255],
            ),
            (
                "ENABLES RUST-LLD LINKING, P-CORE JOBS, LARGE PAGES & PGO KIT".to_string(),
                [185, 232, 245, 255],
            ),
        ];
        for (i, (ln, col)) in act_lines.iter().enumerate() {
            draw_text_rgba(&mut self.rgba, HW_W, HW_H, 578, 458 + (i as i32) * 26, 1, ln, *col, true, true, false);
        }
        self.push_button(578, 540, 828, 586, "RE-RUN MATH+LLVM", false, [95, 225, 175, 255], HyperWinAction::AuditMathCompilerOpt);
        self.push_button(840, 540, 1092, 586, "OPT LLD+JOBS+DEF", false, [95, 185, 235, 255], HyperWinAction::OptimizeCompilerDevRuntime);
        self.push_button(578, 600, 828, 646, "EXPORT PGO+LLD KIT", false, [235, 185, 95, 255], HyperWinAction::ExportMathCompilerPgoKit);
        self.push_button(840, 600, 1092, 646, "VIEW: CREATOR/WEB", false, [135, 240, 185, 255], HyperWinAction::SetDevTabView(false));
    }
}

fn trim_str(s: &str, max_c: usize) -> String {
    if s.chars().count() <= max_c {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_c.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperwin_gui_core_renders_all_tabs_and_hit_tests_cleanly() {
        let mut gui = HyperWinGuiState::new(false);
        for tab in [
            HyperWinTab::Overview,
            HyperWinTab::FullStats,
            HyperWinTab::Processes,
            HyperWinTab::GpuRamGuard,
            HyperWinTab::Search,
            HyperWinTab::StorageHygiene,
            HyperWinTab::NetGpuGaming,
            HyperWinTab::SecurityShield,
            HyperWinTab::RtxVideoVsr,
            HyperWinTab::HiFiAudio,
            HyperWinTab::UniversalOpt,
            HyperWinTab::CreatorWebOpt,
        ] {
            gui.tab = tab;
            gui.render();
            assert_eq!(gui.rgba.len(), HW_W * HW_H * 4);
            let non_bg = gui.rgba.chunks_exact(4).filter(|p| p[0] > 20 || p[1] > 25).count();
            assert!(non_bg > 15_000, "sparse render for tab {:?}", tab);
        }
        // Hit-test tab #2 ("2 STATS") button center
        assert_eq!(gui.hit_test_governor(150, 80), HyperWinAction::SwitchTab(HyperWinTab::FullStats));
        // Hit-test tab #7 ("7 NET/GPU") button center
        assert_eq!(gui.hit_test_governor(605, 80), HyperWinAction::SwitchTab(HyperWinTab::NetGpuGaming));
        // Hit-test tab #8 ("8 SECUR") button center
        assert_eq!(gui.hit_test_governor(695, 80), HyperWinAction::SwitchTab(HyperWinTab::SecurityShield));
        // Hit-test tab #9 ("9 RTX VSR") button center
        assert_eq!(gui.hit_test_governor(785, 80), HyperWinAction::SwitchTab(HyperWinTab::RtxVideoVsr));
        // Hit-test tab #10 ("10 HI-FI") button center
        assert_eq!(gui.hit_test_governor(878, 80), HyperWinAction::SwitchTab(HyperWinTab::HiFiAudio));
        // Hit-test tab #11 ("11 OPT 3.1") button center
        assert_eq!(gui.hit_test_governor(970, 80), HyperWinAction::SwitchTab(HyperWinTab::UniversalOpt));
        // Hit-test tab #12 ("12 DEV/3D") button center & sub-views
        assert_eq!(gui.hit_test_governor(1060, 80), HyperWinAction::SwitchTab(HyperWinTab::CreatorWebOpt));
        gui.tab = HyperWinTab::HiFiAudio;
        gui.render();
        assert_eq!(gui.hit_test_governor(700, 555), HyperWinAction::AuditHiFiAudio);
        assert_eq!(gui.hit_test_governor(960, 615), HyperWinAction::ExportHiFiAudioKit);
        assert_eq!(gui.hit_test_governor(1054, 116), HyperWinAction::SetAudioTabSpeechView(true));
        gui.hifi_tab_speech_view = true;
        gui.render();
        assert_eq!(gui.hit_test_governor(700, 555), HyperWinAction::AuditHyperSpeech);
        assert_eq!(gui.hit_test_governor(960, 555), HyperWinAction::UnlockOneCoreVoices);
        assert_eq!(gui.hit_test_governor(700, 615), HyperWinAction::TestHyperSpeechVoice);
        assert_eq!(gui.hit_test_governor(960, 615), HyperWinAction::ExportHyperSpeechKit);
        gui.tab = HyperWinTab::UniversalOpt;
        gui.render();
        assert_eq!(gui.hit_test_governor(700, 560), HyperWinAction::PruneStaleGpuCaches);
        assert_eq!(gui.hit_test_governor(960, 620), HyperWinAction::ExportUniversalOptKit);
        gui.tab = HyperWinTab::CreatorWebOpt;
        gui.creator_tab_math_view = false;
        gui.render();
        assert_eq!(gui.hit_test_governor(945, 116), HyperWinAction::SetDevTabView(false));
        assert_eq!(gui.hit_test_governor(1054, 116), HyperWinAction::SetDevTabView(true));
        assert_eq!(gui.hit_test_governor(700, 560), HyperWinAction::ApplyBrowserWebTurbo);
        assert_eq!(gui.hit_test_governor(960, 620), HyperWinAction::ExportCreatorDbWebKit);
        gui.creator_tab_math_view = true;
        gui.render();
        assert_eq!(gui.hit_test_governor(700, 560), HyperWinAction::AuditMathCompilerOpt);
        assert_eq!(gui.hit_test_governor(960, 560), HyperWinAction::OptimizeCompilerDevRuntime);
        assert_eq!(gui.hit_test_governor(700, 620), HyperWinAction::ExportMathCompilerPgoKit);
        assert_eq!(gui.hit_test_governor(960, 620), HyperWinAction::SetDevTabView(false));
        // Hit-test Apply Now button
        assert_eq!(gui.hit_test_governor(835, 28), HyperWinAction::ApplyOnceNow);
        // Hit-test tab #2 Copy Full Stats button
        gui.tab = HyperWinTab::FullStats;
        gui.render();
        assert_eq!(gui.hit_test_governor(400, 380), HyperWinAction::CopyFullStats);
        // Hit-test tab #9 Audit, Run 1080p Bench, Export Kit & Optimize All Sync buttons
        gui.tab = HyperWinTab::RtxVideoVsr;
        gui.render();
        assert_eq!(gui.hit_test_governor(150, 376), HyperWinAction::AuditRtxVsr);
        assert_eq!(gui.hit_test_governor(700, 376), HyperWinAction::RunVideoFpsQualityBench);
        assert_eq!(gui.hit_test_governor(950, 376), HyperWinAction::ExportV24RenderSuite);
        assert_eq!(gui.hit_test_governor(670, 636), HyperWinAction::OptimizeAllVideoSync);
        assert_eq!(gui.hit_test_governor(700, 587), HyperWinAction::ToggleLiveFrameGen);
        assert_eq!(gui.hit_test_governor(960, 587), HyperWinAction::UnlockHagsAdmin);
        gui.tab = HyperWinTab::NetGpuGaming;
        gui.net_tab_aaa_view = true;
        gui.render();
        assert_eq!(gui.hit_test_governor(1054, 116), HyperWinAction::SetNetTabAaaView(true));
        assert_eq!(gui.hit_test_governor(700, 560), HyperWinAction::AuditAaaGaming);
        assert_eq!(gui.hit_test_governor(960, 560), HyperWinAction::PrewarmPsoCaches);
        gui.tab = HyperWinTab::SecurityShield;
        gui.render();
        assert_eq!(gui.hit_test_governor(420, 636), HyperWinAction::OpenNetShield);
    }
}
