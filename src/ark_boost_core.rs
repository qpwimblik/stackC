//! ArkBoost v2.13.0 — BattlEye-Safe Universal ARK: Survival Ascended (UE 5.5) Optimizer Facade.
//!
//! Re-exports the acyclic submodules (`ark_boost_types`, `ark_boost_probe`, `ark_boost_solver`,
//! `ark_boost_report`) to preserve 100% backwards compatibility with all callers.
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `cycles = 0`.
//! `fan_out = 4`: `crate::ark_boost_types`, `crate::ark_boost_probe`, `crate::ark_boost_solver`, `crate::ark_boost_report`.

pub use crate::ark_boost_probe::*;
pub use crate::ark_boost_report::*;
pub use crate::ark_boost_solver::*;
pub use crate::ark_boost_types::*;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn synthetic_audit(
        name: &str,
        vendor: GpuVendor,
        vram_mb: u64,
        shared_mb: u64,
        ram_mb: u64,
        is_uma: bool,
        dw: u32,
        dh: u32,
        hz: f64,
    ) -> ArkHostAudit {
        let est_tf = estimate_ark_gpu_tflops(name, vendor, vram_mb, shared_mb, is_uma);
        let tier = classify_ark_gpu_tier(est_tf, vram_mb, shared_mb, is_uma);
        ArkHostAudit {
            gpu_name: name.to_string(),
            gpu_vendor: vendor,
            vram_mb,
            shared_ram_mb: shared_mb,
            is_integrated: is_uma,
            est_tflops: est_tf,
            measured_tflops: None,
            measured_bw_gbs: None,
            thermal_throttle_ratio: None,
            roofline_class: classify_ark_roofline(est_tf, if is_uma { 42.0 } else { 320.0 }),
            live_vram_budget_mb: if is_uma { 0 } else { vram_mb.saturating_sub(512) },
            live_vram_usage_mb: 0,
            rebar_warning: false,
            all_gpus: Vec::new(),
            selected_gpu_idx: 0,
            secondary_gpu_idx: None,
            secondary_gpu_name: None,
            nvof_silicon_available: false,
            all_displays: Vec::new(),
            selected_display_idx: 0,
            tier,
            async_compute_safe: supports_safe_async_compute(name, vendor, tier),
            display_w: dw,
            display_h: dh,
            display_hz: hz,
            hdr10_active: false,
            ram_mb,
            pagefile_risk: false,
            topology: CpuTopologyInfo::default(),
            logical_cores: 8,
            sys_env: WbSystemEnvInfo::default(),
            config_dir: PathBuf::from("C:\\Test\\Config\\Windows"),
            config_dir_exists: false,
            storefront: "Steam",
            launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            game_root: None,
            game_exe: None,
            paks_dir: None,
            high_perf_gpu_pref_set: false,
            dx_flip_vrr_pref_set: false,
            shader_cache_dirs: Vec::new(),
            storage_kind: ArkStorageKind::NvmeSsd,
            storage_free_gb: 250.0,
            storage_qd: 12,
            measured_disk_seq_mb_s: None,
            measured_disk_rand_mb_s: None,
            measured_io_buf_kb: None,
            session_calib: None,
            utoc_block_kb: 0,
            utoc_compressed_count: 0,
            curseforge_mod_count: 0,
            curseforge_mods_gb: 0.0,
            active_save_mb: 0.0,
            saved_cache_mb: 0.0,
        }
    }

    #[test]
    fn igpu_1tflop_perceived_epic_protects_uma_and_keeps_epic_textures() {
        let a = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p.maxsat_ok);
        assert!(p.is_uma);
        assert!(p.tsr_r11g11b10);
        assert!(!p.volumetric_clouds);
        assert_eq!(p.lumen_gi_method, 1);
        assert_eq!(p.sg_texture, 3);
        assert_eq!(p.sg_view_distance, 3);
        assert!(p.mip_lod_bias < -0.2);
        assert!(!p.sp_disable_base_fog);
        assert!(p.hv_boost > p.hv_stock);
    }

    #[test]
    fn handheld_2tflop_120hz_locks_40fps_cadence() {
        let a = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier1Budget2Tflop);
        assert_eq!(p.fps_cap, 40);
        assert!(!p.async_compute);
        assert!(p.tsr_r11g11b10);
    }

    #[test]
    fn ram_8gb_uma_caps_pools_tightly() {
        let a = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Xess);
        assert!(p.streaming_pool_mb <= 640);
        assert!(p.nanite_pool_mb <= 192);
        assert!(p.vsm_physical_pages <= 512);
        assert_eq!(p.lumen_atlas_px, 1024);
    }

    #[test]
    fn rtx_5090_scales_to_tier5_beyond_epic_with_vrr_cap() {
        let a = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier5Flagship35Tf);
        assert!(p.scale_pct >= 77);
        assert_eq!(p.tsr_history_pct, 200);
        assert!(!p.tsr_r11g11b10);
        assert_eq!(p.lumen_probe_ds, 8);
        assert_eq!(p.lumen_atlas_px, 8192);
        assert_eq!(p.vsm_physical_pages, 8192);
        assert!(p.nanite_max_px_per_edge <= 0.55);
        assert_eq!(p.gtao_downsample, 0);
        assert!(!p.sss_half_res);
        assert_eq!(p.fps_cap, 141);
        assert!(p.volumetric_clouds);
        assert!(p.use_reflex);
        assert!(p.async_compute);
        assert_eq!(p.sg_texture, 3);
        assert_eq!(p.sg_gi, 3);
    }

    #[test]
    fn rtx_4070_super_12gb_flagship_caps_vram_pools_safely() {
        let a = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12288, 16384, 32768, false, 2560, 1440, 165.0);
        let p = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p.effective_tier, ArkGpuTier::Tier5Flagship35Tf);
        assert_eq!(p.lumen_atlas_px, 4096);
        assert_eq!(p.vsm_physical_pages, 4096);
        assert!(p.streaming_pool_mb <= 4096);
        assert_eq!(p.fps_cap, 162);
    }

    #[test]
    fn policy_mode_isolates_sp_only_cvars() {
        let a = synthetic_audit("AMD Radeon Vega 8", GpuVendor::Amd, 2048, 8192, 16384, true, 1920, 1080, 60.0);
        let mp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let sp = solve_ark_boost_plan_for(&a, ArkBoostMode::MaxFps1Tflop, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Tsr);
        assert!(!mp.sp_disable_base_fog);
        assert_eq!(mp.lumen_gi_method, 1);
        assert!(sp.sp_disable_base_fog);
        assert_eq!(sp.lumen_gi_method, 0);
        assert!(sp.sp_grass_density_scale < 0.5);
    }

    #[test]
    fn dlss_falls_back_to_tsr_on_non_rtx_and_beyond_epic_clamps_on_uma() {
        let amd = synthetic_audit("AMD Radeon RX 7900 XTX", GpuVendor::Amd, 24576, 16384, 32768, false, 3840, 2160, 144.0);
        let p_amd = solve_ark_boost_plan_for(&amd, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p_amd.upscaler, ArkUpscaler::Tsr);
        assert!(p_amd.note.contains("DLSS requires NVIDIA RTX"));
        assert!(p_amd.one_frame_thread_lag);

        let gtx = synthetic_audit("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia, 6144, 8192, 16384, false, 1920, 1080, 60.0);
        let p_gtx = solve_ark_boost_plan_for(&gtx, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p_gtx.upscaler, ArkUpscaler::Tsr);

        let uma = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p_uma = solve_ark_boost_plan_for(&uma, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_uma.est_vram_mb <= p_uma.usable_vram_mb, "UMA OOM: {} > {}", p_uma.est_vram_mb, p_uma.usable_vram_mb);
        assert!(p_uma.note.contains("clamped"));

        let p_low = solve_ark_boost_plan_for(&uma, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_low.one_frame_thread_lag);
        assert_eq!(p_low.vsm_wpo_disable_lod_bias, 0);
        assert_eq!(p_amd.vsm_wpo_disable_lod_bias, 3);
        assert_eq!(p_uma.vsm_wpo_disable_lod_bias, 0);
    }

    #[test]
    fn normalize_ark_game_root_unwraps_binaries_config_saved_and_exe_paths() {
        let root = PathBuf::from("D:\\Games\\ARK Survival Ascended");
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\Win64")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\WinGDK")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved\\Config\\Windows")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved\\Config\\WinGDK")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Saved")),
            root
        );
        assert_eq!(
            normalize_ark_game_root(&root.join("ShooterGame\\Binaries\\Win64\\ArkAscended.exe")),
            root
        );
    }

    #[test]
    fn steam_vdf_parser_handles_case_insensitive_path_keys() {
        let vdf = "\"libraryfolders\"\n{\n  \"0\"\n  {\n    \"Path\"\t\t\"D:\\\\SteamLibrary\"\n  }\n  \"1\"\n  {\n    \"path\"\t\t\"E:\\\\Games\\\\Steam\"\n  }\n}\n";
        let libs = parse_steam_library_folders(vdf);
        assert_eq!(libs.len(), 2);
        assert_eq!(libs[0], PathBuf::from("D:\\SteamLibrary"));
        assert_eq!(libs[1], PathBuf::from("E:\\Games\\Steam"));
    }

    #[test]
    fn dual_gpu_optiflow_couples_vrr_cadence_and_hyperpath_ssao() {
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        a.secondary_gpu_idx = Some(1);
        a.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        a.nvof_silicon_available = true;
        let p = solve_ark_boost_plan_full(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p.optiflow_backend, ArkOptiFlowBackend::NvidiaOfaSilicon);
        assert_eq!(p.optiflow_adapter_idx, 0);
        assert_eq!(p.fps_cap, 70);
        assert_eq!(p.optiflow_multiplier, 2);
        assert_eq!(p.presented_fps_target, 140);
        assert!(!p.lumen_diffuse_ssao);
        assert!(p.lumen_srao_bent_normal);

        let mut a_no_ofa = a.clone();
        a_no_ofa.nvof_silicon_available = false;
        let p_dual = solve_ark_boost_plan_full(&a_no_ofa, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_dual.optiflow_backend, ArkOptiFlowBackend::DualGpuOffloadSm5);
        assert_eq!(p_dual.optiflow_adapter_idx, 1);

        let igpu = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let pi = solve_ark_boost_plan_full(&igpu, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pi.optiflow_backend, ArkOptiFlowBackend::SingleGpuSm5);
        assert_eq!(pi.fps_cap, 30);
        assert_eq!(pi.presented_fps_target, 60);
        assert!(pi.lumen_diffuse_ssao);
        assert!(!pi.lumen_srao_bent_normal);
    }

    #[test]
    fn physics_harmonic_cadence_and_tier_scaling_across_64bit_rigs() {
        let uma60 = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uma = solve_ark_boost_plan_full(&uma60, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_uma.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_uma.fps_cap, 30);
        assert_eq!(p_uma.phys_harmonic_hz, 60);
        assert_eq!(p_uma.phys_harmonic_hz % p_uma.fps_cap, 0);
        assert_eq!(p_uma.phys_offload_backend, "UMA SM5.0 + AVX2 SoA XPBD");
        assert!((p_uma.phys_substeps as f32) * p_uma.phys_max_substep_dt >= p_uma.phys_max_delta_time - 1e-4);
        assert!(p_uma.niagara_concurrent_emitter_budget <= 10.0);

        let hand120 = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p_hand = solve_ark_boost_plan_full(&hand120, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert_eq!(p_hand.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_hand.fps_cap, 40);
        assert_eq!(p_hand.phys_harmonic_hz, 80);
        assert_eq!(p_hand.phys_harmonic_hz % p_hand.fps_cap, 0);

        let mut dual = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        dual.secondary_gpu_idx = Some(1);
        dual.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        let p_dual = solve_ark_boost_plan_full(&dual, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_dual.fps_cap, 70);
        assert_eq!(p_dual.phys_harmonic_hz, 140);
        assert_eq!(p_dual.phys_harmonic_hz % p_dual.fps_cap, 0);
        assert_eq!(p_dual.phys_offload_backend, "Dual-GPU SM5.0 XPBD+Morton60");

        let mut flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        flag.logical_cores = 16;
        let p_flag = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::SinglePlayerMax, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(p_flag.physics_tier, ArkPhysicsTier::FlagshipHighRate);
        assert!(p_flag.chaos_async_physics);
        assert_eq!(p_flag.chaos_solver_iterations, 10);
        assert_eq!(p_flag.chaos_pushout_iterations, 3);
        assert_eq!(p_flag.chaos_projection_iterations, 2);
        assert_eq!(p_flag.chaos_debris_budget, 64);
        assert!((p_flag.phys_substeps as f32) * p_flag.phys_max_substep_dt >= p_flag.phys_max_delta_time - 1e-4);
        assert!(p_flag.niagara_concurrent_emitter_budget <= 10.0);
        assert_eq!(p_flag.phys_harmonic_hz % p_flag.fps_cap, 0);

        let checks = run_ark_doctor(&dual, &p_dual);
        assert_eq!(checks.len(), 16);
        assert_eq!(checks[12].id, "13_CHAOS_PHYSICS");
        assert_eq!(checks[13].id, "14_XPBD_OFFLOAD");
        assert_eq!(checks[14].id, "15_DATA_STREAMING");
        assert_eq!(checks[15].id, "16_NET_MEM_HYGIENE");
    }

    #[test]
    fn net_audio_gc_scales_across_uma_mid_and_flagship() {
        let uma = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let pu = solve_ark_boost_plan_full(&uma, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pu.gc_clustering);
        assert!((pu.stream_hidden_prim_scale - 0.50).abs() < 1e-4);
        assert_eq!(pu.rt_pool_min_mb, 128);
        assert_eq!(pu.audio_max_channels, 32);
        assert_eq!(pu.net_max_client_rate, 100_000);

        let mid = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        let pm = solve_ark_boost_plan_full(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pm.rt_pool_min_mb, 400);
        assert_eq!(pm.audio_max_channels, 64);
        assert_eq!(pm.net_max_client_rate, 120_000);

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!((pf.stream_hidden_prim_scale - 1.00).abs() < 1e-4);
        assert_eq!(pf.rt_pool_min_mb, 1_000);
        assert_eq!(pf.audio_max_channels, 128);
        assert_eq!(pf.net_max_client_rate, 150_000);
    }

    #[test]
    fn data_streaming_adapts_to_uma_hdd_and_flagship_nvme() {
        let mut hdd = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        hdd.storage_kind = ArkStorageKind::Hdd;
        hdd.storage_qd = ArkStorageKind::Hdd.recommended_qd();
        hdd.storage_free_gb = 10.0;
        let ph = solve_ark_boost_plan_full(&hdd, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(ph.storage_qd, 1);
        assert_eq!(ph.stream_max_tex_per_frame, 2);
        assert!((ph.nanite_bw_limit_mb_s - 1.5).abs() < 1e-4);
        assert!(ph.stream_amortize_copy);
        let d_hdd = run_ark_doctor(&hdd, &ph);
        assert_eq!(d_hdd[14].status, "WARN");

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(pf.stream_max_tex_per_frame, 8);
        assert!((pf.nanite_bw_limit_mb_s - 12.0).abs() < 1e-4);
        assert_eq!(pf.vt_feedback_factor, 4);
        assert_eq!(pf.lumen_mesh_cards_min_size, 10);
        assert!(!pf.sky_aerial_fast_opaque);
    }

    #[test]
    fn fast_loading_iodispatcher_scales_across_ram_cores_and_storage() {
        let mut hdd_low = synthetic_audit("Intel UHD Graphics 630", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        hdd_low.storage_kind = ArkStorageKind::Hdd;
        hdd_low.storage_qd = ArkStorageKind::Hdd.recommended_qd();
        let pl = solve_ark_boost_plan_full(&hdd_low, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pl.storage_qd, 1);
        assert_eq!(pl.io_disp_buffer_mb, 32);
        assert_eq!(pl.io_disp_cache_mb, 64);
        assert_eq!(pl.io_disp_buffer_kb, 128);
        assert_eq!(pl.io_disp_decomp_workers, hdd_low.logical_cores.saturating_sub(2).clamp(2, 12));
        assert!(pl.io_disp_sort_by_offset);
        assert_eq!(pl.level_stream_reg_granularity, 15);
        assert_eq!(pl.level_stream_unreg_granularity, 10);
        assert_eq!(pl.pso_precache_proxy_delay, 1);

        let mut nvme_hi = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        nvme_hi.storage_kind = ArkStorageKind::NvmeSsd;
        nvme_hi.storage_qd = ArkStorageKind::NvmeSsd.recommended_qd();
        nvme_hi.logical_cores = 16;
        let ph = solve_ark_boost_plan_full(&nvme_hi, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(ph.storage_qd, 12);
        assert_eq!(ph.io_disp_buffer_mb, 128);
        assert_eq!(ph.io_disp_cache_mb, 512);
        assert_eq!(ph.io_disp_buffer_kb, 512);
        assert_eq!(ph.io_disp_decomp_workers, 12);
        assert!(!ph.io_disp_sort_by_offset);
        assert_eq!(ph.level_stream_reg_granularity, 25);
        assert_eq!(ph.level_stream_unreg_granularity, 15);
        assert_eq!(ph.pso_precache_proxy_delay, 0);

        let txt = format_ark_plan(&ph);
        let fl = txt.lines().find(|l| l.starts_with("FastLoad")).expect("FastLoad line");
        assert!(fl.len() <= 104, "FastLoad line too wide ({}): {fl}", fl.len());
    }

    #[test]
    fn utoc_header_parser_and_curseforge_mod_discovery_and_pso_gc_work() {
        let mut hdr = vec![0u8; 96];
        hdr[0..16].copy_from_slice(b"-==--==--==--==-");
        hdr[16] = 6;
        hdr[24..28].copy_from_slice(&420u32.to_le_bytes());
        hdr[28..32].copy_from_slice(&1024u32.to_le_bytes());
        hdr[36..40].copy_from_slice(&1u32.to_le_bytes());
        hdr[44..48].copy_from_slice(&65_536u32.to_le_bytes());
        hdr[52..56].copy_from_slice(&2u32.to_le_bytes());
        hdr[80] = 0x09; // Compressed | Indexed
        let parsed = parse_ue5_utoc_header(&hdr).expect("valid utoc");
        assert_eq!(parsed.version, 6);
        assert_eq!(parsed.entry_count, 420);
        assert_eq!(parsed.compression_block_size, 65_536);
        assert_eq!(parsed.partition_count, 2);
        assert!(parsed.is_compressed && parsed.is_indexed && !parsed.is_encrypted);
        assert!(parse_ue5_utoc_header(&hdr[..40]).is_none());

        let root = std::env::temp_dir().join(format!("ark_cf_v260_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let m1 = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374\\929110");
        let m2 = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374\\999999");
        let ud = root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374");
        let logs = root.join("ShooterGame\\Saved\\Logs");
        let cache = root.join("ShooterGame\\Saved\\Cache");
        fs::create_dir_all(&m1).expect("m1");
        fs::create_dir_all(&m2).expect("m2");
        fs::create_dir_all(&ud).expect("ud");
        fs::create_dir_all(&logs).expect("logs");
        fs::create_dir_all(&cache).expect("cache");
        fs::write(m1.join("mod.utoc"), &hdr).expect("utoc");
        fs::write(m2.join("old.bin"), vec![1u8; 4096]).expect("old");
        fs::write(
            ud.join("library.json"),
            r#"[{"modId":929110,"isActive":true},{"modId":999999,"isActive":false}]"#,
        ).expect("lib");
        fs::write(
            logs.join("ShooterGame.log"),
            "Compiling shader PSO batch\nCurseForge modId 929110 load warning slow\n",
        ).expect("log");
        fs::write(cache.join("stale.bin"), vec![2u8; 8192]).expect("cache");

        let (dirs, active, bytes) = discover_ark_curseforge_mod_dirs(&root);
        assert_eq!(active, vec!["929110".to_string()]);
        assert_eq!(dirs.len(), 2);
        assert!(dirs[0].ends_with("929110"));
        assert_eq!(bytes, hdr.len() as u64);

        let diag = inspect_ark_shooter_log(&root.join("ShooterGame\\Saved"));
        assert!(diag.log_found);
        assert_eq!(diag.shader_compile_lines, 1);
        assert!(!diag.mod_load_warnings.is_empty());

        let mut nv = synthetic_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, 16384, 65536, false, 3840, 2160, 144.0);
        nv.utoc_block_kb = 64;
        let mut p = solve_ark_boost_plan_full(&nv, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p.pso_keep_in_memory);
        assert_eq!(p.pso_keep_graphics_max, 4_000);
        assert!(!p.force_gc_after_stream_out);
        assert!(!p.cont_inc_gc_pending_purge);
        assert!(!p.fast_load_priority_only);
        apply_ark_fast_load_override(&mut p, true);
        assert!(p.fast_load_priority_only);
        let prof = format_ark_load_profile(&nv, &p);
        assert!(prof.contains("-NoSplash"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lumen_update_factors_and_quality_presets_scale_correctly_without_inversion() {
        let low = synthetic_audit("Intel UHD Graphics 630", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let pl = solve_ark_boost_plan_full(&low, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pl.lumen_direct_lighting_update, 64);
        assert_eq!(pl.lumen_radiosity_update, 128);
        assert_eq!(pl.lumen_radiosity_probe_spacing, 8);
        assert_eq!(pl.lumen_global_sdf_res, 128);
        assert!(pl.lumen_stochastic_interp);
        assert!((pl.lumen_refl_foliage_max_rough - 0.0).abs() < 1e-4);
        assert!((pl.lumen_rough_spec_max_rough - 0.40).abs() < 1e-4);
        assert!(!pl.lumen_srao_bent_normal);
        assert_eq!(pl.lumen_translucency_grid_px, 64);

        let flag = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let mut pf = solve_ark_boost_plan_full(&flag, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert_eq!(pf.lumen_direct_lighting_update, 16);
        assert_eq!(pf.lumen_radiosity_update, 32);
        assert_eq!(pf.lumen_radiosity_probe_spacing, 2);
        assert_eq!(pf.lumen_global_sdf_res, 384);
        assert!(!pf.lumen_stochastic_interp);
        assert!((pf.lumen_refl_foliage_max_rough - 0.20).abs() < 1e-4);
        assert!((pf.lumen_rough_spec_max_rough - 0.80).abs() < 1e-4);
        assert!(pf.lumen_srao_bent_normal);
        assert_eq!(pf.lumen_srao_downsample, 1);
        assert_eq!(pf.lumen_translucency_grid_px, 16);
        assert!(pl.lumen_direct_lighting_update > pf.lumen_direct_lighting_update);
        assert!(pl.lumen_radiosity_update > pf.lumen_radiosity_update);

        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Perf, 32_000);
        assert_eq!(pf.lumen_quality, ArkLumenQuality::Perf);
        assert_eq!(pf.lumen_direct_lighting_update, 64);
        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Balanced, 5_000);
        assert_eq!(pf.lumen_global_sdf_res, 128);
        apply_ark_lumen_quality_override(&mut pf, ArkLumenQuality::Cinematic, 4_000);
        assert_eq!(pf.lumen_global_sdf_res, 128);
        assert_eq!(pf.lumen_radiosity_probe_spacing, 4);

        let txt = format_ark_plan(&pl);
        let lo = txt.lines().find(|l| l.starts_with("LumenOpt")).expect("LumenOpt line");
        assert!(lo.len() <= 104, "LumenOpt line too wide ({}): {lo}", lo.len());
    }

    #[test]
    fn v280_solver_integrated_lumen_presets_recompute_pareto_and_deep_rays() {
        let mid = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        let pp = solve_ark_boost_plan_with_lumen(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto, ArkLumenQuality::Perf);
        let pc = solve_ark_boost_plan_with_lumen(&mid, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto, ArkLumenQuality::Cinematic);

        assert_eq!(pp.lumen_trace_oct_res, 4);
        assert!(!pp.lumen_trace_mesh_sdfs);
        assert_eq!(pp.lumen_heightfield_steps, 16);
        assert_eq!(pp.lumen_card_max_res, 128);
        assert_eq!(pp.lumen_rad_cache_grid_res, 32);
        assert!(!pp.lumen_trans_front_layer);

        assert_eq!(pc.lumen_trace_oct_res, 12);
        assert!(pc.lumen_trace_mesh_sdfs);
        assert_eq!(pc.lumen_heightfield_steps, 48);
        assert_eq!(pc.lumen_rad_cache_grid_res, 64);
        assert!(pc.lumen_trans_front_layer);

        assert!(pp.est_base_fps > pc.est_base_fps || pp.scale_pct > pc.scale_pct, "MaxSAT should turn Lumen Perf savings into FPS or scale");
        assert!(pp.est_vram_mb <= pc.est_vram_mb);

        let txt = format_ark_plan(&pc);
        let lr = txt.lines().find(|l| l.starts_with("LumenRay")).expect("LumenRay line");
        assert!(lr.len() <= 104, "LumenRay line too wide ({}): {lr}", lr.len());
    }

    #[test]
    fn roofline_and_pareto_hypervolume_behave_monotonically() {
        assert_eq!(classify_ark_roofline(1.9, 22.0), ArkRooflineClass::BandwidthBound);
        assert_eq!(classify_ark_roofline(1.0, 64.0), ArkRooflineClass::ComputeBound);
        assert_eq!(classify_ark_roofline(29.1, 504.0), ArkRooflineClass::Balanced);
        let h1 = ark_pareto_hypervolume_3d(&[(0.5, 0.5, 0.5)]);
        let h2 = ark_pareto_hypervolume_3d(&[(0.8, 0.8, 0.8)]);
        assert!((h1 - 0.125).abs() < 1e-9);
        assert!(h2 > h1);
    }

    #[test]
    fn discrete_vega64_and_rx5600m_not_misclassified_as_uma_or_low_tflop() {
        assert!(!is_known_uma_adapter_name("AMD Radeon RX Vega 64"));
        assert!(!is_known_uma_adapter_name("AMD Radeon RX Vega 56"));
        assert!(!is_known_uma_adapter_name("Radeon Vega Frontier Edition"));
        let v64 = estimate_ark_gpu_tflops("AMD Radeon RX Vega 64", GpuVendor::Amd, 8192, 8192, false);
        assert!(v64 > 12.0, "Vega 64 should be ~12.7 TF, got {v64}");
        let m5600 = estimate_ark_gpu_tflops("AMD Radeon RX 5600M", GpuVendor::Amd, 6144, 8192, false);
        assert!(m5600 > 6.0, "RX 5600M should be ~6.4 TF, got {m5600}");
        let r2080s = estimate_ark_gpu_tflops("NVIDIA GeForce RTX 2080 SUPER", GpuVendor::Nvidia, 8192, 8192, false);
        assert!(r2080s > 11.0, "RTX 2080 SUPER should be ~11.2 TF, got {r2080s}");
        assert_eq!(
            classify_ark_gpu_tier(v64, 8192, 8192, false),
            ArkGpuTier::Tier3UpperMid10Gb
        );
    }

    #[test]
    fn forced_beyond_epic_on_uma_clamps_all_flagship_cvars() {
        let uma = synthetic_audit("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel, 128, 4096, 8192, true, 1920, 1080, 60.0);
        let p = solve_ark_boost_plan_full(&uma, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p.tsr_history_pct, 100);
        assert_eq!(p.tsr_rejection_samples, 2);
        assert_eq!(p.lumen_radiance_probe_res, 16);
        assert_eq!(p.gtao_downsample, 1);
        assert!(p.sss_half_res);
        assert!((p.view_distance_scale - 1.0).abs() < 1e-4);
        assert_eq!(p.streaming_frames_update, 5);
        assert!(p.vsm_smrt_rays <= 2);
        assert!(p.vsm_lod_bias_local >= 0.0);
        assert_eq!(p.vsm_samples_local, 2);
        assert!(p.note.contains("clamped"));
    }

    #[test]
    fn battery_auto_and_30hz_display_do_not_bypass_cap_with_optiflow() {
        let mut batt = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        batt.secondary_gpu_idx = Some(1);
        batt.secondary_gpu_name = Some("Intel(R) UHD Graphics".to_string());
        batt.sys_env.on_battery = true;
        let pb = solve_ark_boost_plan_full(&batt, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pb.optiflow_backend, ArkOptiFlowBackend::Off);
        assert_eq!(pb.optiflow_multiplier, 1);
        assert!(pb.fps_cap <= 40);

        let tv30 = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 30.0);
        let pt_auto = solve_ark_boost_plan_full(&tv30, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(pt_auto.optiflow_backend, ArkOptiFlowBackend::Off);
        assert_eq!(pt_auto.presented_fps_target, 30);

        let pt_forced = solve_ark_boost_plan_full(&tv30, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::External2x);
        assert_eq!(pt_forced.optiflow_multiplier, 2);
        assert!(pt_forced.presented_fps_target <= 30, "got {}", pt_forced.presented_fps_target);
        assert!(pt_forced.phys_harmonic_hz.is_multiple_of(pt_forced.fps_cap));
    }

    #[test]
    fn storage_probe_handles_unc_and_extended_paths_and_overrides_refresh_caches() {
        let (sk_unc, _free) = probe_ark_storage_info(Path::new("\\\\invalid-host-arkboost\\share"));
        assert_eq!(sk_unc, ArkStorageKind::Unknown);

        let dir = std::env::temp_dir().join(format!("ark_ov_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let saved = dir.join("ShooterGame").join("Saved");
        fs::create_dir_all(&saved).expect("mkdir saved");
        let mut a = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 60.0);
        a.shader_cache_dirs.clear();
        apply_ark_host_overrides(&mut a, Some(&dir), None);
        assert!(a.shader_cache_dirs.iter().any(|p| p == &saved));

        let ext_s = format!("\\\\?\\{}", dir.display());
        let (_sk_ext, free_ext) = probe_ark_storage_info(Path::new(&ext_s));
        if cfg!(windows) {
            assert!(free_ext > 0.0, "expected extended-length path to query drive free space");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_and_nan_audit_produce_finite_harmonic_plan() {
        let def = ArkHostAudit::default();
        let pd = solve_ark_boost_plan_full(&def, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pd.est_base_fps.is_finite());
        assert!(pd.display_hz.is_finite() && pd.display_hz >= 23.0);
        assert!(pd.phys_harmonic_hz.is_multiple_of(pd.fps_cap));

        let mut bad = def;
        bad.display_hz = f64::NAN;
        bad.est_tflops = f32::INFINITY;
        bad.measured_tflops = Some(f32::NAN);
        bad.measured_bw_gbs = Some(f32::NEG_INFINITY);
        let pb = solve_ark_boost_plan_full(&bad, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(pb.est_base_fps.is_finite());
        assert!(pb.dyn_res_budget_ms.is_finite());
        assert!(pb.hv_boost.is_finite());
        assert!(pb.phys_harmonic_hz.is_multiple_of(pb.fps_cap));
    }

    #[test]
    fn diagnostic_report_scrubs_username_case_insensitively() {
        let s = "Path=C:\\USERS\\AliceSmith\\AppData\\Local\\ArkBoost\\log.txt\n";
        assert_eq!(
            scrub_windows_username_ci(s, "alicesmith"),
            "Path=C:\\Users\\<USER>\\AppData\\Local\\ArkBoost\\log.txt\n"
        );
        assert_eq!(
            scrub_windows_username_ci("C:\\users\\AliceSmith\\x", "ALICESMITH"),
            "C:\\Users\\<USER>\\x"
        );
    }

    #[test]
    fn intel_core_ultra_arc_tm_and_amd_radeon_igpu_classify_as_uma() {
        let arc_tf = estimate_ark_gpu_tflops("Intel(R) Arc(TM) Graphics", GpuVendor::Intel, 4096, 8192, true);
        assert!((arc_tf - 4.3).abs() < 1e-3, "expected 4.3 TF, got {arc_tf}");
        assert!(is_known_uma_adapter_name("Intel(R) Arc(TM) Graphics"));

        let amd_tf = estimate_ark_gpu_tflops("AMD Radeon Graphics", GpuVendor::Amd, 2048, 8192, true);
        assert!((amd_tf - 1.3).abs() < 1e-3, "expected 1.3 TF, got {amd_tf}");
        assert!(is_known_uma_adapter_name("AMD Radeon Graphics"));
    }

    #[test]
    fn defender_exclusion_matching_handles_exact_parent_and_rejects_prefix_false_positive() {
        let defs = "d:\\games\\ark;d:\\steamlibrary\\;c:\\";
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK\\ShooterGame"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("D:\\SteamLibrary\\steamapps\\common\\ARK"), defs));
        assert!(is_path_covered_by_defender_exclusions(Path::new("C:\\Games\\ARK"), defs));
        assert!(!is_path_covered_by_defender_exclusions(Path::new("D:\\Games\\ARK2"), defs));
        assert!(!is_path_covered_by_defender_exclusions(Path::new("E:\\Games\\ARK"), defs));
    }

    #[test]
    fn vrs_tier2_and_nanite_tessellation_gate_accurately_across_vendors() {
        assert!(supports_vrs_tier2("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia));
        assert!(supports_vrs_tier2("NVIDIA GeForce GTX 1660 Ti", GpuVendor::Nvidia));
        assert!(supports_vrs_tier2("AMD Radeon RX 6700 XT", GpuVendor::Amd));
        assert!(supports_vrs_tier2("AMD Radeon 680M", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel));
        assert!(supports_vrs_tier2("Intel(R) Arc(TM) Graphics", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("Intel(R) UHD Graphics 770", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Plus Graphics", GpuVendor::Intel));
        assert!(!supports_vrs_tier2("NVIDIA GeForce GTX 1060", GpuVendor::Nvidia));
        assert!(!supports_vrs_tier2("AMD Radeon RX Vega 64", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("AMD Radeon RX 5700 XT", GpuVendor::Amd));
        assert!(!supports_vrs_tier2("Microsoft Basic Render Driver", GpuVendor::Other));

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd = solve_ark_boost_plan_full(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(!p_uhd.nanite_tessellation);
        assert!(!p_uhd.vrs_contrast_adaptive);

        let r680 = synthetic_audit("AMD Radeon 680M", GpuVendor::Amd, 4096, 8192, 16384, true, 1920, 1080, 120.0);
        let p_r680 = solve_ark_boost_plan_full(&r680, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert!(!p_r680.nanite_tessellation);
        assert!(p_r680.vrs_contrast_adaptive);

        let r4050 = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5920, 8052, 16104, false, 1920, 1080, 144.0);
        let p_r4050 = solve_ark_boost_plan_full(&r4050, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert!(p_r4050.nanite_tessellation);
        assert!(p_r4050.vrs_contrast_adaptive);

        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, 32768, 65536, false, 3840, 2160, 144.0);
        let p_r5090 = solve_ark_boost_plan_full(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p_r5090.nanite_tessellation);
        assert!(!p_r5090.vrs_contrast_adaptive);
    }

    #[test]
    fn wingdk_discovery_skips_ase_and_prefers_ascended_package() {
        let dir = std::env::temp_dir().join(format!("ark_wingdk_sel_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ase_pkg = dir.join("StudioWildcard.4558480580BB9_1w2mm55455e38");
        let asa_pkg = dir.join("StudioWildcard.ARKSurvivalAscended_xyz");
        let ase_cfg = ase_pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        let asa_cfg = asa_pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        fs::create_dir_all(&ase_cfg).expect("mkdir ase");
        fs::create_dir_all(&asa_cfg).expect("mkdir asa");

        let got = select_wingdk_config_dir_from_entries(&[ase_pkg.clone(), asa_pkg.clone()], true);
        assert_eq!(got, Some(asa_cfg.clone()));

        let only_ase = select_wingdk_config_dir_from_entries(&[ase_pkg], true);
        assert!(only_ase.is_none(), "ASE package 4558480580BB9 must never be selected");

        fs::remove_dir_all(&asa_cfg).expect("rm asa cfg");
        assert!(select_wingdk_config_dir_from_entries(std::slice::from_ref(&asa_pkg), false).is_none());
        assert_eq!(
            select_wingdk_config_dir_from_entries(&[asa_pkg], true),
            Some(asa_cfg)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn high_ram_strix_halo_apu_unlocks_tier3_pools_and_rtx_mxm_keeps_vrs() {
        let strix = synthetic_audit("AMD Radeon 8060S Graphics", GpuVendor::Amd, 4096, 48000, 65536, true, 2560, 1600, 120.0);
        let p_strix = solve_ark_boost_plan_full(&strix, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr, ArkFrameGenMode::Auto);
        assert!(p_strix.effective_tier >= ArkGpuTier::Tier3UpperMid10Gb);
        assert!(p_strix.streaming_pool_mb >= 3072, "got {}", p_strix.streaming_pool_mb);
        assert_eq!(p_strix.physics_tier, ArkPhysicsTier::BalancedParallel);
        assert!(p_strix.nanite_bw_limit_mb_s >= 6.0);
        assert_eq!(p_strix.rt_pool_min_mb, 400);

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd = solve_ark_boost_plan_full(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto);
        assert_eq!(p_uhd.physics_tier, ArkPhysicsTier::CompactUma);
        assert_eq!(p_uhd.rt_pool_min_mb, 128);
        assert!((p_uhd.nanite_bw_limit_mb_s - 1.5).abs() < 1e-4);

        assert!(supports_vrs_tier2("NVIDIA RTX 4000 Ada MXM", GpuVendor::Nvidia));
        assert!(supports_safe_async_compute("NVIDIA RTX 4000 Ada MXM", GpuVendor::Nvidia, ArkGpuTier::Tier4Enthusiast16Gb));
        assert!(!supports_vrs_tier2("NVIDIA GeForce MX570", GpuVendor::Nvidia));
    }

    #[test]
    fn resolve_ark_saved_dir_rejects_flat_custom_config_root() {
        assert_eq!(resolve_ark_saved_dir(Path::new("C:\\FlatCfg"), None), None);
        let ok = resolve_ark_saved_dir(
            Path::new("D:\\Games\\ARK\\ShooterGame\\Saved\\Config\\Windows"),
            None,
        );
        assert_eq!(ok, Some(PathBuf::from("D:\\Games\\ARK\\ShooterGame\\Saved")));
    }

    #[test]
    fn v281_4gb_dgpu_clamp_iris_xe_vrs_and_srao_consistency() {
        let r3050 = synthetic_audit("NVIDIA GeForce RTX 3050 Laptop GPU", GpuVendor::Nvidia, 4096, 8192, 16384, false, 1920, 1080, 144.0);
        let p3050 = solve_ark_boost_plan_full(&r3050, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Auto);
        assert!(p3050.est_vram_mb <= p3050.usable_vram_mb, "4GB dGPU OOM: {} > {}", p3050.est_vram_mb, p3050.usable_vram_mb);
        assert!(!p3050.volumetric_clouds);
        assert!(p3050.lumen_atlas_px <= 1024);
        assert!(p3050.vsm_physical_pages <= 1024);
        assert_eq!(p3050.rt_pool_min_mb, 256);

        assert!((estimate_ark_gpu_tflops("NVIDIA GeForce RTX 2050", GpuVendor::Nvidia, 4096, 8192, false) - 5.5).abs() < 1e-3);
        assert!(!supports_vrs_tier2("Intel(R) Iris(R) Xe Graphics", GpuVendor::Intel));

        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8192, 16384, true, 1920, 1080, 60.0);
        let p_uhd_auto = solve_ark_boost_plan_with_lumen(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto, ArkLumenQuality::Auto);
        assert_eq!(p_uhd_auto.lumen_refl_ds, 2);
        assert!(p_uhd_auto.lumen_diffuse_ssao && !p_uhd_auto.lumen_srao_bent_normal);

        let p_uhd_bal = solve_ark_boost_plan_with_lumen(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr, ArkFrameGenMode::Auto, ArkLumenQuality::Balanced);
        assert!(!p_uhd_bal.lumen_diffuse_ssao && p_uhd_bal.lumen_srao_bent_normal);

        let r4070s = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12288, 16384, 32768, false, 2560, 1440, 165.0);
        let p4070s = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert_eq!(p4070s.tsr_history_pct, 100);
    }

    #[test]
    fn v281_wingdk_curseforge_mods_and_override_launch_uri() {
        let dir = std::env::temp_dir().join(format!("ark_v281_wingdk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let gdk_exe_dir = dir.join("ShooterGame\\Binaries\\WinGDK");
        let gdk_mod = dir.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374\\929420_Spyglass");
        let gdk_lib = dir.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374");
        fs::create_dir_all(&gdk_exe_dir).expect("mkdir exe");
        fs::create_dir_all(&gdk_mod).expect("mkdir mod");
        fs::create_dir_all(&gdk_lib).expect("mkdir lib");
        fs::write(gdk_exe_dir.join("ArkAscended.exe"), b"MZ").expect("write exe");
        fs::write(gdk_lib.join("library.json"), r#"[{"modId":929420,"isActive":true}]"#).expect("write json");

        let (mods, ids, _) = discover_ark_curseforge_mod_dirs(&dir);
        assert_eq!(mods.len(), 1);
        assert_eq!(ids, vec!["929420".to_string()]);

        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8192, 8192, 16384, false, 1920, 1080, 144.0);
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&dir), None);
        assert!(a.launch_uri.is_empty(), "WinGDK override must clear stale Steam launch_uri");

        // Standalone Win64 path outside steamapps\common must also clear stale Steam launch_uri
        let st_dir = dir.join("standalone");
        let st_exe_dir = st_dir.join("ShooterGame\\Binaries\\Win64");
        fs::create_dir_all(&st_exe_dir).expect("mkdir standalone");
        fs::write(st_exe_dir.join("ArkAscended.exe"), b"MZ").expect("write standalone exe");
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&st_dir), None);
        assert!(a.launch_uri.is_empty(), "Standalone Win64 must clear stale Steam launch_uri");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v282_dual_dgpu_select_dual4k_vram_budget_cap_and_profile_scrub() {
        // Dual equal-VRAM dGPU selection prefers higher TFLOPS (RTX 4090 over RTX 3090).
        let gpus = vec![
            WbGpuAdapterInfo {
                index: 0,
                name: "NVIDIA GeForce RTX 3090".to_string(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2204,
                dedicated_vram_mb: 24_576,
                shared_ram_mb: 16_384,
                is_integrated: false,
                live_budget_mb: 23_500,
                live_usage_mb: 512,
                rebar_likely: true,
            },
            WbGpuAdapterInfo {
                index: 1,
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2684,
                dedicated_vram_mb: 24_576,
                shared_ram_mb: 16_384,
                is_integrated: false,
                live_budget_mb: 23_500,
                live_usage_mb: 512,
                rebar_likely: true,
            },
        ];
        assert_eq!(select_preferred_gpu_index(&gpus), Some(1));

        // Dual-4K (7680x2160) VRAM estimate exceeds 4K (3840x2160) after raising out_mp clamp to 8.5.
        let v4k = ark_estimate_vram_mb(ArkGpuTier::Tier5Flagship35Tf, 3840, 2160, 100, 3072, 1024, 4096, 2048, true, true, true, 256, 256, 1);
        let v_d4k = ark_estimate_vram_mb(ArkGpuTier::Tier5Flagship35Tf, 7680, 2160, 100, 3072, 1024, 4096, 2048, true, true, true, 256, 256, 1);
        assert!(v_d4k > v4k + 500, "dual-4k ({v_d4k}) should exceed 4k ({v4k})");

        // live_vram_budget_mb must actually clamp to vram_mb on discrete GPUs.
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 32_768, false, 1920, 1080, 540.0);
        a.live_vram_budget_mb = 12_288;
        let (_, base_mb, _, _) = ark_compute_usable_vram_mb(&a);
        assert_eq!(base_mb, 8_192);

        // 540 Hz clamp is preserved in solver.
        let p540 = solve_ark_boost_plan_for(&a, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p540.fps_cap <= 540);

        // Profile scrub handles backslashes, forward slashes, and trailing delimiters/EOF.
        assert_eq!(
            scrub_windows_username_ci("C:\\Users\\AliceSmith\\AppData and C:/users/alicesmith/cfg and C:\\Users\\AliceSmith", "alicesmith"),
            "C:\\Users\\<USER>\\AppData and C:/Users/<USER>/cfg and C:\\Users\\<USER>"
        );
        assert_eq!(
            scrub_windows_username_ci("path=\"C:\\Users\\Bob\"", "bob"),
            "path=\"C:\\Users\\<USER>\""
        );
    }

    #[test]
    fn v283_540hz_vrr_reflex_battery_xbox_root_and_stale_override_clear() {
        // 360 Hz & 540 Hz RTX 5090 VRR cap (native and OptiFlow 2x).
        let r5090_360 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 360.0);
        let p360_off = solve_ark_boost_plan_full(&r5090_360, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Off);
        assert_eq!(p360_off.fps_cap, 357);
        let p360_2x = solve_ark_boost_plan_full(&r5090_360, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::External2x);
        assert_eq!(p360_2x.fps_cap, 178);

        let r5090_540 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 540.0);
        let p540_off = solve_ark_boost_plan_full(&r5090_540, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Off);
        assert_eq!(p540_off.fps_cap, 537);
        let p540_2x = solve_ark_boost_plan_full(&r5090_540, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::External2x);
        assert_eq!(p540_2x.fps_cap, 268);

        // RTX laptop on battery keeps Reflex enabled but disables Boost (Mode=1 vs Mode=2 on AC).
        let mut lap = synthetic_audit("NVIDIA GeForce RTX 4060 Laptop GPU", GpuVendor::Nvidia, 8_192, 16_384, 16_384, false, 1920, 1080, 144.0);
        lap.sys_env.on_battery = true;
        let p_batt = solve_ark_boost_plan_for(&lap, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_batt.use_reflex && !p_batt.reflex_boost);
        lap.sys_env.on_battery = false;
        let p_ac = solve_ark_boost_plan_for(&lap, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_ac.use_reflex && p_ac.reflex_boost);

        // 12 GB RTX 4070 SUPER Tier 5 note must reflect actual 100% TSR & 4K atlas (not 200%/8K).
        let r4070s = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12_288, 16_384, 32_768, false, 2560, 1440, 165.0);
        let p4070s = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p4070s.note.contains("100%") && p4070s.note.contains("4K"), "unexpected note: {}", p4070s.note);
        assert!(!p4070s.note.contains("200%") && !p4070s.note.contains("8K"), "stale note: {}", p4070s.note);

        // Xbox Content wrapper unwrapping & stale field clearing on --game-dir override.
        let dir = std::env::temp_dir().join(format!("ark_v283_override_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("Content\\ShooterGame")).expect("mkdir content");
        assert_eq!(normalize_ark_game_root(&dir), dir.join("Content"));

        let empty_dir = dir.join("fresh_empty");
        fs::create_dir_all(&empty_dir).expect("mkdir fresh");
        let mut a = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 8_192, 16_384, false, 1920, 1080, 144.0);
        a.game_exe = Some(PathBuf::from("C:\\old\\ArkAscended.exe"));
        a.paks_dir = Some(PathBuf::from("C:\\old\\Paks"));
        a.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
        apply_ark_host_overrides(&mut a, Some(&empty_dir), None);
        assert!(a.game_exe.is_none(), "stale game_exe must be cleared");
        assert!(a.paks_dir.is_none(), "stale paks_dir must be cleared");
        assert!(a.launch_uri.is_empty(), "stale launch_uri must be cleared");
        assert_eq!(a.storefront, "Custom");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v284_gtx_no_nvof_ghost_install_skip_and_16gb_epic_pool() {
        // NVOF silicon requires RTX (Turing+); GTX 10/16 & MX have no optical flow accelerator.
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce GTX 1660 Ti", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce GTX 1080 Ti", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce MX550", true));
        assert!(gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4060", true));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Nvidia, "NVIDIA GeForce RTX 4060", false));
        assert!(!gpu_supports_nvof_silicon(GpuVendor::Amd, "AMD Radeon RX 7900 XTX", true));

        // Ghost install (empty Paks dir, exe: None) is skipped in favor of a complete install.
        let ghost = (
            WbStorefrontInstall {
                storefront: "Steam",
                root: PathBuf::from("C:\\ghost"),
                exe: None,
                paks_dir: Some(PathBuf::from("C:\\ghost\\ShooterGame\\Content\\Paks")),
                launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            },
            PathBuf::from("C:\\ghost\\ShooterGame\\Saved\\Config\\Windows"),
        );
        let real = (
            WbStorefrontInstall {
                storefront: "Steam",
                root: PathBuf::from("D:\\real"),
                exe: Some(PathBuf::from("D:\\real\\ShooterGame\\Binaries\\Win64\\ArkAscended.exe")),
                paks_dir: Some(PathBuf::from("D:\\real\\ShooterGame\\Content\\Paks")),
                launch_uri: format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
            },
            PathBuf::from("D:\\real\\ShooterGame\\Saved\\Config\\Windows"),
        );
        let picked = pick_best_ark_install(vec![ghost, real]).expect("picked");
        assert_eq!(picked.0.root, PathBuf::from("D:\\real"));

        // 16 GB discrete GPU in EpicHighEnd unlocks >4096 MB stream pool (up to 6144); 8 GB stays <=4096.
        let rx7900gre = synthetic_audit("AMD Radeon RX 7900 GRE", GpuVendor::Amd, 16_384, 16_384, 32_768, false, 2560, 1440, 165.0);
        let p_gre = solve_ark_boost_plan_for(&rx7900gre, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Fsr);
        assert!(p_gre.streaming_pool_mb > 4_096 && p_gre.streaming_pool_mb <= 6_144, "got {}", p_gre.streaming_pool_mb);

        let rtx4080 = synthetic_audit("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16_384, 16_384, 32_768, false, 3840, 2160, 144.0);
        let p_4080 = solve_ark_boost_plan_for(&rtx4080, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_4080.streaming_pool_mb > 4_096 && p_4080.streaming_pool_mb <= 6_144, "got {}", p_4080.streaming_pool_mb);

        let rtx4060 = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 16_384, false, 1920, 1080, 144.0);
        let p_4060 = solve_ark_boost_plan_for(&rtx4060, ArkBoostMode::EpicHighEnd, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        assert!(p_4060.streaming_pool_mb <= 4_096, "got {}", p_4060.streaming_pool_mb);
    }

    #[test]
    fn v290_keep_all_on_respect_ingame_coupled_maxsat_pareto_and_invariants() {
        // 1. --keep-all-on keeps Clouds, Fog & Interactions ON with waste-free settings under VRAM budget even on 1-2 TF UMA.
        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8_192, 16_384, true, 1920, 1080, 60.0);
        let p_all = solve_ark_boost_plan_opts(
            &uhd,
            &ArkSolveOpts {
                mode: ArkBoostMode::PerceivedEpic1Tflop,
                keep_all_on: true,
                ..ArkSolveOpts::default()
            },
        );
        assert!(p_all.maxsat_ok);
        assert!(p_all.volumetric_clouds && p_all.volumetric_fog);
        assert!(p_all.foliage_interaction && p_all.fluid_interaction);
        assert_eq!(p_all.cloud_rt_mode, 0);
        assert!(p_all.fog_conservative_depth && !p_all.fog_inject_sep_lights);
        assert!(p_all.vsm_use_receiver_mask && p_all.vsm_one_pass_proj && p_all.vsm_smrt_adaptive);
        assert!(p_all.est_vram_mb <= p_all.usable_vram_mb, "keep-all-on UMA VRAM overflow: {} > {}", p_all.est_vram_mb, p_all.usable_vram_mb);
        assert!(p_all.pareto_frontier_size >= 1);
        assert!(!p_all.note.contains("clouds off"), "contradictory note: {}", p_all.note);
        assert!(p_all.note.contains("Keep-All-ON"), "missing Keep-All-ON tag in note: {}", p_all.note);

        // 2. --respect-ingame parses GameUserSettings.ini & locks enabled features + sg floors.
        let gus_txt = "bDisableVolumetricClouds=False\r\nbDisableVolumetricFog=False\r\nbEnableFoliageInteraction=True\r\nsg.EffectsQuality=3\r\nsg.ShadowQuality=2\r\n";
        let prefs = parse_ark_ingame_prefs(gus_txt);
        assert_eq!(prefs.volumetric_clouds, Some(true));
        assert_eq!(prefs.volumetric_fog, Some(true));
        assert_eq!(prefs.foliage_interaction, Some(true));
        assert_eq!(prefs.sg_effects, Some(3));
        let p_ig = solve_ark_boost_plan_opts(
            &uhd,
            &ArkSolveOpts {
                mode: ArkBoostMode::PerceivedEpic1Tflop,
                respect_ingame: true,
                ingame_prefs: Some(prefs),
                ..ArkSolveOpts::default()
            },
        );
        assert!(p_ig.volumetric_clouds && p_ig.volumetric_fog && p_ig.foliage_interaction);
        assert_eq!(p_ig.sg_effects, 3);
        assert!(p_ig.sg_shadow >= 2);

        // 3. Native 100% scale uses 0.0 mip bias; DLSS gets gentle bias + dyn_res_op_mode=1.
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 144.0);
        let p_nat = solve_ark_boost_plan_for(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        if p_nat.scale_pct == 100 {
            assert_eq!(p_nat.mip_lod_bias, 0.0);
            assert_eq!(p_nat.view_mip_bias_offset, 0.0);
        }
        let r4060 = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 16_384, false, 1920, 1080, 144.0);
        let p_dlss = solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss);
        let p_tsr = solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        if p_dlss.scale_pct < 100 && p_tsr.scale_pct < 100 {
            assert_eq!(p_dlss.dyn_res_op_mode, 1);
            assert_eq!(p_tsr.dyn_res_op_mode, 2);
            assert!(p_dlss.mip_lod_bias.abs() < p_tsr.mip_lod_bias.abs());
        }

        // 4. 12 GB 1440p with TSR unlocks 200% super-sampled TSR history; HDR10 caps sharpen <= 0.25.
        let mut r4070s = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12_288, 16_384, 32_768, false, 2560, 1440, 165.0);
        let p_tsr200 = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert_eq!(p_tsr200.tsr_history_pct, 200);
        r4070s.hdr10_active = true;
        let p_hdr = solve_ark_boost_plan_for(&r4070s, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_hdr.tonemap_sharpen <= 0.25);

        // 5. Closed-loop session calibration tightens usable VRAM on spill_events > 0.
        let mut r_cal = r4060.clone();
        let p_base = solve_ark_boost_plan_for(&r_cal, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        r_cal.session_calib = Some(ArkSessionCalib {
            gpu_name: r_cal.gpu_name.clone(),
            peak_vram_pct: 96.0,
            spill_events: 2,
            min_avail_ram_mb: 1_500,
            log_shader_stalls: 0,
            log_gpu_hangs: 0,
            ..ArkSessionCalib::default()
        });
        let p_cal = solve_ark_boost_plan_for(&r_cal, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_cal.calib_applied);
        assert!(p_cal.usable_vram_mb < p_base.usable_vram_mb);
    }

    #[test]
    fn v2100_joint_maxsat_wireback_map_biome_desktop_vram_upscaler_snap_and_simulate() {
        // 1. Tier 2 dead-zone eliminated: Quality reaches 67% and Perf <= Balanced <= Quality.
        let r_apu = synthetic_audit("AMD Radeon RX 6600", GpuVendor::Amd, 8_192, 16_384, 32_768, false, 1920, 1080, 60.0);
        let p_q = solve_ark_boost_plan_opts(&r_apu, &ArkSolveOpts { mode: ArkBoostMode::BalancedApuMid, quality_bias: ArkQualityBias::Quality, ..ArkSolveOpts::default() });
        let p_b = solve_ark_boost_plan_opts(&r_apu, &ArkSolveOpts { mode: ArkBoostMode::BalancedApuMid, quality_bias: ArkQualityBias::Balanced, ..ArkSolveOpts::default() });
        let p_p = solve_ark_boost_plan_opts(&r_apu, &ArkSolveOpts { mode: ArkBoostMode::BalancedApuMid, quality_bias: ArkQualityBias::Performance, ..ArkSolveOpts::default() });
        assert!(p_q.maxsat_ok && p_b.maxsat_ok && p_p.maxsat_ok);
        assert!(p_q.scale_pct >= p_b.scale_pct && p_b.scale_pct >= p_p.scale_pct);
        assert_eq!(p_q.scale_pct, 67, "expected Tier 2 Quality scale to reach 67%, got {}", p_q.scale_pct);

        // 2. Vendor upscaler sweet-spot snapping (DLSS/FSR/XeSS -> [50, 58, 67, 77, 100]).
        let r4060 = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 32_768, false, 1920, 1080, 144.0);
        for up in [ArkUpscaler::Dlss, ArkUpscaler::Fsr, ArkUpscaler::Xess] {
            let p_up = solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, up);
            assert!(
                matches!(p_up.scale_pct, 50 | 58 | 67 | 77 | 100),
                "upscaler {:?} did not snap to vendor preset: {}",
                up,
                p_up.scale_pct
            );
        }

        // 3. Map-biome weighting: AberrationCave vs OceanForest vs DesertExpanse.
        let p_ab = solve_ark_boost_plan_opts(&r4060, &ArkSolveOpts { map_hint: Some("Aberration_WP".into()), ..ArkSolveOpts::default() });
        let p_oc = solve_ark_boost_plan_opts(&r4060, &ArkSolveOpts { map_hint: Some("TheIsland_WP".into()), ..ArkSolveOpts::default() });
        let p_de = solve_ark_boost_plan_opts(&r4060, &ArkSolveOpts { map_hint: Some("ScorchedEarth_WP".into()), ..ArkSolveOpts::default() });
        assert_eq!(p_ab.map_biome, ArkMapBiome::AberrationCave);
        assert_eq!(p_oc.map_biome, ArkMapBiome::OceanForest);
        assert_eq!(p_de.map_biome, ArkMapBiome::DesertExpanse);
        assert!(!p_ab.volumetric_clouds);
        assert!(p_ab.lumen_fast_update_amount > p_oc.lumen_fast_update_amount);
        assert!(p_de.sky_sample_max > p_ab.sky_sample_max);
        assert_eq!(p_de.water_refract_ds, 2);

        // 4. Pre-launch desktop VRAM reservation (>768 MB dGPU deducts usage-512; <=512 MB deducts 0).
        let mut r_desk = r4060.clone();
        r_desk.live_vram_budget_mb = 8_192;
        r_desk.live_vram_usage_mb = 2_048;
        let (_, _, u_desk, d_res) = ark_compute_usable_vram_mb(&r_desk);
        assert_eq!(d_res, 1_536);
        r_desk.live_vram_usage_mb = 512;
        let (_, _, u_idle, d_res_idle) = ark_compute_usable_vram_mb(&r_desk);
        assert_eq!(d_res_idle, 0);
        assert!(u_desk < u_idle);

        // 5. Self-healing log_gpu_hangs > 0 disables async_compute & tightens usable_vram_mb.
        let mut r_hang = r4060.clone();
        r_hang.session_calib = Some(ArkSessionCalib {
            gpu_name: r_hang.gpu_name.clone(),
            log_gpu_hangs: 2,
            ..ArkSessionCalib::default()
        });
        let p_ok = solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        let p_hang = solve_ark_boost_plan_for(&r_hang, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(!p_hang.async_compute);
        assert!(p_hang.calib_applied);
        assert!(p_hang.usable_vram_mb < p_ok.usable_vram_mb);

        // 6. Sustained thermal throttle ratio widens dyn_res_min_pct.
        let mut r_th = r4060.clone();
        r_th.thermal_throttle_ratio = Some(0.80);
        let p_th = solve_ark_boost_plan_for(&r_th, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p_th.dyn_res_min_pct < p_ok.dyn_res_min_pct);
        assert!(p_th.note.contains("Thermal throttle"));

        // 7. What-If matrix prints all 9 rows + HV.
        let mat = simulate_ark_whatif_matrix(&r4060, &ArkSolveOpts::default());
        assert_eq!(mat.lines().filter(|l| l.contains("->") && l.contains("% |")).count(), 9);
        assert!(mat.contains("HV"));
    }

    #[test]
    fn v2110_coupled_maxsat_headroom_unlock_mod_vram_calib_v2_and_explain() {
        // 1. Live RTX 4050 class (10.99 TF, 5920 MB, 1080p@144Hz) Auto mode unlocks distinct scales across bias.
        let mut r4050 = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5_920, 8_052, 16_104, false, 1920, 1080, 144.0);
        r4050.measured_tflops = Some(10.99);
        r4050.measured_bw_gbs = Some(175.1);
        let p_p = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { mode: ArkBoostMode::Auto, quality_bias: ArkQualityBias::Performance, ..ArkSolveOpts::default() });
        let p_b = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { mode: ArkBoostMode::Auto, quality_bias: ArkQualityBias::Balanced, ..ArkSolveOpts::default() });
        let p_q = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { mode: ArkBoostMode::Auto, quality_bias: ArkQualityBias::Quality, ..ArkSolveOpts::default() });
        assert!(p_p.maxsat_ok && p_b.maxsat_ok && p_q.maxsat_ok);
        assert!(p_p.scale_pct < p_q.scale_pct, "expected distinct Auto scales: perf={} bal={} qual={}", p_p.scale_pct, p_b.scale_pct, p_q.scale_pct);

        // 2. CurseForge modpack + heavy save reserve VRAM & boost PSO keep-in-memory budget.
        let mut r_mod = r4050.clone();
        r_mod.curseforge_mod_count = 25;
        r_mod.curseforge_mods_gb = 4.0;
        r_mod.active_save_mb = 120.0;
        let p_mod = solve_ark_boost_plan_opts(&r_mod, &ArkSolveOpts::default());
        assert!(p_mod.mod_vram_reserved_mb > 0);
        assert!(p_mod.usable_vram_mb < p_b.usable_vram_mb);
        assert!(p_mod.pso_keep_graphics_max > p_b.pso_keep_graphics_max);
        assert!(p_mod.niagara_max_gpu_spawn < p_b.niagara_max_gpu_spawn);

        // 3. Closed-loop ArkSessionCalib v2 fps_calib_factor scales effective TFLOPS & est_base_fps.
        let mut r_cf = r4050.clone();
        r_cf.session_calib = Some(ArkSessionCalib {
            gpu_name: r_cf.gpu_name.clone(),
            fps_calib_factor: 0.85,
            ..ArkSessionCalib::default()
        });
        let p_cf = solve_ark_boost_plan_opts(&r_cf, &ArkSolveOpts::default());
        assert!(p_cf.calib_applied);
        assert!(p_cf.note.contains("HostCalib=0.85x"));
        assert!(p_cf.est_base_fps < p_b.est_base_fps);

        // 4. Hardware RT Lumen enables on RTX 5090 (32 GB, 104 TF) and stays OFF on 8 GB / iGPU.
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 3840, 2160, 144.0);
        let r4060 = synthetic_audit("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8_192, 16_384, 32_768, false, 1920, 1080, 144.0);
        let uhd = synthetic_audit("Intel(R) UHD Graphics 770", GpuVendor::Intel, 128, 8_192, 16_384, true, 1920, 1080, 60.0);
        assert!(solve_ark_boost_plan_for(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss).lumen_hw_raytracing);
        assert!(!solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss).lumen_hw_raytracing);
        assert!(!solve_ark_boost_plan_for(&uhd, ArkBoostMode::PerceivedEpic1Tflop, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr).lumen_hw_raytracing);

        // 5. Upscaler hygiene: TSR enables separate translucency history; DLSS/FSR/XeSS disable it.
        assert!(solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr).tsr_separate_translucency);
        for up in [ArkUpscaler::Dlss, ArkUpscaler::Fsr, ArkUpscaler::Xess] {
            assert!(!solve_ark_boost_plan_for(&r4060, ArkBoostMode::Auto, ArkPolicyMode::MultiplayerSafe, up).tsr_separate_translucency);
        }

        // 6. Cost X-Ray report prints table and Top 3 ROI.
        let xray = explain_ark_plan_costs(&r4050, &ArkSolveOpts::default());
        assert!(xray.contains("Cost X-Ray"));
        assert!(xray.contains("dFPS"));
        assert!(xray.contains("Top 3 Highest-ROI"));
    }

    #[test]
    fn v2120_ultrawide_hwrt_fg_vram_cpu_reinvest_profiles_and_keep_all_diff() {
        // 1. 32:9 ultrawide (5120x1440) costs more GPU ms than equal-pixel 16:9 (3413x2160 approx -> 2880x1620 / 3840x1920).
        let mut r_16_9 = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12_288, 16_384, 32_768, false, 3840, 1920, 144.0);
        let mut r_32_9 = synthetic_audit("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12_288, 16_384, 32_768, false, 5120, 1440, 144.0);
        r_16_9.logical_cores = 16;
        r_32_9.logical_cores = 16;
        let p_16 = solve_ark_boost_plan_opts(&r_16_9, &ArkSolveOpts { mode: ArkBoostMode::EpicHighEnd, ..ArkSolveOpts::default() });
        let p_32 = solve_ark_boost_plan_opts(&r_32_9, &ArkSolveOpts { mode: ArkBoostMode::EpicHighEnd, ..ArkSolveOpts::default() });
        assert!(p_32.est_base_fps < p_16.est_base_fps, "32:9 ({}) should cost more than 16:9 ({})", p_32.est_base_fps, p_16.est_base_fps);

        // 2. Flagship RTX 5090 unlocks Hit-Lighting HW RT (mode=2), and InEngineFG adds FG VRAM.
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 3840, 2160, 144.0);
        let p_off = solve_ark_boost_plan_full(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::Off);
        let p_fg = solve_ark_boost_plan_full(&r5090, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Dlss, ArkFrameGenMode::InEngineFg);
        assert!(p_off.lumen_hw_raytracing);
        assert_eq!(p_off.hw_rt_lighting_mode, 2);
        assert!(p_fg.est_vram_mb > p_off.est_vram_mb);

        // 3. CPU-bound fast GPU reinvests spare GPU cycles into higher scale / TSR 200%.
        let r_cpu = synthetic_audit("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24_576, 32_768, 65_536, false, 1920, 1080, 144.0);
        let p_cpu = solve_ark_boost_plan_opts(&r_cpu, &ArkSolveOpts { mode: ArkBoostMode::Auto, ..ArkSolveOpts::default() });
        assert!(p_cpu.cpu_bound_reinvested || p_cpu.scale_pct >= 92);

        // 4. Named gameplay profiles apply cleanly.
        let r4050 = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5_920, 8_052, 16_104, false, 1920, 1080, 144.0);
        let p_pvp = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { profile: ArkGameplayProfile::Pvp, ..ArkSolveOpts::default() });
        let p_sc = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { profile: ArkGameplayProfile::PveScenic, ..ArkSolveOpts::default() });
        let p_br = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { profile: ArkGameplayProfile::BossRaid, ..ArkSolveOpts::default() });
        let p_mh = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { profile: ArkGameplayProfile::ModdedHeavy, ..ArkSolveOpts::default() });
        assert!(!p_pvp.volumetric_clouds);
        assert!(p_pvp.foliage_wpo_disable_dist <= 2_200);
        assert!(p_sc.view_distance_scale > 1.0);
        assert_eq!(p_br.vsm_max_light_age, 2);
        assert!(p_mh.mod_vram_reserved_mb >= 512);

        // 5. Auto vs Keep-All-ON visibly differentiate on Tier 2 RTX 4050.
        let p_auto = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts::default());
        let p_all = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts { keep_all_on: true, ..ArkSolveOpts::default() });
        assert!(p_all.cloud_shadow_map && !p_auto.cloud_shadow_map);
        assert!(p_all.est_vram_mb > p_auto.est_vram_mb);
    }

    #[test]
    fn v2121_drive_key_bias_override_explain_and_pareto_regressions() {
        // 1. ark_drive_key handles normal, extended, UNC, non-ASCII, and relative paths.
        assert_eq!(ark_drive_key(Path::new(r"D:\Games\ARK")), "D:");
        assert_eq!(ark_drive_key(Path::new(r"D:\游戏\ARK")), "D:");
        assert_eq!(ark_drive_key(Path::new(r"\\?\C:\ArkBoost")), "C:");
        assert_eq!(ark_drive_key(Path::new(r"\\?\UNC\srv\share\Ark")), r"\\srv\share");
        let rel = ark_drive_key(Path::new("relative_dir"));
        assert!(!rel.is_empty());

        // 2. Explicit Performance bias / Pvp profile disables HW RT even on RTX 5090.
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 3840, 2160, 144.0);
        let p_perf = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            quality_bias: ArkQualityBias::Performance,
            bias_explicit: true,
            ..ArkSolveOpts::default()
        });
        assert!(!p_perf.lumen_hw_raytracing, "explicit Performance bias must disable HW RT");
        let p_pvp = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            profile: ArkGameplayProfile::Pvp,
            ..ArkSolveOpts::default()
        });
        assert!(!p_pvp.lumen_hw_raytracing, "Pvp profile must disable HW RT");

        // 3. explain_ark_plan_costs ignores respect_ingame when measuring toggle attributions.
        let r4050 = synthetic_audit("NVIDIA GeForce RTX 4050 Laptop GPU", GpuVendor::Nvidia, 5_920, 8_052, 16_104, false, 1920, 1080, 144.0);
        let xray = explain_ark_plan_costs(&r4050, &ArkSolveOpts { respect_ingame: true, ..ArkSolveOpts::default() });
        assert!(xray.contains("dFPS"));
        let whatif = simulate_ark_whatif_matrix(&r5090, &ArkSolveOpts { mode: ArkBoostMode::BeyondEpic35Tf, ..ArkSolveOpts::default() });
        assert!(!whatif.is_empty());

        // 4. Discrete 3D Pareto frontier stays non-empty and bounded (up to 12 scales * 4 states + solved_pt = 49).
        let p_auto = solve_ark_boost_plan_opts(&r4050, &ArkSolveOpts::default());
        assert!((1..=49).contains(&p_auto.pareto_frontier_size));
    }

    #[test]
    fn deep_audit_substeps_igpu_scale_and_wp_save_discovery() {
        // 1. phys_substeps scales cleanly for 180-540 Hz and stays clamped to [2, 12].
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 3840, 2160, 240.0);
        let p_ultra = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            physics_override: Some(ArkPhysicsTier::FlagshipHighRate),
            ..ArkSolveOpts::default()
        });
        assert!((2..=12).contains(&p_ultra.phys_substeps), "substeps={}", p_ultra.phys_substeps);
        assert!(p_ultra.phys_max_substep_dt > 0.0 && p_ultra.phys_max_substep_dt <= 1.0 / 120.0);
        assert!((p_ultra.phys_substeps as f32) * p_ultra.phys_max_substep_dt >= p_ultra.phys_max_delta_time - 1e-4);

        // 2. scale_step_delta = -8 on 1 TFLOP iGPU reaches below 50% (down to 35% floor).
        let uhd = synthetic_audit("Intel(R) UHD Graphics 620", GpuVendor::Intel, 128, 4_096, 8_192, true, 1920, 1080, 60.0);
        let p_base = solve_ark_boost_plan_opts(&uhd, &ArkSolveOpts::default());
        let p_down = solve_ark_boost_plan_opts(&uhd, &ArkSolveOpts { scale_step_delta: -8, ..ArkSolveOpts::default() });
        assert!(p_down.scale_pct >= 35 && p_down.scale_pct <= p_base.scale_pct);
        assert!(p_down.scale_pct < 50, "expected scale_step_delta=-8 on UHD to drop below 50%, got {}", p_down.scale_pct);

        // 3. ASA <Map>_WP\<Map>_WP.ark 1-level subdirectory save discovery.
        let dir = std::env::temp_dir().join(format!("ark_wp_save_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wp_dir = dir.join("ShooterGame\\Saved\\SavedArksLocal\\Aberration_WP");
        fs::create_dir_all(&wp_dir).expect("mkdir wp");
        let cfg_dir = dir.join("ShooterGame\\Saved\\Config\\Windows");
        fs::create_dir_all(&cfg_dir).expect("mkdir cfg");
        fs::write(wp_dir.join("Aberration_WP.ark"), vec![0u8; 256 * 1024]).expect("write ark");
        let hint = detect_active_ark_map_hint(&cfg_dir, Some(&dir));
        let mb = probe_active_ark_save_mb(&cfg_dir, Some(&dir));
        let _ = fs::remove_dir_all(&dir);
        assert!(hint.as_deref().is_some_and(|h| h.to_ascii_lowercase().contains("aberration")), "hint={hint:?}");
        assert!(mb >= 0.24, "expected >=0.24 MB save size, got {mb}");
    }

    #[test]
    fn rt_mode_software_pt_hybrid_dxr_and_tsr_turbo_verify() {
        let r5090 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 3840, 2160, 120.0);
        let p_native = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            rt_mode: ArkRtMode::NativeHwRt,
            ..ArkSolveOpts::default()
        });
        assert!(p_native.lumen_hw_raytracing);
        assert_eq!(p_native.hw_rt_lighting_mode, 2);

        let p_hybrid = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            rt_mode: ArkRtMode::HybridHwRt,
            ..ArkSolveOpts::default()
        });
        assert!(p_hybrid.lumen_hw_raytracing);
        assert_eq!(p_hybrid.hw_rt_lighting_mode, 0);
        assert!(p_hybrid.hw_rt_max_iterations >= 2048);
        assert!(p_hybrid.hw_rt_skip_backface && p_hybrid.hw_rt_sw_gather_hybrid && !p_hybrid.hw_rt_far_field && !p_hybrid.lumen_far_field);
        // Compare ISO-resolution throughput (MaxSAT may reinvest freed RT headroom into higher scale_pct!).
        let iso_tp = |p: &ArkBoostPlan| p.est_base_fps * (p.scale_pct as f32 / 56.0).powf(1.85);
        assert!(iso_tp(&p_hybrid) > iso_tp(&p_native), "hybrid_iso={} ({}%) vs native_iso={} ({}%)", iso_tp(&p_hybrid), p_hybrid.scale_pct, iso_tp(&p_native), p_native.scale_pct);

        let p_sw = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            rt_mode: ArkRtMode::SoftwarePt,
            ..ArkSolveOpts::default()
        });
        assert!(!p_sw.lumen_hw_raytracing && p_sw.software_pt_active);
        assert!(iso_tp(&p_sw) > iso_tp(&p_hybrid), "sw_iso={} ({}%) vs hybrid_iso={} ({}%)", iso_tp(&p_sw), p_sw.scale_pct, iso_tp(&p_hybrid), p_hybrid.scale_pct);

        let p_turbo = solve_ark_boost_plan_opts(&r5090, &ArkSolveOpts {
            mode: ArkBoostMode::BeyondEpic35Tf,
            rt_mode: ArkRtMode::SoftwarePt,
            tsr_turbo: true,
            ..ArkSolveOpts::default()
        });
        assert!(p_turbo.tsr_turbo && p_turbo.tsr_r11g11b10);
        assert_eq!(p_turbo.tsr_update_quality, 2);
        assert_eq!(p_turbo.tsr_sample_count, 8);
        assert!(!p_turbo.vrs_conservative);
        assert!(iso_tp(&p_turbo) > iso_tp(&p_sw), "turbo_iso={} ({}%) vs sw_iso={} ({}%)", iso_tp(&p_turbo), p_turbo.scale_pct, iso_tp(&p_sw), p_sw.scale_pct);

        let cv_hyb = crate::ark_boost_ini::build_ark_engine_cvars(&p_hybrid);
        assert!(cv_hyb.iter().any(|(k, v)| *k == "r.Lumen.HardwareRayTracing.AvoidSelfIntersections" && v == "3"));
        assert!(cv_hyb.iter().any(|(k, v)| *k == "r.Lumen.ScreenProbeGather.HardwareRayTracing" && v == "0"));
        assert!(cv_hyb.iter().any(|(k, v)| *k == "r.Lumen.Reflections.HardwareRayTracing" && v == "1"));
        assert!(!cv_hyb.iter().any(|(k, _)| k.to_ascii_lowercase().starts_with("r.raytracing.")));

        let cv_sw = crate::ark_boost_ini::build_ark_engine_cvars(&p_turbo);
        assert!(cv_sw.iter().any(|(k, v)| *k == "r.LumenScene.Radiosity" && v == "1"));
        assert!(cv_sw.iter().any(|(k, v)| *k == "r.TSR.History.UpdateQuality" && v == "2"));
        assert!(cv_sw.iter().any(|(k, v)| *k == "r.VRS.ContrastAdaptiveShading.Conservative" && v == "0"));
    }

    #[test]
    fn pass2_gpu_tables_540hz_phys_cap_and_hdr_gus() {
        let uhd_tf = estimate_ark_gpu_tflops("Intel(R) UHD Graphics 770", GpuVendor::Intel, 0, 8_192, true);
        assert!((uhd_tf - 0.8).abs() < 0.05, "unexpected UHD 770 TF: {uhd_tf}");
        let sff_tf = estimate_ark_gpu_tflops("NVIDIA RTX 4000 SFF Ada Generation", GpuVendor::Nvidia, 20_480, 16_384, false);
        assert!((sff_tf - 19.2).abs() < 0.1, "unexpected RTX 4000 SFF Ada TF: {sff_tf}");
        let rx7700 = synthetic_audit("AMD Radeon RX 7700 XT", GpuVendor::Amd, 12_288, 16_384, 32_768, false, 2560, 1440, 165.0);
        assert_eq!(rx7700.tier, ArkGpuTier::Tier3UpperMid10Gb);

        let mut r540 = synthetic_audit("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32_768, 32_768, 65_536, false, 1920, 1080, 540.0);
        r540.hdr10_active = true;
        let p540 = solve_ark_boost_plan_for(&r540, ArkBoostMode::BeyondEpic35Tf, ArkPolicyMode::MultiplayerSafe, ArkUpscaler::Tsr);
        assert!(p540.phys_harmonic_hz <= 240 && p540.phys_harmonic_hz >= 60, "phys_harmonic_hz={}", p540.phys_harmonic_hz);
        let gus = crate::ark_boost_ini::patch_ark_game_user_settings("", &p540);
        assert!(gus.contains("bUseHDRDisplayOutput=True"), "missing bUseHDRDisplayOutput=True:\n{gus}");
    }
}
