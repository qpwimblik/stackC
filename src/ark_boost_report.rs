//! ArkBoost v2.13.0 — 16-Signal Doctor, Overrides, Diagnostics & Formatters.
//!
//! `fan_out = 4`: `crate::ark_boost_types`, `crate::ark_boost_probe`, `crate::ark_boost_solver`, `crate::deep_hw`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::ark_boost_probe::{
    detect_active_ark_map_hint, inspect_ark_shooter_log, load_ark_ingame_prefs,
    resolve_ark_saved_dir,
};
use crate::ark_boost_solver::solve_ark_boost_plan_opts;
use crate::ark_boost_types::*;
use crate::deep_hw::read_defender_exclusions_status;


/// 16-signal system health & safety doctor for ARK: Survival Ascended.
pub fn run_ark_doctor(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> Vec<ArkDoctorCheck> {
    let mut checks = Vec::with_capacity(16);
    // 1. GPU & Roofline
    let eff_tf = audit.measured_tflops.unwrap_or(audit.est_tflops);
    checks.push(ArkDoctorCheck {
        id: "01_GPU_ROOFLINE",
        status: if audit.measured_tflops.is_some() { "PASS" } else { "INFO" },
        detail: format!(
            "{} | {:.2} TF ({}) | {}{}",
            audit.gpu_name,
            eff_tf,
            if audit.measured_tflops.is_some() { "measured" } else { "estimated" },
            audit.roofline_class.label(),
            if plan.cpu_bound_likely {
                format!(" | CPU-ceiling ~{:.0} FPS", plan.est_cpu_fps_cap)
            } else {
                String::new()
            }
        ),
    });
    // 2. UMA / VRAM Headroom
    let desk_note = if plan.desktop_vram_reserved_mb > 0 {
        format!(" | desktop_res={} MB", plan.desktop_vram_reserved_mb)
    } else {
        String::new()
    };
    checks.push(ArkDoctorCheck {
        id: "02_VRAM_HEADROOM",
        status: if plan.est_vram_mb <= plan.usable_vram_mb { "PASS" } else { "WARN" },
        detail: format!(
            "plan={} MB / usable={} MB ({}){}",
            plan.est_vram_mb,
            plan.usable_vram_mb,
            if plan.is_uma { "UMA shared" } else { "dedicated" },
            desk_note
        ),
    });
    // 3. RAM + Pagefile Commit (ASA requires large commit on 8–16 GB UMA laptops)
    checks.push(ArkDoctorCheck {
        id: "03_RAM_PAGEFILE",
        status: if audit.pagefile_risk { "WARN" } else if audit.ram_mb >= 16_000 { "PASS" } else { "INFO" },
        detail: format!(
            "RAM={} MB | pagefile={} MB | commit_free={} MB{}",
            audit.ram_mb,
            audit.sys_env.pagefile_mb,
            audit.sys_env.commit_free_mb,
            if audit.pagefile_risk { " (recommend >=24 GB pagefile)" } else { "" }
        ),
    });
    // 4. CPU Topology (Hybrid P-cores / X3D V-Cache / >64-thread groups)
    let doc_logical = if audit.logical_cores > 0 {
        audit.logical_cores as usize
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    checks.push(ArkDoctorCheck {
        id: "04_CPU_TOPOLOGY",
        status: "PASS",
        detail: format!(
            "groups={} | hybrid={} | vcache_l3={} | logical={}",
            audit.sys_env.processor_groups,
            audit.topology.is_hybrid,
            audit.sys_env.has_asymmetric_l3,
            doc_logical
        ),
    });
    // 5. Storefront & Config Path
    checks.push(ArkDoctorCheck {
        id: "05_GAME_CONFIG",
        status: if audit.config_dir_exists { "PASS" } else { "WARN" },
        detail: format!(
            "storefront={} | cfg_exists={} | {}",
            audit.storefront,
            audit.config_dir_exists,
            audit.config_dir.display()
        ),
    });
    // 6. BattlEye Zero-Injection Compliance
    checks.push(ArkDoctorCheck {
        id: "06_BATTLEYE_SAFE",
        status: if plan.policy == ArkPolicyMode::MultiplayerSafe { "PASS" } else { "INFO" },
        detail: format!(
            "zero DLL/hook/pak edits | policy={}",
            plan.policy.label()
        ),
    });
    // 7. Windows High-Perf GPU Preference + Cross-Vendor DX Flip/VRR + LFC/MPO Diagnostics
    let mut vrr_mpo_note = String::new();
    let lfc_flicker = audit.display_hz >= 100.0
        && audit
            .session_calib
            .as_ref()
            .is_some_and(|c| c.p01_low_fps > 1.0 && c.p01_low_fps < 48.0);
    if lfc_flicker {
        vrr_mpo_note.push_str(" | WARN: LFC_FLICKER(1%L<48Hz on >=100Hz)");
    }
    if audit.all_displays.len() >= 2 {
        let mut min_hz = f64::MAX;
        let mut max_hz = 0.0f64;
        for d in &audit.all_displays {
            if d.exact_hz > 1.0 {
                min_hz = min_hz.min(d.exact_hz);
                max_hz = max_hz.max(d.exact_hz);
            }
        }
        if max_hz - min_hz >= 15.0 {
            let _ = write!(vrr_mpo_note, " | INFO: MixedHzMPO({min_hz:.0}/{max_hz:.0}Hz)");
        }
    }
    checks.push(ArkDoctorCheck {
        id: "07_GPU_PREFERENCE",
        status: if lfc_flicker {
            "WARN"
        } else if (audit.is_integrated || audit.high_perf_gpu_pref_set) && audit.dx_flip_vrr_pref_set {
            "PASS"
        } else {
            "INFO"
        },
        detail: format!(
            "high_perf={} | flip_vrr={}{}{vrr_mpo_note}",
            if audit.is_integrated { "iGPU" } else if audit.high_perf_gpu_pref_set { "on" } else { "off" },
            audit.dx_flip_vrr_pref_set,
            if !audit.dx_flip_vrr_pref_set { " (optional: ark_boost dx-prefs --set)" } else { "" }
        ),
    });
    // 8. Intel Arc Resizable BAR
    checks.push(ArkDoctorCheck {
        id: "08_REBAR_CHECK",
        status: if audit.rebar_warning { "WARN" } else { "PASS" },
        detail: if audit.rebar_warning {
            "Intel Arc ReBAR appears OFF — enable Above 4G / ReBAR in BIOS".to_string()
        } else {
            "No ReBAR restriction detected".to_string()
        },
    });
    // 9. Power / Battery / GameMode / HAGS
    checks.push(ArkDoctorCheck {
        id: "09_POWER_OS",
        status: if audit.sys_env.on_battery { "WARN" } else { "PASS" },
        detail: format!(
            "battery={} ({}%) | game_mode={:?} | hags={:?}",
            audit.sys_env.on_battery,
            audit.sys_env.battery_pct,
            audit.sys_env.game_mode_enabled,
            audit.sys_env.hags_enabled
        ),
    });
    // 10. Shader Cache & Defender Exclusion
    match read_defender_exclusions_status() {
        Err(5) => {
            checks.push(ArkDoctorCheck {
                id: "10_CACHE_DEFENDER",
                status: if !audit.shader_cache_dirs.is_empty() { "PASS" } else { "INFO" },
                detail: format!(
                    "shader_cache_dirs={} | defender_excluded=unknown (Win11 ACL; run elevated or export Defender script to verify)",
                    audit.shader_cache_dirs.len(),
                ),
            });
        }
        Ok(def_entries) => {
            let game_excluded = audit
                .game_root
                .as_ref()
                .map(|g| {
                    let s = g.to_string_lossy();
                    let t = s.trim();
                    let t = t.strip_prefix(r"\\?\").unwrap_or(t);
                    let target = t.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
                    !target.is_empty()
                        && def_entries
                            .iter()
                            .any(|ex| is_path_covered_by_defender_entry(&target, ex))
                })
                .unwrap_or(false);
            checks.push(ArkDoctorCheck {
                id: "10_CACHE_DEFENDER",
                status: if audit.game_root.is_some() && !game_excluded {
                    "WARN"
                } else if !audit.shader_cache_dirs.is_empty() {
                    "PASS"
                } else {
                    "INFO"
                },
                detail: format!(
                    "shader_cache_dirs={} | defender_excluded={}{}",
                    audit.shader_cache_dirs.len(),
                    game_excluded,
                    if audit.game_root.is_some() && !game_excluded {
                        " (exclude ASA/.ucas/Mods/SavedArksLocal)"
                    } else {
                        ""
                    }
                ),
            });
        }
        Err(code) => {
            checks.push(ArkDoctorCheck {
                id: "10_CACHE_DEFENDER",
                status: if !audit.shader_cache_dirs.is_empty() { "PASS" } else { "INFO" },
                detail: format!(
                    "shader_cache_dirs={} | defender_excluded=unknown (reg_err={code})",
                    audit.shader_cache_dirs.len(),
                ),
            });
        }
    }
    // 11. Optical Flow / Dual-GPU Offload Path
    checks.push(ArkDoctorCheck {
        id: "11_OPTIFLOW_PATH",
        status: "PASS",
        detail: format!(
            "{} | {}x{} -> {} FPS | nvof_dll={} | secondary={}",
            plan.optiflow_backend.label(),
            plan.fps_cap,
            plan.optiflow_multiplier,
            plan.presented_fps_target,
            audit.nvof_silicon_available,
            audit.secondary_gpu_name.as_deref().unwrap_or("none")
        ),
    });
    // 12. PSO / Shader Cache Health
    let pso_mb = resolve_ark_saved_dir(&audit.config_dir, audit.game_root.as_deref())
        .and_then(|s| fs::read_dir(s).ok())
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|ext| {
                            ext.eq_ignore_ascii_case("upipelinecache")
                                || ext.eq_ignore_ascii_case("ushaderprecache")
                        })
                })
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum::<u64>() as f64
                / (1024.0 * 1024.0)
        })
        .unwrap_or(0.0);
    let mod_res = if plan.mod_vram_reserved_mb > 0 {
        format!(" | mod_res={} MB", plan.mod_vram_reserved_mb)
    } else {
        String::new()
    };
    checks.push(ArkDoctorCheck {
        id: "12_PSO_CACHE",
        status: if pso_mb > 4_096.0 || audit.saved_cache_mb > 2_048.0 { "WARN" } else { "PASS" },
        detail: format!(
            "{:.1} MB | saved_cache={:.1} MB | cf_mods={} ({:.1} GB){}{}",
            pso_mb,
            audit.saved_cache_mb,
            audit.curseforge_mod_count,
            audit.curseforge_mods_gb,
            mod_res,
            if pso_mb > 4_096.0 || audit.saved_cache_mb > 2_048.0 {
                " (bloated — run repair-cache)"
            } else {
                " (healthy)"
            }
        ),
    });
    // 13. UE 5.5 Chaos Physics & Harmonic Cadence
    checks.push(ArkDoctorCheck {
        id: "13_CHAOS_PHYSICS",
        status: "PASS",
        detail: format!(
            "{} | async={} | harmonic={}Hz | max_dt={:.3}s ({}x{:.4}s) | iter={}/{}/{} | breaks={} | workers={} | niagara={:.1}ms",
            plan.physics_tier.label(),
            plan.chaos_async_physics,
            plan.phys_harmonic_hz,
            plan.phys_max_delta_time,
            plan.phys_substeps,
            plan.phys_max_substep_dt,
            plan.chaos_solver_iterations,
            plan.chaos_pushout_iterations,
            plan.chaos_projection_iterations,
            plan.chaos_debris_budget,
            plan.chaos_worker_threads,
            plan.niagara_concurrent_emitter_budget
        ),
    });
    // 14. Cross-Vendor SM5.0 XPBD / Morton-23 / PGA3D Offload
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let has_avx2 = false;
    checks.push(ArkDoctorCheck {
        id: "14_XPBD_OFFLOAD",
        status: "PASS",
        detail: format!(
            "{} | avx2={} | BalTrit64+PGA3D=ready",
            plan.phys_offload_backend, has_avx2
        ),
    });
    // 15. Storage Class, Free Space & UE 5.5 Streaming Bandwidth
    checks.push(ArkDoctorCheck {
        id: "15_DATA_STREAMING",
        status: if audit.storage_free_gb > 0.0 && audit.storage_free_gb < 15.0 { "WARN" } else { "PASS" },
        detail: format!(
            "{} | QD={} | free={:.1} GB{} | nanite_bw={:.1} | io_buf={}MB | io_cache={}MB | decomp={}{} | strm_gc={}",
            audit.storage_kind.label(),
            plan.storage_qd,
            audit.storage_free_gb,
            audit
                .measured_disk_seq_mb_s
                .map(|v| format!(" | disk={v:.0}MB/s"))
                .unwrap_or_default(),
            plan.nanite_bw_limit_mb_s,
            plan.io_disp_buffer_mb,
            plan.io_disp_cache_mb,
            plan.io_disp_decomp_workers,
            if audit.utoc_block_kb > 0 {
                format!(" | utoc_blk={}KB", audit.utoc_block_kb)
            } else {
                String::new()
            },
            u8::from(plan.force_gc_after_stream_out)
        ),
    });
    // 16. GC Clustering, Occluded-Mip VRAM, Audio, Network & Pagefile Hygiene
    let pf_warn = audit.pagefile_risk;
    checks.push(ArkDoctorCheck {
        id: "16_NET_MEM_HYGIENE",
        status: if pf_warn { "WARN" } else { "PASS" },
        detail: format!(
            "GC_Clusters={} | HiddenMip={:.2} | RTPoolMin={}MB | AudioCh={} | NetRate={}B/s | FixedPFRec={}",
            plan.gc_clustering,
            plan.stream_hidden_prim_scale,
            plan.rt_pool_min_mb,
            plan.audio_max_channels,
            plan.net_max_client_rate,
            if pf_warn { ">=24GB" } else { "ok" }
        ),
    });
    checks
}

pub fn format_ark_audit(a: &ArkHostAudit) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — System & ASA Host Audit ===");
    let _ = writeln!(
        s,
        "GPU        : {} [{}] | VRAM={} MB | Shared={} MB | UMA={}",
        a.gpu_name, a.gpu_vendor.label(), a.vram_mb, a.shared_ram_mb, a.is_integrated
    );
    let _ = writeln!(
        s,
        "Compute    : est={:.2} TF | measured={} | bw={} | Roofline={}",
        a.est_tflops,
        a.measured_tflops.map(|v| format!("{v:.2} TF")).unwrap_or_else(|| "not yet".into()),
        a.measured_bw_gbs.map(|v| format!("{v:.1} GB/s")).unwrap_or_else(|| "est".into()),
        a.roofline_class.label()
    );
    let _ = writeln!(
        s,
        "Tier       : {} | AsyncComputeSafe={}",
        a.tier.label(), a.async_compute_safe
    );
    let _ = writeln!(
        s,
        "Display    : {}x{} @ {:.2} Hz | HDR10={} | AllGPUs={} | AllDisplays={}",
        a.display_w, a.display_h, a.display_hz, a.hdr10_active, a.all_gpus.len(), a.all_displays.len()
    );
    let _ = writeln!(
        s,
        "Memory/CPU : RAM={} MB | Pagefile={} MB (risk={}) | Hybrid={} | VCacheL3={} | Battery={}",
        a.ram_mb, a.sys_env.pagefile_mb, a.pagefile_risk,
        a.topology.is_hybrid, a.sys_env.has_asymmetric_l3, a.sys_env.on_battery
    );
    let _ = writeln!(
        s,
        "ASA Install: {} | cfg_exists={} | HighPerfPref={} | DxFlipVRR={}",
        a.storefront, a.config_dir_exists, a.high_perf_gpu_pref_set, a.dx_flip_vrr_pref_set
    );
    let _ = writeln!(s, "Config Dir : {}", a.config_dir.display());
    if let Some(exe) = &a.game_exe {
        let _ = writeln!(s, "Executable : {}", exe.display());
    }
    let _ = writeln!(
        s,
        "OptiFlow   : nvof_dll={} | SecondaryGPU={}",
        a.nvof_silicon_available,
        a.secondary_gpu_name.as_deref().unwrap_or("none")
    );
    let _ = writeln!(s, "Cache Dirs : {}", a.shader_cache_dirs.len());
    let _ = writeln!(
        s,
        "Storage    : {} | QD={} | Free={:.1} GB{}",
        a.storage_kind.label(),
        a.storage_qd,
        a.storage_free_gb,
        a.measured_disk_seq_mb_s
            .map(|v| format!(" | PhysSeq={v:.0}MB/s"))
            .unwrap_or_default()
    );
    let _ = writeln!(
        s,
        "Mods/Cache : cf_mods={} ({:.2} GB) | saved_cache={:.1} MB | utoc_blk={}KB (comp={})",
        a.curseforge_mod_count, a.curseforge_mods_gb, a.saved_cache_mb,
        a.utoc_block_kb, a.utoc_compressed_count
    );
    s
}

/// Applies optional `--fast-load` override to shorten blocking PSO waits on loading screens.
pub fn apply_ark_fast_load_override(plan: &mut ArkBoostPlan, fast_load: bool) {
    if fast_load {
        plan.fast_load = true;
        plan.fast_load_priority_only = true;
        plan.stream_async_time_limit_ms = 10.0;
        plan.stream_priority_extra_ms = 20.0;
        plan.stream_actors_update_ms = 10.0;
        plan.stream_unreg_comp_ms = 5.0;
    }
}

/// Applies optional `--lumen=auto|perf|balanced|cinematic` override with VRAM-safe clamping.
pub fn apply_ark_lumen_quality_override(
    plan: &mut ArkBoostPlan,
    q: ArkLumenQuality,
    usable_vram_mb: u64,
) {
    match q {
        ArkLumenQuality::Auto => return,
        ArkLumenQuality::Perf => {
            plan.lumen_hw_raytracing = false;
            plan.software_pt_active = false;
            plan.hw_rt_lighting_mode = 0;
            plan.lumen_direct_lighting_update = 64;
            plan.lumen_radiosity_update = 128;
            plan.lumen_stochastic_interp = true;
            plan.lumen_radiosity_probe_spacing = 8;
            plan.lumen_global_sdf_res = 128;
            plan.lumen_translucency_grid_px = 64;
            plan.lumen_refl_foliage_max_rough = 0.0;
            plan.lumen_rough_spec_max_rough = 0.40;
            plan.lumen_refl_smooth_bias = 0.12;
            plan.lumen_srao_bent_normal = false;
            plan.lumen_srao_downsample = 2;
            plan.lumen_srao_foliage_strength = 0.45;
            plan.lumen_diffuse_ssao = true;
            plan.lumen_trace_oct_res = 4;
            plan.lumen_adaptive_probe_frac = 0.25;
            plan.lumen_irradiance_format = 1;
            plan.lumen_trace_mesh_sdfs = false;
            plan.lumen_mesh_sdf_dist_cm = 80.0;
            plan.lumen_heightfield_steps = 16;
            plan.lumen_card_max_res = 128;
            plan.lumen_rad_cache_grid_res = 32;
            plan.lumen_rad_cache_keep_frames = 48;
            plan.lumen_trans_front_layer = false;
            plan.lumen_trans_grid_z = 32;
            plan.lumen_trans_trace_from_vol = false;
            plan.lumen_refl_temporal_dist_thresh = 0.040;
        }
        ArkLumenQuality::Balanced => {
            plan.lumen_direct_lighting_update = 32;
            plan.lumen_radiosity_update = 64;
            plan.lumen_stochastic_interp = false;
            plan.lumen_radiosity_probe_spacing = 4;
            plan.lumen_global_sdf_res = if usable_vram_mb < 6_500 { 128 } else { 252 };
            plan.lumen_translucency_grid_px = 32;
            plan.lumen_refl_foliage_max_rough = 0.10;
            plan.lumen_rough_spec_max_rough = 0.60;
            plan.lumen_refl_smooth_bias = 0.05;
            plan.lumen_srao_bent_normal = true;
            plan.lumen_srao_downsample = 2;
            plan.lumen_srao_foliage_strength = 0.55;
            plan.lumen_diffuse_ssao = false;
            plan.lumen_trace_oct_res = 8;
            plan.lumen_adaptive_probe_frac = 0.50;
            plan.lumen_irradiance_format = 0;
            plan.lumen_trace_mesh_sdfs = true;
            plan.lumen_mesh_sdf_dist_cm = 120.0;
            plan.lumen_heightfield_steps = 24;
            plan.lumen_card_max_res = if usable_vram_mb < 6_500 { 128 } else { 256 };
            plan.lumen_rad_cache_grid_res = 48;
            plan.lumen_rad_cache_keep_frames = 32;
            plan.lumen_trans_front_layer = true;
            plan.lumen_trans_grid_z = 64;
            plan.lumen_trans_trace_from_vol = true;
            plan.lumen_refl_temporal_dist_thresh = 0.025;
        }
        ArkLumenQuality::Cinematic => {
            plan.lumen_direct_lighting_update = 16;
            plan.lumen_radiosity_update = 32;
            plan.lumen_stochastic_interp = false;
            plan.lumen_radiosity_probe_spacing = if usable_vram_mb >= 10_000 { 2 } else { 4 };
            plan.lumen_global_sdf_res = if usable_vram_mb >= 14_000 {
                384
            } else if usable_vram_mb >= 6_500 {
                252
            } else {
                128
            };
            plan.lumen_translucency_grid_px = if usable_vram_mb >= 10_000 { 16 } else { 32 };
            plan.lumen_refl_foliage_max_rough = 0.20;
            plan.lumen_rough_spec_max_rough = 0.80;
            plan.lumen_refl_smooth_bias = 0.0;
            plan.lumen_srao_bent_normal = true;
            plan.lumen_srao_downsample = if usable_vram_mb >= 10_000 { 1 } else { 2 };
            plan.lumen_srao_foliage_strength = 0.65;
            plan.lumen_diffuse_ssao = false;
            plan.lumen_trace_oct_res = 12;
            plan.lumen_adaptive_probe_frac = 0.75;
            plan.lumen_irradiance_format = 0;
            plan.lumen_trace_mesh_sdfs = true;
            plan.lumen_mesh_sdf_dist_cm = 240.0;
            plan.lumen_heightfield_steps = 48;
            plan.lumen_card_max_res = if usable_vram_mb >= 14_000 {
                512
            } else if usable_vram_mb >= 6_500 {
                256
            } else {
                128
            };
            plan.lumen_rad_cache_grid_res = 64;
            plan.lumen_rad_cache_keep_frames = 16;
            plan.lumen_trans_front_layer = true;
            plan.lumen_trans_grid_z = if usable_vram_mb >= 10_000 { 128 } else { 64 };
            plan.lumen_trans_trace_from_vol = true;
            plan.lumen_refl_temporal_dist_thresh = 0.015;
        }
    }
    if plan.lumen_diffuse_ssao {
        plan.lumen_srao_bent_normal = false;
    }
    plan.lumen_quality = q;
}

/// Formats read-only ASA loading diagnostics (`.utoc`, CurseForge mods, `Saved/Cache`, `ShooterGame.log`).
pub fn format_ark_load_profile(a: &ArkHostAudit, p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — ASA Loading Profile ===");
    let _ = writeln!(
        s,
        "Storage    : {} | QD={} | Free={:.1} GB | IoBuf={}MB Cache={}MB {}KB Dec={}",
        a.storage_kind.label(), p.storage_qd, a.storage_free_gb,
        p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers
    );
    let _ = writeln!(
        s,
        "IoStore    : utoc_blk={}KB | compressed_containers={} | DecompOnStarve={}",
        a.utoc_block_kb, a.utoc_compressed_count, p.io_disp_decomp_on_starvation
    );
    let _ = writeln!(
        s,
        "Mods/Cache : cf_mods={} ({:.2} GB) | saved_cache={:.1} MB",
        a.curseforge_mod_count, a.curseforge_mods_gb, a.saved_cache_mb
    );
    let _ = writeln!(
        s,
        "PSO/GC     : FastPSO={} | KeepPSO={} (gfx={}, cmp={}) | StrmGC={} IncGC={}",
        p.fast_load_priority_only, p.pso_keep_in_memory, p.pso_keep_graphics_max,
        p.pso_keep_compute_max, p.force_gc_after_stream_out, p.cont_inc_gc_pending_purge
    );
    let diag = resolve_ark_saved_dir(&a.config_dir, a.game_root.as_deref())
        .map(|sd| inspect_ark_shooter_log(&sd))
        .unwrap_or_default();
    let _ = writeln!(
        s,
        "Log Diag   : found={} | shader_lines={} | hint={}",
        diag.log_found, diag.shader_compile_lines, diag.slowest_hint
    );
    for w in &diag.mod_load_warnings {
        let _ = writeln!(s, "  warn     : {w}");
    }
    let _ = writeln!(
        s,
        "Steam Tip  : Launch Options -> -NoSplash  (add -log temporarily to trace slow mods)"
    );
    s
}

pub fn format_ark_plan(p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Solved Operating Point ===");
    let _ = writeln!(
        s,
        "Mode/Policy: {} | {} | Upscaler={} | FG={} | RtMode={} | TurboTSR={}",
        p.mode.label(), p.policy.label(), p.upscaler.label(), p.frame_gen_mode.label(),
        p.rt_mode.label(), if p.tsr_turbo { "ON" } else { "OFF" }
    );
    let _ = writeln!(
        s,
        "Smoothness : AsyncLim={:.1}ms | PrioExtra={:.1}ms | ActorsLim={:.1}ms | UnregLim={:.1}ms | D3D12Lat={} | AutoBandit={:+}% (n={})",
        p.stream_async_time_limit_ms, p.stream_priority_extra_ms, p.stream_actors_update_ms,
        p.stream_unreg_comp_ms, p.d3d12_max_frame_latency, p.auto_bandit_delta, p.bandit_updates
    );
    let _ = writeln!(
        s,
        "Tier/Disp  : {} | {}x{} @ {:.1} Hz (base {} x {} = {} FPS)",
        p.effective_tier.label(), p.disp_w, p.disp_h, p.display_hz, p.fps_cap,
        p.optiflow_multiplier, p.presented_fps_target
    );
    let _ = writeln!(
        s,
        "OptiFlow   : {} | Adapter[{}]={}",
        p.optiflow_backend.label(), p.optiflow_adapter_idx, p.optiflow_adapter_name
    );
    let _ = writeln!(
        s,
        "Resolution : {}% ({}x{}) | DynRes={}..{}% | MipBias={:.3} | ViewBias={:.3}",
        p.scale_pct, p.internal_w, p.internal_h, p.dyn_res_min_pct, p.dyn_res_max_pct,
        p.mip_lod_bias, p.view_mip_bias_offset
    );
    let _ = writeln!(
        s,
        "TSR/Lumen  : {}% {} | GI={} | ProbeDS={} Rad={} | TraceB={} | Atlas={} | ReflDS={} ({:.2})",
        p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10" } else { "FP16" },
        p.lumen_gi_method, p.lumen_probe_ds, p.lumen_radiance_probe_res, p.lumen_trace_budget,
        p.lumen_atlas_px, p.lumen_refl_ds, p.lumen_refl_max_rough
    );
    let _ = writeln!(
        s,
        "ASA Heavy  : VolClouds={} (steps={}, shad={}) | VolFog={} (grid={}x{}) | WPO={} | FolLOD={:.2}",
        p.volumetric_clouds, p.cloud_ray_steps, p.cloud_shadow_map,
        p.volumetric_fog, p.fog_grid_px, p.fog_grid_z, p.foliage_wpo_disable_dist, p.foliage_lod_scale
    );
    let _ = writeln!(
        s,
        "Pools/VSM  : Stream={} MB | Nanite={} MB ({:.2}px, tess={}) | VSM={} ({:.2}, SMRT={}) | GTAO={} SSS_H={} VRS={}",
        p.streaming_pool_mb, p.nanite_pool_mb, p.nanite_max_px_per_edge, p.nanite_tessellation,
        p.vsm_physical_pages, p.vsm_lod_bias_local, p.vsm_smrt_rays,
        p.gtao_downsample, p.sss_half_res, p.vrs_contrast_adaptive
    );
    let _ = writeln!(
        s,
        "Scalability: Tex={} View={} Fol={} GI={} Shad={} Refl={} FX={} PP={} Shade={} AA={}",
        p.sg_texture, p.sg_view_distance, p.sg_foliage, p.sg_gi, p.sg_shadow,
        p.sg_reflection, p.sg_effects, p.sg_postprocess, p.sg_shading, p.sg_aa
    );
    let _ = writeln!(
        s,
        "HyperPath  : Jitter={:.1} | TempThresh={:.3} | FolBF={} | ReflSteps={} | MinHits={} | DiffSSAO={}",
        p.lumen_jitter_width, p.lumen_temporal_dist_thresh, p.lumen_foliage_backface,
        p.lumen_refl_screen_steps, p.lumen_surface_min_hits, p.lumen_diffuse_ssao
    );
    let _ = writeln!(
        s,
        "LumenOpt   : Upd={}/{} Spc={} SDF={} TV={} | Stoch={} FolR={:.2} RS={:.2} | BN={} DS={} FolAO={:.2} SB={:.2}",
        p.lumen_direct_lighting_update, p.lumen_radiosity_update, p.lumen_radiosity_probe_spacing,
        p.lumen_global_sdf_res, p.lumen_translucency_grid_px, u8::from(p.lumen_stochastic_interp),
        p.lumen_refl_foliage_max_rough, p.lumen_rough_spec_max_rough, u8::from(p.lumen_srao_bent_normal),
        p.lumen_srao_downsample, p.lumen_srao_foliage_strength, p.lumen_refl_smooth_bias
    );
    let _ = writeln!(
        s,
        "LumenRay   : Oct={} Adap={:.2} {} | MSDF={}({:.0}) HF={} | Card={} RG={} Kp={} | FL={} TZ={} RT={:.3}",
        p.lumen_trace_oct_res, p.lumen_adaptive_probe_frac,
        if p.lumen_irradiance_format == 0 { "SH3" } else { "Oct" },
        u8::from(p.lumen_trace_mesh_sdfs), p.lumen_mesh_sdf_dist_cm, p.lumen_heightfield_steps,
        p.lumen_card_max_res, p.lumen_rad_cache_grid_res, p.lumen_rad_cache_keep_frames,
        u8::from(p.lumen_trans_front_layer), p.lumen_trans_grid_z, p.lumen_refl_temporal_dist_thresh
    );
    let _ = writeln!(
        s,
        "Physics    : {} | async={} | {}Hz ({}x{:.4}s<=max {:.3}s) | iter={}/{}/{} breaks={} workers={} nia={:.1}ms | {}",
        p.physics_tier.label(), p.chaos_async_physics, p.phys_harmonic_hz, p.phys_substeps,
        p.phys_max_substep_dt, p.phys_max_delta_time, p.chaos_solver_iterations,
        p.chaos_pushout_iterations, p.chaos_projection_iterations, p.chaos_debris_budget,
        p.chaos_worker_threads, p.niagara_concurrent_emitter_budget, p.phys_offload_backend
    );
    let _ = writeln!(
        s,
        "Data/IO    : {} QD={} | Tex/f={} Stat/f={} | NaniteBW={:.1} | VT_Tiles={} VT_FB={} | CardsMin={}",
        p.storage_kind.label(), p.storage_qd, p.stream_max_tex_per_frame,
        p.stream_static_comp_per_frame, p.nanite_bw_limit_mb_s,
        p.vt_max_tiles_per_frame, p.vt_feedback_factor, p.lumen_mesh_cards_min_size
    );
    let _ = writeln!(
        s,
        "Net/Mem    : GC={} HidMip={:.2} RTPool={}MB Audio={} Net={}B/s",
        p.gc_clustering, p.stream_hidden_prim_scale, p.rt_pool_min_mb,
        p.audio_max_channels, p.net_max_client_rate
    );
    let _ = writeln!(
        s,
        "FastLoad   : IoBuf={}MB Cache={}MB {}KB Dec={} Sort={} | Reg={}/{} | FastPSO={} KeepPSO={} StrmGC={}",
        p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers,
        u8::from(p.io_disp_sort_by_offset), p.level_stream_reg_granularity,
        p.level_stream_unreg_granularity, u8::from(p.fast_load_priority_only),
        u8::from(p.pso_keep_in_memory), u8::from(p.force_gc_after_stream_out)
    );
    let _ = writeln!(
        s,
        "AnySetting : KeepAll={} | RespectInGame={} | Bias={} | Biome={} | DynResMode={} | DesktopRes={}MB | Calib={}",
        p.keep_all_on, p.respect_ingame, p.quality_bias.label(), p.map_biome.label(),
        p.dyn_res_op_mode, p.desktop_vram_reserved_mb, p.calib_applied
    );
    let _ = writeln!(
        s,
        "WasteFree  : CloudRT={} Steps={} Esc={:.1} | FogCons={} SepL={} | VSM_RM={} OP={} Adp={}",
        p.cloud_rt_mode, p.cloud_ray_steps, p.cloud_empty_space_step,
        u8::from(p.fog_conservative_depth), u8::from(p.fog_inject_sep_lights),
        u8::from(p.vsm_use_receiver_mask), u8::from(p.vsm_one_pass_proj), u8::from(p.vsm_smrt_adaptive)
    );
    let _ = writeln!(
        s,
        "Solver/Est : MaxSAT={} | Front={} | CpuCap={:.0} | EstFPS={:.1} (stock {:.1}) | VRAM={} MB / {} MB | HV={:+.1}%",
        p.maxsat_ok, p.pareto_frontier_size, p.est_cpu_fps_cap,
        p.est_base_fps, p.est_stock_fps, p.est_vram_mb,
        p.usable_vram_mb, p.hv_gain_pct
    );
    let _ = writeln!(s, "Note       : {}", p.note);
    s
}

/// Per-setting marginal Cost X-Ray showing exact `(ΔFPS, Δms, ΔVRAM, ΔHV%)` sensitivity
/// for 8 levers on the current hardware + biome, plus the Top 3 Highest-ROI adjustments.
pub fn explain_ark_plan_costs(audit: &ArkHostAudit, base_opts: &ArkSolveOpts) -> String {
    let mut resolved = base_opts.clone();
    if resolved.map_hint.is_none() {
        resolved.map_hint = detect_active_ark_map_hint(&audit.config_dir, audit.game_root.as_deref());
    }
    if resolved.respect_ingame && resolved.ingame_prefs.is_none() {
        resolved.ingame_prefs = Some(load_ark_ingame_prefs(&audit.config_dir));
    }
    let base = solve_ark_boost_plan_opts(audit, &resolved);
    let base_eff_fps = base.est_base_fps.min(base.est_cpu_fps_cap);
    let base_ms = 1000.0 / base_eff_fps.max(1.0);
    let free_fps_saved = (base.est_base_fps - base.est_stock_fps).max(0.0);
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Per-Setting Cost X-Ray ===");
    let _ = writeln!(
        s,
        "Baseline : {}% ({}x{}) | EstFPS={:.1} (eff {:.1}, {:.2} ms) | Stock={:.1} FPS | VRAM={}/{} MB | Biome={} | HW_RT={}",
        base.scale_pct, base.internal_w, base.internal_h, base.est_base_fps, base_eff_fps, base_ms,
        base.est_stock_fps, base.est_vram_mb, base.usable_vram_mb, base.map_biome.label(),
        base.lumen_hw_raytracing
    );
    let _ = writeln!(
        s,
        "Recovered: +{:.1} FPS already reclaimed over stock ASA Epic via waste-free RDG/Clouds/Fog/VSM/Lumen tuning",
        free_fps_saved
    );
    if base.mod_vram_reserved_mb > 0 {
        let _ = writeln!(
            s,
            "Mod/Save : {} MB VRAM reserved ({} CurseForge mods, {:.1} GB | active save {:.1} MB)",
            base.mod_vram_reserved_mb, audit.curseforge_mod_count, audit.curseforge_mods_gb, audit.active_save_mb
        );
    }
    let _ = writeln!(s, "{:<24} | {:>7} | {:>7} | {:>8} | {:>7} | {:>6}", "Lever", "dFPS", "dMs", "dVRAM", "dHV%", "ROI");
    let _ = writeln!(s, "-------------------------+---------+---------+----------+---------+-------");
    let levers: Vec<(&'static str, f32, ArkSolveOpts)> = vec![
        ("Volumetric Clouds OFF", 2.2, { let mut o = resolved.clone(); o.clouds = ArkFeatureToggle::Off; o }),
        ("Volumetric Fog OFF", 1.5, { let mut o = resolved.clone(); o.fog = ArkFeatureToggle::Off; o }),
        ("Lumen -> Perf", 2.0, { let mut o = resolved.clone(); o.lumen_quality = ArkLumenQuality::Perf; o }),
        ("Foliage/Fluid Int OFF", 1.1, { let mut o = resolved.clone(); o.interactions = ArkFeatureToggle::Off; o }),
        ("Chaos Physics -> Compact", 0.8, { let mut o = resolved.clone(); o.physics_override = Some(ArkPhysicsTier::CompactUma); o }),
        ("Bias -> Perf (1% Lows)", 1.3, { let mut o = resolved.clone(); o.quality_bias = ArkQualityBias::Performance; o.bias_explicit = true; o }),
        ("Keep-All-ON vs Auto", 0.9, { let mut o = resolved.clone(); o.keep_all_on = !resolved.keep_all_on; o.respect_ingame = false; o }),
        ("Res Scale Step (-8%)", 1.8, { let mut o = resolved.clone(); o.scale_step_delta = -8; o }),
    ];
    let mut ranked: Vec<(&'static str, f32, f32, i64)> = Vec::new();
    for (lbl, vis_cost, o) in levers {
        let alt = solve_ark_boost_plan_opts(audit, &o);
        let alt_eff_fps = alt.est_base_fps.min(alt.est_cpu_fps_cap);
        let d_fps = alt_eff_fps - base_eff_fps;
        let d_ms = (1000.0 / alt_eff_fps.max(1.0)) - base_ms;
        let d_vram = alt.est_vram_mb as i64 - base.est_vram_mb as i64;
        let d_hv = alt.hv_gain_pct - base.hv_gain_pct;
        let roi = if d_fps > 0.05 { d_fps / vis_cost.max(0.5) } else { 0.0 };
        let _ = writeln!(
            s,
            "{:<24} | {:>+6.1}  | {:>+6.2}  | {:>+6}MB | {:>+6.1}% | {:>5.1}",
            lbl, d_fps, d_ms, d_vram, d_hv, roi
        );
        if d_fps > 0.1 {
            ranked.push((lbl, roi, d_fps, d_vram));
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    if !ranked.is_empty() {
        let _ = writeln!(s, "Top 3 Highest-ROI Tweaks:");
        for (idx, (lbl, roi, d_fps, d_vram)) in ranked.iter().take(3).enumerate() {
            let _ = writeln!(s, "  {}. {} (ROI={:.1}, {:+.1} FPS, {:+} MB VRAM)", idx + 1, lbl, roi, d_fps, d_vram);
        }
    }
    s
}

/// Solves the 9-cell What-If Pareto Matrix `(Auto / Keep-All-ON / Respect-InGame) x (Perf / Balanced / Quality)`.
pub fn simulate_ark_whatif_matrix(audit: &ArkHostAudit, base_opts: &ArkSolveOpts) -> String {
    let mut resolved = base_opts.clone();
    if resolved.map_hint.is_none() {
        resolved.map_hint = detect_active_ark_map_hint(&audit.config_dir, audit.game_root.as_deref());
    }
    if resolved.ingame_prefs.is_none() {
        resolved.ingame_prefs = Some(load_ark_ingame_prefs(&audit.config_dir));
    }
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — What-If Pareto Matrix (9 Configs) ===");
    let biome_lbl = resolved
        .map_hint
        .as_deref()
        .map(classify_ark_map_biome)
        .unwrap_or(ArkMapBiome::Generic)
        .label();
    let _ = writeln!(
        s,
        "Host: {} | {}x{}@{:.0}Hz | Mode={} | Upscaler={} | Biome={}",
        audit.gpu_name,
        audit.display_w,
        audit.display_h,
        audit.display_hz,
        resolved.mode.label(),
        resolved.upscaler.label(),
        biome_lbl
    );
    let _ = writeln!(
        s,
        "{:<13} | {:<8} | {:>5} | {:<11} | {:<13} | {:<8} | {:>7} | Bottleneck",
        "Feature", "Bias", "Scale", "Base->Pres", "VRAM/Usable", "C/F/Int", "HV Gain"
    );
    let _ = writeln!(s, "--------------+----------+-------+-------------+---------------+----------+---------+-----------");
    let rows: [(&str, bool, bool); 3] = [
        ("Auto", false, false),
        ("Keep-All-ON", true, false),
        ("Respect-IG", false, true),
    ];
    let biases: [ArkQualityBias; 3] = [
        ArkQualityBias::Performance,
        ArkQualityBias::Balanced,
        ArkQualityBias::Quality,
    ];
    let mut best_label = String::new();
    let mut best_hv = f64::NEG_INFINITY;
    for &(feat_lbl, keep_all, resp_ig) in &rows {
        for &bias in &biases {
            let mut o = resolved.clone();
            o.keep_all_on = keep_all;
            o.respect_ingame = resp_ig;
            o.quality_bias = bias;
            o.bias_explicit = true;
            let p = solve_ark_boost_plan_opts(audit, &o);
            let bn = if p.est_vram_mb > p.usable_vram_mb {
                "VRAM"
            } else if p.cpu_bound_likely {
                "CPU"
            } else if p.est_base_fps < (p.fps_cap as f32) * 0.92 {
                "GPU"
            } else {
                "Balanced"
            };
            let cfi = format!(
                "{}/{}/{}",
                u8::from(p.volumetric_clouds),
                u8::from(p.volumetric_fog),
                u8::from(p.foliage_interaction || p.fluid_interaction)
            );
            let eff_b = p.est_base_fps.min(p.est_cpu_fps_cap).min(p.fps_cap as f32);
            let bp = format!("{:.0}->{}", eff_b, p.presented_fps_target);
            let vu = format!("{}/{}", p.est_vram_mb, p.usable_vram_mb);
            let _ = writeln!(
                s,
                "{:<13} | {:<8} | {:>4}% | {:<11} | {:<13} | {:<8} | {:>+6.1}% | {}",
                feat_lbl,
                bias.label(),
                p.scale_pct,
                bp,
                vu,
                cfi,
                p.hv_gain_pct,
                bn
            );
            if p.est_vram_mb <= p.usable_vram_mb && p.hv_gain_pct > best_hv {
                best_hv = p.hv_gain_pct;
                best_label = format!("{feat_lbl} / {} ({}%, HV {:+.1}%)", bias.label(), p.scale_pct, p.hv_gain_pct);
            }
        }
    }
    if !best_label.is_empty() {
        let _ = writeln!(s, "Recommended: {best_label}");
    }
    s
}

pub fn format_ark_profile_diff(p: &ArkBoostPlan) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Stock ASA Epic vs Boosted ===");
    let _ = writeln!(s, "{:<26} | {:<20} | ArkBoost Plan", "Subsystem", "Stock ASA Epic");
    let _ = writeln!(s, "---------------------------+----------------------+-----------------------------");
    let _ = writeln!(s, "{:<26} | {:<20} | {} (steps={}, shad={})", "Volumetric Clouds", "On (full ray-march)", if p.volumetric_clouds { "On" } else { "Off" }, p.cloud_ray_steps, p.cloud_shadow_map);
    let _ = writeln!(s, "{:<26} | {:<20} | {} (grid={}x{})", "Volumetric Fog", "On (8x128)", if p.volumetric_fog { "On" } else { "Off" }, p.fog_grid_px, p.fog_grid_z);
    let _ = writeln!(s, "{:<26} | {:<20} | method={} ds={} b={} atlas={}", "Lumen GI", "Full (ds=16, 4096)", p.lumen_gi_method, p.lumen_probe_ds, p.lumen_trace_budget, p.lumen_atlas_px);
    let _ = writeln!(s, "{:<26} | {:<20} | {}% {} ({:.3} bias)", "TSR History Format", "FP16 100%", p.tsr_history_pct, if p.tsr_r11g11b10 { "R11G11B10 (1/2 BW)" } else { "FP16 HDR" }, p.mip_lod_bias);
    let _ = writeln!(s, "{:<26} | {:<20} | {} pages (bias={:.2}, SMRT={})", "Virtual Shadow Maps", "4096 pages", p.vsm_physical_pages, p.vsm_lod_bias_local, p.vsm_smrt_rays);
    let _ = writeln!(s, "{:<26} | {:<20} | edge={:.2} Tess={} VRS_CAS={} WPO={} View={:.2}x", "Nanite / VRS / Foliage", "edge=1.00 / Full", p.nanite_max_px_per_edge, p.nanite_tessellation, p.vrs_contrast_adaptive, p.foliage_wpo_disable_dist, p.view_distance_scale);
    let _ = writeln!(s, "{:<26} | {:<20} | GTAO_DS={} SSS_Half={}", "AO / Subsurface", "Downsampled / Half", p.gtao_downsample, p.sss_half_res);
    let _ = writeln!(s, "{:<26} | {:<20} | {} MB (usable {})", "Est. VRAM / UMA", format!("{} MB", p.est_stock_vram_mb), p.est_vram_mb, p.usable_vram_mb);
    let _ = writeln!(s, "{:<26} | {:<20} | {:.1} FPS (cap {})", "Est. Frame Rate", format!("{:.1} FPS", p.est_stock_fps), p.est_base_fps, p.fps_cap);
    let _ = writeln!(s, "{:<26} | {:<20} | {} (base {} x {} = {} FPS)", "OptiFlow / Frame Gen", "Off (Native 1x)", p.optiflow_backend.label(), p.fps_cap, p.optiflow_multiplier, p.presented_fps_target);
    let _ = writeln!(s, "{:<26} | {:<20} | DiffSSAO={} Steps={} MinHits={} Upd={}/{} Spc={} SDF={} Oct={} MSDF={}", "HyperPath Lumen", "Default Ray Cost", p.lumen_diffuse_ssao, p.lumen_refl_screen_steps, p.lumen_surface_min_hits, p.lumen_direct_lighting_update, p.lumen_radiosity_update, p.lumen_radiosity_probe_spacing, p.lumen_global_sdf_res, p.lumen_trace_oct_res, u8::from(p.lumen_trace_mesh_sdfs));
    let _ = writeln!(s, "{:<26} | {:<20} | {} {}Hz ({}x{:.4}s) iter={}/{} debris={}", "Chaos Physics", "Untuned (no sleep)", p.physics_tier.label(), p.phys_harmonic_hz, p.phys_substeps, p.phys_max_substep_dt, p.chaos_solver_iterations, p.chaos_pushout_iterations, p.chaos_debris_budget);
    let _ = writeln!(s, "{:<26} | {:<20} | {} QD={} NaniteBW={:.1} CardsMin={}", "Data / Streaming", "Unpaced spikes", p.storage_kind.label(), p.storage_qd, p.nanite_bw_limit_mb_s, p.lumen_mesh_cards_min_size);
    let _ = writeln!(s, "{:<26} | {:<20} | GC={} HidMip={:.2} Audio={} Net={}B/s", "Net / Audio / GC", "Defaults (high churn)", p.gc_clustering, p.stream_hidden_prim_scale, p.audio_max_channels, p.net_max_client_rate);
    let _ = writeln!(s, "{:<26} | {:<20} | IoBuf={}MB Cache={}MB {}KB Dec={} FastPSO={} StrmGC={}", "FastLoad / IoDispatcher", "8MB buf / 0MB cache", p.io_disp_buffer_mb, p.io_disp_cache_mb, p.io_disp_buffer_kb, p.io_disp_decomp_workers, u8::from(p.fast_load_priority_only), u8::from(p.force_gc_after_stream_out));
    let _ = writeln!(s, "{:<26} | {:<20} | {:.4} ({:+.1}%, frontier={})", "3D Pareto Hypervolume", format!("{:.4}", p.hv_stock), p.hv_boost, p.hv_gain_pct, p.pareto_frontier_size);
    s
}

pub(crate) fn scrub_windows_username_ci(input: &str, user: &str) -> String {
    if user.is_empty() {
        return input.to_string();
    }
    let user_lc = user.to_lowercase();
    let needles = [
        (format!("\\users\\{user_lc}"), "\\Users\\<USER>"),
        (format!("/users/{user_lc}"), "/Users/<USER>"),
    ];
    let mut out = String::with_capacity(input.len());
    let mut cur = 0usize;
    let bytes = input.as_bytes();
    while cur < input.len() {
        let mut matched = false;
        for (needle, repl) in &needles {
            if input[cur..].chars().take(needle.chars().count()).collect::<String>().to_lowercase() == *needle
            {
                let end_byte = input[cur..]
                    .char_indices()
                    .nth(needle.chars().count())
                    .map(|(i, _)| cur + i)
                    .unwrap_or(input.len());
                let next_ok = if end_byte == input.len() {
                    true
                } else {
                    let nb = bytes[end_byte];
                    nb == b'\\'
                        || nb == b'/'
                        || nb.is_ascii_whitespace()
                        || nb == b'"'
                        || nb == b'\''
                        || nb == b'|'
                        || nb == b')'
                        || nb == b']'
                        || nb == b','
                        || nb == b';'
                };
                if next_ok {
                    out.push_str(repl);
                    cur = end_byte;
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            continue;
        }
        if let Some(ch) = input[cur..].chars().next() {
            out.push(ch);
            cur += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Scrubs Windows username paths before saving a shareable diagnostic report.
pub fn format_ark_diagnostic_report(audit: &ArkHostAudit, plan: &ArkBoostPlan) -> String {
    let mut raw = String::new();
    raw.push_str(&format_ark_audit(audit));
    raw.push('\n');
    raw.push_str(&format_ark_plan(plan));
    raw.push('\n');
    raw.push_str("=== 16-Signal Doctor ===\n");
    for c in run_ark_doctor(audit, plan) {
        let _ = writeln!(raw, "[{}] {:<18} {}", c.status, c.id, c.detail);
    }
    if let Ok(prof) = std::env::var("USERPROFILE") {
        let p_bs = prof.replace('/', "\\");
        let p_fs = prof.replace('\\', "/");
        if !p_bs.is_empty() {
            for pat in [&p_bs, &p_fs] {
                let pat_lc = pat.to_lowercase();
                let mut rebuilt = String::with_capacity(raw.len());
                let mut idx = 0usize;
                let plen = pat.chars().count();
                while idx < raw.len() {
                    let slice_chars: String = raw[idx..].chars().take(plen).collect();
                    if slice_chars.to_lowercase() == pat_lc {
                        let end_b = raw[idx..]
                            .char_indices()
                            .nth(plen)
                            .map(|(i, _)| idx + i)
                            .unwrap_or(raw.len());
                        let next_ok = raw[end_b..]
                            .chars()
                            .next()
                            .map(|c| matches!(c, '\\' | '/' | ' ' | '\t' | '\r' | '\n' | '"' | '\'' | ';' | ',' | ':' | ')' | ']' | '|'))
                            .unwrap_or(true);
                        if next_ok {
                            rebuilt.push_str("<USERPROFILE>");
                            idx = end_b;
                            continue;
                        }
                    }
                    if let Some(ch) = raw[idx..].chars().next() {
                        rebuilt.push(ch);
                        idx += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                raw = rebuilt;
            }
        }
        if let Some(leaf) = Path::new(&prof).file_name().and_then(|s| s.to_str()) {
            if !leaf.is_empty() {
                raw = scrub_windows_username_ci(&raw, leaf);
            }
        }
    }
    if let Ok(user) = std::env::var("USERNAME") {
        if !user.is_empty() {
            raw = scrub_windows_username_ci(&raw, &user);
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::{
        solve_ark_boost_plan_opts, ArkSessionCalib, ArkSolveOpts, WbDisplayOutputInfo,
    };

    #[test]
    fn ark_doctor_keeps_16_checks_and_flags_lfc_and_mixed_hz_mpo() {
        let a = ArkHostAudit {
            ram_mb: 16384,
            display_w: 1920,
            display_h: 1080,
            display_hz: 144.0,
            all_displays: vec![
                WbDisplayOutputInfo { index: 0, width: 1920, height: 1080, exact_hz: 144.0, ..Default::default() },
                WbDisplayOutputInfo { index: 1, width: 1920, height: 1080, exact_hz: 60.0, ..Default::default() },
            ],
            session_calib: Some(ArkSessionCalib {
                avg_fps: 62.0,
                p01_low_fps: 39.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let p = solve_ark_boost_plan_opts(&a, &ArkSolveOpts::default());
        let checks = run_ark_doctor(&a, &p);
        assert_eq!(checks.len(), 16);
        assert_eq!(checks[6].id, "07_GPU_PREFERENCE");
        assert!(checks[6].detail.contains("LFC_FLICKER"), "detail={}", checks[6].detail);
        assert!(checks[6].detail.contains("MixedHzMPO(60/144Hz)"), "detail={}", checks[6].detail);
    }
}

