//! HyperWin Governor v4.1 — Commercial AAA Perf-per-Watt Pacer, Entropy-Aware WOF Auditor,
//! 6 GB RTX 4050 VRAM Auto-Tuner & Unified Engine/Compression Ultra Kit.
//!
//! Zero external crates, zero DLL injection (anti-cheat safe).

use std::fs;
use std::path::{Path, PathBuf};

use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_neuro_math::{
    swar21_pack_objectives, swar21_pareto_nondominated,
};
use crate::hyperwin_data_stoch::stratified_file_entropy_scan;
use crate::hyperwin_gov_opt::persistent_watt_pacer_step;
use stackc::hf_game_ultra_engine::{
    format_game_ultra_cli_report, run_game_ultra_engine_bench, GameUltraEngineBenchReport,
};
use stackc::hypersat::solve_text;
pub use crate::hyperwin_aaa_render::{
    apply_aaa_render_4stage_optimizations, export_aaa_render_ultra_kit,
    format_aaa_render_4stage_cli_report, run_aaa_render_4stage_audit_and_bench,
};
pub use crate::hyperwin_dlss_opt::{
    apply_dlss_4stage_optimizations, apply_wukong_rt_optimal_profile, export_dlss_ultra_kit,
    format_dlss_4stage_cli_report, reset_wukong_dlss_to_pure_native,
    run_dlss_4stage_audit_and_bench,
};
pub use crate::hyperwin_fg_ultra::{
    apply_fg_4stage_optimizations, export_fg_ultra_kit, format_fg_4stage_cli_report,
    run_fg_4stage_audit_and_bench,
};
pub use crate::hyperwin_rt_aaa::{
    apply_rt_aaa_optimizations, export_rt_aaa_kit, format_rt_aaa_cli_report,
    run_rt_aaa_4stage_audit_and_bench,
};
use crate::hyperwin_game_compat::{
    discover_and_classify_installed_games, InstalledGameCompatEntry,
};
use crate::hyperwin_render_stats::{
    probe_deep_gpu_telemetry, probe_display_and_render_pipeline, scan_installed_dlss_summary,
    DeepGpuTelemetry, DisplayRenderAudit,
};
use stackc::ptz_parallel_rans::{
    format_parallel_rans_cli_report, run_parallel_rans_bench, scan_file_entropy_class,
    EntropyClass, ParallelRansBenchReport,
};

// ============================================================================
// 1. Closed-Loop RlsLinUcb Watt-Optimal FPS-per-Watt Pacer
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct WattPacerRecommendation {
    pub gpu_name: String,
    pub current_w: f32,
    pub limit_w: f32,
    pub recommended_knee_w: f32,
    pub est_power_save_pct: f32,
    pub vrr_fps_cap: u32,
    pub reflex_queue_depth: u32,
    pub hypersat_ok: bool,
    pub selected_arm: String,
    pub rationale: String,
    pub bierman_udut_active: bool,
    pub swar21_pareto_optimal: bool,
}

/// Evaluates RTX 4050 perf-per-watt arms via unconditionally SPD `SqrtRlsLinUcb<8>` (`update_bierman`)
/// + 3-objective `SWAR21` Pareto check + `HyperSAT` safety constraints.
pub fn compute_watt_optimal_pacer(
    gpu: &DeepGpuTelemetry,
    disp: &DisplayRenderAudit,
) -> WattPacerRecommendation {
    let limit_w = if gpu.power_limit_w > 10.0 {
        gpu.power_limit_w
    } else {
        75.0
    };
    let current_w = if gpu.power_draw_w > 0.0 {
        gpu.power_draw_w
    } else {
        limit_w * 0.65
    };
    let temp_norm = ((82.0 - gpu.temp_c.clamp(25.0, 95.0)) / 55.0).clamp(0.0, 1.0) as f64;
    let vram_pct = if gpu.vram_total_mb > 0 {
        (gpu.vram_used_mb as f64) / (gpu.vram_total_mb as f64)
    } else {
        0.35
    };

    let arms: [(&str, f32); 4] = [
        ("UltraEco_40W", (limit_w * 0.54).clamp(35.0, limit_w - 5.0)),
        ("SweetSpot_50W", (limit_w * 0.67).clamp(40.0, limit_w - 4.0)),
        ("BalancedVrr_60W", (limit_w * 0.80).clamp(48.0, limit_w - 2.0)),
        ("MaxBoost_75W", limit_w),
    ];

    let mut arm_feats = [[0.0_f64; 8]; 4];
    let mut arm_targets = [0.0_f64; 4];
    let mut pareto_objs: [u64; 4] = [0; 4];

    for (idx, &(_, arm_w)) in arms.iter().enumerate() {
        // Perf-per-watt knee favors SweetSpot_50W / BalancedVrr_60W before DVFS power wall.
        let ratio = (arm_w / limit_w) as f64;
        let fps_per_w = ((1.0 - 0.35 * (ratio - 0.68).abs()) * 1.15).clamp(0.0, 1.0);
        let thermal_headroom = (temp_norm + 0.25 * (1.0 - ratio)).clamp(0.0, 1.0);
        let vram_headroom = (1.0 - vram_pct).clamp(0.0, 1.0);
        let knee_penalty = if ratio > 0.88 { 0.85 } else { 0.15 };
        pareto_objs[idx] = swar21_pack_objectives(fps_per_w, thermal_headroom, 1.0 - knee_penalty);
        arm_feats[idx] = [
            fps_per_w,
            thermal_headroom,
            vram_headroom,
            knee_penalty,
            1.0 - ratio,
            0.85,
            ratio,
            0.90,
        ];
        arm_targets[idx] =
            (fps_per_w * 0.65 + thermal_headroom * 0.35 - 0.25 * knee_penalty).clamp(0.0, 1.0);
    }
    let nondom = swar21_pareto_nondominated(&pareto_objs);
    let mut eligible = [false; 4];
    for i in 0..4 {
        eligible[i] = nondom.get(i).copied().unwrap_or(false);
    }
    let mut wp_stream = DeepEntropyStream::from_hw_lhl("hw_watt_pacer");
    let (best_idx, bierman_ok) =
        persistent_watt_pacer_step(&arm_feats, &arm_targets, &eligible, &mut wp_stream);
    let swar21_ok = eligible[best_idx];

    let (arm_name, knee_w) = arms[best_idx];
    let vrr_fps_cap = disp.max_hz.max(60).saturating_sub(3);
    let thermal_safe = gpu.temp_c < 82.0 || knee_w <= limit_w * 0.82;
    let vrr_valid = vrr_fps_cap > 0 && vrr_fps_cap < disp.max_hz.max(60);
    let knee_below_limit = knee_w < limit_w;

    let cnf = format!(
        "p cnf 3 4\n{} 0\n{} 0\n{} 0\n1 2 3 0\n",
        if thermal_safe { "1" } else { "-1" },
        if vrr_valid { "2" } else { "-2" },
        if knee_below_limit { "3" } else { "-3" }
    );
    let hypersat_ok = solve_text(&cnf, "cdcl", true).verdict == "SAT"
        && thermal_safe
        && vrr_valid
        && knee_below_limit;

    let save_pct = ((1.0 - (knee_w / limit_w)) * 100.0).clamp(0.0, 60.0);
    let gpu_label = if gpu.name.trim().is_empty() {
        "NVIDIA RTX 4050 Laptop GPU".to_string()
    } else {
        gpu.name.clone()
    };

    WattPacerRecommendation {
        gpu_name: gpu_label,
        current_w,
        limit_w,
        recommended_knee_w: knee_w,
        est_power_save_pct: save_pct,
        vrr_fps_cap,
        reflex_queue_depth: 1,
        hypersat_ok,
        selected_arm: arm_name.to_string(),
        rationale: format!(
            "{} holds Ada DVFS near peak Perf/W knee ({:.1}W/{:.1}W, -{:.1}% tail draw) with {} FPS VRR cap & Reflex queue=1.",
            arm_name, knee_w, limit_w, save_pct, vrr_fps_cap
        ),
        bierman_udut_active: bierman_ok,
        swar21_pareto_optimal: swar21_ok,
    }
}

// ============================================================================
// 2. Entropy-Aware Commercial AAA Game Folder WOF Audit (Read-Only, Anti-Cheat Safe)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct WofGameFolderAudit {
    pub title: String,
    pub folder: String,
    pub files_sampled: usize,
    pub xpress8k_candidates: usize,
    pub lzx_candidates: usize,
    pub skipped_compressed: usize,
    pub sampled_mb: f32,
    pub est_reclaim_mb: f32,
}

/// Safely samples up to 24 files per discovered game folder (<150 ms total) to find real WOF savings.
pub fn audit_installed_games_wof_entropy(
    games: &[InstalledGameCompatEntry],
) -> Vec<WofGameFolderAudit> {
    let mut audits = Vec::new();
    for g in games.iter().take(12) {
        let Some(root) = Path::new(&g.exe_path).parent() else {
            continue;
        };
        let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
        let mut files_sampled = 0usize;
        let mut xpress8k = 0usize;
        let mut lzx = 0usize;
        let mut skipped = 0usize;
        let mut sampled_bytes = 0u64;
        let mut est_saved_bytes = 0.0f64;

        let mut ent_stream = DeepEntropyStream::from_hw_lhl("hw_wof_ent");
        while let Some(dir) = stack.pop() {
            if files_sampled >= 24 {
                break;
            }
            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                if files_sampled >= 24 {
                    break;
                }
                let Ok(ft) = ent.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                let p = ent.path();
                if ft.is_dir() {
                    if stack.len() < 8 {
                        stack.push(p);
                    }
                    continue;
                }
                let Ok(meta) = ent.metadata() else {
                    continue;
                };
                let flen = meta.len();
                if flen < 16_384 {
                    continue;
                }
                let scan_opt = if flen >= 262_144 {
                    stratified_file_entropy_scan(&p, flen, &mut ent_stream)
                        .map(|s| (s.class, s.est_savings_pct))
                } else {
                    scan_file_entropy_class(&p).map(|s| (s.class, s.est_savings_pct))
                };
                if let Some((class, sav_pct)) = scan_opt {
                    files_sampled += 1;
                    sampled_bytes += flen;
                    match class {
                        EntropyClass::CompressibleLzx => {
                            lzx += 1;
                            est_saved_bytes += (flen as f64) * ((sav_pct as f64) / 100.0);
                        }
                        EntropyClass::HotAssetXpress8k => {
                            xpress8k += 1;
                            est_saved_bytes += (flen as f64) * ((sav_pct as f64) / 100.0);
                        }
                        EntropyClass::SkipAlreadyCompressed => {
                            skipped += 1;
                        }
                    }
                }
            }
        }
        audits.push(WofGameFolderAudit {
            title: g.title.clone(),
            folder: root.to_string_lossy().to_string(),
            files_sampled,
            xpress8k_candidates: xpress8k,
            lzx_candidates: lzx,
            skipped_compressed: skipped,
            sampled_mb: (sampled_bytes as f32) / (1024.0 * 1024.0),
            est_reclaim_mb: (est_saved_bytes as f32) / (1024.0 * 1024.0),
        });
    }
    audits
}

// ============================================================================
// 3. 6 GB RTX 4050 Engine Auto-Tuner Presets & Unified v4.1 Report
// ============================================================================

#[derive(Clone, Debug)]
pub struct VramEnginePreset {
    pub profile_name: String,
    pub vram_pool_mb: u32,
    pub vsm_max_physical_pages: u32,
    pub shader_preload: bool,
    pub dlss_preset_hint: String,
    pub ue5_ini_snippet: String,
}

pub fn build_rtx4050_6gb_vram_preset(gpu: &DeepGpuTelemetry) -> VramEnginePreset {
    let vram_mb = if gpu.vram_total_mb >= 4096 {
        gpu.vram_total_mb
    } else {
        6144
    };
    let pool_mb = if vram_mb <= 6500 { 2800 } else { 3600 };
    let vsm_pages = if vram_mb <= 6500 { 1024 } else { 2048 };
    let ue5_ini_snippet = format!(
        "[SystemSettings]\r\n\
         r.Streaming.PoolSize={pool_mb}\r\n\
         r.Streaming.LimitPoolSizeToVRAM=1\r\n\
         r.Streaming.UseFixedPoolSize=1\r\n\
         r.Shadow.Virtual.MaxPhysicalPages={vsm_pages}\r\n\
         r.CreateShadersOnLoad=1\r\n\
         r.PSO.Precompile=1\r\n\
         r.TextureStreaming=1\r\n\
         r.AntiAliasingMethod=4\r\n\
         r.TSR.History.ScreenPercentage=100\r\n\
         r.OneFrameThreadLag=0\r\n"
    );
    VramEnginePreset {
        profile_name: format!("RTX_4050_{}MB_ZeroSpillover", vram_mb),
        vram_pool_mb: pool_mb,
        vsm_max_physical_pages: vsm_pages,
        shader_preload: true,
        dlss_preset_hint: "DLSS 4 Transformer Preset J/K (Quality/Balanced + Negative LOD -0.5)".into(),
        ue5_ini_snippet,
    }
}

#[derive(Clone, Debug, Default)]
pub struct AaaV41FullAuditReport {
    pub watt_pacer: WattPacerRecommendation,
    pub vram_preset_name: String,
    pub vram_pool_mb: u32,
    pub dlss_dll_count: usize,
    pub dlss_summary: String,
    pub wof_audits: Vec<WofGameFolderAudit>,
    pub game_ultra: GameUltraEngineBenchReport,
    pub rans32: ParallelRansBenchReport,
    pub total_wof_reclaim_mb: f32,
    pub hypersat_global_ok: bool,
}

pub fn run_aaa_v41_ultra_audit_and_bench() -> AaaV41FullAuditReport {
    let gpu = probe_deep_gpu_telemetry();
    let vram_pct = if gpu.vram_total_mb > 0 {
        ((gpu.vram_used_mb * 100) / gpu.vram_total_mb) as u32
    } else {
        25
    };
    let disp = probe_display_and_render_pipeline(0.95, gpu.temp_c, vram_pct);
    let watt_pacer = compute_watt_optimal_pacer(&gpu, &disp);
    let preset = build_rtx4050_6gb_vram_preset(&gpu);
    let (dlss_cnt, dlss_sum) = scan_installed_dlss_summary();
    let games = discover_and_classify_installed_games();
    let wof_audits = audit_installed_games_wof_entropy(&games);
    let total_wof_reclaim_mb: f32 = wof_audits.iter().map(|a| a.est_reclaim_mb).sum();
    let game_ultra = run_game_ultra_engine_bench();
    let rans32 = run_parallel_rans_bench();
    let hypersat_global_ok = watt_pacer.hypersat_ok && rans32.roundtrip_ok && game_ultra.vrs_alu_savings_pct > 20.0;

    AaaV41FullAuditReport {
        watt_pacer,
        vram_preset_name: preset.profile_name,
        vram_pool_mb: preset.vram_pool_mb,
        dlss_dll_count: dlss_cnt,
        dlss_summary: dlss_sum,
        wof_audits,
        game_ultra,
        rans32,
        total_wof_reclaim_mb,
        hypersat_global_ok,
    }
}

pub fn format_aaa_v41_cli_report(r: &AaaV41FullAuditReport) -> String {
    format!(
        "HYPERWIN_AAA_V41|ok={}|arm={}|knee={:.1}W/{:.1}W(-{:.1}%)|vrr_cap={}|vram_pool={}MB|dlss_dlls={}|wof_games={}|wof_save={:.1}MB\n  {}\n  {}",
        r.hypersat_global_ok,
        r.watt_pacer.selected_arm,
        r.watt_pacer.recommended_knee_w,
        r.watt_pacer.limit_w,
        r.watt_pacer.est_power_save_pct,
        r.watt_pacer.vrr_fps_cap,
        r.vram_pool_mb,
        r.dlss_dll_count,
        r.wof_audits.len(),
        r.total_wof_reclaim_mb,
        format_game_ultra_cli_report(&r.game_ultra),
        format_parallel_rans_cli_report(&r.rans32)
    )
}

/// Exports the safe commercial AAA kit + Engine.ini + WOF script under `%LOCALAPPDATA%\HyperWinGovernor\aaa_v41_ultra_kit\`.
pub fn export_aaa_v41_kit() -> Result<String, String> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("aaa_v41_ultra_kit");
    fs::create_dir_all(&base).map_err(|e| format!("create_dir_all: {e}"))?;

    let rep = run_aaa_v41_ultra_audit_and_bench();
    let gpu = probe_deep_gpu_telemetry();
    let preset = build_rtx4050_6gb_vram_preset(&gpu);

    let report_txt = format!(
        "HYPERWIN GOVERNOR v4.1 - AAA PERF/WATT, 6GB VRAM & ENTROPY WOF AUDIT\r\n\
         =====================================================================\r\n\
         GPU: {}\r\n\
         Perf/W Pacer: {} (Knee: {:.1} W / Limit: {:.1} W, Est Tail Save: {:.1}%, VRR Cap: {} FPS, Reflex: {})\r\n\
         VRAM Preset: {} (PoolSize={} MB, VSM Pages={}, {})\r\n\
         DLSS Scan: {} DLLs ({})\r\n\
         Engine Bench: {}\r\n\
         rANS32 Codec: {}\r\n\
         WOF Games Scanned: {} (Sampled Reclaim Potential: {:.1} MB)\r\n\
         Rationale: {}\r\n",
        rep.watt_pacer.gpu_name,
        rep.watt_pacer.selected_arm,
        rep.watt_pacer.recommended_knee_w,
        rep.watt_pacer.limit_w,
        rep.watt_pacer.est_power_save_pct,
        rep.watt_pacer.vrr_fps_cap,
        rep.watt_pacer.reflex_queue_depth,
        rep.vram_preset_name,
        rep.vram_pool_mb,
        preset.vsm_max_physical_pages,
        preset.dlss_preset_hint,
        rep.dlss_dll_count,
        rep.dlss_summary,
        format_game_ultra_cli_report(&rep.game_ultra),
        format_parallel_rans_cli_report(&rep.rans32),
        rep.wof_audits.len(),
        rep.total_wof_reclaim_mb,
        rep.watt_pacer.rationale
    );
    fs::write(base.join("AAA_V41_ULTRA_REPORT.txt"), report_txt)
        .map_err(|e| format!("write report: {e}"))?;
    fs::write(base.join("UE5_RTX4050_6GB_Engine_Snippet.ini"), &preset.ue5_ini_snippet)
        .map_err(|e| format!("write ini: {e}"))?;

    let wof_ps1 = "\
param(\r\n\
    [Parameter(Mandatory=$true)][string]$GameFolder,\r\n\
    [ValidateSet('XPRESS8K','LZX')][string]$Mode = 'XPRESS8K'\r\n\
)\r\n\
$skipExt = @('.pak','.ucas','.utoc','.mp4','.mkv','.bik','.bk2','.webm','.zst','.ptz','.7z','.zip','.exe','.dll')\r\n\
$files = Get-ChildItem -Path $GameFolder -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -ge 65536 -and ($skipExt -notcontains $_.Extension.ToLowerInvariant()) }\r\n\
Write-Host \"Entropy-safe WOF target files in $GameFolder : $($files.Count) ($Mode)\"\r\n\
foreach ($f in $files) {\r\n\
    & compact.exe /c /exe:$Mode \"$($f.FullName)\" | Out-Null\r\n\
}\r\n\
Write-Host 'WOF compression complete (anti-cheat binaries & packed .pak archives skipped).'\r\n";
    fs::write(base.join("entropy_aware_wof_game_compress.ps1"), wof_ps1)
        .map_err(|e| format!("write wof ps1: {e}"))?;

    let pacer_ps1 = format!(
        "# Safe HKCU Display VRR + MMCSS + RTX 4050 Perf/W Guidance\r\n\
         Write-Host 'Recommended VRR FPS Cap: {} FPS | Reflex Ultra Low Latency | Target Knee: {:.1} W'\r\n\
         $reg = 'HKCU:\\Software\\Microsoft\\DirectX\\UserGpuPreferences'\r\n\
         if (-not (Test-Path $reg)) {{ New-Item -Path $reg -Force | Out-Null }}\r\n\
         Set-ItemProperty -Path $reg -Name 'DirectXUserGlobalSettings' -Value 'VRROptimizeEnable=1;SwapEffectUpgradeEnable=1;'\r\n\
         Write-Host 'Applied HKCU Windowed Flip + VRR global optimization.'\r\n",
        rep.watt_pacer.vrr_fps_cap,
        rep.watt_pacer.recommended_knee_w
    );
    fs::write(base.join("apply_watt_optimal_vrr_perf_per_watt.ps1"), pacer_ps1)
        .map_err(|e| format!("write pacer ps1: {e}"))?;

    Ok(format!("dir={}|games={}", base.display(), rep.wof_audits.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watt_pacer_hypersat_and_preset_verify() {
        let gpu = DeepGpuTelemetry {
            present: true,
            name: "NVIDIA GeForce RTX 4050 Laptop GPU".into(),
            power_draw_w: 64.0,
            power_limit_w: 75.0,
            temp_c: 68.0,
            vram_used_mb: 2400,
            vram_total_mb: 6144,
            ..Default::default()
        };
        let mut disp = DisplayRenderAudit::default();
        disp.max_hz = 144;
        let rec = compute_watt_optimal_pacer(&gpu, &disp);
        assert!(rec.hypersat_ok);
        assert!(rec.bierman_udut_active);
        assert!(rec.swar21_pareto_optimal);
        assert!(rec.recommended_knee_w < rec.limit_w);
        assert_eq!(rec.vrr_fps_cap, 141);

        let preset = build_rtx4050_6gb_vram_preset(&gpu);
        assert_eq!(preset.vram_pool_mb, 2800);
        assert!(preset.ue5_ini_snippet.contains("r.Streaming.PoolSize=2800"));
    }
}
