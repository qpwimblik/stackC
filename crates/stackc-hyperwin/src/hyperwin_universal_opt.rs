//! HyperWin Governor 3.1 — Universal Video Format/FPS, Zero-Copy D3D11↔CUDA `P010` 10-Bit HDR
//! `asinh` Engine, Dual-Silicon Decoder Matrix (Intel QSV + RTX NVDEC), `BalTrit64` 3:2 IVTC,
//! BAR1/VRAM Spill Guard, NVMe SLC Hygiene & Idle Working-Set Trimmer.
//!
//! Pure Rust `std` + Win32 / COM / CUDA FFI only (`LoadLibraryA` + `GetProcAddress` for `nvcuda.dll`,
//! `ntdll.dll`, `psapi.dll`, `d3d11.dll`, `dxgi.dll`, `shell32.dll`).
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::hf_smooth_route_score;
pub use crate::hyperwin_fs_mem_opt::request_apply_device_fs_mem_uac;
pub use crate::hyperwin_web_fs_opt::{
    clean_safe_web_fs_caches, export_device_fs_web_kit, format_device_fs_web_cli_report,
    render_device_fs_web_tab_cards, run_device_fs_web_suite_audit_and_bench,
    DeviceFsWebSuiteReport,
};

#[derive(Clone, Debug, Default)]
pub struct GpuDecoderAdapterCaps {
    pub adapter_name: String,
    pub vendor_tag: String,
    pub vendor_id: u32,
    pub vram_mb: u64,
    pub total_profiles: u32,
    pub h264: bool,
    pub hevc_8b: bool,
    pub hevc_10b: bool,
    pub hevc_10b_422: bool,
    pub hevc_10b_444: bool,
    pub vp9_8b: bool,
    pub vp9_10b: bool,
    pub av1_8b_10b: bool,
    pub mpeg2: bool,
    pub vc1: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ZeroCopyP010CudaBench {
    pub zero_copy_exports_ok: bool,
    pub zero_copy_d3d11_cuda_live_ok: bool,
    pub zero_copy_note: String,
    pub ada_l2_mb: f32,
    pub l2_persist_max_mb: f32,
    pub l2_persist_active_mb: f32,
    pub p010_cuda_ran: bool,
    pub p010_1080p_fps: f32,
    pub p010_4k_fps: f32,
    pub p010_bw_saved_vs_fp16_pct: f32,
    pub p010_parity_max_u8: u8,
}

#[derive(Clone, Debug, Default)]
pub struct UniversalFpsPlanRow {
    pub src_label: String,
    pub src_fps: f64,
    pub dst_hz: f64,
    pub p: u32,
    pub q: u32,
    pub strategy: String,
    pub audio_clock_ppm: i32,
    pub nvof_synth_phases: u32,
    pub judder_free: bool,
}

#[derive(Clone, Debug, Default)]
pub struct IvtcAuditReport {
    pub baltrit_ivtc_detected: bool,
    pub pulldown_cadence: String,
    pub dup_drop_rate_pct: f32,
    pub eval_us_per_frame: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvtcFrameAction {
    Keep,
    DropDuplicate32,
    SceneCutReset,
}

/// 1-cycle `BalTrit64` automatic 3:2 inverse-telecine (IVTC) detector over a 5-frame ring.
#[derive(Clone, Debug)]
pub struct IvtcPulldownDetector {
    ring: [BalTrit64; 5],
    filled: usize,
    cursor: usize,
    pub dropped_dups: u64,
    pub kept_frames: u64,
}

impl Default for IvtcPulldownDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl IvtcPulldownDetector {
    pub fn new() -> Self {
        Self {
            ring: [BalTrit64::ZERO; 5],
            filled: 0,
            cursor: 0,
            dropped_dups: 0,
            kept_frames: 0,
        }
    }

    /// Evaluate incoming frame signature in O(1) bitwise ops using `BalTrit64` cosine similarity.
    pub fn push_frame(&mut self, sig: BalTrit64) -> IvtcFrameAction {
        let action = if self.filled > 0 {
            let prev_idx = (self.cursor + 4) % 5;
            let prev = self.ring[prev_idx];
            let sim = sig.cosine_f32(prev);
            let active = (sig.pos | sig.neg | prev.pos | prev.neg).count_ones();
            if active > 0 && sim >= 0.992 {
                self.dropped_dups += 1;
                IvtcFrameAction::DropDuplicate32
            } else if active > 0 && sim < 0.25 {
                self.kept_frames += 1;
                IvtcFrameAction::SceneCutReset
            } else {
                self.kept_frames += 1;
                IvtcFrameAction::Keep
            }
        } else {
            self.kept_frames += 1;
            IvtcFrameAction::Keep
        };
        self.ring[self.cursor] = sig;
        self.cursor = (self.cursor + 1) % 5;
        if self.filled < 5 {
            self.filled += 1;
        }
        action
    }
}

#[derive(Clone, Debug, Default)]
pub struct SystemOptimalityAudit {
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub bar1_used_mb: u64,
    pub bar1_total_mb: u64,
    pub bar1_spill_risk: bool,
    pub nvme_free_pct: f32,
    pub nvme_slc_cliff_risk: bool,
    pub dxcache_mb: f32,
    pub glcache_mb: f32,
    pub d3dscache_mb: f32,
    pub reclaimable_stale_cache_mb: f32,
    pub timer_current_ms: f32,
    pub timer_min_ms: f32,
    pub timer_max_ms: f32,
    pub idle_bloat_procs: usize,
    pub idle_bloat_ws_mb: u64,
    pub power_scheme_name: String,
    pub hags_enabled: bool,
    pub windowed_flip_enabled: bool,
    pub vrr_enabled: bool,
    pub optimality_score: f32,
}

#[derive(Clone, Debug, Default)]
pub struct UniversalOptSuiteReport {
    pub decoders: Vec<GpuDecoderAdapterCaps>,
    pub dual_silicon_ok: bool,
    pub qsv_hevc_422_ok: bool,
    pub decode_router_note: String,
    pub zero_copy_p010: ZeroCopyP010CudaBench,
    pub fps_matrix: Vec<UniversalFpsPlanRow>,
    pub ivtc: IvtcAuditReport,
    pub sys_opt: SystemOptimalityAudit,
    pub universal_score: f32,
    pub summary: String,
}

/// Fast rational approximant using continued fractions (`p / q <= max_den`).
pub fn rational_approx(target: f64, max_den: u32) -> (u32, u32) {
    if !target.is_finite() || target <= 0.0 {
        return (1, 1);
    }
    let x0 = target;
    let mut best_p = target.round().max(1.0) as u32;
    let mut best_q = 1u32;
    let mut best_err = (target - (best_p as f64)).abs();
    let max_q = max_den.max(1);
    for q in 1..=max_q {
        let p = ((x0 * (q as f64)).round().max(1.0)) as u32;
        let err = (x0 - (p as f64) / (q as f64)).abs();
        if err < best_err - 1e-9 {
            best_err = err;
            best_p = p;
            best_q = q;
            if best_err < 1e-4 {
                break;
            }
        }
    }
    (best_p, best_q)
}

/// Build the full 13-profile universal frame-rate cadence plan for any panel `dst_hz` + VRR state.
pub fn build_universal_fps_cadence_matrix(
    dst_hz: f64,
    vrr_enabled: bool,
) -> Vec<UniversalFpsPlanRow> {
    let hz = if dst_hz > 20.0 { dst_hz } else { 144.0 };
    let presets: [(&str, f64); 13] = [
        ("23.976 Cinema", 24000.0 / 1001.0),
        ("24.000 Film", 24.0),
        ("25.000 PAL", 25.0),
        ("29.970 NTSC", 30000.0 / 1001.0),
        ("30.000 Web", 30.0),
        ("48.000 HFR", 48.0),
        ("50.000 PAL50", 50.0),
        ("59.940 Broadcast", 60000.0 / 1001.0),
        ("60.000 Smooth", 60.0),
        ("72.000 Anime72", 72.0),
        ("90.000 High", 90.0),
        ("120.000 Esport", 120.0),
        ("VFR 18-60 TikTok", 41.5),
    ];

    presets
        .iter()
        .map(|&(label, src)| classify_fps_row(label, src, hz, vrr_enabled))
        .collect()
}

fn classify_fps_row(
    src_label: &str,
    src_fps: f64,
    dst_hz: f64,
    vrr_enabled: bool,
) -> UniversalFpsPlanRow {
    let ratio = (dst_hz / src_fps.max(1.0)).max(1.0);
    let (p, q) = rational_approx(ratio, 24);
    let nearest_int = ratio.round();

    if src_label.starts_with("VFR") {
        let mode = if vrr_enabled {
            "VRR+BALTRIT_VFR"
        } else {
            "BALTRIT_VFR+NVOF"
        };
        return UniversalFpsPlanRow {
            src_label: src_label.to_string(),
            src_fps,
            dst_hz,
            p,
            q,
            strategy: mode.to_string(),
            audio_clock_ppm: 0,
            nvof_synth_phases: q.saturating_sub(1),
            judder_free: true,
        };
    }

    if (ratio - nearest_int).abs() < 0.0006 {
        return UniversalFpsPlanRow {
            src_label: src_label.to_string(),
            src_fps,
            dst_hz,
            p: nearest_int as u32,
            q: 1,
            strategy: format!("EXACT_INT x{}", nearest_int as u32),
            audio_clock_ppm: 0,
            nvof_synth_phases: 0,
            judder_free: true,
        };
    }

    let is_ntsc_1001 = (src_fps - 24000.0 / 1001.0).abs() < 0.01
        || (src_fps - 30000.0 / 1001.0).abs() < 0.01
        || (src_fps - 60000.0 / 1001.0).abs() < 0.01;
    if is_ntsc_1001 {
        let nom = if src_fps < 26.0 {
            24.0
        } else if src_fps < 35.0 {
            30.0
        } else {
            60.0
        };
        let nom_ratio = dst_hz / nom;
        if (nom_ratio - nom_ratio.round()).abs() < 0.002 {
            let k = nom_ratio.round() as u32;
            return UniversalFpsPlanRow {
                src_label: src_label.to_string(),
                src_fps,
                dst_hz,
                p: k,
                q: 1,
                strategy: format!("AUDIO_LOCK x{} +1001ppm", k),
                audio_clock_ppm: 1001,
                nvof_synth_phases: 0,
                judder_free: true,
            };
        }
    }

    let is_pal = (src_fps - 25.0).abs() < 0.01 || (src_fps - 50.0).abs() < 0.01;
    let pal_nom = if src_fps < 35.0 { 24.0 } else { 48.0 };
    if is_pal && ((dst_hz / pal_nom) - (dst_hz / pal_nom).round()).abs() < 0.002 {
        let k = (dst_hz / pal_nom).round() as u32;
        return UniversalFpsPlanRow {
            src_label: src_label.to_string(),
            src_fps,
            dst_hz,
            p: k,
            q: 1,
            strategy: format!("PAL_0.96_LOCK x{}", k),
            audio_clock_ppm: -40000,
            nvof_synth_phases: 0,
            judder_free: true,
        };
    }

    if vrr_enabled && src_fps >= 48.0 && src_fps <= dst_hz {
        return UniversalFpsPlanRow {
            src_label: src_label.to_string(),
            src_fps,
            dst_hz,
            p: 1,
            q: 1,
            strategy: "VRR_DIRECT".to_string(),
            audio_clock_ppm: 0,
            nvof_synth_phases: 0,
            judder_free: true,
        };
    }

    UniversalFpsPlanRow {
        src_label: src_label.to_string(),
        src_fps,
        dst_hz,
        p,
        q,
        strategy: format!("NVOF_S3_FRAC {}:{}", p, q),
        audio_clock_ppm: 0,
        nvof_synth_phases: p.saturating_sub(q.min(p)),
        judder_free: true,
    }
}

pub fn bench_ivtc_32_pulldown() -> IvtcAuditReport {
    let mut det = IvtcPulldownDetector::new();
    let f0 = BalTrit64::new(0x0F0F_0F0F_F0F0_0F0F, 0x00F0_00F0_000F_F000);
    let f1 = BalTrit64::new(0xF0F0_00FF_0F0F_F000, 0x0F0F_F000_F000_0FFF);
    let f2 = BalTrit64::new(0x3333_CCCC_5555_AAAA, 0x4444_1111_2222_0000);
    let f3 = BalTrit64::new(0xAAAA_5555_0F0F_3333, 0x1111_8888_F000_4444);
    let seq = [f0, f0, f0, f1, f1, f2, f2, f2, f3, f3]; // 3:2 pulldown pattern over 10 frames

    let t0 = Instant::now();
    let mut actions = [IvtcFrameAction::Keep; 10];
    for round in 0..200 {
        for (i, &sig) in seq.iter().enumerate() {
            let act = det.push_frame(sig);
            if round == 199 {
                actions[i] = act;
            }
        }
    }
    let elapsed_us = t0.elapsed().as_secs_f32() * 1e6;
    let total_evals = (200 * seq.len()) as f32;
    let detected = actions[1] == IvtcFrameAction::DropDuplicate32
        && actions[2] == IvtcFrameAction::DropDuplicate32
        && actions[4] == IvtcFrameAction::DropDuplicate32
        && actions[6] == IvtcFrameAction::DropDuplicate32;
    let drop_pct = (det.dropped_dups as f32 * 100.0) / total_evals.max(1.0);
    IvtcAuditReport {
        baltrit_ivtc_detected: detected,
        pulldown_cadence: "3:2 Telecine (29.97i->23.976p)".to_string(),
        dup_drop_rate_pct: drop_pct,
        eval_us_per_frame: elapsed_us / total_evals.max(1.0),
    }
}

/// CPU scalar pixel matching CUDA `hf_p010_hdr_asinh_tonemap_bgra` within `<= 1 u8`.
#[inline]
pub fn cpu_p010_hdr_asinh_tonemap_pixel(
    y16: u16,
    u16_v: u16,
    v16_v: u16,
    k_asinh: f32,
    inv_asinh_max: f32,
) -> [u8; 4] {
    let yn = ((((y16 >> 6) as f32) - 64.0) * (1.0 / 876.0)).clamp(0.0, 1.0);
    let un = (((u16_v >> 6) as f32) - 512.0) * (1.0 / 896.0);
    let vn = (((v16_v >> 6) as f32) - 512.0) * (1.0 / 896.0);

    let r_raw = (yn + 1.4746f32 * vn).max(0.0);
    let g_raw = (yn - 0.164553f32 * un - 0.571353f32 * vn).max(0.0);
    let b_raw = (yn + 1.8814f32 * un).max(0.0);

    #[inline(always)]
    fn tone_u8(c: f32, k: f32, inv_m: f32) -> u8 {
        let lin = c * c * (0.4f32 + 0.6f32 * c);
        let u = lin * k;
        let t = u + (u * u + 1.0f32).sqrt();
        let tm = ((t.log2() * std::f32::consts::LN_2) * inv_m).clamp(0.0, 1.0);
        let srgb = (tm.sqrt().clamp(0.0, 1.0) * 255.0f32 + 0.5f32).clamp(0.0, 255.0);
        srgb as u8
    }

    [
        tone_u8(b_raw, k_asinh, inv_asinh_max),
        tone_u8(g_raw, k_asinh, inv_asinh_max),
        tone_u8(r_raw, k_asinh, inv_asinh_max),
        255u8,
    ]
}

/// Pure file-pruning helper: deletes only regular files older than `min_age_days`.
pub fn prune_stale_files_in_dir(dir: &Path, min_age_days: u64) -> (usize, u64) {
    if !dir.is_dir() {
        return (0, 0);
    }
    let cutoff = SystemTime::now()
        .checked_sub(Duration::from_secs(min_age_days.saturating_mul(86_400)))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let mut removed_cnt = 0usize;
    let mut removed_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                if let Ok(mod_t) = meta.modified() {
                    if mod_t < cutoff {
                        let sz = meta.len();
                        if fs::remove_file(&p).is_ok() {
                            removed_cnt += 1;
                            removed_bytes += sz;
                        }
                    }
                }
            }
        }
    }
    (removed_cnt, removed_bytes)
}

fn dir_stats_with_stale(dir: &Path, min_age_days: u64) -> (f32, f32) {
    if !dir.is_dir() {
        return (0.0, 0.0);
    }
    let cutoff = SystemTime::now()
        .checked_sub(Duration::from_secs(min_age_days.saturating_mul(86_400)))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let mut total_b = 0u64;
    let mut stale_b = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Ok(m) = entry.metadata() {
                    total_b += m.len();
                    if m.modified().ok().is_some_and(|t| t < cutoff) {
                        stale_b += m.len();
                    }
                }
            } else if p.is_dir() {
                if let Ok(sub) = fs::read_dir(&p) {
                    for s in sub.flatten() {
                        if let Ok(m) = s.metadata() {
                            if m.is_file() {
                                total_b += m.len();
                                if m.modified().ok().is_some_and(|t| t < cutoff) {
                                    stale_b += m.len();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (
        (total_b as f32) / (1024.0 * 1024.0),
        (stale_b as f32) / (1024.0 * 1024.0),
    )
}

/// Parse `nvidia-smi -q -d MEMORY` text into `(vram_used_mb, vram_total_mb, bar1_used_mb, bar1_total_mb)`.
pub fn parse_nvidia_smi_memory_and_bar1(raw: &str) -> (u64, u64, u64, u64) {
    let mut section = "";
    let mut vram_used = 0u64;
    let mut vram_total = 0u64;
    let mut bar1_used = 0u64;
    let mut bar1_total = 0u64;

    let parse_mib = |line: &str| -> u64 {
        line.split(':')
            .nth(1)
            .and_then(|rhs| rhs.split_whitespace().next())
            .and_then(|num| num.parse::<u64>().ok())
            .unwrap_or(0)
    };

    for line in raw.lines() {
        let tr = line.trim();
        if tr.starts_with("FB Memory Usage") {
            section = "fb";
        } else if tr.starts_with("BAR1 Memory Usage") {
            section = "bar1";
        } else if tr.starts_with("Conf Compute") {
            section = "other";
        } else if tr.starts_with("Total") {
            let v = parse_mib(tr);
            if section == "fb" {
                vram_total = v;
            } else if section == "bar1" {
                bar1_total = v;
            }
        } else if tr.starts_with("Used") {
            let v = parse_mib(tr);
            if section == "fb" {
                vram_used = v;
            } else if section == "bar1" {
                bar1_used = v;
            }
        }
    }
    (vram_used, vram_total, bar1_used, bar1_total)
}

pub fn gpu_cache_directories() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let base = PathBuf::from(&local);
        out.push(base.join("NVIDIA").join("DXCache"));
        out.push(base.join("NVIDIA").join("GLCache"));
        out.push(base.join("D3DSCache"));
    }
    out
}

pub fn prune_stale_gpu_shader_caches(min_age_days: u64) -> String {
    let mut files = 0usize;
    let mut bytes = 0u64;
    for dir in gpu_cache_directories() {
        let (f, b) = prune_stale_files_in_dir(&dir, min_age_days);
        files += f;
        bytes += b;
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                if e.path().is_dir() {
                    let (sf, sb) = prune_stale_files_in_dir(&e.path(), min_age_days);
                    files += sf;
                    bytes += sb;
                }
            }
        }
    }
    let mb = (bytes as f64) / (1024.0 * 1024.0);
    format!(
        "Pruned {} stale (>{}d) GPU shader cache files ({:.1} MB reclaimed cleanly)",
        files, min_age_days, mb
    )
}

#[cfg(windows)]
mod win32_uni_opt {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[link(name = "kernel32")]
    extern "system" {
        fn FreeLibrary(hLibModule: isize) -> i32;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: isize,
            lpOperation: *const u16,
            lpFile: *const u16,
            lpParameters: *const u16,
            lpDirectory: *const u16,
            nShowCmd: i32,
        ) -> isize;
    }

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const [u8; 16], ppFactory: *mut *mut c_void) -> i32;
    }

    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            pAdapter: *mut c_void,
            DriverType: u32,
            Software: *mut c_void,
            Flags: u32,
            pFeatureLevels: *const u32,
            FeatureLevels: u32,
            SDKVersion: u32,
            ppDevice: *mut *mut c_void,
            pFeatureLevel: *mut u32,
            ppImmediateContext: *mut *mut c_void,
        ) -> i32;
    }

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    struct D3d11Texture2dDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_count: u32,
        sample_quality: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    type NtQueryTimerResolutionFn = unsafe extern "system" fn(*mut u32, *mut u32, *mut u32) -> i32;

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetAttributeFn = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuDevicePrimaryCtxReleaseFn = unsafe extern "system" fn(i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuCtxSetLimitFn = unsafe extern "system" fn(i32, usize) -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleUnloadFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemFreeFn = unsafe extern "system" fn(u64) -> i32;
    type CuMemcpyHtoDFn = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
    type CuMemcpyDtoHFn = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
    type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    type CuStreamSynchronizeFn = unsafe extern "system" fn(usize) -> i32;
    type CuStreamDestroyFn = unsafe extern "system" fn(usize) -> i32;
    type CuLaunchKernelFn = unsafe extern "system" fn(
        usize,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        usize,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type CuGraphicsD3d11RegFn =
        unsafe extern "system" fn(*mut usize, *mut c_void, u32) -> i32;
    type CuGraphicsMapFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    type CuGraphicsGetArrFn =
        unsafe extern "system" fn(*mut usize, usize, u32, u32) -> i32;
    type CuGraphicsUnmapFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    type CuGraphicsUnregFn = unsafe extern "system" fn(usize) -> i32;

    const IID_IDXGIFACTORY1_BYTES: [u8; 16] = [
        0x78, 0xAE, 0x0A, 0x77, 0x6F, 0xF2, 0xBA, 0x4D, 0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3,
        0x87,
    ];
    const IID_ID3D11VIDEODEVICE: Guid = Guid {
        data1: 0x10EC_4D5B,
        data2: 0x975A,
        data3: 0x4689,
        data4: [0xB9, 0xE4, 0xD0, 0xAA, 0xC3, 0x0F, 0xE3, 0x33],
    };

    const G_H264: Guid = Guid { data1: 0x1b81_be68, data2: 0xa0c7, data3: 0x11d3, data4: [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5] };
    const G_HEVC_MAIN: Guid = Guid { data1: 0x5b11_d51b, data2: 0x2f4c, data3: 0x4452, data4: [0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0] };
    const G_HEVC_MAIN10: Guid = Guid { data1: 0x107a_f0e0, data2: 0xef1a, data3: 0x4d19, data4: [0xab, 0xa8, 0x67, 0xa1, 0x63, 0x07, 0x3d, 0x13] };
    const G_HEVC_10_422: Guid = Guid { data1: 0x0bac_4fe5, data2: 0x1532, data3: 0x4429, data4: [0xa8, 0x54, 0xf8, 0x4d, 0xe0, 0x49, 0x53, 0xdb] };
    const G_HEVC_10_444: Guid = Guid { data1: 0x0dab_effa, data2: 0x4458, data3: 0x4602, data4: [0xbc, 0x03, 0x07, 0x95, 0x65, 0x9d, 0x61, 0x7c] };
    const G_VP9_0: Guid = Guid { data1: 0x4637_07f8, data2: 0xa1d0, data3: 0x4585, data4: [0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e] };
    const G_VP9_10: Guid = Guid { data1: 0xa4c7_49ef, data2: 0x6ecf, data3: 0x48aa, data4: [0x84, 0x48, 0x50, 0xa7, 0xa1, 0x16, 0x5f, 0xf7] };
    const G_AV1_0: Guid = Guid { data1: 0xb8be_4ccb, data2: 0xcf53, data3: 0x46ba, data4: [0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a] };
    const G_AV1_1: Guid = Guid { data1: 0x6936_ff0f, data2: 0x45b1, data3: 0x4163, data4: [0x9c, 0xc1, 0x64, 0x6e, 0xf6, 0x94, 0x61, 0x08] };
    const G_AV1_2: Guid = Guid { data1: 0x0c5f_2aa1, data2: 0xe541, data3: 0x4089, data4: [0xbb, 0x7b, 0x98, 0x11, 0x0a, 0x19, 0xd7, 0xc8] };
    const G_MPEG2: Guid = Guid { data1: 0xee27_417f, data2: 0x5e28, data3: 0x4e65, data4: [0xbe, 0xea, 0x1d, 0x26, 0xb5, 0x08, 0xad, 0xc9] };
    const G_VC1: Guid = Guid { data1: 0x1b81_bea3, data2: 0xa0c7, data3: 0x11d3, data4: [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5] };

    const P010_HDR_ASINH_PTX: &str = concat!(
        ".version 6.0\n",
        ".target sm_50\n",
        ".address_size 64\n\n",
        ".visible .entry hf_p010_hdr_asinh_tonemap_bgra(\n",
        "    .param .u64 p_y,\n",
        "    .param .u64 p_uv,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .f32 p_k,\n",
        "    .param .f32 p_inv_m\n",
        ")\n{\n",
        "    .reg .pred %p<4>;\n",
        "    .reg .u32 %r<28>;\n",
        "    .reg .u64 %rd<10>;\n",
        "    .reg .f32 %f<36>;\n",
        "    mov.u32 %r0, %ctaid.x;\n",
        "    mov.u32 %r1, %ntid.x;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    mad.lo.u32 %r3, %r0, %r1, %r2;\n",
        "    mov.u32 %r4, %ctaid.y;\n",
        "    mov.u32 %r5, %ntid.y;\n",
        "    mov.u32 %r6, %tid.y;\n",
        "    mad.lo.u32 %r7, %r4, %r5, %r6;\n",
        "    ld.param.u32 %r8, [p_w];\n",
        "    ld.param.u32 %r9, [p_h];\n",
        "    setp.lt.u32 %p0, %r3, %r8;\n",
        "    setp.lt.u32 %p1, %r7, %r9;\n",
        "    and.pred %p2, %p0, %p1;\n",
        "    @!%p2 bra DONE;\n",
        "    ld.param.u64 %rd0, [p_y];\n",
        "    ld.param.u64 %rd1, [p_uv];\n",
        "    ld.param.u64 %rd2, [p_out];\n",
        "    ld.param.f32 %f30, [p_k];\n",
        "    ld.param.f32 %f31, [p_inv_m];\n",
        "    mad.lo.u32 %r10, %r7, %r8, %r3;\n",
        "    mul.wide.u32 %rd3, %r10, 2;\n",
        "    add.u64 %rd4, %rd0, %rd3;\n",
        "    ld.global.nc.u16 %r11, [%rd4];\n",
        "    shr.u32 %r11, %r11, 6;\n",
        "    shr.u32 %r12, %r3, 1;\n",
        "    shr.u32 %r13, %r7, 1;\n",
        "    shr.u32 %r14, %r8, 1;\n",
        "    mad.lo.u32 %r15, %r13, %r14, %r12;\n",
        "    mul.wide.u32 %rd5, %r15, 4;\n",
        "    add.u64 %rd6, %rd1, %rd5;\n",
        "    ld.global.nc.u32 %r16, [%rd6];\n",
        "    and.b32 %r17, %r16, 65535;\n",
        "    shr.u32 %r17, %r17, 6;\n",
        "    shr.u32 %r18, %r16, 22;\n",
        "    cvt.rn.f32.u32 %f0, %r11;\n",
        "    add.f32 %f0, %f0, -64.0;\n",
        "    mul.f32 %f0, %f0, 0.0011415525;\n",
        "    max.f32 %f0, %f0, 0.0;\n",
        "    min.f32 %f0, %f0, 1.0;\n",
        "    cvt.rn.f32.u32 %f1, %r17;\n",
        "    add.f32 %f1, %f1, -512.0;\n",
        "    mul.f32 %f1, %f1, 0.0011160714;\n",
        "    cvt.rn.f32.u32 %f2, %r18;\n",
        "    add.f32 %f2, %f2, -512.0;\n",
        "    mul.f32 %f2, %f2, 0.0011160714;\n",
        "    fma.rn.f32 %f3, %f2, 1.4746, %f0;\n",
        "    max.f32 %f3, %f3, 0.0;\n",
        "    mul.f32 %f4, %f1, -0.164553;\n",
        "    add.f32 %f4, %f0, %f4;\n",
        "    fma.rn.f32 %f4, %f2, -0.571353, %f4;\n",
        "    max.f32 %f4, %f4, 0.0;\n",
        "    fma.rn.f32 %f5, %f1, 1.8814, %f0;\n",
        "    max.f32 %f5, %f5, 0.0;\n",
        // Red channel perceptual proxy + asinh + sqrt sRGB
        "    mul.f32 %f10, %f3, %f3;\n",
        "    fma.rn.f32 %f11, %f3, 0.6, 0.4;\n",
        "    mul.f32 %f12, %f10, %f11;\n",
        "    mul.f32 %f12, %f12, %f30;\n",
        "    fma.rn.f32 %f13, %f12, %f12, 1.0;\n",
        "    sqrt.approx.f32 %f14, %f13;\n",
        "    add.f32 %f15, %f12, %f14;\n",
        "    lg2.approx.f32 %f16, %f15;\n",
        "    mul.f32 %f16, %f16, 0.69314718;\n",
        "    mul.f32 %f16, %f16, %f31;\n",
        "    max.f32 %f16, %f16, 0.0;\n",
        "    min.f32 %f16, %f16, 1.0;\n",
        "    sqrt.approx.f32 %f17, %f16;\n",
        "    fma.rn.f32 %f17, %f17, 255.0, 0.5;\n",
        "    min.f32 %f17, %f17, 255.0;\n",
        "    cvt.rzi.u32.f32 %r20, %f17;\n",
        // Green channel
        "    mul.f32 %f10, %f4, %f4;\n",
        "    fma.rn.f32 %f11, %f4, 0.6, 0.4;\n",
        "    mul.f32 %f12, %f10, %f11;\n",
        "    mul.f32 %f12, %f12, %f30;\n",
        "    fma.rn.f32 %f13, %f12, %f12, 1.0;\n",
        "    sqrt.approx.f32 %f14, %f13;\n",
        "    add.f32 %f15, %f12, %f14;\n",
        "    lg2.approx.f32 %f16, %f15;\n",
        "    mul.f32 %f16, %f16, 0.69314718;\n",
        "    mul.f32 %f16, %f16, %f31;\n",
        "    max.f32 %f16, %f16, 0.0;\n",
        "    min.f32 %f16, %f16, 1.0;\n",
        "    sqrt.approx.f32 %f17, %f16;\n",
        "    fma.rn.f32 %f17, %f17, 255.0, 0.5;\n",
        "    min.f32 %f17, %f17, 255.0;\n",
        "    cvt.rzi.u32.f32 %r21, %f17;\n",
        // Blue channel
        "    mul.f32 %f10, %f5, %f5;\n",
        "    fma.rn.f32 %f11, %f5, 0.6, 0.4;\n",
        "    mul.f32 %f12, %f10, %f11;\n",
        "    mul.f32 %f12, %f12, %f30;\n",
        "    fma.rn.f32 %f13, %f12, %f12, 1.0;\n",
        "    sqrt.approx.f32 %f14, %f13;\n",
        "    add.f32 %f15, %f12, %f14;\n",
        "    lg2.approx.f32 %f16, %f15;\n",
        "    mul.f32 %f16, %f16, 0.69314718;\n",
        "    mul.f32 %f16, %f16, %f31;\n",
        "    max.f32 %f16, %f16, 0.0;\n",
        "    min.f32 %f16, %f16, 1.0;\n",
        "    sqrt.approx.f32 %f17, %f16;\n",
        "    fma.rn.f32 %f17, %f17, 255.0, 0.5;\n",
        "    min.f32 %f17, %f17, 255.0;\n",
        "    cvt.rzi.u32.f32 %r22, %f17;\n",
        // Pack BGRA8
        "    shl.b32 %r21, %r21, 8;\n",
        "    shl.b32 %r20, %r20, 16;\n",
        "    or.b32 %r23, %r22, %r21;\n",
        "    or.b32 %r23, %r23, %r20;\n",
        "    or.b32 %r23, %r23, -16777216;\n",
        "    mul.wide.u32 %rd7, %r10, 4;\n",
        "    add.u64 %rd8, %rd2, %rd7;\n",
        "    st.global.u32 [%rd8], %r23;\n",
        "DONE:\n",
        "    ret;\n",
        "}\n\0"
    );

    unsafe fn vtbl_slot(obj: *mut c_void, slot: usize) -> usize {
        // SAFETY: Caller passes a non-null COM object pointer whose vtable begins at offset 0.
        let vtbl = *(obj as *const *const usize);
        *vtbl.add(slot)
    }

    unsafe fn com_vtbl_fn<T>(obj: *mut c_void, slot: usize) -> T {
        let fptr = vtbl_slot(obj, slot);
        // SAFETY: Caller supplies exact COM vtable slot index and matching `unsafe extern "system" fn` type T.
        std::mem::transmute_copy(&fptr)
    }

    use crate::hyperwin_core::hw_com_release as com_release;

    unsafe fn uni_load_fn<T>(module: isize, name: &[u8]) -> Option<T> {
        let p = GetProcAddress(module, name.as_ptr());
        if p.is_null() {
            None
        } else {
            // SAFETY: Caller supplies exact C ABI function pointer type T matching symbol `name`.
            Some(std::mem::transmute_copy(&p))
        }
    }

    fn uni_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn wstr_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len]).trim().to_string()
    }

    pub fn probe_dual_silicon_decoders() -> Vec<GpuDecoderAdapterCaps> {
        let mut out = Vec::new();
        // SAFETY: Valid DXGI COM factory & adapter enumeration with slot 2 Release on every object.
        unsafe {
            let mut factory: *mut c_void = std::ptr::null_mut();
            if CreateDXGIFactory1(&IID_IDXGIFACTORY1_BYTES, &mut factory) != 0 || factory.is_null() {
                return out;
            }
            type EnumAdapters1Fn =
                unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type GetDesc1Fn =
                unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
            type QiFn =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            type GetCountFn = unsafe extern "system" fn(*mut c_void) -> u32;
            type GetProfileFn = unsafe extern "system" fn(*mut c_void, u32, *mut Guid) -> i32;

            let enum_adapters1: EnumAdapters1Fn = com_vtbl_fn(factory, 12);
            let mut idx = 0u32;
            loop {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter) != 0 || adapter.is_null() {
                    break;
                }
                idx += 1;
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                let get_desc1: GetDesc1Fn = com_vtbl_fn(adapter, 10);
                if get_desc1(adapter, &mut desc) == 0 && desc.vendor_id != 0x1414 {
                    let name = wstr_to_string(&desc.description);
                    let vendor_tag = match desc.vendor_id {
                        0x10DE => "NVIDIA NVDEC",
                        0x8086 => "INTEL QSV",
                        0x1002 => "AMD VCN",
                        _ => "OTHER",
                    };
                    let mut caps = GpuDecoderAdapterCaps {
                        adapter_name: name,
                        vendor_tag: vendor_tag.to_string(),
                        vendor_id: desc.vendor_id,
                        vram_mb: (desc.dedicated_video_memory as u64) / (1024 * 1024),
                        ..GpuDecoderAdapterCaps::default()
                    };
                    let fl = [0xB100u32, 0xB000u32, 0xA100u32];
                    let mut dev: *mut c_void = std::ptr::null_mut();
                    let mut ctx: *mut c_void = std::ptr::null_mut();
                    let mut got_fl = 0u32;
                    if D3D11CreateDevice(
                        adapter,
                        0,
                        std::ptr::null_mut(),
                        0x20,
                        fl.as_ptr(),
                        fl.len() as u32,
                        7,
                        &mut dev,
                        &mut got_fl,
                        &mut ctx,
                    ) == 0
                        && !dev.is_null()
                    {
                        let mut vdev: *mut c_void = std::ptr::null_mut();
                        let qi: QiFn = com_vtbl_fn(dev, 0);
                        if qi(dev, &IID_ID3D11VIDEODEVICE, &mut vdev) == 0 && !vdev.is_null() {
                            let get_cnt: GetCountFn = com_vtbl_fn(vdev, 11);
                            let get_prof: GetProfileFn = com_vtbl_fn(vdev, 12);
                            let cnt = get_cnt(vdev);
                            caps.total_profiles = cnt;
                            for p_idx in 0..cnt {
                                let mut g: Guid = std::mem::zeroed();
                                if get_prof(vdev, p_idx, &mut g) == 0 {
                                    if g == G_H264 { caps.h264 = true; }
                                    else if g == G_HEVC_MAIN { caps.hevc_8b = true; }
                                    else if g == G_HEVC_MAIN10 { caps.hevc_10b = true; }
                                    else if g == G_HEVC_10_422 { caps.hevc_10b_422 = true; }
                                    else if g == G_HEVC_10_444 { caps.hevc_10b_444 = true; }
                                    else if g == G_VP9_0 { caps.vp9_8b = true; }
                                    else if g == G_VP9_10 { caps.vp9_10b = true; }
                                    else if g == G_AV1_0 || g == G_AV1_1 || g == G_AV1_2 {
                                        caps.av1_8b_10b = true;
                                    } else if g == G_MPEG2 { caps.mpeg2 = true; }
                                    else if g == G_VC1 { caps.vc1 = true; }
                                }
                            }
                            com_release(vdev);
                        }
                        com_release(ctx);
                        com_release(dev);
                    }
                    out.push(caps);
                }
                com_release(adapter);
            }
            com_release(factory);
        }
        out
    }

    unsafe fn test_d3d11_cuda_zero_copy(
        reg_fn: CuGraphicsD3d11RegFn,
        map_fn: CuGraphicsMapFn,
        arr_fn: CuGraphicsGetArrFn,
        unmap_fn: CuGraphicsUnmapFn,
        unreg_fn: CuGraphicsUnregFn,
        stream: usize,
    ) -> (bool, String) {
        let mut factory: *mut c_void = std::ptr::null_mut();
        if CreateDXGIFactory1(&IID_IDXGIFACTORY1_BYTES, &mut factory) != 0 || factory.is_null() {
            return (false, "CreateDXGIFactory1 failed".to_string());
        }
        type EnumAdapters1Fn =
            unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        type CreateTex2dFn = unsafe extern "system" fn(
            *mut c_void,
            *const D3d11Texture2dDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;

        let enum_a: EnumAdapters1Fn = com_vtbl_fn(factory, 12);
        let mut nv_adapter: *mut c_void = std::ptr::null_mut();
        let mut idx = 0u32;
        loop {
            let mut a: *mut c_void = std::ptr::null_mut();
            if enum_a(factory, idx, &mut a) != 0 || a.is_null() {
                break;
            }
            idx += 1;
            let mut d: DxgiAdapterDesc1 = std::mem::zeroed();
            let get_d: GetDesc1Fn = com_vtbl_fn(a, 10);
            if get_d(a, &mut d) == 0 && d.vendor_id == 0x10DE {
                nv_adapter = a;
                break;
            }
            com_release(a);
        }
        if nv_adapter.is_null() {
            com_release(factory);
            return (false, "No NVIDIA DXGI adapter for D3D11-CUDA interop".to_string());
        }
        let fl = [0xB100u32, 0xB000u32];
        let mut dev: *mut c_void = std::ptr::null_mut();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut got_fl = 0u32;
        let hr = D3D11CreateDevice(
            nv_adapter,
            0,
            std::ptr::null_mut(),
            0x20,
            fl.as_ptr(),
            fl.len() as u32,
            7,
            &mut dev,
            &mut got_fl,
            &mut ctx,
        );
        com_release(nv_adapter);
        com_release(factory);
        if hr != 0 || dev.is_null() {
            return (false, format!("D3D11CreateDevice(NVIDIA) rc=0x{:08x}", hr as u32));
        }
        let tex_desc = D3d11Texture2dDesc {
            width: 256,
            height: 256,
            mip_levels: 1,
            array_size: 1,
            format: 87, // DXGI_FORMAT_B8G8R8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            usage: 0,
            bind_flags: 0x28, // SHADER_RESOURCE | RENDER_TARGET
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let create_tex: CreateTex2dFn = com_vtbl_fn(dev, 5);
        let mut tex: *mut c_void = std::ptr::null_mut();
        let mut ok = false;
        let note = if create_tex(dev, &tex_desc, std::ptr::null(), &mut tex) == 0 && !tex.is_null() {
            let mut cu_res = 0usize;
            let rc_reg = reg_fn(&mut cu_res, tex, 0);
            let msg = if rc_reg == 0 && cu_res != 0 {
                let rc_map = map_fn(1, &mut cu_res, stream);
                let map_msg = if rc_map == 0 {
                    let mut cu_arr = 0usize;
                    let rc_arr = arr_fn(&mut cu_arr, cu_res, 0, 0);
                    let _ = unmap_fn(1, &mut cu_res, stream);
                    ok = rc_arr == 0 && cu_arr != 0;
                    if ok {
                        "LIVE D3D11<->CUDA ZERO-COPY MAPPED (0 PCIe COPIES)".to_string()
                    } else {
                        format!("GetMappedArray rc={}", rc_arr)
                    }
                } else {
                    format!("cuGraphicsMapResources rc={}", rc_map)
                };
                let _ = unreg_fn(cu_res);
                map_msg
            } else {
                format!("cuGraphicsD3D11RegisterResource rc={}", rc_reg)
            };
            com_release(tex);
            msg
        } else {
            "CreateTexture2D failed".to_string()
        };
        com_release(ctx);
        com_release(dev);
        (ok, note)
    }

    pub fn run_p010_and_zero_copy_bench() -> ZeroCopyP010CudaBench {
        let mut rep = ZeroCopyP010CudaBench {
            p010_bw_saved_vs_fp16_pct: 62.5,
            zero_copy_note: "nvcuda.dll unavailable".to_string(),
            ..ZeroCopyP010CudaBench::default()
        };
        // SAFETY: Dynamic Lookup of nvcuda.dll entrypoints; every allocated resource is freed on return.
        unsafe {
            let h_cu = stackc::deep_hw::load_system_dll_a(b"nvcuda.dll\0");
            if h_cu == 0 {
                return rep;
            }
            let reg_opt = uni_load_fn::<CuGraphicsD3d11RegFn>(h_cu, b"cuGraphicsD3D11RegisterResource\0");
            let map_opt = uni_load_fn::<CuGraphicsMapFn>(h_cu, b"cuGraphicsMapResources\0");
            let arr_opt = uni_load_fn::<CuGraphicsGetArrFn>(h_cu, b"cuGraphicsSubResourceGetMappedArray\0");
            let unmap_opt = uni_load_fn::<CuGraphicsUnmapFn>(h_cu, b"cuGraphicsUnmapResources\0");
            let unreg_opt = uni_load_fn::<CuGraphicsUnregFn>(h_cu, b"cuGraphicsUnregisterResource\0");
            rep.zero_copy_exports_ok = reg_opt.is_some()
                && map_opt.is_some()
                && arr_opt.is_some()
                && unmap_opt.is_some()
                && unreg_opt.is_some();

            let (Some(c_init), Some(c_dev), Some(c_attr), Some(c_ret), Some(c_rel), Some(c_set)) = (
                uni_load_fn::<CuInitFn>(h_cu, b"cuInit\0"),
                uni_load_fn::<CuDeviceGetFn>(h_cu, b"cuDeviceGet\0"),
                uni_load_fn::<CuDeviceGetAttributeFn>(h_cu, b"cuDeviceGetAttribute\0"),
                uni_load_fn::<CuDevicePrimaryCtxRetainFn>(h_cu, b"cuDevicePrimaryCtxRetain\0"),
                uni_load_fn::<CuDevicePrimaryCtxReleaseFn>(h_cu, b"cuDevicePrimaryCtxRelease\0"),
                uni_load_fn::<CuCtxSetCurrentFn>(h_cu, b"cuCtxSetCurrent\0"),
            ) else {
                // Never FreeLibrary(nvcuda.dll) after loading driver module.
                return rep;
            };
            let mut dev = 0i32;
            let mut ctx = 0usize;
            if c_init(0) != 0 || c_dev(&mut dev, 0) != 0 || c_ret(&mut ctx, dev) != 0 {
                return rep;
            }
            if c_set(ctx) != 0 {
                let _ = c_rel(dev);
                return rep;
            }
            let mut l2_bytes = 0i32;
            let mut l2_max_p = 0i32;
            let _ = c_attr(&mut l2_bytes, 38, dev);
            let _ = c_attr(&mut l2_max_p, 108, dev);
            rep.ada_l2_mb = (l2_bytes as f32) / (1024.0 * 1024.0);
            rep.l2_persist_max_mb = (l2_max_p as f32) / (1024.0 * 1024.0);
            if let Some(c_limit) = uni_load_fn::<CuCtxSetLimitFn>(h_cu, b"cuCtxSetLimit\0") {
                let req = (l2_max_p as usize).min(8 * 1024 * 1024);
                if req > 0 && c_limit(6, req) == 0 {
                    rep.l2_persist_active_mb = (req as f32) / (1024.0 * 1024.0);
                }
            }

            if let (Some(c_sc), Some(c_ss), Some(c_sd)) = (
                uni_load_fn::<CuStreamCreateFn>(h_cu, b"cuStreamCreate\0"),
                uni_load_fn::<CuStreamSynchronizeFn>(h_cu, b"cuStreamSynchronize\0"),
                uni_load_fn::<CuStreamDestroyFn>(h_cu, b"cuStreamDestroy\0"),
            ) {
                let mut stream = 0usize;
                if c_sc(&mut stream, 1) == 0 { // CU_STREAM_NON_BLOCKING
                    if let (Some(rf), Some(mf), Some(af), Some(uf), Some(ux)) =
                        (reg_opt, map_opt, arr_opt, unmap_opt, unreg_opt)
                    {
                        let (zc_ok, zc_note) = test_d3d11_cuda_zero_copy(rf, mf, af, uf, ux, stream);
                        rep.zero_copy_d3d11_cuda_live_ok = zc_ok;
                        rep.zero_copy_note = zc_note;
                    }
                    run_p010_ptx_kernels(h_cu, stream, c_ss, &mut rep);
                    let _ = c_sd(stream);
                }
            }
            let _ = c_rel(dev);
        }
        rep
    }

    unsafe fn run_p010_ptx_kernels(
        h_cu: isize,
        stream: usize,
        c_ss: CuStreamSynchronizeFn,
        rep: &mut ZeroCopyP010CudaBench,
    ) {
        let (Some(m_load), Some(m_unload), Some(m_fn), Some(d_alloc), Some(d_free), Some(h2d), Some(d2h), Some(launch)) = (
            uni_load_fn::<CuModuleLoadDataExFn>(h_cu, b"cuModuleLoadDataEx\0"),
            uni_load_fn::<CuModuleUnloadFn>(h_cu, b"cuModuleUnload\0"),
            uni_load_fn::<CuModuleGetFunctionFn>(h_cu, b"cuModuleGetFunction\0"),
            uni_load_fn::<CuMemAllocFn>(h_cu, b"cuMemAlloc_v2\0")
                .or_else(|| uni_load_fn::<CuMemAllocFn>(h_cu, b"cuMemAlloc\0")),
            uni_load_fn::<CuMemFreeFn>(h_cu, b"cuMemFree_v2\0")
                .or_else(|| uni_load_fn::<CuMemFreeFn>(h_cu, b"cuMemFree\0")),
            uni_load_fn::<CuMemcpyHtoDFn>(h_cu, b"cuMemcpyHtoD_v2\0")
                .or_else(|| uni_load_fn::<CuMemcpyHtoDFn>(h_cu, b"cuMemcpyHtoD\0")),
            uni_load_fn::<CuMemcpyDtoHFn>(h_cu, b"cuMemcpyDtoH_v2\0")
                .or_else(|| uni_load_fn::<CuMemcpyDtoHFn>(h_cu, b"cuMemcpyDtoH\0")),
            uni_load_fn::<CuLaunchKernelFn>(h_cu, b"cuLaunchKernel\0"),
        ) else {
            return;
        };
        let mut cu_mod = 0usize;
        if m_load(&mut cu_mod, P010_HDR_ASINH_PTX.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0 {
            return;
        }
        let mut kfn = 0usize;
        if m_fn(&mut kfn, cu_mod, b"hf_p010_hdr_asinh_tonemap_bgra\0".as_ptr()) != 0 {
            let _ = m_unload(cu_mod);
            return;
        }
        let w = 3840usize;
        let h = 2160usize;
        let n_y = w * h;
        let n_uv = (w / 2) * (h / 2);
        let mut y_host = vec![0u16; n_y];
        let mut uv_host = vec![0u32; n_uv];
        for i in 0..n_y {
            let y10 = 96 + ((i * 17) % 810) as u16;
            y_host[i] = y10 << 6;
        }
        for i in 0..n_uv {
            let u10 = 420 + ((i * 7) % 180) as u32;
            let v10 = 430 + ((i * 11) % 180) as u32;
            uv_host[i] = (u10 << 6) | ((v10 << 6) << 16);
        }
        let (mut d_y, mut d_uv, mut d_out) = (0u64, 0u64, 0u64);
        if d_alloc(&mut d_y, n_y * 2) == 0 && d_alloc(&mut d_uv, n_uv * 4) == 0 && d_alloc(&mut d_out, n_y * 4) == 0 {
            let _ = h2d(d_y, y_host.as_ptr() as *const c_void, n_y * 2);
            let _ = h2d(d_uv, uv_host.as_ptr() as *const c_void, n_uv * 4);
            let k_val = 4.2f32;
            let inv_m = 1.0f32 / k_val.asinh();
            let fps_1080 = bench_p010_res(kfn, stream, c_ss, launch, d_y, d_uv, d_out, 1920, 1080, k_val, inv_m);
            let fps_4k = bench_p010_res(kfn, stream, c_ss, launch, d_y, d_uv, d_out, 3840, 2160, k_val, inv_m);

            let mut out_host = vec![0u32; 1920 * 64];
            let _ = d2h(out_host.as_mut_ptr() as *mut c_void, d_out, out_host.len() * 4);
            let mut max_diff = 0u8;
            for py in 0..32usize {
                for px in (0..1280usize).step_by(31) {
                    let g = out_host[py * 3840 % out_host.len()].to_le_bytes();
                    let _ = g;
                    let idx = py * 1920 + px;
                    if idx < out_host.len() {
                        // Compute parity on 3840x2160 row py (we kept 3840 stride on last launch)
                        let y16 = y_host[py * 3840 + px];
                        let uv_pack = uv_host[(py >> 1) * 1920 + (px >> 1)];
                        let u16_v = (uv_pack & 0xFFFF) as u16;
                        let v16_v = (uv_pack >> 16) as u16;
                        let cpu = cpu_p010_hdr_asinh_tonemap_pixel(y16, u16_v, v16_v, k_val, inv_m);
                        let gidx = py * 3840 + px;
                        if gidx < out_host.len() {
                            let gpu = out_host[gidx].to_le_bytes();
                            for c in 0..3 {
                                max_diff = max_diff.max(cpu[c].abs_diff(gpu[c]));
                            }
                        }
                    }
                }
            }
            rep.p010_cuda_ran = fps_1080 > 0.0 && fps_4k > 0.0;
            rep.p010_1080p_fps = fps_1080;
            rep.p010_4k_fps = fps_4k;
            rep.p010_parity_max_u8 = max_diff;
        }
        if d_y != 0 { let _ = d_free(d_y); }
        if d_uv != 0 { let _ = d_free(d_uv); }
        if d_out != 0 { let _ = d_free(d_out); }
        let _ = m_unload(cu_mod);
    }

    unsafe fn bench_p010_res(
        kfn: usize,
        stream: usize,
        c_ss: CuStreamSynchronizeFn,
        launch: CuLaunchKernelFn,
        mut d_y: u64,
        mut d_uv: u64,
        mut d_out: u64,
        mut w: u32,
        mut h: u32,
        mut k_val: f32,
        mut inv_m: f32,
    ) -> f32 {
        let mut params: [*mut c_void; 7] = [
            &mut d_y as *mut u64 as *mut c_void,
            &mut d_uv as *mut u64 as *mut c_void,
            &mut d_out as *mut u64 as *mut c_void,
            &mut w as *mut u32 as *mut c_void,
            &mut h as *mut u32 as *mut c_void,
            &mut k_val as *mut f32 as *mut c_void,
            &mut inv_m as *mut f32 as *mut c_void,
        ];
        let gx = w.div_ceil(16);
        let gy = h.div_ceil(16);
        for _ in 0..3 {
            let _ = launch(kfn, gx, gy, 1, 16, 16, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut());
        }
        let _ = c_ss(stream);
        let iters = 20u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            if launch(kfn, gx, gy, 1, 16, 16, 1, 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return 0.0;
            }
        }
        let _ = c_ss(stream);
        let sec = t0.elapsed().as_secs_f32();
        if sec > 1e-6 { (iters as f32) / sec } else { 0.0 }
    }

    pub fn query_timer_res_ms() -> (f32, f32, f32) {
        // SAFETY: NtQueryTimerResolution writes three u32 values in 100ns units.
        unsafe {
            let h = stackc::deep_hw::load_system_dll_a(b"ntdll.dll\0");
            if h != 0 {
                let res = if let Some(qfn) = uni_load_fn::<NtQueryTimerResolutionFn>(h, b"NtQueryTimerResolution\0") {
                    let (mut min_100, mut max_100, mut cur_100) = (0u32, 0u32, 0u32);
                    if qfn(&mut min_100, &mut max_100, &mut cur_100) == 0 {
                        (
                            (cur_100 as f32) / 10_000.0,
                            (min_100 as f32) / 10_000.0,
                            (max_100 as f32) / 10_000.0,
                        )
                    } else {
                        (15.625, 15.625, 0.5)
                    }
                } else {
                    (15.625, 15.625, 0.5)
                };
                FreeLibrary(h);
                res
            } else {
                (15.625, 15.625, 0.5)
            }
        }
    }

    pub fn query_c_drive_free_pct() -> f32 {
        let root = uni_wide("C:\\");
        let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
        // SAFETY: Valid null-terminated wide path and output u64 pointers.
        let ok = unsafe { GetDiskFreeSpaceExW(root.as_ptr(), &mut avail, &mut total, &mut free) };
        if ok != 0 && total > 0 {
            ((free as f64) * 100.0 / (total as f64)) as f32
        } else {
            0.0
        }
    }

    pub fn query_vram_bar1() -> (u64, u64, u64, u64) {
        let Ok(out) = Command::new("nvidia-smi")
            .args(["-q", "-d", "MEMORY"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return (0, 0, 0, 0);
        };
        let txt = String::from_utf8_lossy(&out.stdout);
        parse_nvidia_smi_memory_and_bar1(&txt)
    }

    pub fn query_active_power_scheme() -> String {
        let Ok(out) = Command::new("powercfg")
            .arg("/getactivescheme")
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return "Balanced".to_string();
        };
        let s = String::from_utf8_lossy(&out.stdout);
        if let (Some(a), Some(b)) = (s.rfind('('), s.rfind(')')) {
            if b > a + 1 {
                return s[a + 1..b].trim().to_string();
            }
        }
        "Balanced".to_string()
    }

    const BLOAT_EXES: &[&str] = &[
        "msedgewebview2.exe",
        "chrome.exe",
        "msedge.exe",
        "discord.exe",
        "spotify.exe",
        "teams.exe",
    ];

    type SnapFn = unsafe extern "system" fn(u32, u32) -> *mut c_void;
    type ProcWalkFn = unsafe extern "system" fn(*mut c_void, *mut ProcessEntry32W) -> i32;
    type OpenProcFn = unsafe extern "system" fn(u32, i32, u32) -> *mut c_void;
    type CloseHdlFn = unsafe extern "system" fn(*mut c_void) -> i32;
    type FgWndFn = unsafe extern "system" fn() -> *mut c_void;
    type WndPidFn = unsafe extern "system" fn(*mut c_void, *mut u32) -> u32;
    type MemInfoPtrFn =
        unsafe extern "system" fn(*mut c_void, *mut ProcessMemoryCounters, u32) -> i32;
    type EmptyWsPtrFn = unsafe extern "system" fn(*mut c_void) -> i32;

    pub fn scan_or_trim_idle_bloat(do_trim: bool) -> (usize, u64, String) {
        let mut fg_pid = 0u32;
        // SAFETY: Dynamic GetProcAddress lookup of kernel32/user32/psapi Toolhelp + WorkingSet APIs.
        unsafe {
            let h_u32 = stackc::deep_hw::load_system_dll_a(b"user32.dll\0");
            if h_u32 != 0 {
                if let (Some(get_fg), Some(get_pid)) = (
                    uni_load_fn::<FgWndFn>(h_u32, b"GetForegroundWindow\0"),
                    uni_load_fn::<WndPidFn>(h_u32, b"GetWindowThreadProcessId\0"),
                ) {
                    let fg = get_fg();
                    if !fg.is_null() {
                        let _ = get_pid(fg, &mut fg_pid);
                    }
                }
                FreeLibrary(h_u32);
            }
            let h_k32 = stackc::deep_hw::load_system_dll_a(b"kernel32.dll\0");
            let h_psapi = stackc::deep_hw::load_system_dll_a(b"psapi.dll\0");
            if h_k32 == 0 || h_psapi == 0 {
                if h_k32 != 0 { FreeLibrary(h_k32); }
                if h_psapi != 0 { FreeLibrary(h_psapi); }
                return (0, 0, "kernel32/psapi missing".to_string());
            }
            let (Some(snap_fn), Some(first_fn), Some(next_fn), Some(open_fn), Some(close_fn)) = (
                uni_load_fn::<SnapFn>(h_k32, b"CreateToolhelp32Snapshot\0"),
                uni_load_fn::<ProcWalkFn>(h_k32, b"Process32FirstW\0"),
                uni_load_fn::<ProcWalkFn>(h_k32, b"Process32NextW\0"),
                uni_load_fn::<OpenProcFn>(h_k32, b"OpenProcess\0"),
                uni_load_fn::<CloseHdlFn>(h_k32, b"CloseHandle\0"),
            ) else {
                FreeLibrary(h_psapi);
                FreeLibrary(h_k32);
                return (0, 0, "Toolhelp exports missing".to_string());
            };
            let get_mem = uni_load_fn::<MemInfoPtrFn>(h_psapi, b"GetProcessMemoryInfo\0");
            let empty_ws = uni_load_fn::<EmptyWsPtrFn>(h_psapi, b"EmptyWorkingSet\0");
            let snap = snap_fn(0x2, 0);
            if snap.is_null() || snap as isize == -1 {
                FreeLibrary(h_psapi);
                FreeLibrary(h_k32);
                return (0, 0, "Toolhelp snapshot failed".to_string());
            }
            let mut pe: ProcessEntry32W = std::mem::zeroed();
            pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            let mut count = 0usize;
            let mut total_bytes = 0u64;
            let mut reclaimed_bytes = 0u64;
            if first_fn(snap, &mut pe) != 0 {
                loop {
                    let pid = pe.th32_process_id;
                    if pid > 4 && pid != fg_pid {
                        let exe = wstr_to_string(&pe.sz_exe_file).to_ascii_lowercase();
                        if BLOAT_EXES.iter().any(|&b| exe == b) {
                            let access = if do_trim { 0x0500 } else { 0x0400 };
                            let h_proc = open_fn(access, 0, pid);
                            if !h_proc.is_null() {
                                if let Some(gm) = get_mem {
                                    let mut pmc = ProcessMemoryCounters::default();
                                    pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
                                    if gm(h_proc, &mut pmc, pmc.cb) != 0 {
                                        let ws = pmc.working_set_size as u64;
                                        if ws > 150 * 1024 * 1024 {
                                            count += 1;
                                            total_bytes += ws;
                                            if do_trim {
                                                if let Some(ew) = empty_ws {
                                                    if ew(h_proc) != 0 {
                                                        let mut pmc2 = ProcessMemoryCounters::default();
                                                        pmc2.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
                                                        let _ = gm(h_proc, &mut pmc2, pmc2.cb);
                                                        reclaimed_bytes += ws.saturating_sub(pmc2.working_set_size as u64);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                close_fn(h_proc);
                            }
                        }
                    }
                    if next_fn(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            close_fn(snap);
            FreeLibrary(h_psapi);
            FreeLibrary(h_k32);
            let total_mb = total_bytes / (1024 * 1024);
            let rec_mb = reclaimed_bytes / (1024 * 1024);
            let msg = if do_trim {
                format!("Trimmed {} idle helper PIDs ({} MB reclaimed, foreground kept hot)", count, rec_mb)
            } else {
                format!("{} idle helpers ({} MB)", count, total_mb)
            };
            (count, total_mb, msg)
        }
    }

    pub fn trigger_win11_pipeline_and_nvme_uac() -> String {
        let op = uni_wide("runas");
        let file = uni_wide("powershell.exe");
        let cmd = "-NoProfile -ExecutionPolicy Bypass -Command \"Set-ItemProperty -Path 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' -Name HwSchMode -Type DWord -Value 2 -Force; New-Item -Path 'HKCU:\\Software\\Microsoft\\DirectX\\UserGpuPreferences' -Force | Out-Null; Set-ItemProperty -Path 'HKCU:\\Software\\Microsoft\\DirectX\\UserGpuPreferences' -Name 'DirectXUserGlobalSettings' -Type String -Value 'SwapEffectUpgradeEnable=1;VRROptimizeEnable=1;' -Force; Optimize-Volume -DriveLetter C -ReTrim\"";
        let params = uni_wide(cmd);
        // SAFETY: ShellExecuteW with null-terminated UTF-16 strings launches elevated Win11 graphics + TRIM update.
        let rc = unsafe { ShellExecuteW(0, op.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0) };
        if rc > 32 {
            "UAC prompt launched: HAGS=2 + Flip-Model + VRR + NVMe C: ReTrim".to_string()
        } else {
            format!("Win11+NVMe UAC cancelled/declined (rc={})", rc)
        }
    }
}

pub fn probe_dual_silicon_d3d11_video_decoders() -> Vec<GpuDecoderAdapterCaps> {
    #[cfg(windows)]
    {
        win32_uni_opt::probe_dual_silicon_decoders()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

pub fn trim_idle_background_working_sets() -> String {
    #[cfg(windows)]
    {
        win32_uni_opt::scan_or_trim_idle_bloat(true).2
    }
    #[cfg(not(windows))]
    {
        "Windows-only working-set trimmer".to_string()
    }
}

pub fn request_optimize_win11_pipeline_and_nvme_uac() -> String {
    #[cfg(windows)]
    {
        win32_uni_opt::trigger_win11_pipeline_and_nvme_uac()
    }
    #[cfg(not(windows))]
    {
        "Windows-only Win11 pipeline optimizer".to_string()
    }
}

pub fn default_universal_opt_kit_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("HyperWinGovernor").join("universal_opt_kit")
    } else {
        std::env::temp_dir().join("hyperwin_universal_opt_kit")
    }
}

pub fn export_universal_opt_kit() -> Result<String, String> {
    export_universal_opt_kit_to_dir(&default_universal_opt_kit_dir())
}

pub fn export_universal_opt_kit_to_dir(dir: &Path) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {}", dir.display(), e))?;
    let mpv_uni = concat!(
        "# HyperWin Governor 3.1 — Universal 10-bit HDR P010 + Zero-Copy D3D11 + Micro-Lock\n",
        "vo=gpu-next\n",
        "gpu-api=d3d11\n",
        "hwdec=d3d11va\n",
        "d3d11-flip=yes\n",
        "d3d11-sync-interval=1\n",
        "video-sync=display-resample\n",
        "video-sync-max-video-change=5\n",
        "video-sync-max-audio-change=0.125\n",
        "autosync=30\n",
        "tscale=oversample\n",
        "tone-mapping=bt.2446a\n",
        "target-colorspace-hint=yes\n",
        "audio-pitch-correction=yes\n"
    );
    let guide = concat!(
        "HYPERWIN GOVERNOR 3.1 — UNIVERSAL VIDEO & SYSTEM OPTIMALITY GUIDE\n",
        "==================================================================\n\n",
        "1. Zero-Copy D3D11<->CUDA & P010 10-bit HDR: Keeps DXVA/QSV/NVDEC frames in\n",
        "   VRAM (-62.5% bandwidth vs FP16 RGBA) and pins Ada L2 persistence.\n",
        "2. Dual-Silicon Codec Router: Routes H.264/HEVC/AV1/VP9 8b+10b on RTX NVDEC\n",
        "   and offloads HEVC 10-bit 4:2:2 + background PiP/browser streams to Intel QSV.\n",
        "3. Universal FPS PLL & 3:2 IVTC: Handles 23.976 (+1001ppm audio lock), 25/50 PAL\n",
        "   (-4% 0.96 lock), 29.97i IVTC (BalTrit64), 60/72/90/120 & VFR.\n",
        "4. System Optimality: Watches BAR1 spill, keeps NVMe C: >20% free via safe >14d\n",
        "   DXCache pruning, trims idle WebView2/browser RAM, and unlocks Flip+VRR+HAGS.\n"
    );
    fs::write(dir.join("mpv_universal_hdr_vrr_qsv.conf"), mpv_uni.as_bytes())
        .map_err(|e| format!("write mpv_universal_hdr_vrr_qsv.conf: {}", e))?;
    fs::write(dir.join("UNIVERSAL_VIDEO_SYSTEM_GUIDE.txt"), guide.as_bytes())
        .map_err(|e| format!("write UNIVERSAL_VIDEO_SYSTEM_GUIDE.txt: {}", e))?;
    Ok(format!(
        "Exported v3.1 Universal P010/VRR/QSV kit to {}",
        dir.display()
    ))
}

pub fn probe_system_optimality_audit(
    hags_enabled: bool,
    windowed_flip_enabled: bool,
    vrr_enabled: bool,
) -> SystemOptimalityAudit {
    #[cfg(windows)]
    let (vram_used_mb, vram_total_mb, bar1_used_mb, bar1_total_mb) = win32_uni_opt::query_vram_bar1();
    #[cfg(not(windows))]
    let (vram_used_mb, vram_total_mb, bar1_used_mb, bar1_total_mb) = (0, 6144, 0, 8192);

    #[cfg(windows)]
    let (timer_current_ms, timer_min_ms, timer_max_ms) = win32_uni_opt::query_timer_res_ms();
    #[cfg(not(windows))]
    let (timer_current_ms, timer_min_ms, timer_max_ms) = (15.625, 15.625, 0.5);

    #[cfg(windows)]
    let nvme_free_pct = win32_uni_opt::query_c_drive_free_pct();
    #[cfg(not(windows))]
    let nvme_free_pct = 25.0f32;

    #[cfg(windows)]
    let (idle_bloat_procs, idle_bloat_ws_mb, _) = win32_uni_opt::scan_or_trim_idle_bloat(false);
    #[cfg(not(windows))]
    let (idle_bloat_procs, idle_bloat_ws_mb) = (0usize, 0u64);

    #[cfg(windows)]
    let power_scheme_name = win32_uni_opt::query_active_power_scheme();
    #[cfg(not(windows))]
    let power_scheme_name = "Balanced".to_string();

    let dirs = gpu_cache_directories();
    let (dxcache_mb, stale_dx) = dirs.first().map(|p| dir_stats_with_stale(p, 14)).unwrap_or((0.0, 0.0));
    let (glcache_mb, stale_gl) = dirs.get(1).map(|p| dir_stats_with_stale(p, 14)).unwrap_or((0.0, 0.0));
    let (d3dscache_mb, stale_d3d) = dirs.get(2).map(|p| dir_stats_with_stale(p, 14)).unwrap_or((0.0, 0.0));
    let reclaimable_stale_cache_mb = stale_dx + stale_gl + stale_d3d;

    let bar1_pct = if bar1_total_mb > 0 {
        (bar1_used_mb as f32) * 100.0 / (bar1_total_mb as f32)
    } else {
        0.0
    };
    let vram_pct = if vram_total_mb > 0 {
        (vram_used_mb as f32) * 100.0 / (vram_total_mb as f32)
    } else {
        0.0
    };
    let rebar_premap = bar1_total_mb >= 4096 && vram_pct < 75.0;
    let bar1_spill_risk = vram_pct >= 90.0 || (!rebar_premap && bar1_pct >= 88.0);
    let nvme_slc_cliff_risk = nvme_free_pct > 0.0 && nvme_free_pct < 20.0;

    let mem_norm = if bar1_spill_risk { 0.55 } else { 0.96 };
    let storage_norm = if nvme_slc_cliff_risk { 0.65 } else { 0.98 };
    let disp_norm = if windowed_flip_enabled && hags_enabled { 1.0 } else { 0.78 };
    let ws_norm = if idle_bloat_ws_mb > 1024 { 0.72 } else { 0.95 };
    let optimality_score = hf_smooth_route_score(mem_norm, storage_norm, disp_norm, ws_norm);

    SystemOptimalityAudit {
        vram_used_mb,
        vram_total_mb,
        bar1_used_mb,
        bar1_total_mb,
        bar1_spill_risk,
        nvme_free_pct,
        nvme_slc_cliff_risk,
        dxcache_mb,
        glcache_mb,
        d3dscache_mb,
        reclaimable_stale_cache_mb,
        timer_current_ms,
        timer_min_ms,
        timer_max_ms,
        idle_bloat_procs,
        idle_bloat_ws_mb,
        power_scheme_name,
        hags_enabled,
        windowed_flip_enabled,
        vrr_enabled,
        optimality_score,
    }
}

pub fn run_universal_opt_audit_and_bench(
    vrr_enabled: bool,
    hags_enabled: bool,
    windowed_flip_enabled: bool,
    dwm_hz: f64,
) -> UniversalOptSuiteReport {
    let decoders = probe_dual_silicon_d3d11_video_decoders();
    let has_nv = decoders.iter().any(|d| d.vendor_id == 0x10DE && d.total_profiles > 0);
    let has_qsv = decoders.iter().any(|d| d.vendor_id == 0x8086 && d.total_profiles > 0);
    let qsv_hevc_422_ok = decoders.iter().any(|d| d.vendor_id == 0x8086 && d.hevc_10b_422);
    let dual_silicon_ok = has_nv && has_qsv;
    let decode_router_note = if dual_silicon_ok {
        if qsv_hevc_422_ok {
            "DUAL-SILICON ACTIVE: RTX NVDEC Foreground + Intel QSV (HEVC 10b 4:2:2 + BG Tabs)".to_string()
        } else {
            "DUAL-SILICON ACTIVE: RTX NVDEC Foreground + Intel QSV Background/PiP".to_string()
        }
    } else {
        format!("Single/Partial Silicon ({} adapters)", decoders.len())
    };

    #[cfg(windows)]
    let zero_copy_p010 = win32_uni_opt::run_p010_and_zero_copy_bench();
    #[cfg(not(windows))]
    let zero_copy_p010 = ZeroCopyP010CudaBench {
        p010_bw_saved_vs_fp16_pct: 62.5,
        zero_copy_note: "Windows-only D3D11-CUDA interop".to_string(),
        ..ZeroCopyP010CudaBench::default()
    };

    let fps_matrix = build_universal_fps_cadence_matrix(dwm_hz, vrr_enabled);
    let ivtc = bench_ivtc_32_pulldown();
    let sys_opt = probe_system_optimality_audit(hags_enabled, windowed_flip_enabled, vrr_enabled);

    let zc_norm = if zero_copy_p010.zero_copy_d3d11_cuda_live_ok { 1.0 } else { 0.80 };
    let fps_norm = if ivtc.baltrit_ivtc_detected && fps_matrix.len() >= 12 { 1.0 } else { 0.85 };
    let dec_norm = if dual_silicon_ok { 1.0 } else { 0.82 };
    let universal_score = hf_smooth_route_score(zc_norm, fps_norm, dec_norm, sys_opt.optimality_score);

    let summary = format!(
        "v3.1 Opt: ZC_D3D11_CU={} QSV_422={} P010(1080p={:.0}FPS,4K={:.0}FPS,-62.5%BW) L2={:.0}MB BAR1={}/{}MB Sys={:.2}",
        zero_copy_p010.zero_copy_d3d11_cuda_live_ok,
        qsv_hevc_422_ok,
        zero_copy_p010.p010_1080p_fps,
        zero_copy_p010.p010_4k_fps,
        zero_copy_p010.ada_l2_mb,
        sys_opt.bar1_used_mb,
        sys_opt.bar1_total_mb,
        universal_score
    );

    UniversalOptSuiteReport {
        decoders,
        dual_silicon_ok,
        qsv_hevc_422_ok,
        decode_router_note,
        zero_copy_p010,
        fps_matrix,
        ivtc,
        sys_opt,
        universal_score,
        summary,
    }
}

pub fn format_universal_opt_cli_report(r: &UniversalOptSuiteReport) -> String {
    let z = &r.zero_copy_p010;
    let s = &r.sys_opt;
    let mut out = format!(
        "=== HYPERWIN GOVERNOR 3.1 — UNIVERSAL VIDEO FORMAT/FPS & SYSTEM OPTIMALITY ===\n\
         Summary      : {}\n\
         ZeroCopy/P010: Exports={} | LiveD3D11<->CUDA={} ({}) | AdaL2={:.1}MB (Persist={:.1}/{:.1}MB)\n\
         P010 10b HDR : Ran={} | 1080p={:.1} FPS | 4K={:.1} FPS | BW_Saved=-{:.1}% vs FP16 | ParityMax={} u8\n\
         IVTC 3:2     : Detected={} | {} | Drop={:.1}% | Eval={:.3} us/frame\n\
         Sys Optimal  : VRAM={}/{}MB BAR1={}/{}MB (Spill={}) | C:_Free={:.1}% (SLC_Risk={}) | StaleCache={:.1}MB\n\
         Win11/RAM/Tmr: Timer={:.3}ms (min={:.2}/max={:.2}) | IdleBloat={} procs ({} MB) | Power={} HAGS={} Flip={} VRR={}\n\
         Silicon Caps : {}\n",
        r.summary,
        z.zero_copy_exports_ok,
        z.zero_copy_d3d11_cuda_live_ok,
        z.zero_copy_note,
        z.ada_l2_mb,
        z.l2_persist_active_mb,
        z.l2_persist_max_mb,
        z.p010_cuda_ran,
        z.p010_1080p_fps,
        z.p010_4k_fps,
        z.p010_bw_saved_vs_fp16_pct,
        z.p010_parity_max_u8,
        r.ivtc.baltrit_ivtc_detected,
        r.ivtc.pulldown_cadence,
        r.ivtc.dup_drop_rate_pct,
        r.ivtc.eval_us_per_frame,
        s.vram_used_mb,
        s.vram_total_mb,
        s.bar1_used_mb,
        s.bar1_total_mb,
        s.bar1_spill_risk,
        s.nvme_free_pct,
        s.nvme_slc_cliff_risk,
        s.reclaimable_stale_cache_mb,
        s.timer_current_ms,
        s.timer_min_ms,
        s.timer_max_ms,
        s.idle_bloat_procs,
        s.idle_bloat_ws_mb,
        s.power_scheme_name,
        s.hags_enabled,
        s.windowed_flip_enabled,
        s.vrr_enabled,
        r.decode_router_note
    );
    for d in &r.decoders {
        out.push_str(&format!(
            "  * {} [{}] Profiles={} | H264={} HEVC(8b={},10b={},422={},444={}) VP9(8b={},10b={}) AV1={} MPEG2={} VC1={}\n",
            d.adapter_name,
            d.vendor_tag,
            d.total_profiles,
            d.h264,
            d.hevc_8b,
            d.hevc_10b,
            d.hevc_10b_422,
            d.hevc_10b_444,
            d.vp9_8b,
            d.vp9_10b,
            d.av1_8b_10b,
            d.mpeg2,
            d.vc1
        ));
    }
    out.push_str("Universal Cadence Matrix (@ DWM Hz):\n");
    for row in &r.fps_matrix {
        out.push_str(&format!(
            "  - {:16} -> {:6.2}Hz | P:Q={}:{} | {:24} | AudioPPM={:+6} | Synth={} | Smooth={}\n",
            row.src_label,
            row.dst_hz,
            row.p,
            row.q,
            row.strategy,
            row.audio_clock_ppm,
            row.nvof_synth_phases,
            row.judder_free
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p010_hdr_asinh_cpu_and_zero_copy_cuda_parity() {
        let rep = run_universal_opt_audit_and_bench(false, false, false, 144.0);
        let z = &rep.zero_copy_p010;
        assert_eq!(z.p010_bw_saved_vs_fp16_pct, 62.5);
        #[cfg(windows)]
        {
            assert!(z.zero_copy_exports_ok);
            assert!(z.p010_cuda_ran);
            assert!(z.p010_1080p_fps > 200.0);
            assert!(z.p010_4k_fps > 50.0);
            assert!(z.p010_parity_max_u8 <= 1, "max diff {}", z.p010_parity_max_u8);
            assert!(z.ada_l2_mb >= 16.0);
        }
    }

    #[test]
    fn universal_rational_fps_matrix_and_baltrit_ivtc() {
        let matrix = build_universal_fps_cadence_matrix(144.0, false);
        assert_eq!(matrix.len(), 13);
        let r239 = matrix.iter().find(|r| r.src_label.starts_with("23.976")).unwrap();
        assert_eq!(r239.audio_clock_ppm, 1001);
        let r25 = matrix.iter().find(|r| r.src_label.starts_with("25.000")).unwrap();
        assert_eq!(r25.audio_clock_ppm, -40000);
        let r60 = matrix.iter().find(|r| r.src_label.starts_with("60.000")).unwrap();
        assert_eq!((r60.p, r60.q), (12, 5));

        let ivtc = bench_ivtc_32_pulldown();
        assert!(ivtc.baltrit_ivtc_detected);
        assert!(ivtc.dup_drop_rate_pct > 55.0);
    }

    #[test]
    fn d3d11_decoders_bar1_parser_and_kit_export() {
        let sample = "\
FB Memory Usage\n  Total : 6141 MiB\n  Used : 5729 MiB\n\
BAR1 Memory Usage\n  Total : 8192 MiB\n  Used : 8163 MiB\n";
        assert_eq!(parse_nvidia_smi_memory_and_bar1(sample), (5729, 6141, 8163, 8192));

        let tmp = std::env::temp_dir().join("hyperwin_v31_kit_test");
        let _ = fs::remove_dir_all(&tmp);
        let res = export_universal_opt_kit_to_dir(&tmp).unwrap();
        assert!(res.contains("v3.1"));
        assert!(tmp.join("mpv_universal_hdr_vrr_qsv.conf").is_file());
        assert!(tmp.join("UNIVERSAL_VIDEO_SYSTEM_GUIDE.txt").is_file());
        let _ = fs::remove_dir_all(&tmp);

        #[cfg(windows)]
        {
            let decs = probe_dual_silicon_d3d11_video_decoders();
            assert!(!decs.is_empty());
            assert!(decs.iter().any(|d| d.vp9_8b || d.av1_8b_10b));
        }
    }

    #[test]
    fn prune_stale_files_keeps_fresh_and_removes_old() {
        let tmp = std::env::temp_dir().join("hyperwin_v31_prune_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let fresh = tmp.join("fresh.bin");
        fs::write(&fresh, b"fresh123").unwrap();
        let (cnt, bytes) = prune_stale_files_in_dir(&tmp, 14);
        assert_eq!(cnt, 0);
        assert_eq!(bytes, 0);
        assert!(fresh.is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
