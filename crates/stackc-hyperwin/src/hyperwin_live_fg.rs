//! HyperWin Governor 2.8 — Optimus-Safe DXGI Desktop Duplication (`IDXGIFactory6` MINIMUM_POWER),
//! Automatic `GdiRoiCapturer` Fallback (`GetDC(0)` + `BitBlt`), `BalTrit64` Cadence Deduplicator,
//! Fractional PLL Pacing, `WDA_EXCLUDEFROMCAPTURE` Overlay (`Ctrl+Alt+F`) & Admin HAGS Unlocker.
//!
//! Pure Rust `std` + Win32 / COM (`dxgi.dll`, `d3d11.dll`, `dwmapi.dll`, `user32.dll`, `gdi32.dll`,
//! `shell32.dll`) FFI only. Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::SqrtRlsLinUcb;
use stackc::hf_fg_ultra::solve_fg_tropical_half_period_pacing;
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use crate::hyperwin_nv12_cadence::s3_glome_blend_weight;
use crate::hyperwin_nvof_fg::{
    nvof_advance_bidir_dev_bgra_1080p, nvof_advance_bidir_frame_1080p,
    nvof_get_bidir_resident_ptrs_1080p, nvof_prepare_bidir_pair_1080p,
    nvof_synthesize_bgra_1080p_roi, nvof_synthesize_only_warp_1080p, nvof_warp_bidir_v5_1080p,
};
use crate::hyperwin_portrait_fast::detect_portrait_video_roi_baltrit64;
pub use crate::hyperwin_video_sync::probe_dwm_vblank_timing;

#[derive(Clone, Debug, Default)]
pub struct DxgiDupAudit {
    pub ok: bool,
    pub wgc_shared_ok: bool,
    pub d3d11_cuda_zerocopy_ok: bool,
    pub d3d11_cuda_note: String,
    pub adapter_name: String,
    pub capture_backend: String,
    pub width: u32,
    pub height: u32,
    pub note: String,
}

/// Fast BGRA bilinear resizer enabling any-resolution live FrameGen (1080p / 1440p / 4K).
/// Uses an exact `copy_from_slice` fast path when `(sw, sh) == (dw, dh)`.
pub fn resize_bgra_bilinear(
    src: &[u8],
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dw: usize,
    dh: usize,
) {
    let s_need = sw.saturating_mul(sh).saturating_mul(4);
    let d_need = dw.saturating_mul(dh).saturating_mul(4);
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < s_need || dst.len() < d_need {
        return;
    }
    if sw == dw && sh == dh {
        dst[..d_need].copy_from_slice(&src[..s_need]);
        return;
    }
    let sx_scale = (sw as f32) / (dw as f32);
    let sy_scale = (sh as f32) / (dh as f32);
    let sw_m1 = sw - 1;
    let sh_m1 = sh - 1;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, sh_m1 as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh_m1);
        let wy = fy - (y0 as f32);
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, sw_m1 as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw_m1);
            let wx = fx - (x0 as f32);
            let i00 = (row0 + x0) * 4;
            let i10 = (row0 + x1) * 4;
            let i01 = (row1 + x0) * 4;
            let i11 = (row1 + x1) * 4;
            let out = dst_row + dx * 4;
            for ch in 0..3 {
                let top = src[i00 + ch] as f32 + (src[i10 + ch] as f32 - src[i00 + ch] as f32) * wx;
                let bot = src[i01 + ch] as f32 + (src[i11 + ch] as f32 - src[i01 + ch] as f32) * wx;
                dst[out + ch] = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
            }
            dst[out + 3] = 255;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LiveFrameGenStats {
    pub running: bool,
    pub dxgi_dup_ok: bool,
    pub target_mult: u32,
    pub unique_src_fps_x10: u32,
    pub output_fps_x10: u32,
    pub last_ofa_us: u32,
    pub last_warp_us: u32,
    pub cut_fallbacks: u64,
    pub status_note: String,
}

#[derive(Default)]
struct SharedLiveFgCounters {
    running: AtomicBool,
    dxgi_ok: AtomicBool,
    stop_flag: AtomicBool,
    target_mult: AtomicU32,
    src_fps_x10: AtomicU32,
    out_fps_x10: AtomicU32,
    last_ofa_us: AtomicU32,
    last_warp_us: AtomicU32,
    cut_fallbacks: AtomicU64,
    audio_delay_ms: AtomicU32,
    tsr_s3_enhance: AtomicBool,
}

/// Bounded FIFO video-delay ring buffer enabling Bluetooth A2DP lip-sync on any windowed/browser stream.
pub struct AvDelayRingBuffer {
    frames: Vec<Vec<u8>>,
    head: usize,
    count: usize,
    delay_frames: usize,
    frame_bytes: usize,
}

impl AvDelayRingBuffer {
    pub fn new(frame_bytes: usize, delay_frames: usize) -> Self {
        let cap = delay_frames.min(32);
        Self {
            frames: Vec::with_capacity(cap),
            head: 0,
            count: 0,
            delay_frames: cap,
            frame_bytes,
        }
    }

    pub fn delay_frames(&self) -> usize {
        self.delay_frames
    }

    pub fn set_delay_ms(&mut self, delay_ms: u32, vblank_ms: f64) {
        let vb = if vblank_ms.is_finite() && vblank_ms >= 2.0 {
            vblank_ms
        } else {
            16.6667
        };
        let target = ((delay_ms as f64) / vb).round().clamp(0.0, 32.0) as usize;
        if target != self.delay_frames {
            self.delay_frames = target;
            self.frames.clear();
            self.head = 0;
            self.count = 0;
        }
    }

    /// Pushes `incoming` and writes the delayed frame into `out`.
    /// Returns `true` when `out` received a ready frame (`false` while priming buffer).
    pub fn push_and_pop(&mut self, incoming: &[u8], out: &mut [u8]) -> bool {
        if incoming.len() < self.frame_bytes || out.len() < self.frame_bytes {
            return false;
        }
        if self.delay_frames == 0 {
            out[..self.frame_bytes].copy_from_slice(&incoming[..self.frame_bytes]);
            return true;
        }
        let ring_cap = self.delay_frames;
        if self.frames.len() < ring_cap {
            self.frames.push(incoming[..self.frame_bytes].to_vec());
            self.count += 1;
            return false;
        }
        out[..self.frame_bytes].copy_from_slice(&self.frames[self.head][..self.frame_bytes]);
        self.frames[self.head][..self.frame_bytes].copy_from_slice(&incoming[..self.frame_bytes]);
        self.head = (self.head + 1) % ring_cap;
        true
    }
}

pub struct LiveFrameGenHandle {
    counters: Arc<SharedLiveFgCounters>,
    worker: Option<JoinHandle<()>>,
    note: String,
}

impl Drop for LiveFrameGenHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

impl LiveFrameGenHandle {
    pub fn start(target_mult: u32) -> Result<Self, String> {
        Self::start_on_display(target_mult, None, 0)
    }

    /// Starts live Ada OFA frame generation pinned to an optional target monitor (e.g. `\\.\DISPLAY2`)
    /// with a Bluetooth A2DP video-delay ring buffer (`audio_delay_ms`).
    pub fn start_on_display(
        target_mult: u32,
        target_display: Option<String>,
        audio_delay_ms: u32,
    ) -> Result<Self, String> {
        let audit = probe_dxgi_dup_readiness();
        let mult = target_mult.clamp(2, 6);
        let counters = Arc::new(SharedLiveFgCounters {
            running: AtomicBool::new(true),
            dxgi_ok: AtomicBool::new(audit.ok),
            stop_flag: AtomicBool::new(false),
            target_mult: AtomicU32::new(mult),
            src_fps_x10: AtomicU32::new(0),
            out_fps_x10: AtomicU32::new(0),
            last_ofa_us: AtomicU32::new(0),
            last_warp_us: AtomicU32::new(0),
            cut_fallbacks: AtomicU64::new(0),
            audio_delay_ms: AtomicU32::new(audio_delay_ms.min(500)),
            tsr_s3_enhance: AtomicBool::new(false),
        });
        let c_worker = Arc::clone(&counters);
        let disp_label = target_display.clone().unwrap_or_else(|| "primary".to_string());
        let handle = thread::Builder::new()
            .name("hyperwin_live_fg".to_string())
            .spawn(move || {
                #[cfg(windows)]
                win32_live_fg::run_live_fg_loop_for(c_worker, mult, target_display.as_deref());
                #[cfg(not(windows))]
                {
                    let _ = target_display;
                    c_worker.running.store(false, Ordering::SeqCst);
                }
            })
            .map_err(|e| format!("spawn live fg thread: {}", e))?;

        let note = if audit.ok {
            format!(
                "Live Ada OFA FG ({}x, {}ms BT delay) on {} [{}] | Hotkey Ctrl+Alt+F stops",
                mult, audio_delay_ms, audit.adapter_name, disp_label
            )
        } else {
            format!("Live FG thread armed ({}) | Hotkey Ctrl+Alt+F stops", audit.note)
        };
        Ok(Self {
            counters,
            worker: Some(handle),
            note,
        })
    }

    pub fn set_audio_delay_ms(&self, delay_ms: u32) {
        self.counters
            .audio_delay_ms
            .store(delay_ms.min(500), Ordering::Relaxed);
    }

    pub fn set_tsr_s3_enhance(&self, enabled: bool) {
        self.counters.tsr_s3_enhance.store(enabled, Ordering::Relaxed);
    }

    pub fn is_running(&self) -> bool {
        self.counters.running.load(Ordering::Relaxed)
    }

    pub fn stop(&mut self) {
        self.counters.stop_flag.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.counters.running.store(false, Ordering::SeqCst);
    }

    pub fn stats_snapshot(&self) -> LiveFrameGenStats {
        LiveFrameGenStats {
            running: self.counters.running.load(Ordering::Relaxed),
            dxgi_dup_ok: self.counters.dxgi_ok.load(Ordering::Relaxed),
            target_mult: self.counters.target_mult.load(Ordering::Relaxed),
            unique_src_fps_x10: self.counters.src_fps_x10.load(Ordering::Relaxed),
            output_fps_x10: self.counters.out_fps_x10.load(Ordering::Relaxed),
            last_ofa_us: self.counters.last_ofa_us.load(Ordering::Relaxed),
            last_warp_us: self.counters.last_warp_us.load(Ordering::Relaxed),
            cut_fallbacks: self.counters.cut_fallbacks.load(Ordering::Relaxed),
            status_note: self.note.clone(),
        }
    }
}

/// Closed-loop VBlank & source-period pacer backed by `Tropical Min-Plus` half-period DAG
/// scheduling and Bierman-Thornton `UDU^T` (`SqrtRlsLinUcb<8>`) overhead adaptation.
#[derive(Clone, Debug)]
pub struct LiveFgSyncPacer {
    pub dwm_hz: f64,
    pub vblank_ms: f64,
    pub src_period_ms: f64,
    pub overhead_ms: f64,
    pub initialized: bool,
    pub anchor_presented: bool,
    pub tropical_half_period_ms: f64,
    pub tropical_jitter_drop_pct: f32,
    pub udut_pred_work_ms: f64,
    pub udut_steps: u64,
    udut_rls: SqrtRlsLinUcb<8>,
}

impl LiveFgSyncPacer {
    pub fn new(dwm_hz: f64) -> Self {
        let hz = if dwm_hz.is_finite() && (24.0..=480.0).contains(&dwm_hz) {
            dwm_hz
        } else {
            60.0
        };
        let vb = 1000.0 / hz;
        let tp = solve_fg_tropical_half_period_pacing(30.0, hz.round().clamp(24.0, 480.0) as u32, 3.0);
        Self {
            dwm_hz: hz,
            vblank_ms: vb,
            src_period_ms: 33.333,
            overhead_ms: 3.0,
            initialized: false,
            anchor_presented: false,
            tropical_half_period_ms: tp.half_period_ms as f64,
            tropical_jitter_drop_pct: tp.jitter_drop_pct,
            udut_pred_work_ms: 3.0,
            udut_steps: 0,
            udut_rls: SqrtRlsLinUcb::<8>::new([1.2, 0.5, 0.25, 0.85, 0.15, 0.1, 0.1, 0.1], 0.08, 0.25, 0.96),
        }
    }

    pub fn snap_canonical_period_ms(raw_ms: f64) -> f64 {
        let clamped = raw_ms.clamp(8.0, 100.0);
        const CANON_PERIODS: [f64; 9] = [
            1000.0 / 60.0,
            1001.0 / 60.0,
            1000.0 / 50.0,
            1000.0 / 48.0,
            1000.0 / 30.0,
            1001.0 / 30.0,
            1000.0 / 25.0,
            1000.0 / 24.0,
            1001.0 / 24.0,
        ];
        let mut best_c = clamped;
        let mut best_rel = f64::MAX;
        for c in CANON_PERIODS {
            let rel = (clamped - c).abs() / c;
            if rel < best_rel {
                best_rel = rel;
                best_c = c;
            }
        }
        if best_rel <= 0.025 {
            0.65 * clamped + 0.35 * best_c
        } else {
            clamped
        }
    }

    pub fn observe_source_interval(&mut self, dt_ms: f64, work_ms: f64) {
        if dt_ms.is_finite() && (7.0..=120.0).contains(&dt_ms) {
            let snapped = Self::snap_canonical_period_ms(dt_ms);
            if !self.initialized {
                self.src_period_ms = snapped;
                self.initialized = true;
            } else {
                self.src_period_ms = (self.src_period_ms * 0.75 + snapped * 0.25).clamp(8.0, 100.0);
            }
        }
        if work_ms.is_finite() && work_ms >= 0.0 {
            let w_clamped = work_ms.clamp(1.0, 25.0);
            let dt_err = if dt_ms.is_finite() { (dt_ms - self.src_period_ms).abs() } else { 0.0 };
            let feat = [
                1.0,
                (self.src_period_ms / 40.0).clamp(0.1, 3.0),
                (self.vblank_ms / 16.667).clamp(0.1, 3.0),
                (self.overhead_ms / 10.0).clamp(0.1, 3.0),
                (dt_err / 10.0).clamp(0.0, 3.0),
                0.5,
                0.5,
                1.0,
            ];
            let (_pred, _std, ucb) = self.udut_rls.predict_with_ucb(&feat, 0.12);
            let _ = self.udut_rls.update_bierman(&feat, w_clamped);
            self.udut_pred_work_ms = ucb.clamp(1.0, 25.0);
            self.udut_steps = self.udut_steps.saturating_add(1);
            self.overhead_ms = (self.overhead_ms * 0.70 + w_clamped * 0.30).clamp(1.0, 25.0);
        }
        let tp = solve_fg_tropical_half_period_pacing(
            (1000.0 / self.src_period_ms.max(8.0)) as f32,
            self.dwm_hz.round().clamp(24.0, 480.0) as u32,
            self.overhead_ms as f32,
        );
        self.tropical_half_period_ms = tp.half_period_ms as f64;
        self.tropical_jitter_drop_pct = tp.jitter_drop_pct;
    }

    pub fn recommended_ofa_perf_tier(&self) -> &'static str {
        let budget = self.deadline_budget_ms();
        if self.udut_pred_work_ms > budget * 0.85 {
            "FAST"
        } else if self.udut_pred_work_ms > budget * 0.45 {
            "MEDIUM"
        } else {
            "SLOW"
        }
    }

    pub fn canonical_src_rational(&self) -> (u32, u32) {
        const RATES: [(u32, u32); 11] = [
            (24_000, 1001),
            (24, 1),
            (25, 1),
            (30_000, 1001),
            (30, 1),
            (48, 1),
            (50, 1),
            (60_000, 1001),
            (60, 1),
            (72, 1),
            (120, 1),
        ];
        let est_fps = 1000.0 / self.src_period_ms.clamp(8.0, 100.0);
        let mut best = (30u32, 1u32);
        let mut best_err = f64::MAX;
        for (n, d) in RATES {
            let f = n as f64 / d as f64;
            let err = (est_fps - f).abs() / f;
            if err < best_err {
                best_err = err;
                best = (n, d);
            }
        }
        best
    }

    pub fn plan_subframe_phases(&self, target_mult: u32, is_cut: bool) -> Vec<(u32, f32)> {
        if is_cut || target_mult <= 1 {
            return vec![(1, 1.0)];
        }
        let slots = (self.src_period_ms / self.vblank_ms).round().clamp(1.0, 6.0) as u32;
        let steps = target_mult.clamp(1, 6).min(slots).max(1);
        let mut out = Vec::with_capacity(steps as usize);
        let mut prev_slot = 0u32;
        for k in 1..=steps {
            let max_slot = slots.saturating_sub(steps - k);
            let target_slot = ((k * slots + steps / 2) / steps)
                .max(prev_slot + 1)
                .min(max_slot);
            let wait = target_slot.saturating_sub(prev_slot).max(1);
            prev_slot = target_slot;
            let t = if k == steps {
                1.0
            } else {
                s3_glome_blend_weight((k as f32) / (steps as f32))
            };
            out.push((wait, t));
        }
        out
    }

    pub fn deadline_budget_ms(&self) -> f64 {
        (self.src_period_ms - self.overhead_ms - 1.5).max(self.vblank_ms * 0.5)
    }
}

/// Samples 64 strided luma locations inside `roi` (or full frame if `None`) into fixed
/// stack buffers and classifies `(is_unique_frame, is_scene_cut)` via 1-cycle `BalTrit64`.
pub fn lfg_detect_unique_and_cut_roi(
    prev_bgra: &[u8],
    curr_bgra: &[u8],
    w: usize,
    h: usize,
    roi: Option<(u32, u32, u32, u32)>,
) -> (bool, bool) {
    let need = w.saturating_mul(h).saturating_mul(4);
    if w < 16 || h < 16 || prev_bgra.len() < need || curr_bgra.len() < need {
        return (false, false);
    }
    let (rx, ry, rw, rh) = match roi {
        Some((x, y, rw0, rh0)) => {
            let cx = (x as usize).min(w.saturating_sub(16));
            let cy = (y as usize).min(h.saturating_sub(16));
            let cw = (rw0 as usize).min(w.saturating_sub(cx));
            let ch = (rh0 as usize).min(h.saturating_sub(cy));
            if cw >= 16 && ch >= 16 {
                (cx, cy, cw, ch)
            } else {
                (0, 0, w, h)
            }
        }
        None => (0, 0, w, h),
    };
    let mut prev_luma = [0.0f32; 64];
    let mut delta_luma = [0.0f32; 64];
    for gy in 0..8usize {
        let py = (ry + (gy * rh) / 8 + (rh / 16).min(rh - 1)).min(h - 1);
        for gx in 0..8usize {
            let px = (rx + (gx * rw) / 8 + (rw / 16).min(rw - 1)).min(w - 1);
            let k = (py * w + px) * 4;
            let yp = (19 * (prev_bgra[k] as u32) + 183 * (prev_bgra[k + 1] as u32) + 54 * (prev_bgra[k + 2] as u32)) as f32 / (256.0 * 255.0);
            let yc = (19 * (curr_bgra[k] as u32) + 183 * (curr_bgra[k + 1] as u32) + 54 * (curr_bgra[k + 2] as u32)) as f32 / (256.0 * 255.0);
            let idx = (gy << 3) | gx;
            prev_luma[idx] = yp - 0.5;
            delta_luma[idx] = yc - yp;
        }
    }
    let tr_uniq = BalTrit64::from_f32_deadzone(&delta_luma, 0.012);
    let tr_prev = BalTrit64::from_f32_deadzone(&prev_luma, 0.03);
    let tr_cut = BalTrit64::from_f32_deadzone(&delta_luma, 0.04);
    let is_unique = tr_uniq.active_count() >= 2;
    let is_cut = tr_cut.active_count() >= 52 && tr_prev.sign_conflict_mask(tr_cut).count_ones() >= 22;
    (is_unique, is_cut)
}

/// Samples 64 strided luma locations into fixed stack buffers (zero heap allocation)
/// and classifies `(is_unique_frame, is_scene_cut)` via 1-cycle `BalTrit64`.
pub fn lfg_detect_unique_and_cut(prev_bgra: &[u8], curr_bgra: &[u8], w: usize, h: usize) -> (bool, bool) {
    lfg_detect_unique_and_cut_roi(prev_bgra, curr_bgra, w, h, None)
}

#[cfg(windows)]
mod win32_live_fg {
    use super::{
        detect_portrait_video_roi_baltrit64, lfg_detect_unique_and_cut_roi,
        nvof_advance_bidir_dev_bgra_1080p, nvof_advance_bidir_frame_1080p,
        nvof_get_bidir_resident_ptrs_1080p, nvof_prepare_bidir_pair_1080p,
        nvof_synthesize_bgra_1080p_roi, nvof_synthesize_only_warp_1080p,
        nvof_warp_bidir_v5_1080p, probe_dwm_vblank_timing, resize_bgra_bilinear,
        BalTrit64, CudaMiniRuntime, DxgiDupAudit, LiveFgSyncPacer, SharedLiveFgCounters,
    };
    use crate::hyperwin_nv12_cadence::FractionalCadencePll;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const DXGI_ERROR_ACCESS_LOST: i32 = 0x887A_0026u32 as i32;
    const DXGI_ERROR_WAIT_TIMEOUT: i32 = 0x887A_0027u32 as i32;
    const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
    const D3D11_SDK_VERSION: u32 = 7;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
    const WS_POPUP: u32 = 0x8000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_LAYERED: u32 = 0x0008_0000;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    const MOD_ALT: u32 = 0x0001;
    const MOD_CONTROL: u32 = 0x0002;
    const WM_HOTKEY: u32 = 0x0312;
    const WM_CLOSE: u32 = 0x0010;
    const PM_REMOVE: u32 = 0x0001;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00CC_0020;

    // {770aae78-f26f-4dba-a829-253c83d1b387}
    const IID_IDXGIFACTORY1: [u8; 16] = [
        0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3,
        0x87,
    ];
    // {c1b6694f-ff09-44a9-b03c-77900a0a1d17}
    const IID_IDXGIFACTORY6: [u8; 16] = [
        0x4f, 0x69, 0xb6, 0xc1, 0x09, 0xff, 0xa9, 0x44, 0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d,
        0x17,
    ];
    // {29038f61-3839-4626-91fd-086879011a05}
    const IID_IDXGIADAPTER1: [u8; 16] = [
        0x61, 0x8f, 0x03, 0x29, 0x39, 0x38, 0x26, 0x46, 0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a,
        0x05,
    ];
    // {00cddea8-939b-4b83-a340-a685226666cc}
    const IID_IDXGIOUTPUT1: [u8; 16] = [
        0xa8, 0xde, 0xcd, 0x00, 0x9b, 0x93, 0x83, 0x4b, 0xa3, 0x40, 0xa6, 0x85, 0x22, 0x66, 0x66,
        0xcc,
    ];
    // {80a07424-ab52-42eb-833c-0c42fd282d98}
    const IID_IDXGIOUTPUT5: [u8; 16] = [
        0x24, 0x74, 0xa0, 0x80, 0x52, 0xab, 0xeb, 0x42, 0x83, 0x3c, 0x0c, 0x42, 0xfd, 0x28, 0x2d,
        0x98,
    ];
    // {6f15aaf2-d208-4e89-9ab4-489535d34f9c}
    const IID_ID3D11TEXTURE2D: [u8; 16] = [
        0xf2, 0xaa, 0x15, 0x6f, 0x08, 0xd2, 0x89, 0x4e, 0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f,
        0x9c,
    ];
    // {30961379-4609-4a41-998e-54fe567ee0c1}
    const IID_IDXGIRESOURCE1: [u8; 16] = [
        0x79, 0x13, 0x96, 0x30, 0x09, 0x46, 0x41, 0x4a, 0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0,
        0xc1,
    ];
    const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
    const D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX: u32 = 0x100;
    const D3D11_RESOURCE_MISC_SHARED_NTHANDLE: u32 = 0x800;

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
    struct DxgiOutputDesc {
        device_name: [u16; 32],
        desktop_coords: [i32; 4],
        attached_to_desktop: i32,
        rotation: u32,
        monitor: usize,
    }

    #[repr(C)]
    struct DxgiOutduplFrameInfo {
        last_present_time: i64,
        last_mouse_update_time: i64,
        accumulated_frames: u32,
        rects_coalesced: i32,
        protected_content_masked_out: i32,
        pointer_pos: [i32; 3],
        total_metadata_size: u32,
        pointer_shape_size: u32,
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
    struct D3d11MappedSubresource {
        p_data: *mut u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_xpels: i32,
        bi_ypels: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: isize,
        h_icon: isize,
        h_cursor: isize,
        hbr_background: isize,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct Msg {
        hwnd: isize,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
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

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmFlush() -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(lpWndClass: *const WndClassW) -> u16;
        fn SetWindowDisplayAffinity(hWnd: isize, dwAffinity: u32) -> i32;
        fn RegisterHotKey(hWnd: isize, id: i32, fsModifiers: u32, vk: u32) -> i32;
        fn UnregisterHotKey(hWnd: isize, id: i32) -> i32;
        fn GetDC(hWnd: isize) -> isize;
        fn ReleaseDC(hWnd: isize, hDC: isize) -> i32;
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

    type FnSetThreadDpi = unsafe extern "system" fn(isize) -> isize;
    type FnPeekMessageW = unsafe extern "system" fn(*mut Msg, isize, u32, u32, u32) -> i32;
    type FnTranslateMessage = unsafe extern "system" fn(*const Msg) -> i32;
    type FnDispatchMessageW = unsafe extern "system" fn(*const Msg) -> isize;

    unsafe fn lfg_user32_sym<T>(dll: &[u8], sym: &[u8]) -> Option<T> {
        static DLLS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<Vec<u8>, isize>>> =
            std::sync::OnceLock::new();
        let h = {
            let map = DLLS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
            let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&cached) = g.get(dll) {
                cached
            } else {
                let loaded = stackc::deep_hw::load_system_dll_a(dll);
                if loaded != 0 {
                    g.insert(dll.to_vec(), loaded);
                }
                loaded
            }
        };
        if h == 0 {
            return None;
        }
        let p = GetProcAddress(h, sym.as_ptr());
        if p.is_null() {
            return None;
        }
        // SAFETY: Symbol pointer was null-checked and matches target Win32 signature.
        Some(std::mem::transmute_copy::<*const c_void, T>(&p))
    }

    fn lfg_wide(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    unsafe fn lfg_vtable_fn<T: Copy>(obj: *mut c_void, slot: usize) -> T {
        // SAFETY: Valid COM interface pointer whose first word points to its C vtable array.
        let vtbl = *(obj as *const *const *const c_void);
        // SAFETY: Slot index matches Windows SDK header vtable ordering on x64.
        let entry = *vtbl.add(slot);
        // SAFETY: Reinterprets COM slot address as matching `extern "system"` function pointer.
        std::mem::transmute_copy::<*const c_void, T>(&entry)
    }

    unsafe fn lfg_com_release(obj: *mut c_void) {
        if !obj.is_null() {
            type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
            let f: ReleaseFn = lfg_vtable_fn(obj, 2);
            let _ = f(obj);
        }
    }

    struct DxgiCudaDirectCapture {
        rt: CudaMiniRuntime,
        interop_tex: *mut c_void,
        cu_res: usize,
        d_bgra: u64,
    }

    impl Drop for DxgiCudaDirectCapture {
        fn drop(&mut self) {
            self.rt.free(self.d_bgra);
            self.rt.d3d11_unregister_resource(self.cu_res);
            // SAFETY: Releases owned D3D11 interop texture once.
            unsafe { lfg_com_release(self.interop_tex); }
        }
    }

    pub(super) struct DxgiDupSession {
        dev: *mut c_void,
        ctx: *mut c_void,
        dupl: *mut c_void,
        staging: *mut c_void,
        output1: *mut c_void,
        left: i32,
        top: i32,
        width: usize,
        height: usize,
        adapter_name: String,
        cuda_direct: Option<DxgiCudaDirectCapture>,
    }

    impl DxgiDupSession {
        unsafe fn wait_for_vblank(&self) -> bool {
            if self.output1.is_null() {
                return false;
            }
            type WaitVblankFn = unsafe extern "system" fn(*mut c_void) -> i32;
            let f: WaitVblankFn = lfg_vtable_fn(self.output1, 10);
            f(self.output1) == 0
        }
    }

    impl Drop for DxgiDupSession {
        fn drop(&mut self) {
            // Unregister/free CUDA interop before releasing the D3D11 device.
            self.cuda_direct = None;
            // SAFETY: Releases held D3D11/DXGI COM objects cleanly.
            unsafe {
                lfg_com_release(self.staging);
                lfg_com_release(self.dupl);
                lfg_com_release(self.output1);
                lfg_com_release(self.ctx);
                lfg_com_release(self.dev);
            }
        }
    }

    unsafe fn try_duplicate_output(output1: *mut c_void, dev: *mut c_void) -> Result<*mut c_void, i32> {
        type QueryIfaceFn = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type DuplicateOutputFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32;
        type DuplicateOutput1Fn = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const u32,
            *mut *mut c_void,
        ) -> i32;

        let qi: QueryIfaceFn = lfg_vtable_fn(output1, 0);
        let mut output5: *mut c_void = std::ptr::null_mut();
        if qi(output1, &IID_IDXGIOUTPUT5, &mut output5) == 0 && !output5.is_null() {
            let dup1_fn: DuplicateOutput1Fn = lfg_vtable_fn(output5, 26);
            let formats = [87u32]; // DXGI_FORMAT_B8G8R8A8_UNORM
            let mut dupl: *mut c_void = std::ptr::null_mut();
            let rc1 = dup1_fn(output5, dev, 0, formats.len() as u32, formats.as_ptr(), &mut dupl);
            lfg_com_release(output5);
            if rc1 == 0 && !dupl.is_null() {
                return Ok(dupl);
            }
        }
        let dup_fn: DuplicateOutputFn = lfg_vtable_fn(output1, 22);
        let mut dupl: *mut c_void = std::ptr::null_mut();
        let dup_rc = dup_fn(output1, dev, &mut dupl);
        if dup_rc == 0 && !dupl.is_null() {
            Ok(dupl)
        } else {
            Err(dup_rc)
        }
    }

    pub(super) unsafe fn open_dxgi_dup_session() -> Result<DxgiDupSession, String> {
        open_dxgi_dup_session_for(None)
    }

    unsafe fn open_dxgi_dup_session_for(target_display: Option<&str>) -> Result<DxgiDupSession, String> {
        type QueryIfaceFn = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type EnumByGpuPrefFn =
            unsafe extern "system" fn(*mut c_void, u32, u32, *const [u8; 16], *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        type EnumOutputsFn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type OutGetDescFn = unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDesc) -> i32;
        type CreateTex2dFn = unsafe extern "system" fn(*mut c_void, *const D3d11Texture2dDesc, *const c_void, *mut *mut c_void) -> i32;

        // Engage Per-Monitor DPI v2 temporarily for clean Windows 11 `DuplicateOutput` probing.
        let set_dpi = lfg_user32_sym::<FnSetThreadDpi>(b"user32.dll\0", b"SetThreadDpiAwarenessContext\0");
        let prev_dpi = set_dpi.map(|f| f(-4isize));
        let mut factory: *mut c_void = std::ptr::null_mut();
        let rc = CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory);
        if rc != 0 || factory.is_null() {
            if let (Some(f), Some(p)) = (set_dpi, prev_dpi) {
                if p != 0 { let _ = f(p); }
            }
            return Err(format!("CreateDXGIFactory1 hr=0x{:08x}", rc));
        }

        let qi_fac: QueryIfaceFn = lfg_vtable_fn(factory, 0);
        let mut factory6: *mut c_void = std::ptr::null_mut();
        let have_f6 = qi_fac(factory, &IID_IDXGIFACTORY6, &mut factory6) == 0 && !factory6.is_null();
        let enum_adp: EnumAdapters1Fn = lfg_vtable_fn(factory, 12);
        let mut errs: Vec<String> = Vec::new();

        // Pass 0 (if Factory6 exists): Optimus `MINIMUM_POWER` (1) puts display-owning iGPU first.
        // Pass 1: standard `EnumAdapters1` sweep.
        for pass in 0..2u32 {
            if pass == 0 && !have_f6 {
                continue;
            }
            for a_idx in 0..8u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                let arc = if pass == 0 {
                    let enum_pref: EnumByGpuPrefFn = lfg_vtable_fn(factory6, 29);
                    enum_pref(factory6, a_idx, 1, &IID_IDXGIADAPTER1, &mut adapter)
                } else {
                    enum_adp(factory, a_idx, &mut adapter)
                };
                if arc != 0 || adapter.is_null() {
                    break;
                }
                let get_desc: GetDesc1Fn = lfg_vtable_fn(adapter, 10);
                let mut adesc: DxgiAdapterDesc1 = std::mem::zeroed();
                let _ = get_desc(adapter, &mut adesc);
                let end_n = adesc.description.iter().position(|&c| c == 0).unwrap_or(128);
                let adp_name = String::from_utf16_lossy(&adesc.description[..end_n]);

                let enum_out: EnumOutputsFn = lfg_vtable_fn(adapter, 7);
                for o_idx in 0..4u32 {
                    let mut output: *mut c_void = std::ptr::null_mut();
                    if enum_out(adapter, o_idx, &mut output) != 0 || output.is_null() {
                        break;
                    }
                    let qi: QueryIfaceFn = lfg_vtable_fn(output, 0);
                    let mut output1: *mut c_void = std::ptr::null_mut();
                    let qrc = qi(output, &IID_IDXGIOUTPUT1, &mut output1);
                    lfg_com_release(output);
                    if qrc != 0 || output1.is_null() {
                        continue;
                    }

                    let oget: OutGetDescFn = lfg_vtable_fn(output1, 7);
                    let mut odesc: DxgiOutputDesc = std::mem::zeroed();
                    let _ = oget(output1, &mut odesc);
                    let dev_end = odesc.device_name.iter().position(|&c| c == 0).unwrap_or(32);
                    let odev_name = String::from_utf16_lossy(&odesc.device_name[..dev_end]);
                    if let Some(want) = target_display {
                        if !odev_name.eq_ignore_ascii_case(want) {
                            lfg_com_release(output1);
                            continue;
                        }
                    }
                    let oleft = odesc.desktop_coords[0];
                    let otop = odesc.desktop_coords[1];
                    let ow = (odesc.desktop_coords[2] - odesc.desktop_coords[0]).max(0) as usize;
                    let oh = (odesc.desktop_coords[3] - odesc.desktop_coords[1]).max(0) as usize;

                    let mut dev: *mut c_void = std::ptr::null_mut();
                    let mut ctx: *mut c_void = std::ptr::null_mut();
                    let mut fl = 0u32;
                    let fls = [0xb100u32, 0xb000u32];
                    let drc = D3D11CreateDevice(
                        adapter,
                        D3D_DRIVER_TYPE_UNKNOWN,
                        std::ptr::null_mut(),
                        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                        fls.as_ptr(),
                        2,
                        D3D11_SDK_VERSION,
                        &mut dev,
                        &mut fl,
                        &mut ctx,
                    );
                    if drc == 0 && !dev.is_null() && !ctx.is_null() && ow > 0 && oh > 0 {
                        match try_duplicate_output(output1, dev) {
                            Ok(dupl) => {
                                let tdesc = D3d11Texture2dDesc {
                                    width: ow as u32,
                                    height: oh as u32,
                                    mip_levels: 1,
                                    array_size: 1,
                                    format: 87, // DXGI_FORMAT_B8G8R8A8_UNORM
                                    sample_count: 1,
                                    sample_quality: 0,
                                    usage: D3D11_USAGE_STAGING,
                                    bind_flags: 0,
                                    cpu_access_flags: D3D11_CPU_ACCESS_READ,
                                    misc_flags: 0,
                                };
                                let mk_tex: CreateTex2dFn = lfg_vtable_fn(dev, 5);
                                let mut staging: *mut c_void = std::ptr::null_mut();
                                let trc = mk_tex(dev, &tdesc, std::ptr::null(), &mut staging);
                                lfg_com_release(adapter);
                                if have_f6 {
                                    lfg_com_release(factory6);
                                }
                                lfg_com_release(factory);
                                if trc == 0 && !staging.is_null() {
                                    // Optimus-safe: only enable direct DXGI->CUDA interop on same-adapter NVIDIA 1080p displays.
                                    let cuda_direct = if adp_name.to_ascii_uppercase().contains("NVIDIA") && ow == 1920 && oh == 1080 {
                                        let idesc = D3d11Texture2dDesc {
                                            width: ow as u32,
                                            height: oh as u32,
                                            mip_levels: 1,
                                            array_size: 1,
                                            format: 87,
                                            sample_count: 1,
                                            sample_quality: 0,
                                            usage: 0, // D3D11_USAGE_DEFAULT
                                            bind_flags: 0x20 | 0x08,
                                            cpu_access_flags: 0,
                                            misc_flags: 0,
                                        };
                                        let mut itex: *mut c_void = std::ptr::null_mut();
                                        if mk_tex(dev, &idesc, std::ptr::null(), &mut itex) == 0 && !itex.is_null() {
                                            if let Ok(rt) = CudaMiniRuntime::new() {
                                                if let Ok(cu_res) = rt.d3d11_register_resource(itex) {
                                                    if let Ok(d_bgra) = rt.alloc_u64(ow * oh * 4) {
                                                        Some(DxgiCudaDirectCapture { rt, interop_tex: itex, cu_res, d_bgra })
                                                    } else {
                                                        rt.d3d11_unregister_resource(cu_res);
                                                        lfg_com_release(itex);
                                                        None
                                                    }
                                                } else {
                                                    lfg_com_release(itex);
                                                    None
                                                }
                                            } else {
                                                lfg_com_release(itex);
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    if let (Some(f), Some(p)) = (set_dpi, prev_dpi) {
                                        if p != 0 { let _ = f(p); }
                                    }
                                    return Ok(DxgiDupSession {
                                        dev,
                                        ctx,
                                        dupl,
                                        staging,
                                        output1,
                                        left: oleft,
                                        top: otop,
                                        width: ow,
                                        height: oh,
                                        adapter_name: adp_name,
                                        cuda_direct,
                                    });
                                }
                                lfg_com_release(output1);
                                lfg_com_release(dupl);
                                lfg_com_release(ctx);
                                lfg_com_release(dev);
                                return Err(format!("CreateTexture2D staging hr=0x{:08x}", trc));
                            }
                            Err(dup_rc) => {
                                let msg = format!("DuplicateOutput({}) hr=0x{:08x}", adp_name.trim(), dup_rc);
                                if !errs.contains(&msg) {
                                    errs.push(msg);
                                }
                                lfg_com_release(ctx);
                                lfg_com_release(dev);
                            }
                        }
                    } else {
                        lfg_com_release(ctx);
                        lfg_com_release(dev);
                    }
                    lfg_com_release(output1);
                }
                lfg_com_release(adapter);
            }
        }
        if have_f6 {
            lfg_com_release(factory6);
        }
        lfg_com_release(factory);
        if let (Some(f), Some(p)) = (set_dpi, prev_dpi) {
            if p != 0 { let _ = f(p); }
        }
        if errs.is_empty() {
            Err("No active desktop output found".to_string())
        } else {
            Err(errs.join(" ; "))
        }
    }

    type FnGetSysMetrics = unsafe extern "system" fn(i32) -> i32;
    type FnCreateCompatDc = unsafe extern "system" fn(isize) -> isize;
    type FnCreateDibSection = unsafe extern "system" fn(
        isize,
        *const BitmapInfoHeader,
        u32,
        *mut *mut c_void,
        isize,
        u32,
    ) -> isize;
    type FnSelectObject = unsafe extern "system" fn(isize, isize) -> isize;
    type FnBitBlt = unsafe extern "system" fn(isize, i32, i32, i32, i32, isize, i32, i32, u32) -> i32;
    type FnDeleteDc = unsafe extern "system" fn(isize) -> i32;
    type FnDeleteObject = unsafe extern "system" fn(isize) -> i32;

    pub(super) struct GdiRoiCapturer {
        screen_dc: isize,
        mem_dc: isize,
        hbmp: isize,
        old_obj: isize,
        bits: *mut u8,
        width: usize,
        height: usize,
        f_bitblt: FnBitBlt,
        f_select: FnSelectObject,
        f_del_dc: FnDeleteDc,
        f_del_obj: FnDeleteObject,
    }

    impl GdiRoiCapturer {
        pub(super) unsafe fn open() -> Result<Self, String> {
            let f_metrics = lfg_user32_sym::<FnGetSysMetrics>(b"user32.dll\0", b"GetSystemMetrics\0")
                .ok_or_else(|| "GetSystemMetrics unavailable".to_string())?;
            let f_compat = lfg_user32_sym::<FnCreateCompatDc>(b"gdi32.dll\0", b"CreateCompatibleDC\0")
                .ok_or_else(|| "CreateCompatibleDC unavailable".to_string())?;
            let f_dib = lfg_user32_sym::<FnCreateDibSection>(b"gdi32.dll\0", b"CreateDIBSection\0")
                .ok_or_else(|| "CreateDIBSection unavailable".to_string())?;
            let f_select = lfg_user32_sym::<FnSelectObject>(b"gdi32.dll\0", b"SelectObject\0")
                .ok_or_else(|| "SelectObject unavailable".to_string())?;
            let f_bitblt = lfg_user32_sym::<FnBitBlt>(b"gdi32.dll\0", b"BitBlt\0")
                .ok_or_else(|| "BitBlt unavailable".to_string())?;
            let f_del_dc = lfg_user32_sym::<FnDeleteDc>(b"gdi32.dll\0", b"DeleteDC\0")
                .ok_or_else(|| "DeleteDC unavailable".to_string())?;
            let f_del_obj = lfg_user32_sym::<FnDeleteObject>(b"gdi32.dll\0", b"DeleteObject\0")
                .ok_or_else(|| "DeleteObject unavailable".to_string())?;

            let sw = f_metrics(0).max(640) as usize;
            let sh = f_metrics(1).max(480) as usize;
            let screen_dc = GetDC(0);
            if screen_dc == 0 {
                return Err("GetDC(0) failed".to_string());
            }
            let mem_dc = f_compat(screen_dc);
            if mem_dc == 0 {
                let _ = ReleaseDC(0, screen_dc);
                return Err("CreateCompatibleDC failed".to_string());
            }
            let bmi = BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: sw as i32,
                bi_height: -(sh as i32),
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: (sw * sh * 4) as u32,
                bi_xpels: 0,
                bi_ypels: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let hbmp = f_dib(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, 0, 0);
            if hbmp == 0 || bits.is_null() {
                let _ = f_del_dc(mem_dc);
                let _ = ReleaseDC(0, screen_dc);
                return Err("CreateDIBSection failed".to_string());
            }
            let old_obj = f_select(mem_dc, hbmp);
            Ok(Self {
                screen_dc,
                mem_dc,
                hbmp,
                old_obj,
                bits: bits as *mut u8,
                width: sw,
                height: sh,
                f_bitblt,
                f_select,
                f_del_dc,
                f_del_obj,
            })
        }

        unsafe fn grab(&self, dst: &mut [u8]) -> i32 {
            self.grab_roi(0, 0, self.width, self.height, dst)
        }

        unsafe fn grab_roi(&self, rx: i32, ry: i32, rw: usize, rh: usize, dst: &mut [u8]) -> i32 {
            let need = self.width * self.height * 4;
            if dst.len() < need {
                return -1;
            }
            let cx = rx.clamp(0, self.width as i32);
            let cy = ry.clamp(0, self.height as i32);
            let cw = rw.min(self.width.saturating_sub(cx as usize));
            let ch = rh.min(self.height.saturating_sub(cy as usize));
            if cw == 0 || ch == 0 {
                return -1;
            }
            let ok = (self.f_bitblt)(
                self.mem_dc,
                cx,
                cy,
                cw as i32,
                ch as i32,
                self.screen_dc,
                cx,
                cy,
                SRCCOPY,
            );
            if ok == 0 {
                return -1;
            }
            if cx == 0 && cy == 0 && cw == self.width && ch == self.height {
                // SAFETY: `bits` backs an initialized top-down `width*height*4` DIBSection; `dst.len() >= need`.
                std::ptr::copy_nonoverlapping(self.bits, dst.as_mut_ptr(), need);
            } else {
                let row_bytes = cw * 4;
                let stride = self.width * 4;
                for row in 0..ch {
                    let off = (cy as usize + row) * stride + (cx as usize) * 4;
                    // SAFETY: Both `self.bits` and `dst` have `width*height*4` bytes; `off + row_bytes <= need`.
                    std::ptr::copy_nonoverlapping(
                        self.bits.add(off),
                        dst.as_mut_ptr().add(off),
                        row_bytes,
                    );
                }
            }
            0
        }
    }

    impl Drop for GdiRoiCapturer {
        fn drop(&mut self) {
            // SAFETY: Restores original bitmap selection and releases owned GDI/desktop DCs once.
            unsafe {
                if self.old_obj != 0 {
                    let _ = (self.f_select)(self.mem_dc, self.old_obj);
                }
                if self.hbmp != 0 {
                    let _ = (self.f_del_obj)(self.hbmp);
                }
                if self.mem_dc != 0 {
                    let _ = (self.f_del_dc)(self.mem_dc);
                }
                if self.screen_dc != 0 {
                    let _ = ReleaseDC(0, self.screen_dc);
                }
            }
        }
    }

    pub(super) enum CaptureBackend {
        Dxgi(Box<DxgiDupSession>),
        Gdi(GdiRoiCapturer),
    }

    impl CaptureBackend {
        pub(super) fn width(&self) -> usize {
            match self {
                Self::Dxgi(s) => s.width,
                Self::Gdi(g) => g.width,
            }
        }

        pub(super) fn height(&self) -> usize {
            match self {
                Self::Dxgi(s) => s.height,
                Self::Gdi(g) => g.height,
            }
        }

        pub(super) fn cuda_direct_dev_bgra(&self) -> Option<u64> {
            match self {
                Self::Dxgi(s) => s.cuda_direct.as_ref().map(|c| c.d_bgra),
                Self::Gdi(_) => None,
            }
        }

        pub(super) unsafe fn grab(&self, dst: &mut [u8], timeout_ms: u32) -> i32 {
            match self {
                Self::Dxgi(s) => grab_bgra_frame(s, dst, timeout_ms),
                Self::Gdi(g) => g.grab(dst),
            }
        }

        unsafe fn grab_with_roi(
            &self,
            dst: &mut [u8],
            timeout_ms: u32,
            roi: Option<(u32, u32, u32, u32)>,
        ) -> i32 {
            match (self, roi) {
                (Self::Gdi(g), Some((x, y, w, h))) => {
                    g.grab_roi(x as i32, y as i32, w as usize, h as usize, dst)
                }
                _ => self.grab(dst, timeout_ms),
            }
        }
    }

    unsafe fn probe_wgc_d3d11_shared_capture() -> (bool, String) {
        type QueryIfaceFn = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type CreateTex2dFn = unsafe extern "system" fn(*mut c_void, *const D3d11Texture2dDesc, *const c_void, *mut *mut c_void) -> i32;
        type CreateSharedHandleFn = unsafe extern "system" fn(*mut c_void, *const c_void, u32, *const u16, *mut isize) -> i32;
        type CloseHandleFn = unsafe extern "system" fn(isize) -> i32;

        let combase = stackc::deep_hw::load_system_dll_a(b"combase.dll\0");
        let wgc_dll = combase != 0 && !GetProcAddress(combase, b"RoGetActivationFactory\0".as_ptr()).is_null();
        let mut dev: *mut c_void = std::ptr::null_mut();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut fl = 0u32;
        let fls = [0xb100u32, 0xb000u32];
        let drc = D3D11CreateDevice(
            std::ptr::null_mut(),
            1, // D3D_DRIVER_TYPE_HARDWARE
            std::ptr::null_mut(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            fls.as_ptr(),
            2,
            D3D11_SDK_VERSION,
            &mut dev,
            &mut fl,
            &mut ctx,
        );
        if drc != 0 || dev.is_null() {
            return (false, format!("D3D11 hardware create hr=0x{:08x}", drc));
        }
        let desc = D3d11Texture2dDesc {
            width: 1920,
            height: 1080,
            mip_levels: 1,
            array_size: 1,
            format: 87, // DXGI_FORMAT_B8G8R8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            usage: 0, // D3D11_USAGE_DEFAULT
            bind_flags: 0x20 | 0x08, // RENDER_TARGET | SHADER_RESOURCE
            cpu_access_flags: 0,
            misc_flags: D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX,
        };
        let mk_tex: CreateTex2dFn = lfg_vtable_fn(dev, 5);
        let mut tex: *mut c_void = std::ptr::null_mut();
        let trc = mk_tex(dev, &desc, std::ptr::null(), &mut tex);
        let mut shared_ok = false;
        let mut detail = format!("CreateSharedTexture hr=0x{:08x}", trc);
        if trc == 0 && !tex.is_null() {
            let qi: QueryIfaceFn = lfg_vtable_fn(tex, 0);
            let mut res1: *mut c_void = std::ptr::null_mut();
            if qi(tex, &IID_IDXGIRESOURCE1, &mut res1) == 0 && !res1.is_null() {
                let mk_sh: CreateSharedHandleFn = lfg_vtable_fn(res1, 13);
                let mut h_nt: isize = 0;
                // GENERIC_ALL = 0x10000000
                let src = mk_sh(res1, std::ptr::null(), 0x1000_0000, std::ptr::null(), &mut h_nt);
                if src == 0 && h_nt != 0 {
                    shared_ok = true;
                    detail = format!("WGC+D3D11 NT-SharedHandle READY (1920x1080 BGRA, WinRT={})", wgc_dll);
                    if let Some(close_fn) = lfg_user32_sym::<CloseHandleFn>(b"kernel32.dll\0", b"CloseHandle\0") {
                        let _ = close_fn(h_nt);
                    }
                } else {
                    detail = format!("CreateSharedHandle hr=0x{:08x}", src);
                }
                lfg_com_release(res1);
            }
            lfg_com_release(tex);
        }
        lfg_com_release(ctx);
        lfg_com_release(dev);
        (shared_ok, detail)
    }

    unsafe fn probe_d3d11_cuda_interop_zerocopy() -> (bool, String) {
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        type CreateTex2dFn = unsafe extern "system" fn(*mut c_void, *const D3d11Texture2dDesc, *const c_void, *mut *mut c_void) -> i32;

        let Ok(rt) = CudaMiniRuntime::new() else {
            return (false, "CUDA runtime unavailable for D3D11 interop".to_string());
        };
        let mut factory: *mut c_void = std::ptr::null_mut();
        if CreateDXGIFactory1(&IID_IDXGIFACTORY1, &mut factory) != 0 || factory.is_null() {
            return (false, "CreateDXGIFactory1 failed".to_string());
        }
        let enum_adp: EnumAdapters1Fn = lfg_vtable_fn(factory, 12);
        let mut nv_adapter: *mut c_void = std::ptr::null_mut();
        for a_idx in 0..8u32 {
            let mut adp: *mut c_void = std::ptr::null_mut();
            if enum_adp(factory, a_idx, &mut adp) != 0 || adp.is_null() {
                break;
            }
            let get_desc: GetDesc1Fn = lfg_vtable_fn(adp, 10);
            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            if get_desc(adp, &mut desc) == 0 && desc.vendor_id == 0x10DE {
                nv_adapter = adp;
                break;
            }
            lfg_com_release(adp);
        }
        lfg_com_release(factory);
        if nv_adapter.is_null() {
            return (false, "No NVIDIA DXGI adapter for CUDA interop".to_string());
        }
        let mut dev: *mut c_void = std::ptr::null_mut();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut fl = 0u32;
        let fls = [0xb100u32, 0xb000u32];
        let drc = D3D11CreateDevice(
            nv_adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            std::ptr::null_mut(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            fls.as_ptr(),
            2,
            D3D11_SDK_VERSION,
            &mut dev,
            &mut fl,
            &mut ctx,
        );
        lfg_com_release(nv_adapter);
        if drc != 0 || dev.is_null() {
            return (false, format!("NVIDIA D3D11 create hr=0x{:08x}", drc));
        }
        let tdesc = D3d11Texture2dDesc {
            width: 1920,
            height: 1080,
            mip_levels: 1,
            array_size: 1,
            format: 87,
            sample_count: 1,
            sample_quality: 0,
            usage: 0,
            bind_flags: 0x20 | 0x08,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let mk_tex: CreateTex2dFn = lfg_vtable_fn(dev, 5);
        let mut tex: *mut c_void = std::ptr::null_mut();
        let trc = mk_tex(dev, &tdesc, std::ptr::null(), &mut tex);
        let res = if trc == 0 && !tex.is_null() {
            match rt.d3d11_register_resource(tex) {
                Ok(h) => {
                    rt.d3d11_unregister_resource(h);
                    (true, "NVIDIA D3D11<->CUDA zero-copy interop READY".to_string())
                }
                Err(e) => (false, format!("D3D11<->CUDA register: {}", e)),
            }
        } else {
            (false, format!("CreateTexture2D interop hr=0x{:08x}", trc))
        };
        lfg_com_release(tex);
        lfg_com_release(ctx);
        lfg_com_release(dev);
        res
    }

    pub fn probe_dxgi_dup() -> DxgiDupAudit {
        // SAFETY: Probes Optimus-ordered DXGI Desktop Duplication first, then WGC+D3D11 shared handle, then GDI-ROI.
        unsafe {
            let (zc_ok, zc_note) = probe_d3d11_cuda_interop_zerocopy();
            match open_dxgi_dup_session() {
                Ok(s) => DxgiDupAudit {
                    ok: true,
                    wgc_shared_ok: true,
                    d3d11_cuda_zerocopy_ok: zc_ok,
                    d3d11_cuda_note: zc_note,
                    adapter_name: s.adapter_name.clone(),
                    capture_backend: "DXGI-Dup (Optimus MINIMUM_POWER)".to_string(),
                    width: s.width as u32,
                    height: s.height as u32,
                    note: format!("DXGI DesktopDuplication READY ({}x{})", s.width, s.height),
                },
                Err(dxgi_err) => {
                    let (wgc_ok, wgc_note) = probe_wgc_d3d11_shared_capture();
                    if wgc_ok {
                        let (mut w, mut h) = (1920u32, 1080u32);
                        if let Some(f_m) = lfg_user32_sym::<FnGetSysMetrics>(b"user32.dll\0", b"GetSystemMetrics\0") {
                            w = f_m(0).max(640) as u32;
                            h = f_m(1).max(480) as u32;
                        }
                        return DxgiDupAudit {
                            ok: true,
                            wgc_shared_ok: true,
                            d3d11_cuda_zerocopy_ok: zc_ok,
                            d3d11_cuda_note: zc_note,
                            adapter_name: "Intel/NVIDIA Optimus Zero-Copy".to_string(),
                            capture_backend: "WGC+D3D11 Shared-Handle".to_string(),
                            width: w,
                            height: h,
                            note: format!("{}; DXGI: {}", wgc_note, dxgi_err),
                        };
                    }
                    match GdiRoiCapturer::open() {
                        Ok(g) => DxgiDupAudit {
                            ok: true,
                            wgc_shared_ok: false,
                            d3d11_cuda_zerocopy_ok: zc_ok,
                            d3d11_cuda_note: zc_note,
                            adapter_name: "Intel/NVIDIA Optimus Desktop".to_string(),
                            capture_backend: "GDI-ROI Fallback".to_string(),
                            width: g.width as u32,
                            height: g.height as u32,
                            note: format!(
                                "GDI-ROI READY ({}x{}); WGC: {}; DXGI: {}",
                                g.width, g.height, wgc_note, dxgi_err
                            ),
                        },
                        Err(gdi_err) => DxgiDupAudit {
                            ok: false,
                            wgc_shared_ok: false,
                            d3d11_cuda_zerocopy_ok: zc_ok,
                            d3d11_cuda_note: zc_note,
                            adapter_name: "unavailable".to_string(),
                            capture_backend: "none".to_string(),
                            width: 0,
                            height: 0,
                            note: format!("DXGI: {} | WGC: {} | GDI: {}", dxgi_err, wgc_note, gdi_err),
                        },
                    }
                }
            }
        }
    }

    unsafe fn grab_bgra_frame(sess: &DxgiDupSession, dst: &mut [u8], timeout_ms: u32) -> i32 {
        type AcquireFn = unsafe extern "system" fn(*mut c_void, u32, *mut DxgiOutduplFrameInfo, *mut *mut c_void) -> i32;
        type ReleaseFrameFn = unsafe extern "system" fn(*mut c_void) -> i32;
        type QueryIfaceFn = unsafe extern "system" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
        type CopyResFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
        type MapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3d11MappedSubresource) -> i32;
        type UnmapFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);

        let need = sess.width.checked_mul(sess.height).and_then(|v| v.checked_mul(4)).unwrap_or(usize::MAX);
        if dst.len() < need {
            return -2;
        }
        let acq: AcquireFn = lfg_vtable_fn(sess.dupl, 8);
        let rel_f: ReleaseFrameFn = lfg_vtable_fn(sess.dupl, 14);
        let mut info: DxgiOutduplFrameInfo = std::mem::zeroed();
        let mut res: *mut c_void = std::ptr::null_mut();
        let rc = acq(sess.dupl, timeout_ms, &mut info, &mut res);
        if rc != 0 || res.is_null() {
            return rc;
        }
        let qi: QueryIfaceFn = lfg_vtable_fn(res, 0);
        let mut tex: *mut c_void = std::ptr::null_mut();
        let qrc = qi(res, &IID_ID3D11TEXTURE2D, &mut tex);
        lfg_com_release(res);
        if qrc == 0 && !tex.is_null() {
            let copy_fn: CopyResFn = lfg_vtable_fn(sess.ctx, 47);
            let map_fn: MapFn = lfg_vtable_fn(sess.ctx, 14);
            let unmap_fn: UnmapFn = lfg_vtable_fn(sess.ctx, 15);
            copy_fn(sess.ctx, sess.staging, tex);
            if let Some(ref cd) = sess.cuda_direct {
                type FlushFn = unsafe extern "system" fn(*mut c_void);
                let flush_fn: FlushFn = lfg_vtable_fn(sess.ctx, 111);
                copy_fn(sess.ctx, cd.interop_tex, tex);
                flush_fn(sess.ctx);
                let _ = cd.rt.d3d11_copy_subresource_to_dev(cd.cu_res, cd.d_bgra, sess.width * 4, sess.height);
            }
            let mut mapped: D3d11MappedSubresource = std::mem::zeroed();
            if map_fn(sess.ctx, sess.staging, 0, D3D11_MAP_READ, 0, &mut mapped) == 0 && !mapped.p_data.is_null() {
                let row_bytes = sess.width * 4;
                let pitch = mapped.row_pitch as usize;
                for y in 0..sess.height {
                    // SAFETY: Mapped staging texture holds at least `height * pitch` readable bytes.
                    let src_row = std::slice::from_raw_parts(mapped.p_data.add(y * pitch), row_bytes);
                    let dst_off = y * row_bytes;
                    dst[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
                }
                unmap_fn(sess.ctx, sess.staging, 0);
            }
            lfg_com_release(tex);
        }
        let _ = rel_f(sess.dupl);
        0
    }

    unsafe extern "system" fn overlay_wnd_proc(
        hwnd: isize,
        msg: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        type DefWndProcFn = unsafe extern "system" fn(isize, u32, usize, isize) -> isize;
        static DEF_WND_PROC: std::sync::OnceLock<Option<DefWndProcFn>> = std::sync::OnceLock::new();
        let p_def = *DEF_WND_PROC.get_or_init(|| {
            lfg_user32_sym::<DefWndProcFn>(b"user32.dll\0", b"DefWindowProcW\0")
        });
        match p_def {
            Some(f) => f(hwnd, msg, wparam, lparam),
            None => 0,
        }
    }

    struct OverlayBackbuffer {
        mem_dc: isize,
        hbmp: isize,
        old_obj: isize,
        bits: *mut u8,
        width: usize,
        height: usize,
        f_bitblt: FnBitBlt,
        f_select: FnSelectObject,
        f_del_dc: FnDeleteDc,
        f_del_obj: FnDeleteObject,
    }

    impl OverlayBackbuffer {
        unsafe fn open(dst_hdc: isize, w: usize, h: usize) -> Option<Self> {
            let f_compat = lfg_user32_sym::<FnCreateCompatDc>(b"gdi32.dll\0", b"CreateCompatibleDC\0")?;
            let f_dib = lfg_user32_sym::<FnCreateDibSection>(b"gdi32.dll\0", b"CreateDIBSection\0")?;
            let f_select = lfg_user32_sym::<FnSelectObject>(b"gdi32.dll\0", b"SelectObject\0")?;
            let f_bitblt = lfg_user32_sym::<FnBitBlt>(b"gdi32.dll\0", b"BitBlt\0")?;
            let f_del_dc = lfg_user32_sym::<FnDeleteDc>(b"gdi32.dll\0", b"DeleteDC\0")?;
            let f_del_obj = lfg_user32_sym::<FnDeleteObject>(b"gdi32.dll\0", b"DeleteObject\0")?;
            let mem_dc = f_compat(dst_hdc);
            if mem_dc == 0 {
                return None;
            }
            let bmi = BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: w as i32,
                bi_height: -(h as i32),
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: (w * h * 4) as u32,
                bi_xpels: 0,
                bi_ypels: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let hbmp = f_dib(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, 0, 0);
            if hbmp == 0 || bits.is_null() {
                let _ = f_del_dc(mem_dc);
                return None;
            }
            let old_obj = f_select(mem_dc, hbmp);
            Some(Self {
                mem_dc,
                hbmp,
                old_obj,
                bits: bits as *mut u8,
                width: w,
                height: h,
                f_bitblt,
                f_select,
                f_del_dc,
                f_del_obj,
            })
        }

        unsafe fn bits_slice_mut(&mut self) -> &mut [u8] {
            let need = self.width.saturating_mul(self.height).saturating_mul(4);
            if self.bits.is_null() || need == 0 {
                return &mut [];
            }
            // SAFETY: `self.bits` is a live DIB section owned exclusively by `&mut self` with `width * height * 4` writable bytes.
            std::slice::from_raw_parts_mut(self.bits, need)
        }

        unsafe fn present_vsync_inplace(&self, dst_hdc: isize) {
            let _ = DwmFlush();
            let _ = (self.f_bitblt)(
                dst_hdc,
                0,
                0,
                self.width as i32,
                self.height as i32,
                self.mem_dc,
                0,
                0,
                SRCCOPY,
            );
        }

        unsafe fn present_vsync(&self, dst_hdc: isize, bgra: &[u8]) {
            let need = self.width * self.height * 4;
            if bgra.len() < need {
                return;
            }
            // SAFETY: bgra.len() >= need and self.bits backs an initialized width*height*4 DIBSection.
            std::ptr::copy_nonoverlapping(bgra.as_ptr(), self.bits, need);
            let _ = DwmFlush();
            let _ = (self.f_bitblt)(
                dst_hdc,
                0,
                0,
                self.width as i32,
                self.height as i32,
                self.mem_dc,
                0,
                0,
                SRCCOPY,
            );
        }
    }

    impl Drop for OverlayBackbuffer {
        fn drop(&mut self) {
            // SAFETY: Restores previous bitmap and releases GDI backbuffer objects once.
            unsafe {
                if self.old_obj != 0 {
                    let _ = (self.f_select)(self.mem_dc, self.old_obj);
                }
                if self.hbmp != 0 {
                    let _ = (self.f_del_obj)(self.hbmp);
                }
                if self.mem_dc != 0 {
                    let _ = (self.f_del_dc)(self.mem_dc);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn present_subframes_paced(
        counters: &SharedLiveFgCounters,
        pacer: &mut LiveFgSyncPacer,
        backbuf: &mut OverlayBackbuffer,
        hdc: isize,
        prev_bgra: &[u8],
        curr_bgra: &[u8],
        prev_1080: &mut [u8],
        curr_1080: &mut [u8],
        synth_1080: &mut [u8],
        synth_out: &mut [u8],
        mon_w: usize,
        mon_h: usize,
        bidir_primed: &mut bool,
        tsr_gov: &mut crate::hyperwin_tsr_ultra::TsrLiveGovernorState,
        dev_next_bgra: Option<u64>,
        active_roi: Option<(u32, u32, u32, u32)>,
        phases: &[(u32, f32)],
        is_cut: bool,
        frame_start: Instant,
    ) -> u32 {
        let mut presented = 0u32;
        let budget_ms = pacer.deadline_budget_ms();
        let is_1080 = mon_w == 1920 && mon_h == 1080;
        let p_ref = if is_1080 { prev_bgra } else { resize_bgra_bilinear(prev_bgra, mon_w, mon_h, prev_1080, 1920, 1080); prev_1080 };
        let c_ref = if is_1080 { curr_bgra } else { resize_bgra_bilinear(curr_bgra, mon_w, mon_h, curr_1080, 1920, 1080); curr_1080 };
        let enhance = is_1080 && counters.tsr_s3_enhance.load(Ordering::Relaxed);
        let live_t = if enhance { Some(tsr_gov.poll_live_tuning()) } else { None };
        let (warp_clarity, warp_hud_lock) = live_t.as_ref().map(|lt| (lt.clarity, lt.hud_lock)).unwrap_or((0.20, true));
        let mut use_bidir = true;

        for (idx, &(wait_vblanks, t_phase)) in phases.iter().enumerate() {
            if counters.stop_flag.load(Ordering::Relaxed) {
                break;
            }
            if t_phase >= 0.999 {
                for _ in 1..wait_vblanks {
                    if counters.stop_flag.load(Ordering::Relaxed)
                        || (frame_start.elapsed().as_secs_f64() * 1000.0 + pacer.vblank_ms) >= budget_ms
                    {
                        break;
                    }
                    let _ = DwmFlush();
                }
                let mut did_inplace = false;
                if let Some(ref lt) = live_t {
                    if *bidir_primed && !is_cut {
                        if let Some((d_prev, d_curr, d_flow, f_stride)) = nvof_get_bidir_resident_ptrs_1080p() {
                            if crate::hyperwin_tsr_ultra::apply_live_tsr_ultra5_ofafused_anchor_1080p(
                                d_prev, d_curr, d_flow, f_stride, backbuf.bits_slice_mut(),
                                lt.clarity, lt.firefly_ratio, 0.55, lt.hud_lock,
                            ).is_some() {
                                did_inplace = true;
                            }
                        }
                    }
                    if !did_inplace
                        && crate::hyperwin_tsr_ultra::apply_live_tsr_ultra3_streaming_frame(
                            curr_bgra, backbuf.bits_slice_mut(), 1920, 1080,
                            lt.clarity, lt.firefly_ratio, 0.55, lt.hud_lock, is_cut,
                        ).is_some()
                    {
                        did_inplace = true;
                    }
                }
                if did_inplace {
                    backbuf.present_vsync_inplace(hdc);
                } else {
                    backbuf.present_vsync(hdc, curr_bgra);
                }
                pacer.anchor_presented = true;
                presented += 1;
                break;
            }
            if (frame_start.elapsed().as_secs_f64() * 1000.0 + pacer.vblank_ms) >= budget_ms {
                backbuf.present_vsync(hdc, curr_bgra);
                pacer.anchor_presented = true;
                presented += 1;
                break;
            }
            let synth_ok = if use_bidir {
                if idx == 0 {
                    let prep = if *bidir_primed && !is_cut {
                        dev_next_bgra
                            .and_then(|dn| nvof_advance_bidir_dev_bgra_1080p(dn, is_cut).map(|(o, p, _)| (o, p)))
                            .or_else(|| nvof_advance_bidir_frame_1080p(c_ref, is_cut))
                    } else {
                        nvof_prepare_bidir_pair_1080p(p_ref, c_ref, is_cut)
                    };
                    if let Some((ofa_ms, _post_ms)) = prep {
                        *bidir_primed = true;
                        counters.last_ofa_us.store((ofa_ms * 1000.0) as u32, Ordering::Relaxed);
                    } else {
                        *bidir_primed = false;
                        use_bidir = false;
                    }
                }
                if use_bidir {
                    let dst = if is_1080 { backbuf.bits_slice_mut() } else { &mut *synth_1080 };
                    if let Some(warp_ms) = nvof_warp_bidir_v5_1080p(t_phase, is_cut, 0.0, warp_clarity, warp_hud_lock, dst) {
                        counters.last_warp_us.store((warp_ms * 1000.0) as u32, Ordering::Relaxed);
                        true
                    } else {
                        use_bidir = false;
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            let synth_ok = if synth_ok {
                true
            } else if idx == 0 {
                if let Some((ofa_ms, warp_ms, _, _)) = nvof_synthesize_bgra_1080p_roi(
                    p_ref, c_ref, t_phase, is_cut, if is_1080 { active_roi } else { None }, synth_1080,
                ) {
                    counters.last_ofa_us.store((ofa_ms * 1000.0) as u32, Ordering::Relaxed);
                    counters.last_warp_us.store((warp_ms * 1000.0) as u32, Ordering::Relaxed);
                    true
                } else {
                    false
                }
            } else {
                nvof_synthesize_only_warp_1080p(t_phase, is_cut, synth_1080).is_some()
            };
            if !synth_ok {
                backbuf.present_vsync(hdc, curr_bgra);
                pacer.anchor_presented = true;
                presented += 1;
                break;
            }
            for _ in 1..wait_vblanks {
                if counters.stop_flag.load(Ordering::Relaxed)
                    || (frame_start.elapsed().as_secs_f64() * 1000.0 + pacer.vblank_ms) >= budget_ms
                {
                    break;
                }
                let _ = DwmFlush();
            }
            if is_1080 {
                if use_bidir {
                    backbuf.present_vsync_inplace(hdc);
                } else {
                    backbuf.present_vsync(hdc, synth_1080);
                }
            } else {
                resize_bgra_bilinear(synth_1080, 1920, 1080, synth_out, mon_w, mon_h);
                backbuf.present_vsync(hdc, synth_out);
            }
            pacer.anchor_presented = false;
            presented += 1;
        }
        presented
    }

    pub fn run_live_fg_loop_for(
        counters: Arc<SharedLiveFgCounters>,
        target_mult: u32,
        target_display: Option<&str>,
    ) {
        // SAFETY: Allocates thread-owned DXGI/GDI session, overlay HWND with `WDA_EXCLUDEFROMCAPTURE`, and pumps messages.
        unsafe {
            let mut backend = match open_dxgi_dup_session_for(target_display) {
                Ok(s) => CaptureBackend::Dxgi(Box::new(s)),
                Err(_) => match GdiRoiCapturer::open() {
                    Ok(g) => CaptureBackend::Gdi(g),
                    Err(_) => {
                        counters.dxgi_ok.store(false, Ordering::SeqCst);
                        counters.running.store(false, Ordering::SeqCst);
                        return;
                    }
                },
            };
            let (ov_left, ov_top) = match &backend {
                CaptureBackend::Dxgi(s) => (s.left, s.top),
                CaptureBackend::Gdi(_) => (0, 0),
            };
            counters.dxgi_ok.store(true, Ordering::SeqCst);
            let mon_w = backend.width();
            let mon_h = backend.height();
            if mon_w < 640 || mon_h < 360 {
                counters.running.store(false, Ordering::SeqCst);
                return;
            }
            let Some(fn_get_mod) = lfg_user32_sym::<unsafe extern "system" fn(*const u16) -> isize>(b"kernel32.dll\0", b"GetModuleHandleW\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let Some(fn_create_wnd) = lfg_user32_sym::<unsafe extern "system" fn(u32, *const u16, *const u16, u32, i32, i32, i32, i32, isize, isize, isize, *mut c_void) -> isize>(b"user32.dll\0", b"CreateWindowExW\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let Some(fn_destroy_wnd) = lfg_user32_sym::<unsafe extern "system" fn(isize) -> i32>(b"user32.dll\0", b"DestroyWindow\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let Some(fn_peek) = lfg_user32_sym::<FnPeekMessageW>(b"user32.dll\0", b"PeekMessageW\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let Some(fn_trans) = lfg_user32_sym::<FnTranslateMessage>(b"user32.dll\0", b"TranslateMessage\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let Some(fn_disp) = lfg_user32_sym::<FnDispatchMessageW>(b"user32.dll\0", b"DispatchMessageW\0") else {
                counters.running.store(false, Ordering::SeqCst);
                return;
            };

            let cls = lfg_wide("HyperWinLiveFgOverlay");
            let title = lfg_wide("HyperWin 2.9 Live FrameGen");
            let hinst = fn_get_mod(std::ptr::null());
            let wc = WndClassW {
                style: 0,
                lpfn_wnd_proc: overlay_wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinst,
                h_icon: 0,
                h_cursor: 0,
                hbr_background: 0,
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: cls.as_ptr(),
            };
            RegisterClassW(&wc);
            let hwnd = fn_create_wnd(
                WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                cls.as_ptr(),
                title.as_ptr(),
                WS_POPUP | WS_VISIBLE,
                ov_left,
                ov_top,
                mon_w as i32,
                mon_h as i32,
                0,
                0,
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd == 0 {
                counters.running.store(false, Ordering::SeqCst);
                return;
            }
            if let Some(fn_slwa) = lfg_user32_sym::<unsafe extern "system" fn(isize, u32, u8, u32) -> i32>(
                b"user32.dll\0",
                b"SetLayeredWindowAttributes\0",
            ) {
                let _ = fn_slwa(hwnd, 0, 255, 2); // LWA_ALPHA = 2: enables true WS_EX_TRANSPARENT click-through
            }
            // Prevent DXGI Desktop Duplication from ever capturing our own overlay window!
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            let _ = RegisterHotKey(hwnd, 9001, MOD_CONTROL | MOD_ALT, 0x46); // Ctrl+Alt+F

            let hdc = GetDC(hwnd);
            let Some(mut backbuf) = OverlayBackbuffer::open(hdc, mon_w, mon_h) else {
                let _ = ReleaseDC(hwnd, hdc);
                let _ = UnregisterHotKey(hwnd, 9001);
                let _ = fn_destroy_wnd(hwnd);
                counters.running.store(false, Ordering::SeqCst);
                return;
            };
            let n_bytes = mon_w * mon_h * 4;
            let n_1080 = 1920usize * 1080 * 4;
            let mut prev_bgra = vec![0u8; n_bytes];
            let mut curr_bgra = vec![0u8; n_bytes];
            let mut synth_out = vec![0u8; n_bytes];
            let mut prev_1080 = if mon_w == 1920 && mon_h == 1080 { Vec::new() } else { vec![0u8; n_1080] };
            let mut curr_1080 = if mon_w == 1920 && mon_h == 1080 { Vec::new() } else { vec![0u8; n_1080] };
            let mut synth_1080 = vec![0u8; n_1080];
            let mut delayed_bgra = vec![0u8; n_bytes];
            let mut bidir_primed = false;
            struct FgTimerPriorityGuard {
                timer_on: bool,
                f_end: Option<unsafe extern "system" fn(u32) -> u32>,
            }
            impl Drop for FgTimerPriorityGuard {
                fn drop(&mut self) {
                    if self.timer_on {
                        if let Some(f) = self.f_end {
                            // SAFETY: Pairs with `timeBeginPeriod(1)` acquired in this thread.
                            unsafe { let _ = f(1); }
                        }
                    }
                }
            }
            let _fg_prio_guard = {
                type FnTimePeriod = unsafe extern "system" fn(u32) -> u32;
                type FnCurThr = unsafe extern "system" fn() -> isize;
                type FnSetPrio = unsafe extern "system" fn(isize, i32) -> i32;
                let f_beg = lfg_user32_sym::<FnTimePeriod>(b"winmm.dll\0", b"timeBeginPeriod\0");
                let f_end = lfg_user32_sym::<FnTimePeriod>(b"winmm.dll\0", b"timeEndPeriod\0");
                let timer_on = f_beg.map(|f| f(1) == 0).unwrap_or(false);
                if let (Some(fc), Some(fs)) = (
                    lfg_user32_sym::<FnCurThr>(b"kernel32.dll\0", b"GetCurrentThread\0"),
                    lfg_user32_sym::<FnSetPrio>(b"kernel32.dll\0", b"SetThreadPriority\0"),
                ) {
                    let _ = fs(fc(), 1); // THREAD_PRIORITY_ABOVE_NORMAL
                }
                FgTimerPriorityGuard { timer_on, f_end }
            };
            let dwm_hz = probe_dwm_vblank_timing().exact_hz;
            let mut tsr_gov = crate::hyperwin_tsr_ultra::TsrLiveGovernorState::new(60, dwm_hz);
            let mut pacer = LiveFgSyncPacer::new(dwm_hz);
            let mut delay_ring = super::AvDelayRingBuffer::new(n_bytes, 0);
            delay_ring.set_delay_ms(counters.audio_delay_ms.load(Ordering::Relaxed), pacer.vblank_ms);
            let mut last_src_rat = pacer.canonical_src_rational();
            let mut cadence_pll = FractionalCadencePll::new(last_src_rat.0, last_src_rat.1, dwm_hz.round().clamp(24.0, 480.0) as u32, 1);
            cadence_pll.dwm_slew_adjust(pacer.dwm_hz);

            let mut win_start = Instant::now();
            let mut last_unique_at: Option<Instant> = None;
            let mut last_work_ms = 2.0f64;
            let mut uniq_cnt = 0u32;
            let mut out_cnt = 0u32;
            let mut have_prev = false;
            let mut frame_seq = 0u64;
            let mut active_roi: Option<(u32, u32, u32, u32)> = None;

            while !counters.stop_flag.load(Ordering::Relaxed) {
                let mut m: Msg = std::mem::zeroed();
                while fn_peek(&mut m, 0, 0, 0, PM_REMOVE) != 0 {
                    if m.message == WM_HOTKEY || m.message == WM_CLOSE {
                        counters.stop_flag.store(true, Ordering::SeqCst);
                    }
                    fn_trans(&m);
                    fn_disp(&m);
                }
                if counters.stop_flag.load(Ordering::Relaxed) {
                    break;
                }

                let frame_start = Instant::now();
                let use_roi = if frame_seq % 30 == 0 { None } else { active_roi };
                let rc = backend.grab_with_roi(&mut curr_bgra, 4, use_roi);
                if rc == 0 {
                    frame_seq = frame_seq.saturating_add(1);
                    if !have_prev {
                        prev_bgra.copy_from_slice(&curr_bgra);
                        backbuf.present_vsync(hdc, &curr_bgra);
                        pacer.anchor_presented = true;
                        last_unique_at = Some(frame_start);
                        have_prev = true;
                        continue;
                    }
                    let (unique, is_cut) =
                        lfg_detect_unique_and_cut_roi(&prev_bgra, &curr_bgra, mon_w, mon_h, use_roi);
                    if unique {
                        delay_ring.set_delay_ms(counters.audio_delay_ms.load(Ordering::Relaxed), pacer.vblank_ms);
                        if delay_ring.delay_frames() > 0 && !delay_ring.push_and_pop(&curr_bgra, &mut delayed_bgra) {
                            prev_bgra.copy_from_slice(&curr_bgra);
                            continue;
                        }
                        if delay_ring.delay_frames() > 0 {
                            curr_bgra.copy_from_slice(&delayed_bgra);
                        }
                        if let CaptureBackend::Dxgi(s) = &backend {
                            let _ = s.wait_for_vblank();
                        }
                        uniq_cnt += 1;
                        if let Some(prev_t) = last_unique_at {
                            let dt_src_ms = prev_t.elapsed().as_secs_f64() * 1000.0;
                            pacer.observe_source_interval(dt_src_ms, last_work_ms);
                            let cur_rat = pacer.canonical_src_rational();
                            tsr_gov.update_source_fps(cur_rat.0 as f32 / cur_rat.1.max(1) as f32);
                            if cur_rat != last_src_rat {
                                last_src_rat = cur_rat;
                                cadence_pll = FractionalCadencePll::new(cur_rat.0, cur_rat.1, dwm_hz.round().clamp(24.0, 480.0) as u32, 1);
                                cadence_pll.dwm_slew_adjust(pacer.dwm_hz);
                            }
                        }
                        last_unique_at = Some(frame_start);

                        let prev_roi = active_roi;
                        if frame_seq % 15 == 1 {
                            let roi = detect_portrait_video_roi_baltrit64(&prev_bgra, &curr_bgra, mon_w, mon_h);
                            active_roi = if roi.is_portrait && roi.width < (mon_w as u32 * 5) / 6 {
                                Some((roi.x, roi.y, roi.width, roi.height))
                            } else {
                                None
                            };
                        }
                        if active_roi != prev_roi && use_roi.is_some() {
                            let _ = backend.grab(&mut curr_bgra, 4);
                        }
                        if is_cut {
                            counters.cut_fallbacks.fetch_add(1, Ordering::Relaxed);
                            bidir_primed = false;
                        }
                        let tick0 = cadence_pll.step_tick(
                            BalTrit64::ZERO,
                            if is_cut { BalTrit64::ALL_POS } else { BalTrit64::ZERO },
                        );
                        let phases = pacer.plan_subframe_phases(
                            target_mult,
                            is_cut || tick0.scene_cut_snapped,
                        );
                        out_cnt += present_subframes_paced(
                            &counters,
                            &mut pacer,
                            &mut backbuf,
                            hdc,
                            &prev_bgra,
                            &curr_bgra,
                            &mut prev_1080,
                            &mut curr_1080,
                            &mut synth_1080,
                            &mut synth_out,
                            mon_w,
                            mon_h,
                            &mut bidir_primed,
                            &mut tsr_gov,
                            if mon_w == 1920 && mon_h == 1080 { backend.cuda_direct_dev_bgra() } else { None },
                            active_roi,
                            &phases,
                            is_cut || tick0.scene_cut_snapped,
                            frame_start,
                        );
                        last_work_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
                        prev_bgra.copy_from_slice(&curr_bgra);
                    } else if !pacer.anchor_presented {
                        backbuf.present_vsync(hdc, &curr_bgra);
                        pacer.anchor_presented = true;
                        out_cnt += 1;
                    }
                } else if rc == DXGI_ERROR_ACCESS_LOST {
                    std::thread::sleep(Duration::from_millis(50));
                    if let Ok(new_sess) = open_dxgi_dup_session_for(target_display) {
                        if new_sess.width == mon_w && new_sess.height == mon_h {
                            backend = CaptureBackend::Dxgi(Box::new(new_sess));
                            have_prev = false;
                        }
                    }
                } else if rc == DXGI_ERROR_WAIT_TIMEOUT {
                    std::thread::sleep(Duration::from_millis(1));
                }

                let dt = win_start.elapsed().as_secs_f32();
                if dt >= 1.0 {
                    counters.src_fps_x10.store(((uniq_cnt as f32 * 10.0) / dt) as u32, Ordering::Relaxed);
                    counters.out_fps_x10.store(((out_cnt as f32 * 10.0) / dt) as u32, Ordering::Relaxed);
                    uniq_cnt = 0;
                    out_cnt = 0;
                    win_start = Instant::now();
                }
            }

            let _ = ReleaseDC(hwnd, hdc);
            let _ = UnregisterHotKey(hwnd, 9001);
            let _ = fn_destroy_wnd(hwnd);
            counters.running.store(false, Ordering::SeqCst);
        }
    }

    pub fn trigger_enable_hags_uac() -> String {
        let op = lfg_wide("runas");
        let exe = lfg_wide("reg.exe");
        let params = lfg_wide(r#"add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v HwSchMode /t REG_DWORD /d 2 /f"#);
        // SAFETY: Standard elevated `ShellExecuteW("runas", "reg.exe", ...)` updating `HwSchMode=2`.
        let rc = unsafe {
            ShellExecuteW(
                0,
                op.as_ptr(),
                exe.as_ptr(),
                params.as_ptr(),
                std::ptr::null(),
                0,
            )
        };
        if rc > 32 {
            "Requested HAGS (HwSchMode=2) via UAC; reboot to activate".to_string()
        } else {
            format!("HAGS UAC cancelled or failed (rc={})", rc)
        }
    }
}

pub fn probe_dxgi_dup_readiness() -> DxgiDupAudit {
    #[cfg(windows)]
    {
        win32_live_fg::probe_dxgi_dup()
    }
    #[cfg(not(windows))]
    {
        DxgiDupAudit {
            ok: false,
            note: "Windows-only DXGI Desktop Duplication".to_string(),
            ..DxgiDupAudit::default()
        }
    }
}

pub fn request_enable_hags_admin() -> String {
    #[cfg(windows)]
    {
        win32_live_fg::trigger_enable_hags_uac()
    }
    #[cfg(not(windows))]
    {
        "Windows-only HAGS registry toggle".to_string()
    }
}

/// Public non-blocking desktop capture handle reusing the Optimus-safe DXGI / GDI fallback stack.
pub struct LiveDesktopCapture {
    #[cfg(windows)]
    inner: win32_live_fg::CaptureBackend,
}

impl LiveDesktopCapture {
    pub fn open_desktop_capture() -> Result<Self, String> {
        #[cfg(windows)]
        {
            // SAFETY: Initializes DXGI Desktop Duplication (or GDI fallback) cleanly on the calling thread.
            let inner = unsafe {
                match win32_live_fg::open_dxgi_dup_session() {
                    Ok(s) => win32_live_fg::CaptureBackend::Dxgi(Box::new(s)),
                    Err(_) => win32_live_fg::CaptureBackend::Gdi(win32_live_fg::GdiRoiCapturer::open()?),
                }
            };
            Ok(Self { inner })
        }
        #[cfg(not(windows))]
        {
            Err("live_desktop_capture_windows_only".to_string())
        }
    }

    pub fn capture_dims(&self) -> (usize, usize) {
        #[cfg(windows)]
        { (self.inner.width(), self.inner.height()) }
        #[cfg(not(windows))]
        { (0, 0) }
    }

    pub fn is_dxgi(&self) -> bool {
        #[cfg(windows)]
        { matches!(self.inner, win32_live_fg::CaptureBackend::Dxgi(_)) }
        #[cfg(not(windows))]
        { false }
    }

    pub fn cuda_direct_dev_bgra(&self) -> Option<u64> {
        #[cfg(windows)]
        { self.inner.cuda_direct_dev_bgra() }
        #[cfg(not(windows))]
        { None }
    }

    pub fn grab_nonblocking(&self, dst: &mut [u8], timeout_ms: u32) -> i32 {
        #[cfg(windows)]
        // SAFETY: `self.inner` is a valid live capture backend and `dst` is caller-owned writable slice.
        { unsafe { self.inner.grab(dst, timeout_ms) } }
        #[cfg(not(windows))]
        { let _ = (dst, timeout_ms); -1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baltrit64_cadence_dedup_distinguishes_dup_motion_and_cut() {
        let (w, h) = (64usize, 32usize);
        let prev = vec![36u8; w * h * 4];
        let dup = vec![36u8; w * h * 4];
        assert_eq!(lfg_detect_unique_and_cut(&prev, &dup, w, h), (false, false));

        let mut moved = prev.clone();
        for y in 4..20 {
            for x in 10..28 {
                let k = (y * w + x) * 4;
                moved[k] = 180;
                moved[k + 1] = 180;
                moved[k + 2] = 180;
            }
        }
        assert_eq!(lfg_detect_unique_and_cut(&prev, &moved, w, h), (true, false));

        let cut = vec![235u8; w * h * 4];
        assert_eq!(lfg_detect_unique_and_cut(&prev, &cut, w, h), (true, true));
    }

    #[test]
    fn dxgi_dup_readiness_probe_is_safe_without_panicking() {
        let audit = probe_dxgi_dup_readiness();
        if audit.ok {
            assert!(audit.width >= 640 && audit.height >= 480);
            assert!(!audit.adapter_name.is_empty());
            assert!(!audit.capture_backend.is_empty());
        } else {
            assert!(!audit.note.is_empty());
        }
    }

    #[test]
    fn live_fg_sync_pacer_plans_anchor_final_phases_without_overrun() {
        let mut pacer = LiveFgSyncPacer::new(144.0009);
        for (src_ms, exp_slots) in [
            (41.7, 6u32),
            (40.0, 6u32),
            (33.3, 5u32),
            (16.6, 2u32),
        ] {
            let mut p = pacer.clone();
            p.observe_source_interval(src_ms, 2.5);
            let phases = p.plan_subframe_phases(2, false);
            assert_eq!(phases.len(), 2);
            let total_waits: u32 = phases.iter().map(|x| x.0).sum();
            assert_eq!(total_waits, exp_slots, "src_ms={}", src_ms);
            assert!((phases.last().copied().unwrap_or((0, 0.0)).1 - 1.0).abs() < 1e-5);
            assert!(phases[0].1 > 0.1 && phases[0].1 < 0.9);
        }
        pacer.observe_source_interval(41.66, 2.0);
        let cut = pacer.plan_subframe_phases(4, true);
        assert_eq!(cut, vec![(1, 1.0)]);

        let (w, h) = (128usize, 64usize);
        let prev = vec![32u8; w * h * 4];
        let mut curr = prev.clone();
        for y in 16..48 {
            for x in 48..80 {
                let k = (y * w + x) * 4;
                curr[k] = 200;
                curr[k + 1] = 200;
                curr[k + 2] = 200;
            }
        }
        let (uniq_roi, cut_roi) =
            lfg_detect_unique_and_cut_roi(&prev, &curr, w, h, Some((44, 12, 40, 40)));
        assert!(uniq_roi && !cut_roi);
    }

    #[test]
    fn av_delay_ring_buffer_handles_bt_lip_sync_fifo_and_clamp() {
        let mut buf = AvDelayRingBuffer::new(4, 0);
        let mut out = [0u8; 4];
        assert!(buf.push_and_pop(&[1, 2, 3, 4], &mut out));
        assert_eq!(out, [1, 2, 3, 4]);

        buf.set_delay_ms(50, 16.6667); // 3 frames at 60 Hz
        assert_eq!(buf.delay_frames(), 3);
        assert!(!buf.push_and_pop(&[10, 0, 0, 0], &mut out));
        assert!(!buf.push_and_pop(&[20, 0, 0, 0], &mut out));
        assert!(!buf.push_and_pop(&[30, 0, 0, 0], &mut out));
        assert!(buf.push_and_pop(&[40, 0, 0, 0], &mut out));
        assert_eq!(out[0], 10);
        assert!(buf.push_and_pop(&[50, 0, 0, 0], &mut out));
        assert_eq!(out[0], 20);

        buf.set_delay_ms(10_000, 6.944); // clamps to 32 max
        assert_eq!(buf.delay_frames(), 32);
    }

    #[test]
    fn live_fg_v5_pacer_udut_tropical_anyres_and_interop_probe() {
        let mut pacer = LiveFgSyncPacer::new(144.0);
        for _ in 0..8 {
            pacer.observe_source_interval(41.6667, 2.2);
        }
        assert_eq!(pacer.udut_steps, 8);
        assert!(pacer.tropical_jitter_drop_pct > 20.0);
        assert_eq!(pacer.canonical_src_rational(), (24, 1));
        assert!(!pacer.recommended_ofa_perf_tier().is_empty());

        let (sw, sh, dw, dh) = (8usize, 4usize, 16usize, 8usize);
        let mut src = vec![0u8; sw * sh * 4];
        for y in 0..sh {
            for x in 0..sw {
                let k = (y * sw + x) * 4;
                src[k] = (x * 30) as u8;
                src[k + 1] = (y * 60) as u8;
                src[k + 2] = 128;
                src[k + 3] = 255;
            }
        }
        let mut dst = vec![0u8; dw * dh * 4];
        resize_bgra_bilinear(&src, sw, sh, &mut dst, dw, dh);
        assert!(dst[(dh - 1) * dw * 4 + (dw - 1) * 4] > 180);
        assert_eq!(dst[3], 255);

        let audit = probe_dxgi_dup_readiness();
        println!(
            "LIVE_FG_AUDIT|ok={}|backend={}|zc={}|zc_note={}|tier={}|trop_jit_drop={:.1}%",
            audit.ok,
            audit.capture_backend,
            audit.d3d11_cuda_zerocopy_ok,
            audit.d3d11_cuda_note,
            pacer.recommended_ofa_perf_tier(),
            pacer.tropical_jitter_drop_pct
        );
    }

    #[test]
    fn live_fg_pacer_30hz_tv_clean_passthrough_and_24p_cadence() {
        let pacer = LiveFgSyncPacer::new(30.0);
        assert!((pacer.vblank_ms - 33.3333).abs() < 0.05, "vb={}", pacer.vblank_ms);
        assert!((pacer.tropical_half_period_ms - 33.3333).abs() < 0.2, "tp={}", pacer.tropical_half_period_ms);
        assert_eq!(pacer.plan_subframe_phases(2, false), vec![(1, 1.0)]);
    }
}
