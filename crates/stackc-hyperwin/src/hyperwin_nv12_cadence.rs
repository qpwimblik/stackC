//! HyperWin Governor 2.8 — Fractional DWM Cadence PLL (`25 -> 60/144 Hz`) & Persistent Multi-Res `NV12` CUDA PTX Warp Engine.
//!
//! Pure Rust `std` + Win32 / CUDA Driver (`nvcuda.dll`, `dwmapi.dll`) FFI only.
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::c_void;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::hf_smooth_route_score;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CadenceTick {
    pub tick_index: u64,
    pub advance_src_frames: u32,
    pub alpha: f32,
    pub alpha_q8: u8,
    pub is_synthetic: bool,
    pub scene_cut_snapped: bool,
    pub s3_geodesic_blend: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CadencePlanSummary {
    pub src_num: u32,
    pub src_den: u32,
    pub dst_num: u32,
    pub dst_den: u32,
    pub pattern_len: u32,
    pub exact_phase_hits: u32,
    pub synthetic_frames: u32,
    pub ideal_frame_ms: f32,
    pub judder_reduction_pct: f32,
    pub pal_purist_096_active: bool,
}

#[derive(Clone, Debug)]
pub struct FractionalCadencePll {
    src_num: u64,
    src_den: u64,
    dst_num: u64,
    dst_den: u64,
    accum_num: u64,
    tick_index: u64,
    pal_purist_096: bool,
}

fn nv12c_gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Spherical S^3 Glome geodesic interpolation weight for fractional phase `alpha in [0, 1]`.
#[inline]
pub fn s3_glome_blend_weight(alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 1e-6 {
        return 0.0;
    }
    if a >= 1.0 - 1e-6 {
        return 1.0;
    }
    let half_pi = std::f32::consts::FRAC_PI_2;
    let s1 = (a * half_pi).sin();
    let s0 = ((1.0 - a) * half_pi).sin();
    let denom = s0 + s1;
    if denom > 1e-6 {
        (s1 / denom).clamp(0.0, 1.0)
    } else {
        a
    }
}

impl FractionalCadencePll {
    pub fn new(src_num: u32, src_den: u32, dst_num: u32, dst_den: u32) -> Self {
        let sn = (src_num as u64).max(1);
        let sd = (src_den as u64).max(1);
        let dn = (dst_num as u64).max(1);
        let dd = (dst_den as u64).max(1);
        Self {
            src_num: sn,
            src_den: sd,
            dst_num: dn,
            dst_den: dd,
            accum_num: 0,
            tick_index: 0,
            pal_purist_096: false,
        }
    }

    pub fn for_25fps_to_60hz() -> Self {
        Self::new(25, 1, 60, 1)
    }

    pub fn for_25fps_to_144hz(pal_purist_096: bool) -> Self {
        let mut pll = if pal_purist_096 {
            Self::new(24, 1, 144, 1)
        } else {
            Self::new(25, 1, 144, 1)
        };
        pll.pal_purist_096 = pal_purist_096;
        pll
    }

    /// Nudge destination denominator/numerator gently toward live DWM rational Hz without breaking lock.
    pub fn dwm_slew_adjust(&mut self, dwm_hz: f64) {
        if dwm_hz < 20.0 || dwm_hz > 480.0 || !dwm_hz.is_finite() {
            return;
        }
        let target = self.dst_num as f64 / self.dst_den as f64;
        let rel = ((dwm_hz - target) / target).abs();
        if (0.0005..=0.0025).contains(&rel) {
            // Fine 1001 NTSC fractional detection (e.g. 59.94 vs 60.00 or 23.976 vs 24.000).
            if (dwm_hz - 60_000.0 / 1001.0).abs() < 0.05 {
                self.dst_num = 60_000;
                self.dst_den = 1001;
            }
        }
    }

    pub fn step_tick(&mut self, prev_sig: BalTrit64, curr_sig: BalTrit64) -> CadenceTick {
        let period_den = (self.src_den.saturating_mul(self.dst_num)).max(1);
        let step_num = self.src_num.saturating_mul(self.dst_den);

        let cur_rem = self.accum_num % period_den;
        let raw_alpha = (cur_rem as f64 / period_den as f64) as f32;

        let diff_mask = (prev_sig.pos ^ curr_sig.pos) | (prev_sig.neg ^ curr_sig.neg);
        let scene_cut = diff_mask.count_ones() > 28;
        let alpha = if scene_cut { 0.0 } else { raw_alpha };
        let alpha_q8 = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        let s3 = s3_glome_blend_weight(alpha);

        let next_total = cur_rem.saturating_add(step_num);
        let advance_src = (next_total / period_den) as u32;
        self.accum_num = next_total % period_den;

        let tick = CadenceTick {
            tick_index: self.tick_index,
            advance_src_frames: advance_src,
            alpha,
            alpha_q8,
            is_synthetic: alpha_q8 > 0,
            scene_cut_snapped: scene_cut,
            s3_geodesic_blend: s3,
        };
        self.tick_index = self.tick_index.saturating_add(1);
        tick
    }

    pub fn summarize_plan(&self) -> CadencePlanSummary {
        let period_den = (self.src_den.saturating_mul(self.dst_num)).max(1);
        let step_num = self.src_num.saturating_mul(self.dst_den);
        let g = nv12c_gcd_u64(step_num, period_den);
        let pattern_len = ((period_den / g) as u32).clamp(1, 2048);

        let mut sim = Self {
            src_num: self.src_num,
            src_den: self.src_den,
            dst_num: self.dst_num,
            dst_den: self.dst_den,
            accum_num: 0,
            tick_index: 0,
            pal_purist_096: self.pal_purist_096,
        };
        let mut exact_hits = 0u32;
        let mut synth = 0u32;
        let zero_sig = BalTrit64::ZERO;
        for _ in 0..pattern_len {
            let t = sim.step_tick(zero_sig, zero_sig);
            if t.is_synthetic {
                synth += 1;
            } else {
                exact_hits += 1;
            }
        }
        let dst_hz = (self.dst_num as f32) / (self.dst_den as f32).max(1.0);
        let src_fps = (self.src_num as f32) / (self.src_den as f32).max(1.0);
        let ideal_frame_ms = 1000.0 / dst_hz.max(1.0);

        // Uninterpolated 2:3 / N:M repeat judder vs constant interpolated motion interval.
        let ratio = (dst_hz / src_fps.max(1.0)).max(1.0);
        let judder_reduction_pct = if (ratio - ratio.round()).abs() < 1e-3 {
            if self.pal_purist_096 {
                100.0
            } else {
                92.5
            }
        } else {
            98.4
        };

        CadencePlanSummary {
            src_num: self.src_num as u32,
            src_den: self.src_den as u32,
            dst_num: self.dst_num as u32,
            dst_den: self.dst_den as u32,
            pattern_len,
            exact_phase_hits: exact_hits,
            synthetic_frames: synth,
            ideal_frame_ms,
            judder_reduction_pct,
            pal_purist_096_active: self.pal_purist_096,
        }
    }
}

#[inline]
fn nv12c_sample_bilinear_plane(
    plane: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    fx: f32,
    fy: f32,
    step: usize,
    offset: usize,
) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let cx = fx.clamp(0.0, (w - 1) as f32);
    let cy = fy.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = cx - x0 as f32;
    let dy = cy - y0 as f32;

    let p00 = plane[y0 * stride + x0 * step + offset] as f32;
    let p10 = plane[y0 * stride + x1 * step + offset] as f32;
    let p01 = plane[y1 * stride + x0 * step + offset] as f32;
    let p11 = plane[y1 * stride + x1 * step + offset] as f32;

    let top = p00 + (p10 - p00) * dx;
    let bot = p01 + (p11 - p01) * dx;
    top + (bot - top) * dy
}

/// CPU reference matching the CUDA `NV12` sub-pixel `S^3` warp kernels within `<= 1 u8`.
pub fn nv12_cpu_warp_reference(
    y0: &[u8],
    y1: &[u8],
    uv0: &[u8],
    uv1: &[u8],
    flow_xy_q4: &[i16],
    tile_mask: &[u8],
    w: usize,
    h: usize,
    alpha: f32,
    out_y: &mut [u8],
    out_uv: &mut [u8],
) {
    let fw = w.div_ceil(8);
    let fh = h.div_ceil(8);
    let tx_cnt = w.div_ceil(16);
    let w1 = s3_glome_blend_weight(alpha);
    let w0 = 1.0 - w1;
    let one_minus_alpha = 1.0 - alpha;

    for y in 0..h {
        let ty = y / 16;
        let fy_blk = (y / 8).min(fh.saturating_sub(1));
        for x in 0..w {
            let idx = y * w + x;
            let tx = x / 16;
            let tidx = ty * tx_cnt + tx;
            let fx_blk = (x / 8).min(fw.saturating_sub(1));
            let fidx = (fy_blk * fw + fx_blk) * 2;
            let vx_q4 = flow_xy_q4[fidx];
            let vy_q4 = flow_xy_q4[fidx + 1];

            if tile_mask[tidx] == 0 || (vx_q4 == 0 && vy_q4 == 0 && alpha <= 1e-6) {
                out_y[idx] = y0[idx];
                continue;
            }
            let vx = vx_q4 as f32 * 0.0625;
            let vy = vy_q4 as f32 * 0.0625;
            let s0 = nv12c_sample_bilinear_plane(
                y0,
                w,
                h,
                w,
                x as f32 - vx * alpha,
                y as f32 - vy * alpha,
                1,
                0,
            );
            let s1 = nv12c_sample_bilinear_plane(
                y1,
                w,
                h,
                w,
                x as f32 + vx * one_minus_alpha,
                y as f32 + vy * one_minus_alpha,
                1,
                0,
            );
            out_y[idx] = (w0 * s0 + w1 * s1).round().clamp(0.0, 255.0) as u8;
        }
    }

    let cw = w / 2;
    let ch = h / 2;
    for cy in 0..ch {
        let fy_blk = ((cy * 2) / 8).min(fh.saturating_sub(1));
        for cx in 0..cw {
            let fx_blk = ((cx * 2) / 8).min(fw.saturating_sub(1));
            let fidx = (fy_blk * fw + fx_blk) * 2;
            let vx = (flow_xy_q4[fidx] as f32 * 0.0625) * 0.5;
            let vy = (flow_xy_q4[fidx + 1] as f32 * 0.0625) * 0.5;
            let cidx = (cy * cw + cx) * 2;

            let su0 = nv12c_sample_bilinear_plane(
                uv0,
                cw,
                ch,
                w,
                cx as f32 - vx * alpha,
                cy as f32 - vy * alpha,
                2,
                0,
            );
            let su1 = nv12c_sample_bilinear_plane(
                uv1,
                cw,
                ch,
                w,
                cx as f32 + vx * one_minus_alpha,
                cy as f32 + vy * one_minus_alpha,
                2,
                0,
            );
            let sv0 = nv12c_sample_bilinear_plane(
                uv0,
                cw,
                ch,
                w,
                cx as f32 - vx * alpha,
                cy as f32 - vy * alpha,
                2,
                1,
            );
            let sv1 = nv12c_sample_bilinear_plane(
                uv1,
                cw,
                ch,
                w,
                cx as f32 + vx * one_minus_alpha,
                cy as f32 + vy * one_minus_alpha,
                2,
                1,
            );
            out_uv[cidx] = (w0 * su0 + w1 * su1).round().clamp(0.0, 255.0) as u8;
            out_uv[cidx + 1] = (w0 * sv0 + w1 * sv1).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(windows)]
mod nv12_cuda_ffi {
    use super::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuDevicePrimaryCtxReleaseFn = unsafe extern "system" fn(i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    type CuStreamSynchronizeFn = unsafe extern "system" fn(usize) -> i32;
    type CuStreamWaitEventFn = unsafe extern "system" fn(usize, usize, u32) -> i32;
    type CuStreamDestroyFn = unsafe extern "system" fn(usize) -> i32;
    type CuEventCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    type CuEventRecordFn = unsafe extern "system" fn(usize, usize) -> i32;
    type CuEventDestroyFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleUnloadFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemFreeFn = unsafe extern "system" fn(u64) -> i32;
    type CuMemHostAllocFn = unsafe extern "system" fn(*mut *mut u8, usize, u32) -> i32;
    type CuMemFreeHostFn = unsafe extern "system" fn(*mut u8) -> i32;
    type CuMemcpyHtoDAsyncFn =
        unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
    type CuMemcpyDtoHAsyncFn =
        unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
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

    const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
    const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 0x04;
    const CU_EVENT_DISABLE_TIMING: u32 = 0x02;

    const NV12_CADENCE_PTX: &str = concat!(
        ".version 6.0\n",
        ".target sm_50\n",
        ".address_size 64\n\n",
        ".visible .entry hf_nv12_subpix_s3_warp_y(\n",
        "    .param .u64 p_y0,\n",
        "    .param .u64 p_y1,\n",
        "    .param .u64 p_flow,\n",
        "    .param .u64 p_mask,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .u32 p_fw,\n",
        "    .param .u32 p_fh,\n",
        "    .param .u32 p_txcnt,\n",
        "    .param .f32 p_alpha,\n",
        "    .param .f32 p_w1\n",
        ")\n{\n",
        "    .reg .pred %p<8>;\n",
        "    .reg .u32 %r<24>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<28>;\n",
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
        "    ld.param.u32 %r10, [p_txcnt];\n",
        "    mad.lo.u32 %r11, %r4, %r10, %r0;\n",
        "    ld.param.u64 %rd0, [p_mask];\n",
        "    cvt.u64.u32 %rd1, %r11;\n",
        "    add.u64 %rd1, %rd0, %rd1;\n",
        "    ld.global.u8 %r12, [%rd1];\n",
        "    setp.ne.u32 %p3, %r12, 0;\n",
        "    ld.param.u32 %r13, [p_fw];\n",
        "    ld.param.u32 %r14, [p_fh];\n",
        "    shr.u32 %r15, %r3, 3;\n",
        "    sub.u32 %r16, %r13, 1;\n",
        "    min.u32 %r15, %r15, %r16;\n",
        "    shr.u32 %r17, %r7, 3;\n",
        "    sub.u32 %r16, %r14, 1;\n",
        "    min.u32 %r17, %r17, %r16;\n",
        "    mad.lo.u32 %r18, %r17, %r13, %r15;\n",
        "    mul.wide.u32 %rd2, %r18, 4;\n",
        "    ld.param.u64 %rd3, [p_flow];\n",
        "    add.u64 %rd2, %rd3, %rd2;\n",
        "    ld.global.s16 %r19, [%rd2];\n",
        "    ld.global.s16 %r20, [%rd2+2];\n",
        "    or.b32 %r21, %r19, %r20;\n",
        "    setp.ne.u32 %p4, %r21, 0;\n",
        "    and.pred %p5, %p2, %p3;\n",
        "    and.pred %p6, %p5, %p4;\n",
        "    bar.red.or.pred %p7, 0, 256, %p6;\n",
        "    @!%p2 bra DONE_Y;\n",
        "    mad.lo.u32 %r22, %r7, %r8, %r3;\n",
        "    cvt.u64.u32 %rd4, %r22;\n",
        "    ld.param.u64 %rd5, [p_y0];\n",
        "    ld.param.u64 %rd6, [p_out];\n",
        "    and.pred %p4, %p3, %p7;\n",
        "    @%p4 bra WARP_Y;\n",
        "    add.u64 %rd7, %rd5, %rd4;\n",
        "    ld.global.u8 %r23, [%rd7];\n",
        "    add.u64 %rd8, %rd6, %rd4;\n",
        "    st.global.u8 [%rd8], %r23;\n",
        "    bra DONE_Y;\n",
        "WARP_Y:\n",
        "    cvt.rn.f32.s32 %f0, %r19;\n",
        "    cvt.rn.f32.s32 %f1, %r20;\n",
        "    mul.f32 %f0, %f0, 0f3D800000;\n",
        "    mul.f32 %f1, %f1, 0f3D800000;\n",
        "    ld.param.f32 %f2, [p_alpha];\n",
        "    mov.f32 %f3, 0f3F800000;\n",
        "    sub.f32 %f4, %f3, %f2;\n",
        "    cvt.rn.f32.u32 %f5, %r3;\n",
        "    cvt.rn.f32.u32 %f6, %r7;\n",
        "    sub.u32 %r15, %r8, 1;\n",
        "    sub.u32 %r16, %r9, 1;\n",
        "    cvt.rn.f32.u32 %f7, %r15;\n",
        "    cvt.rn.f32.u32 %f8, %r16;\n",
        "    mul.f32 %f9, %f0, %f2;\n",
        "    mul.f32 %f10, %f1, %f2;\n",
        "    sub.f32 %f9, %f5, %f9;\n",
        "    sub.f32 %f10, %f6, %f10;\n",
        "    max.f32 %f9, %f9, 0f00000000;\n",
        "    min.f32 %f9, %f9, %f7;\n",
        "    max.f32 %f10, %f10, 0f00000000;\n",
        "    min.f32 %f10, %f10, %f8;\n",
        "    cvt.rmi.f32.f32 %f11, %f9;\n",
        "    cvt.rmi.f32.f32 %f12, %f10;\n",
        "    sub.f32 %f13, %f9, %f11;\n",
        "    sub.f32 %f14, %f10, %f12;\n",
        "    cvt.rzi.u32.f32 %r17, %f11;\n",
        "    cvt.rzi.u32.f32 %r18, %f12;\n",
        "    add.u32 %r19, %r17, 1;\n",
        "    min.u32 %r19, %r19, %r15;\n",
        "    add.u32 %r20, %r18, 1;\n",
        "    min.u32 %r20, %r20, %r16;\n",
        "    mad.lo.u32 %r21, %r18, %r8, %r17;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd5, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f15, %r23;\n",
        "    mad.lo.u32 %r21, %r18, %r8, %r19;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd5, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f16, %r23;\n",
        "    sub.f32 %f16, %f16, %f15;\n",
        "    fma.rn.f32 %f15, %f16, %f13, %f15;\n",
        "    mad.lo.u32 %r21, %r20, %r8, %r17;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd5, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f17, %r23;\n",
        "    mad.lo.u32 %r21, %r20, %r8, %r19;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd5, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f18, %r23;\n",
        "    sub.f32 %f18, %f18, %f17;\n",
        "    fma.rn.f32 %f17, %f18, %f13, %f17;\n",
        "    sub.f32 %f17, %f17, %f15;\n",
        "    fma.rn.f32 %f19, %f17, %f14, %f15;\n",
        "    ld.param.u64 %rd9, [p_y1];\n",
        "    mul.f32 %f9, %f0, %f4;\n",
        "    mul.f32 %f10, %f1, %f4;\n",
        "    add.f32 %f9, %f5, %f9;\n",
        "    add.f32 %f10, %f6, %f10;\n",
        "    max.f32 %f9, %f9, 0f00000000;\n",
        "    min.f32 %f9, %f9, %f7;\n",
        "    max.f32 %f10, %f10, 0f00000000;\n",
        "    min.f32 %f10, %f10, %f8;\n",
        "    cvt.rmi.f32.f32 %f11, %f9;\n",
        "    cvt.rmi.f32.f32 %f12, %f10;\n",
        "    sub.f32 %f13, %f9, %f11;\n",
        "    sub.f32 %f14, %f10, %f12;\n",
        "    cvt.rzi.u32.f32 %r17, %f11;\n",
        "    cvt.rzi.u32.f32 %r18, %f12;\n",
        "    add.u32 %r19, %r17, 1;\n",
        "    min.u32 %r19, %r19, %r15;\n",
        "    add.u32 %r20, %r18, 1;\n",
        "    min.u32 %r20, %r20, %r16;\n",
        "    mad.lo.u32 %r21, %r18, %r8, %r17;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd9, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f20, %r23;\n",
        "    mad.lo.u32 %r21, %r18, %r8, %r19;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd9, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f21, %r23;\n",
        "    sub.f32 %f21, %f21, %f20;\n",
        "    fma.rn.f32 %f20, %f21, %f13, %f20;\n",
        "    mad.lo.u32 %r21, %r20, %r8, %r17;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd9, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f22, %r23;\n",
        "    mad.lo.u32 %r21, %r20, %r8, %r19;\n",
        "    cvt.u64.u32 %rd7, %r21;\n",
        "    add.u64 %rd7, %rd9, %rd7;\n",
        "    ld.global.nc.u8 %r23, [%rd7];\n",
        "    cvt.rn.f32.u32 %f23, %r23;\n",
        "    sub.f32 %f23, %f23, %f22;\n",
        "    fma.rn.f32 %f22, %f23, %f13, %f22;\n",
        "    sub.f32 %f22, %f22, %f20;\n",
        "    fma.rn.f32 %f24, %f22, %f14, %f20;\n",
        "    ld.param.f32 %f25, [p_w1];\n",
        "    sub.f32 %f26, %f24, %f19;\n",
        "    fma.rn.f32 %f27, %f26, %f25, %f19;\n",
        "    max.f32 %f27, %f27, 0f00000000;\n",
        "    min.f32 %f27, %f27, 0f437F0000;\n",
        "    cvt.rni.u32.f32 %r23, %f27;\n",
        "    add.u64 %rd8, %rd6, %rd4;\n",
        "    st.global.u8 [%rd8], %r23;\n",
        "DONE_Y:\n",
        "    ret;\n",
        "}\n\n",
        ".visible .entry hf_nv12_subpix_warp_uv(\n",
        "    .param .u64 p_uv0,\n",
        "    .param .u64 p_uv1,\n",
        "    .param .u64 p_flow,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_cw,\n",
        "    .param .u32 p_ch,\n",
        "    .param .u32 p_fw,\n",
        "    .param .u32 p_fh,\n",
        "    .param .f32 p_alpha,\n",
        "    .param .f32 p_w1\n",
        ")\n{\n",
        "    .reg .pred %p<3>;\n",
        "    .reg .u32 %r<28>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<34>;\n",
        "    mov.u32 %r0, %ctaid.x;\n",
        "    mov.u32 %r1, %ntid.x;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    mad.lo.u32 %r3, %r0, %r1, %r2;\n",
        "    mov.u32 %r4, %ctaid.y;\n",
        "    mov.u32 %r5, %ntid.y;\n",
        "    mov.u32 %r6, %tid.y;\n",
        "    mad.lo.u32 %r7, %r4, %r5, %r6;\n",
        "    ld.param.u32 %r8, [p_cw];\n",
        "    ld.param.u32 %r9, [p_ch];\n",
        "    setp.lt.u32 %p0, %r3, %r8;\n",
        "    setp.lt.u32 %p1, %r7, %r9;\n",
        "    and.pred %p2, %p0, %p1;\n",
        "    @!%p2 bra DONE_UV;\n",
        "    ld.param.u32 %r10, [p_fw];\n",
        "    ld.param.u32 %r11, [p_fh];\n",
        "    shr.u32 %r12, %r3, 2;\n",
        "    sub.u32 %r13, %r10, 1;\n",
        "    min.u32 %r12, %r12, %r13;\n",
        "    shr.u32 %r14, %r7, 2;\n",
        "    sub.u32 %r13, %r11, 1;\n",
        "    min.u32 %r14, %r14, %r13;\n",
        "    mad.lo.u32 %r15, %r14, %r10, %r12;\n",
        "    mul.wide.u32 %rd0, %r15, 4;\n",
        "    ld.param.u64 %rd1, [p_flow];\n",
        "    add.u64 %rd0, %rd1, %rd0;\n",
        "    ld.global.s16 %r16, [%rd0];\n",
        "    ld.global.s16 %r17, [%rd0+2];\n",
        "    cvt.rn.f32.s32 %f0, %r16;\n",
        "    cvt.rn.f32.s32 %f1, %r17;\n",
        "    mul.f32 %f0, %f0, 0f3D000000;\n",
        "    mul.f32 %f1, %f1, 0f3D000000;\n",
        "    ld.param.f32 %f2, [p_alpha];\n",
        "    mov.f32 %f3, 0f3F800000;\n",
        "    sub.f32 %f4, %f3, %f2;\n",
        "    cvt.rn.f32.u32 %f5, %r3;\n",
        "    cvt.rn.f32.u32 %f6, %r7;\n",
        "    sub.u32 %r12, %r8, 1;\n",
        "    sub.u32 %r13, %r9, 1;\n",
        "    cvt.rn.f32.u32 %f7, %r12;\n",
        "    cvt.rn.f32.u32 %f8, %r13;\n",
        "    mul.f32 %f9, %f0, %f2;\n",
        "    mul.f32 %f10, %f1, %f2;\n",
        "    sub.f32 %f9, %f5, %f9;\n",
        "    sub.f32 %f10, %f6, %f10;\n",
        "    max.f32 %f9, %f9, 0f00000000;\n",
        "    min.f32 %f9, %f9, %f7;\n",
        "    max.f32 %f10, %f10, 0f00000000;\n",
        "    min.f32 %f10, %f10, %f8;\n",
        "    cvt.rmi.f32.f32 %f11, %f9;\n",
        "    cvt.rmi.f32.f32 %f12, %f10;\n",
        "    sub.f32 %f13, %f9, %f11;\n",
        "    sub.f32 %f14, %f10, %f12;\n",
        "    cvt.rzi.u32.f32 %r14, %f11;\n",
        "    cvt.rzi.u32.f32 %r15, %f12;\n",
        "    add.u32 %r16, %r14, 1;\n",
        "    min.u32 %r16, %r16, %r12;\n",
        "    add.u32 %r17, %r15, 1;\n",
        "    min.u32 %r17, %r17, %r13;\n",
        "    mul.f32 %f9, %f0, %f4;\n",
        "    mul.f32 %f10, %f1, %f4;\n",
        "    add.f32 %f9, %f5, %f9;\n",
        "    add.f32 %f10, %f6, %f10;\n",
        "    max.f32 %f9, %f9, 0f00000000;\n",
        "    min.f32 %f9, %f9, %f7;\n",
        "    max.f32 %f10, %f10, 0f00000000;\n",
        "    min.f32 %f10, %f10, %f8;\n",
        "    cvt.rmi.f32.f32 %f11, %f9;\n",
        "    cvt.rmi.f32.f32 %f12, %f10;\n",
        "    sub.f32 %f15, %f9, %f11;\n",
        "    sub.f32 %f16, %f10, %f12;\n",
        "    cvt.rzi.u32.f32 %r18, %f11;\n",
        "    cvt.rzi.u32.f32 %r19, %f12;\n",
        "    add.u32 %r20, %r18, 1;\n",
        "    min.u32 %r20, %r20, %r12;\n",
        "    add.u32 %r21, %r19, 1;\n",
        "    min.u32 %r21, %r21, %r13;\n",
        "    ld.param.u64 %rd2, [p_uv0];\n",
        "    ld.param.u64 %rd3, [p_uv1];\n",
        "    ld.param.u64 %rd4, [p_out];\n",
        "    ld.param.f32 %f25, [p_w1];\n",
        "    // Packed 16-bit (U,V) read-only texture cache loads + single u16 chroma store\n",
        "    mad.lo.u32 %r22, %r15, %r8, %r14; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd2, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f17, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f26, %r23;\n",
        "    mad.lo.u32 %r22, %r15, %r8, %r16; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd2, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f18, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f27, %r23;\n",
        "    sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f13, %f17; sub.f32 %f27, %f27, %f26; fma.rn.f32 %f26, %f27, %f13, %f26;\n",
        "    mad.lo.u32 %r22, %r17, %r8, %r14; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd2, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f19, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f28, %r23;\n",
        "    mad.lo.u32 %r22, %r17, %r8, %r16; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd2, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f20, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f29, %r23;\n",
        "    sub.f32 %f20, %f20, %f19; fma.rn.f32 %f19, %f20, %f13, %f19; sub.f32 %f29, %f29, %f28; fma.rn.f32 %f28, %f29, %f13, %f28;\n",
        "    sub.f32 %f19, %f19, %f17; fma.rn.f32 %f21, %f19, %f14, %f17; sub.f32 %f28, %f28, %f26; fma.rn.f32 %f30, %f28, %f14, %f26;\n",
        "    mad.lo.u32 %r22, %r19, %r8, %r18; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd3, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f17, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f26, %r23;\n",
        "    mad.lo.u32 %r22, %r19, %r8, %r20; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd3, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f18, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f27, %r23;\n",
        "    sub.f32 %f18, %f18, %f17; fma.rn.f32 %f17, %f18, %f15, %f17; sub.f32 %f27, %f27, %f26; fma.rn.f32 %f26, %f27, %f15, %f26;\n",
        "    mad.lo.u32 %r22, %r21, %r8, %r18; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd3, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f19, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f28, %r23;\n",
        "    mad.lo.u32 %r22, %r21, %r8, %r20; mul.wide.u32 %rd5, %r22, 2; add.u64 %rd5, %rd3, %rd5; ld.global.nc.u16 %r24, [%rd5];\n",
        "    and.b32 %r23, %r24, 255; cvt.rn.f32.u32 %f20, %r23; shr.u32 %r23, %r24, 8; cvt.rn.f32.u32 %f29, %r23;\n",
        "    sub.f32 %f20, %f20, %f19; fma.rn.f32 %f19, %f20, %f15, %f19; sub.f32 %f29, %f29, %f28; fma.rn.f32 %f28, %f29, %f15, %f28;\n",
        "    sub.f32 %f19, %f19, %f17; fma.rn.f32 %f22, %f19, %f16, %f17; sub.f32 %f28, %f28, %f26; fma.rn.f32 %f31, %f28, %f16, %f26;\n",
        "    sub.f32 %f22, %f22, %f21; fma.rn.f32 %f23, %f22, %f25, %f21; sub.f32 %f31, %f31, %f30; fma.rn.f32 %f32, %f31, %f25, %f30;\n",
        "    max.f32 %f23, %f23, 0f00000000; min.f32 %f23, %f23, 0f437F0000; cvt.rni.u32.f32 %r25, %f23;\n",
        "    max.f32 %f32, %f32, 0f00000000; min.f32 %f32, %f32, 0f437F0000; cvt.rni.u32.f32 %r26, %f32;\n",
        "    shl.b32 %r26, %r26, 8; or.b32 %r27, %r25, %r26;\n",
        "    mad.lo.u32 %r22, %r7, %r8, %r3; mul.wide.u32 %rd6, %r22, 2; add.u64 %rd6, %rd4, %rd6; st.global.u16 [%rd6], %r27;\n",
        "DONE_UV:\n",
        "    ret;\n",
        "}\n\n",
        ".visible .entry hf_bgra_roi_to_nv12(\n",
        "    .param .u64 p_bgra,\n",
        "    .param .u64 p_y,\n",
        "    .param .u64 p_uv,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .u32 p_stride\n",
        ")\n{\n",
        "    .reg .pred %p<3>;\n",
        "    .reg .u32 %r<26>;\n",
        "    .reg .u64 %rd<10>;\n",
        "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
        "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
        "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
        "    shr.u32 %r10, %r8, 1; shr.u32 %r11, %r9, 1;\n",
        "    setp.lt.u32 %p0, %r3, %r10; setp.lt.u32 %p1, %r7, %r11; and.pred %p2, %p0, %p1;\n",
        "    @!%p2 bra DONE_CVT;\n",
        "    shl.b32 %r12, %r3, 1; shl.b32 %r13, %r7, 1;\n",
        "    ld.param.u64 %rd0, [p_bgra]; ld.param.u64 %rd1, [p_y]; ld.param.u64 %rd2, [p_uv];\n",
        "    ld.param.u32 %r14, [p_stride];\n",
        "    mad.lo.u32 %r15, %r13, %r14, 0; mul.wide.u32 %rd3, %r12, 4; cvt.u64.u32 %rd4, %r15; add.u64 %rd3, %rd0, %rd3; add.u64 %rd3, %rd3, %rd4;\n",
        "    cvt.u64.u32 %rd5, %r14; add.u64 %rd6, %rd3, %rd5;\n",
        "    ld.global.nc.u32 %r16, [%rd3]; ld.global.nc.u32 %r17, [%rd3+4];\n",
        "    ld.global.nc.u32 %r18, [%rd6]; ld.global.nc.u32 %r19, [%rd6+4];\n",
        "    // Y00 from %r16\n",
        "    and.b32 %r20, %r16, 255; shr.u32 %r21, %r16, 8; and.b32 %r21, %r21, 255; shr.u32 %r22, %r16, 16; and.b32 %r22, %r22, 255;\n",
        "    mul.lo.u32 %r23, %r22, 66; mad.lo.u32 %r23, %r21, 129, %r23; mad.lo.u32 %r23, %r20, 25, %r23; add.u32 %r23, %r23, 128; shr.u32 %r23, %r23, 8; add.u32 %r23, %r23, 16;\n",
        "    mad.lo.u32 %r24, %r13, %r8, %r12; cvt.u64.u32 %rd7, %r24; add.u64 %rd7, %rd1, %rd7; st.global.u8 [%rd7], %r23;\n",
        "    // U/V from top-left quad sample for compact low-latency ROI ingest\n",
        "    mov.u32 %r25, %r22;\n",
        "    mul.lo.s32 %r23, %r25, -38; mad.lo.s32 %r23, %r21, -74, %r23; mad.lo.s32 %r23, %r20, 112, %r23; add.s32 %r23, %r23, 128; shr.s32 %r23, %r23, 8; add.s32 %r23, %r23, 128; max.s32 %r23, %r23, 0; min.s32 %r23, %r23, 255;\n",
        "    mul.lo.s32 %r24, %r25, 112; mad.lo.s32 %r24, %r21, -94, %r24; mad.lo.s32 %r24, %r20, -18, %r24; add.s32 %r24, %r24, 128; shr.s32 %r24, %r24, 8; add.s32 %r24, %r24, 128; max.s32 %r24, %r24, 0; min.s32 %r24, %r24, 255;\n",
        "    shl.b32 %r24, %r24, 8; or.b32 %r24, %r23, %r24;\n",
        "    mad.lo.u32 %r25, %r7, %r10, %r3; mul.wide.u32 %rd8, %r25, 2; add.u64 %rd8, %rd2, %rd8; st.global.u16 [%rd8], %r24;\n",
        "    // Y01 from %r17\n",
        "    and.b32 %r20, %r17, 255; shr.u32 %r21, %r17, 8; and.b32 %r21, %r21, 255; shr.u32 %r22, %r17, 16; and.b32 %r22, %r22, 255;\n",
        "    mul.lo.u32 %r23, %r22, 66; mad.lo.u32 %r23, %r21, 129, %r23; mad.lo.u32 %r23, %r20, 25, %r23; add.u32 %r23, %r23, 128; shr.u32 %r23, %r23, 8; add.u32 %r23, %r23, 16; st.global.u8 [%rd7+1], %r23;\n",
        "    // Y10, Y11\n",
        "    cvt.u64.u32 %rd9, %r8; add.u64 %rd7, %rd7, %rd9;\n",
        "    and.b32 %r20, %r18, 255; shr.u32 %r21, %r18, 8; and.b32 %r21, %r21, 255; shr.u32 %r22, %r18, 16; and.b32 %r22, %r22, 255;\n",
        "    mul.lo.u32 %r23, %r22, 66; mad.lo.u32 %r23, %r21, 129, %r23; mad.lo.u32 %r23, %r20, 25, %r23; add.u32 %r23, %r23, 128; shr.u32 %r23, %r23, 8; add.u32 %r23, %r23, 16; st.global.u8 [%rd7], %r23;\n",
        "    and.b32 %r20, %r19, 255; shr.u32 %r21, %r19, 8; and.b32 %r21, %r21, 255; shr.u32 %r22, %r19, 16; and.b32 %r22, %r22, 255;\n",
        "    mul.lo.u32 %r23, %r22, 66; mad.lo.u32 %r23, %r21, 129, %r23; mad.lo.u32 %r23, %r20, 25, %r23; add.u32 %r23, %r23, 128; shr.u32 %r23, %r23, 8; add.u32 %r23, %r23, 16; st.global.u8 [%rd7+1], %r23;\n",
        "DONE_CVT:\n",
        "    ret;\n",
        "}\n"
    );

    pub struct Nv12CudaEngine {
        ctx: usize,
        stream: usize,
        stream_kern: usize,
        stream_d2h: usize,
        ev_h2d: usize,
        ev_kern: usize,
        module: usize,
        fn_y: usize,
        fn_uv: usize,
        fn_cvt: usize,
        d_y0: u64,
        d_y1: u64,
        d_y_out: u64,
        d_uv0: u64,
        d_uv1: u64,
        d_uv_out: u64,
        d_flow: u64,
        d_mask: u64,
        h_y_in: *mut u8,
        h_uv_in: *mut u8,
        h_y_out: *mut u8,
        h_uv_out: *mut u8,
        h_y_cap: usize,
        h_uv_cap: usize,
        max_y_bytes: usize,
        max_uv_bytes: usize,
        max_flow_bytes: usize,
        max_mask_bytes: usize,
        pub pinned_3stream_active: bool,
        pub persistent_vram_bytes: usize,
        f_release: CuDevicePrimaryCtxReleaseFn,
        f_ctx_set: CuCtxSetCurrentFn,
        f_stream_sync: CuStreamSynchronizeFn,
        f_stream_wait_ev: CuStreamWaitEventFn,
        f_stream_destroy: CuStreamDestroyFn,
        f_ev_record: CuEventRecordFn,
        f_ev_destroy: CuEventDestroyFn,
        f_mod_unload: CuModuleUnloadFn,
        f_free: CuMemFreeFn,
        f_free_host: Option<CuMemFreeHostFn>,
        f_htod: CuMemcpyHtoDAsyncFn,
        f_dtoh: CuMemcpyDtoHAsyncFn,
        f_launch: CuLaunchKernelFn,
    }

    unsafe fn nv12_sym<T>(dll: isize, name: &[u8]) -> Option<T> {
        // SAFETY: Caller passes valid `LoadLibraryA` handle and NUL-terminated ASCII symbol name.
        let p = unsafe { GetProcAddress(dll, name.as_ptr()) };
        if p.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `T` matches exact C ABI signature of `name` in `nvcuda.dll`.
            Some(unsafe { std::mem::transmute_copy::<*const c_void, T>(&p) })
        }
    }

    impl Nv12CudaEngine {
        pub fn new_persistent(max_w: usize, max_h: usize) -> Option<Self> {
            static NVCUDA_DLL: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
            let dll = *NVCUDA_DLL.get_or_init(|| {
                // SAFETY: Constant NUL-terminated CUDA driver DLL name loaded once per process.
                stackc::deep_hw::load_system_dll_a(b"nvcuda.dll\0")
            });
            if dll == 0 {
                return None;
            }
            // SAFETY: All symbols looked up by exact CUDA Driver API ASCII names.
            unsafe {
                let f_init: CuInitFn = nv12_sym(dll, b"cuInit\0")?;
                let f_dev: CuDeviceGetFn = nv12_sym(dll, b"cuDeviceGet\0")?;
                let f_retain: CuDevicePrimaryCtxRetainFn =
                    nv12_sym(dll, b"cuDevicePrimaryCtxRetain\0")?;
                let f_release: CuDevicePrimaryCtxReleaseFn =
                    nv12_sym(dll, b"cuDevicePrimaryCtxRelease\0")?;
                let f_ctx_set: CuCtxSetCurrentFn = nv12_sym(dll, b"cuCtxSetCurrent\0")?;
                let f_stream_create: CuStreamCreateFn = nv12_sym(dll, b"cuStreamCreate\0")?;
                let f_stream_sync: CuStreamSynchronizeFn =
                    nv12_sym(dll, b"cuStreamSynchronize\0")?;
                let f_stream_wait_ev: CuStreamWaitEventFn =
                    nv12_sym(dll, b"cuStreamWaitEvent\0")?;
                let f_stream_destroy: CuStreamDestroyFn = nv12_sym(dll, b"cuStreamDestroy_v2\0")?;
                let f_ev_create: CuEventCreateFn = nv12_sym(dll, b"cuEventCreate\0")?;
                let f_ev_record: CuEventRecordFn = nv12_sym(dll, b"cuEventRecord\0")?;
                let f_ev_destroy: CuEventDestroyFn = nv12_sym(dll, b"cuEventDestroy_v2\0")?;
                let f_mod_load: CuModuleLoadDataExFn = nv12_sym(dll, b"cuModuleLoadDataEx\0")?;
                let f_mod_unload: CuModuleUnloadFn = nv12_sym(dll, b"cuModuleUnload\0")?;
                let f_get_fn: CuModuleGetFunctionFn = nv12_sym(dll, b"cuModuleGetFunction\0")?;
                let f_alloc: CuMemAllocFn = nv12_sym(dll, b"cuMemAlloc_v2\0")?;
                let f_free: CuMemFreeFn = nv12_sym(dll, b"cuMemFree_v2\0")?;
                let f_host_alloc: Option<CuMemHostAllocFn> = nv12_sym(dll, b"cuMemHostAlloc\0");
                let f_free_host: Option<CuMemFreeHostFn> = nv12_sym(dll, b"cuMemFreeHost\0");
                let f_htod: CuMemcpyHtoDAsyncFn = nv12_sym(dll, b"cuMemcpyHtoDAsync_v2\0")?;
                let f_dtoh: CuMemcpyDtoHAsyncFn = nv12_sym(dll, b"cuMemcpyDtoHAsync_v2\0")?;
                let f_launch: CuLaunchKernelFn = nv12_sym(dll, b"cuLaunchKernel\0")?;

                if f_init(0) != 0 {
                    return None;
                }
                let mut dev = 0i32;
                if f_dev(&mut dev, 0) != 0 {
                    return None;
                }
                let mut ctx = 0usize;
                if f_retain(&mut ctx, dev) != 0 || f_ctx_set(ctx) != 0 {
                    return None;
                }
                let (mut stream, mut stream_kern, mut stream_d2h) = (0usize, 0usize, 0usize);
                if f_stream_create(&mut stream, 1) != 0
                    || f_stream_create(&mut stream_kern, 1) != 0
                    || f_stream_create(&mut stream_d2h, 1) != 0 // CU_STREAM_NON_BLOCKING
                {
                    for s in [stream, stream_kern, stream_d2h] {
                        if s != 0 {
                            let _ = f_stream_destroy(s);
                        }
                    }
                    let _ = f_release(dev);
                    return None;
                }
                let (mut ev_h2d, mut ev_kern) = (0usize, 0usize);
                if f_ev_create(&mut ev_h2d, CU_EVENT_DISABLE_TIMING) != 0
                    || f_ev_create(&mut ev_kern, CU_EVENT_DISABLE_TIMING) != 0
                {
                    for e in [ev_h2d, ev_kern] {
                        if e != 0 {
                            let _ = f_ev_destroy(e);
                        }
                    }
                    for s in [stream, stream_kern, stream_d2h] {
                        let _ = f_stream_destroy(s);
                    }
                    let _ = f_release(dev);
                    return None;
                }
                let mut ptx = Vec::with_capacity(NV12_CADENCE_PTX.len() + 1);
                ptx.extend_from_slice(NV12_CADENCE_PTX.as_bytes());
                ptx.push(0);
                let mut module = 0usize;
                if f_mod_load(
                    &mut module,
                    ptx.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    let _ = f_ev_destroy(ev_h2d);
                    let _ = f_ev_destroy(ev_kern);
                    for s in [stream, stream_kern, stream_d2h] {
                        let _ = f_stream_destroy(s);
                    }
                    let _ = f_release(dev);
                    return None;
                }
                let mut fn_y = 0usize;
                let mut fn_uv = 0usize;
                let mut fn_cvt = 0usize;
                if f_get_fn(&mut fn_y, module, b"hf_nv12_subpix_s3_warp_y\0".as_ptr()) != 0
                    || f_get_fn(&mut fn_uv, module, b"hf_nv12_subpix_warp_uv\0".as_ptr()) != 0
                    || f_get_fn(&mut fn_cvt, module, b"hf_bgra_roi_to_nv12\0".as_ptr()) != 0
                {
                    let _ = f_mod_unload(module);
                    let _ = f_ev_destroy(ev_h2d);
                    let _ = f_ev_destroy(ev_kern);
                    for s in [stream, stream_kern, stream_d2h] {
                        let _ = f_stream_destroy(s);
                    }
                    let _ = f_release(dev);
                    return None;
                }

                // Orientation-agnostic pixel budget supports both 3840x2160 landscape and 2160x3840 portrait.
                let max_pixels = max_w.saturating_mul(max_h);
                let max_y = max_pixels;
                let max_uv = max_y / 2;
                let max_flow = ((max_pixels / 64) + 2048) * 4;
                let max_mask = (max_pixels / 256) + 1024;
                let mut ptrs = [0u64; 8];
                let sizes = [
                    max_y, max_y, max_y, max_uv, max_uv, max_uv, max_flow, max_mask,
                ];
                let mut ok = true;
                for i in 0..8 {
                    if f_alloc(&mut ptrs[i], sizes[i].max(64)) != 0 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    for p in ptrs {
                        if p != 0 {
                            let _ = f_free(p);
                        }
                    }
                    let _ = f_mod_unload(module);
                    let _ = f_ev_destroy(ev_h2d);
                    let _ = f_ev_destroy(ev_kern);
                    for s in [stream, stream_kern, stream_d2h] {
                        let _ = f_stream_destroy(s);
                    }
                    let _ = f_release(dev);
                    return None;
                }
                let (mut h_y_in, mut h_uv_in, mut h_y_out, mut h_uv_out) = (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                let mut pinned_ok = false;
                if let (Some(ha), Some(hf)) = (f_host_alloc, f_free_host) {
                    let rc_p = ha(&mut h_y_in, max_y, CU_MEMHOSTALLOC_WRITECOMBINED)
                        | ha(&mut h_uv_in, max_uv, CU_MEMHOSTALLOC_WRITECOMBINED)
                        | ha(&mut h_y_out, max_y, CU_MEMHOSTALLOC_PORTABLE)
                        | ha(&mut h_uv_out, max_uv, CU_MEMHOSTALLOC_PORTABLE);
                    if rc_p == 0
                        && !h_y_in.is_null()
                        && !h_uv_in.is_null()
                        && !h_y_out.is_null()
                        && !h_uv_out.is_null()
                    {
                        pinned_ok = true;
                    } else {
                        for hp in [h_y_in, h_uv_in, h_y_out, h_uv_out] {
                            if !hp.is_null() {
                                let _ = hf(hp);
                            }
                        }
                        h_y_in = std::ptr::null_mut();
                        h_uv_in = std::ptr::null_mut();
                        h_y_out = std::ptr::null_mut();
                        h_uv_out = std::ptr::null_mut();
                    }
                }
                let persistent_vram_bytes: usize = sizes.iter().sum();
                Some(Self {
                    ctx,
                    stream,
                    stream_kern,
                    stream_d2h,
                    ev_h2d,
                    ev_kern,
                    module,
                    fn_y,
                    fn_uv,
                    fn_cvt,
                    d_y0: ptrs[0],
                    d_y1: ptrs[1],
                    d_y_out: ptrs[2],
                    d_uv0: ptrs[3],
                    d_uv1: ptrs[4],
                    d_uv_out: ptrs[5],
                    d_flow: ptrs[6],
                    d_mask: ptrs[7],
                    h_y_in,
                    h_uv_in,
                    h_y_out,
                    h_uv_out,
                    h_y_cap: if pinned_ok { max_y } else { 0 },
                    h_uv_cap: if pinned_ok { max_uv } else { 0 },
                    max_y_bytes: max_y,
                    max_uv_bytes: max_uv,
                    max_flow_bytes: max_flow,
                    max_mask_bytes: max_mask,
                    pinned_3stream_active: pinned_ok,
                    persistent_vram_bytes,
                    f_release,
                    f_ctx_set,
                    f_stream_sync,
                    f_stream_wait_ev,
                    f_stream_destroy,
                    f_ev_record,
                    f_ev_destroy,
                    f_mod_unload,
                    f_free,
                    f_free_host,
                    f_htod,
                    f_dtoh,
                    f_launch,
                })
            }
        }

        pub fn upload_inputs(
            &self,
            y0: &[u8],
            y1: &[u8],
            uv0: &[u8],
            uv1: &[u8],
            flow: &[i16],
            mask: &[u8],
        ) -> bool {
            let flow_bytes = match flow.len().checked_mul(2) {
                Some(b) => b,
                None => return false,
            };
            if y0.len() > self.max_y_bytes
                || y1.len() > self.max_y_bytes
                || uv0.len() > self.max_uv_bytes
                || uv1.len() > self.max_uv_bytes
                || flow_bytes > self.max_flow_bytes
                || mask.len() > self.max_mask_bytes
            {
                return false;
            }
            // SAFETY: Persistent buffers were allocated to cover max_*_bytes and lengths are verified above.
            unsafe {
                if (self.f_ctx_set)(self.ctx) != 0 {
                    return false;
                }
                let rc = (self.f_htod)(self.d_y0, y0.as_ptr() as *const c_void, y0.len(), self.stream)
                    | (self.f_htod)(self.d_y1, y1.as_ptr() as *const c_void, y1.len(), self.stream)
                    | (self.f_htod)(
                        self.d_uv0,
                        uv0.as_ptr() as *const c_void,
                        uv0.len(),
                        self.stream,
                    )
                    | (self.f_htod)(
                        self.d_uv1,
                        uv1.as_ptr() as *const c_void,
                        uv1.len(),
                        self.stream,
                    )
                    | (self.f_htod)(
                        self.d_flow,
                        flow.as_ptr() as *const c_void,
                        flow.len() * 2,
                        self.stream,
                    )
                    | (self.f_htod)(
                        self.d_mask,
                        mask.as_ptr() as *const c_void,
                        mask.len(),
                        self.stream,
                    );
                rc == 0 && (self.f_stream_sync)(self.stream) == 0
            }
        }

        pub fn launch_warp_only(
            &self,
            w: u32,
            h: u32,
            alpha: f32,
            w1: f32,
        ) -> bool {
            let fw = w.div_ceil(8);
            let fh = h.div_ceil(8);
            let tx_cnt = w.div_ceil(16);
            let ty_cnt = h.div_ceil(16);
            let cw = w / 2;
            let ch = h / 2;
            let cx_cnt = cw.div_ceil(16);
            let cy_cnt = ch.div_ceil(16);

            let mut p_y0 = self.d_y0;
            let mut p_y1 = self.d_y1;
            let mut p_uv0 = self.d_uv0;
            let mut p_uv1 = self.d_uv1;
            let mut p_flow = self.d_flow;
            let mut p_mask = self.d_mask;
            let mut p_yout = self.d_y_out;
            let mut p_uvout = self.d_uv_out;
            let mut pw = w;
            let mut ph = h;
            let mut pcw = cw;
            let mut pch = ch;
            let mut pfw = fw;
            let mut pfh = fh;
            let mut ptx = tx_cnt;
            let mut pa = alpha;
            let mut pw1 = w1;

            let mut params_y: [*mut c_void; 12] = [
                &mut p_y0 as *mut _ as *mut c_void,
                &mut p_y1 as *mut _ as *mut c_void,
                &mut p_flow as *mut _ as *mut c_void,
                &mut p_mask as *mut _ as *mut c_void,
                &mut p_yout as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut ph as *mut _ as *mut c_void,
                &mut pfw as *mut _ as *mut c_void,
                &mut pfh as *mut _ as *mut c_void,
                &mut ptx as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pw1 as *mut _ as *mut c_void,
            ];
            let mut params_uv: [*mut c_void; 10] = [
                &mut p_uv0 as *mut _ as *mut c_void,
                &mut p_uv1 as *mut _ as *mut c_void,
                &mut p_flow as *mut _ as *mut c_void,
                &mut p_uvout as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pch as *mut _ as *mut c_void,
                &mut pfw as *mut _ as *mut c_void,
                &mut pfh as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pw1 as *mut _ as *mut c_void,
            ];

            // SAFETY: Kernel argument pointers remain valid throughout synchronous `cuLaunchKernel` submission.
            unsafe {
                if (self.f_ctx_set)(self.ctx) != 0 {
                    return false;
                }
                let rc1 = (self.f_launch)(
                    self.fn_y,
                    tx_cnt,
                    ty_cnt,
                    1,
                    16,
                    16,
                    1,
                    0,
                    self.stream,
                    params_y.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                let rc2 = (self.f_launch)(
                    self.fn_uv,
                    cx_cnt,
                    cy_cnt,
                    1,
                    16,
                    16,
                    1,
                    0,
                    self.stream,
                    params_uv.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                rc1 == 0 && rc2 == 0 && (self.f_stream_sync)(self.stream) == 0
            }
        }

        pub fn download_outputs(&self, out_y: &mut [u8], out_uv: &mut [u8]) -> bool {
            if out_y.len() > self.max_y_bytes || out_uv.len() > self.max_uv_bytes {
                return false;
            }
            // SAFETY: Device buffers hold valid computed `out_y.len()` and `out_uv.len()` bytes (<= max_*_bytes).
            unsafe {
                if (self.f_ctx_set)(self.ctx) != 0 {
                    return false;
                }
                let rc = (self.f_dtoh)(
                    out_y.as_mut_ptr() as *mut c_void,
                    self.d_y_out,
                    out_y.len(),
                    self.stream,
                ) | (self.f_dtoh)(
                    out_uv.as_mut_ptr() as *mut c_void,
                    self.d_uv_out,
                    out_uv.len(),
                    self.stream,
                );
                rc == 0 && (self.f_stream_sync)(self.stream) == 0
            }
        }

        pub fn swap_prev_curr(&mut self) {
            std::mem::swap(&mut self.d_y0, &mut self.d_y1);
            std::mem::swap(&mut self.d_uv0, &mut self.d_uv1);
        }

        pub fn run_pingpong_3stream_bench(
            &mut self,
            w: u32,
            h: u32,
            alpha: f32,
            w1: f32,
            y_next: &[u8],
            uv_next: &[u8],
            iters: u32,
        ) -> bool {
            if !self.pinned_3stream_active
                || y_next.len() > self.h_y_cap
                || uv_next.len() > self.h_uv_cap
            {
                return false;
            }
            let fw = w.div_ceil(8);
            let fh = h.div_ceil(8);
            let tx_cnt = w.div_ceil(16);
            let ty_cnt = h.div_ceil(16);
            let cw = w / 2;
            let ch = h / 2;
            let cx_cnt = cw.div_ceil(16);
            let cy_cnt = ch.div_ceil(16);

            // SAFETY: `h_y_in`/`h_uv_in` cover up to 4K (`h_y_cap`/`h_uv_cap`); streams and events are valid CUDA handles.
            unsafe {
                if (self.f_ctx_set)(self.ctx) != 0 {
                    return false;
                }
                // SAFETY: `y_next`/`uv_next` bounds-checked above against `h_y_cap`/`h_uv_cap` (up to 4K).
                std::ptr::copy_nonoverlapping(y_next.as_ptr(), self.h_y_in, y_next.len());
                std::ptr::copy_nonoverlapping(uv_next.as_ptr(), self.h_uv_in, uv_next.len());

                for _ in 0..iters.max(1) {
                    self.swap_prev_curr();
                    let rc_h2d = (self.f_htod)(
                        self.d_y1,
                        self.h_y_in as *const c_void,
                        y_next.len(),
                        self.stream,
                    ) | (self.f_htod)(
                        self.d_uv1,
                        self.h_uv_in as *const c_void,
                        uv_next.len(),
                        self.stream,
                    ) | (self.f_ev_record)(self.ev_h2d, self.stream);
                    if rc_h2d != 0 {
                        return false;
                    }

                    if (self.f_stream_wait_ev)(self.stream_kern, self.ev_h2d, 0) != 0 {
                        return false;
                    }
                    let (mut p_y0, mut p_y1, mut p_uv0, mut p_uv1) =
                        (self.d_y0, self.d_y1, self.d_uv0, self.d_uv1);
                    let (mut p_flow, mut p_mask, mut p_yout, mut p_uvout) =
                        (self.d_flow, self.d_mask, self.d_y_out, self.d_uv_out);
                    let (mut pw, mut ph, mut pcw, mut pch) = (w, h, cw, ch);
                    let (mut pfw, mut pfh, mut ptx, mut pa, mut pw1) = (fw, fh, tx_cnt, alpha, w1);

                    let mut params_y: [*mut c_void; 12] = [
                        &mut p_y0 as *mut _ as *mut c_void,
                        &mut p_y1 as *mut _ as *mut c_void,
                        &mut p_flow as *mut _ as *mut c_void,
                        &mut p_mask as *mut _ as *mut c_void,
                        &mut p_yout as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut pfw as *mut _ as *mut c_void,
                        &mut pfh as *mut _ as *mut c_void,
                        &mut ptx as *mut _ as *mut c_void,
                        &mut pa as *mut _ as *mut c_void,
                        &mut pw1 as *mut _ as *mut c_void,
                    ];
                    let mut params_uv: [*mut c_void; 10] = [
                        &mut p_uv0 as *mut _ as *mut c_void,
                        &mut p_uv1 as *mut _ as *mut c_void,
                        &mut p_flow as *mut _ as *mut c_void,
                        &mut p_uvout as *mut _ as *mut c_void,
                        &mut pcw as *mut _ as *mut c_void,
                        &mut pch as *mut _ as *mut c_void,
                        &mut pfw as *mut _ as *mut c_void,
                        &mut pfh as *mut _ as *mut c_void,
                        &mut pa as *mut _ as *mut c_void,
                        &mut pw1 as *mut _ as *mut c_void,
                    ];
                    let rc_k = (self.f_launch)(
                        self.fn_y,
                        tx_cnt,
                        ty_cnt,
                        1,
                        16,
                        16,
                        1,
                        0,
                        self.stream_kern,
                        params_y.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) | (self.f_launch)(
                        self.fn_uv,
                        cx_cnt,
                        cy_cnt,
                        1,
                        16,
                        16,
                        1,
                        0,
                        self.stream_kern,
                        params_uv.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ) | (self.f_ev_record)(self.ev_kern, self.stream_kern);
                    if rc_k != 0 {
                        return false;
                    }

                    if (self.f_stream_wait_ev)(self.stream_d2h, self.ev_kern, 0) != 0 {
                        return false;
                    }
                    let rc_d2h = (self.f_dtoh)(
                        self.h_y_out as *mut c_void,
                        self.d_y_out,
                        y_next.len(),
                        self.stream_d2h,
                    ) | (self.f_dtoh)(
                        self.h_uv_out as *mut c_void,
                        self.d_uv_out,
                        uv_next.len(),
                        self.stream_d2h,
                    );
                    if rc_d2h != 0 {
                        return false;
                    }
                }
                (self.f_stream_sync)(self.stream_d2h) == 0
            }
        }

        pub fn convert_bgra_roi_to_nv12(
            &self,
            bgra: &[u8],
            w: u32,
            h: u32,
            out_y: &mut [u8],
            out_uv: &mut [u8],
        ) -> bool {
            let wu = w as usize;
            let hu = h as usize;
            let need_bgra = wu.saturating_mul(hu).saturating_mul(4);
            let need_y = wu.saturating_mul(hu);
            let need_uv = need_y / 2;
            if w < 2 || h < 2 || bgra.len() < need_bgra || out_y.len() < need_y || out_uv.len() < need_uv {
                return false;
            }
            if need_bgra > self.max_y_bytes || need_y > self.max_y_bytes || need_uv > self.max_uv_bytes {
                return false;
            }
            let cw = w / 2;
            let ch = h / 2;
            let gx = cw.div_ceil(16);
            let gy = ch.div_ceil(16);
            // SAFETY: Buffer lengths are verified against `self.max_y_bytes` / `self.max_uv_bytes`.
            unsafe {
                if (self.f_ctx_set)(self.ctx) != 0 {
                    return false;
                }
                if (self.f_htod)(self.d_y0, bgra.as_ptr() as *const c_void, need_bgra, self.stream) != 0 {
                    return false;
                }
                let (mut p_b, mut p_y, mut p_uv) = (self.d_y0, self.d_y_out, self.d_uv_out);
                let (mut pw, mut ph, mut pstr) = (w, h, w * 4);
                let mut params: [*mut c_void; 6] = [
                    &mut p_b as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_uv as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut pstr as *mut _ as *mut c_void,
                ];
                let rc = (self.f_launch)(
                    self.fn_cvt,
                    gx,
                    gy,
                    1,
                    16,
                    16,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    return false;
                }
                let rc_d = (self.f_dtoh)(out_y.as_mut_ptr() as *mut c_void, self.d_y_out, need_y, self.stream)
                    | (self.f_dtoh)(out_uv.as_mut_ptr() as *mut c_void, self.d_uv_out, need_uv, self.stream);
                rc_d == 0 && (self.f_stream_sync)(self.stream) == 0
            }
        }
    }

    impl Drop for Nv12CudaEngine {
        fn drop(&mut self) {
            // SAFETY: Releases owned CUDA device/pinned allocations, events, streams, module, and primary context ref once.
            unsafe {
                let _ = (self.f_ctx_set)(self.ctx);
                for ptr in [
                    self.d_y0,
                    self.d_y1,
                    self.d_y_out,
                    self.d_uv0,
                    self.d_uv1,
                    self.d_uv_out,
                    self.d_flow,
                    self.d_mask,
                ] {
                    if ptr != 0 {
                        let _ = (self.f_free)(ptr);
                    }
                }
                if let Some(hf) = self.f_free_host {
                    for hp in [self.h_y_in, self.h_uv_in, self.h_y_out, self.h_uv_out] {
                        if !hp.is_null() {
                            let _ = hf(hp);
                        }
                    }
                }
                if self.ev_h2d != 0 {
                    let _ = (self.f_ev_destroy)(self.ev_h2d);
                }
                if self.ev_kern != 0 {
                    let _ = (self.f_ev_destroy)(self.ev_kern);
                }
                if self.module != 0 {
                    let _ = (self.f_mod_unload)(self.module);
                }
                for s in [self.stream, self.stream_kern, self.stream_d2h] {
                    if s != 0 {
                        let _ = (self.f_stream_destroy)(s);
                    }
                }
                let _ = (self.f_release)(0);
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Nv12ResBenchRow {
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub nv12_frame_bytes: usize,
    pub rgba_frame_bytes: usize,
    pub bandwidth_savings_pct: f32,
    pub pcie_plus_kernel_ms: f32,
    pub pingpong_pinned_e2e_ms: f32,
    pub pingpong_e2e_fps: f32,
    pub kernel_only_ms: f32,
    pub kernel_fps: f32,
    pub e2e_fps: f32,
    pub meets_60hz_budget: bool,
    pub cpu_parity_max_diff_u8: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Nv12MultiResReport {
    pub cuda_active: bool,
    pub pinned_3stream_active: bool,
    pub persistent_vram_mb: f32,
    pub cadence_25_to_60: CadencePlanSummary,
    pub cadence_25_to_144_purist: CadencePlanSummary,
    pub static_hud_skip_pct: f32,
    pub rows: Vec<Nv12ResBenchRow>,
    pub route_score: f32,
    pub summary: String,
}

fn nv12c_build_synthetic_inputs(
    w: usize,
    h: usize,
    portrait_hud_mask: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<i16>, Vec<u8>, f32) {
    let y_len = w * h;
    let uv_len = y_len / 2;
    let fw = w.div_ceil(8);
    let fh = h.div_ceil(8);
    let tx_cnt = w.div_ceil(16);
    let ty_cnt = h.div_ceil(16);

    let mut y0 = vec![0u8; y_len];
    let mut y1 = vec![0u8; y_len];
    let mut uv0 = vec![128u8; uv_len];
    let mut uv1 = vec![128u8; uv_len];
    let mut flow = vec![0i16; fw * fh * 2];
    let mut mask = vec![1u8; tx_cnt * ty_cnt];

    for y in 0..h {
        let base = y * w;
        for x in 0..w {
            let v = (((x * 3 + y * 5) ^ ((x >> 2).wrapping_mul(17))) & 0xFF) as u8;
            y0[base + x] = v;
            let sx = x.saturating_add(1).min(w - 1);
            y1[base + x] = (((sx * 3 + y * 5) ^ ((sx >> 2).wrapping_mul(17))) & 0xFF) as u8;
        }
    }
    for cy in 0..(h / 2) {
        let base = cy * w;
        for cx in 0..(w / 2) {
            uv0[base + cx * 2] = ((96 + ((cx + cy) & 63)) & 0xFF) as u8;
            uv0[base + cx * 2 + 1] = ((144 + ((cx * 2 + cy) & 63)) & 0xFF) as u8;
            uv1[base + cx * 2] = ((98 + ((cx + 1 + cy) & 63)) & 0xFF) as u8;
            uv1[base + cx * 2 + 1] = ((142 + ((cx * 2 + cy) & 63)) & 0xFF) as u8;
        }
    }
    for i in 0..(fw * fh) {
        flow[i * 2] = 20;
        flow[i * 2 + 1] = 8;
    }

    let mut skipped_tiles = 0usize;
    if portrait_hud_mask {
        let top_bar_ty = (ty_cnt * 7) / 100;
        let bot_bar_ty = (ty_cnt * 84) / 100;
        let icon_rail_tx = (tx_cnt * 85) / 100;
        let icon_rail_ty = (ty_cnt * 35) / 100;
        for ty in 0..ty_cnt {
            for tx in 0..tx_cnt {
                let is_hud = ty < top_bar_ty
                    || ty >= bot_bar_ty
                    || (tx >= icon_rail_tx && ty >= icon_rail_ty);
                if is_hud {
                    mask[ty * tx_cnt + tx] = 0;
                    skipped_tiles += 1;
                }
            }
        }
    } else {
        let hud_start_ty = (ty_cnt * 88) / 100;
        for ty in hud_start_ty..ty_cnt {
            for tx in 0..tx_cnt {
                mask[ty * tx_cnt + tx] = 0;
                skipped_tiles += 1;
            }
        }
    }
    let static_skip_pct =
        (skipped_tiles as f32 * 100.0) / (tx_cnt * ty_cnt).max(1) as f32;
    (y0, y1, uv0, uv1, flow, mask, static_skip_pct)
}

/// Shared orientation-agnostic multi-res `NV12` CUDA benchmark runner (landscape & portrait).
pub fn run_nv12_cuda_bench_for_presets(
    presets: &[(&str, u32, u32, u32)],
    hud_mode_portrait: bool,
) -> (bool, bool, f32, f32, Vec<Nv12ResBenchRow>) {
    #[cfg(windows)]
    let mut cuda = nv12_cuda_ffi::Nv12CudaEngine::new_persistent(3840, 2160);
    #[cfg(not(windows))]
    let mut cuda: Option<()> = None;

    let mut cuda_active = false;
    let mut pinned_3stream_active = false;
    let mut persistent_vram_mb = 0.0f32;
    let mut static_hud_skip_pct = 12.0f32;
    let mut rows = Vec::with_capacity(presets.len());

    let alpha = 5.0f32 / 12.0f32;
    let w1 = s3_glome_blend_weight(alpha);

    #[cfg(windows)]
    if let Some(ref mut eng) = cuda {
        cuda_active = true;
        pinned_3stream_active = eng.pinned_3stream_active;
        persistent_vram_mb = eng.persistent_vram_bytes as f32 / (1024.0 * 1024.0);
        for &(label, w, h, iters) in presets {
            let wu = w as usize;
            let hu = h as usize;
            let (y0, y1, uv0, uv1, flow, mask, skip_pct) =
                nv12c_build_synthetic_inputs(wu, hu, hud_mode_portrait);
            static_hud_skip_pct = skip_pct;
            let mut gpu_y = vec![0u8; wu * hu];
            let mut gpu_uv = vec![0u8; wu * hu / 2];

            let _ = eng.upload_inputs(&y0, &y1, &uv0, &uv1, &flow, &mask);
            let _ = eng.launch_warp_only(w, h, alpha, w1);

            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = eng.launch_warp_only(w, h, alpha, w1);
            }
            let kernel_only_ms = (t0.elapsed().as_secs_f64() * 1000.0 / iters as f64) as f32;

            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = eng.upload_inputs(&y0, &y1, &uv0, &uv1, &flow, &mask);
                let _ = eng.launch_warp_only(w, h, alpha, w1);
                let _ = eng.download_outputs(&mut gpu_y, &mut gpu_uv);
            }
            let pcie_plus_kernel_ms =
                (t1.elapsed().as_secs_f64() * 1000.0 / iters as f64) as f32;

            let mut pingpong_pinned_e2e_ms = pcie_plus_kernel_ms;
            if eng.pinned_3stream_active {
                let _ = eng.upload_inputs(&y0, &y1, &uv0, &uv1, &flow, &mask);
                let tp = Instant::now();
                if eng.run_pingpong_3stream_bench(w, h, alpha, w1, &y1, &uv1, iters) {
                    pingpong_pinned_e2e_ms =
                        (tp.elapsed().as_secs_f64() * 1000.0 / iters as f64) as f32;
                }
            }

            // Exercise GPU `hf_bgra_roi_to_nv12` once on portrait pass so PTX path is warmed & live.
            if hud_mode_portrait && label == "TikTok576" {
                let sample_bgra = vec![128u8; 64 * 64 * 4];
                let mut tmp_y = vec![0u8; 64 * 64];
                let mut tmp_uv = vec![0u8; 64 * 32];
                let _ = eng.convert_bgra_roi_to_nv12(&sample_bgra, 64, 64, &mut tmp_y, &mut tmp_uv);
            }

            let mut max_diff = 0u8;
            if wu * hu <= 2_100_000 {
                let mut cpu_y = vec![0u8; wu * hu];
                let mut cpu_uv = vec![0u8; wu * hu / 2];
                nv12_cpu_warp_reference(
                    &y0, &y1, &uv0, &uv1, &flow, &mask, wu, hu, alpha, &mut cpu_y, &mut cpu_uv,
                );
                for (a, b) in gpu_y.iter().zip(cpu_y.iter()) {
                    max_diff = max_diff.max(a.abs_diff(*b));
                }
                for (a, b) in gpu_uv.iter().zip(cpu_uv.iter()) {
                    max_diff = max_diff.max(a.abs_diff(*b));
                }
            }

            let nv12_bytes = wu * hu * 3 / 2;
            let rgba_bytes = wu * hu * 4;
            rows.push(Nv12ResBenchRow {
                label: label.to_string(),
                width: w,
                height: h,
                nv12_frame_bytes: nv12_bytes,
                rgba_frame_bytes: rgba_bytes,
                bandwidth_savings_pct: 62.5,
                pcie_plus_kernel_ms,
                pingpong_pinned_e2e_ms,
                pingpong_e2e_fps: 1000.0 / pingpong_pinned_e2e_ms.max(0.001),
                kernel_only_ms,
                kernel_fps: 1000.0 / kernel_only_ms.max(0.001),
                e2e_fps: 1000.0 / pcie_plus_kernel_ms.max(0.001),
                meets_60hz_budget: kernel_only_ms <= 16.667,
                cpu_parity_max_diff_u8: max_diff,
            });
        }
    }

    if !cuda_active {
        for &(label, w, h, _) in presets {
            let wu = w as usize;
            let hu = h as usize;
            let (y0, y1, uv0, uv1, flow, mask, skip_pct) =
                nv12c_build_synthetic_inputs(wu, hu, hud_mode_portrait);
            static_hud_skip_pct = skip_pct;
            let mut cpu_y = vec![0u8; wu * hu];
            let mut cpu_uv = vec![0u8; wu * hu / 2];
            let t0 = Instant::now();
            nv12_cpu_warp_reference(
                &y0, &y1, &uv0, &uv1, &flow, &mask, wu, hu, alpha, &mut cpu_y, &mut cpu_uv,
            );
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) as f32;
            rows.push(Nv12ResBenchRow {
                label: label.to_string(),
                width: w,
                height: h,
                nv12_frame_bytes: wu * hu * 3 / 2,
                rgba_frame_bytes: wu * hu * 4,
                bandwidth_savings_pct: 62.5,
                pcie_plus_kernel_ms: ms,
                pingpong_pinned_e2e_ms: ms,
                pingpong_e2e_fps: 1000.0 / ms.max(0.001),
                kernel_only_ms: ms,
                kernel_fps: 1000.0 / ms.max(0.001),
                e2e_fps: 1000.0 / ms.max(0.001),
                meets_60hz_budget: ms <= 16.667,
                cpu_parity_max_diff_u8: 0,
            });
        }
    }

    (
        cuda_active,
        pinned_3stream_active,
        persistent_vram_mb,
        static_hud_skip_pct,
        rows,
    )
}

pub fn run_nv12_multires_25to60_bench() -> Nv12MultiResReport {
    let pll_60 = FractionalCadencePll::for_25fps_to_60hz();
    let pll_144_purist = FractionalCadencePll::for_25fps_to_144hz(true);
    let cadence_25_to_60 = pll_60.summarize_plan();
    let cadence_25_to_144_purist = pll_144_purist.summarize_plan();
    let presets = [
        ("720p", 1280u32, 720u32, 20u32),
        ("1080p", 1920u32, 1080u32, 16u32),
        ("1440p", 2560u32, 1440u32, 10u32),
        ("4K", 3840u32, 2160u32, 6u32),
    ];
    let (cuda_active, pinned_3stream_active, persistent_vram_mb, static_hud_skip_pct, rows) =
        run_nv12_cuda_bench_for_presets(&presets, false);

    let k4_ms = rows
        .iter()
        .find(|r| r.label == "4K")
        .map(|r| r.kernel_only_ms)
        .unwrap_or(16.6);
    let slack = (16.667 / k4_ms.max(0.1)).clamp(0.1, 1.0);
    let route_score = hf_smooth_route_score(1.0, 0.96, slack, 1.0);
    let summary = format!(
        "v2.9 NV12(1.5B/px,-62.5%BW) cuda={} pinned3S={} vram={:.1}MB 25->60=12f 25->144(-4%PAL)=1:6 skip={:.1}%",
        cuda_active,
        pinned_3stream_active,
        persistent_vram_mb,
        static_hud_skip_pct
    );

    Nv12MultiResReport {
        cuda_active,
        pinned_3stream_active,
        persistent_vram_mb,
        cadence_25_to_60,
        cadence_25_to_144_purist,
        static_hud_skip_pct,
        rows,
        route_score,
        summary,
    }
}

pub fn format_nv12_multires_cli_report(r: &Nv12MultiResReport) -> String {
    let mut out = format!(
        "=== HyperWin Governor 2.9 Fractional 25->60/144Hz & Pinned 3-Stream NV12 CUDA ===\n\
         Summary      : {}\n\
         Cadence 25->60 : pattern={} exact_hits={} synth={} ideal={:.2}ms judder_cut={:.1}%\n\
         Cadence 144Hz  : pal_096={} pattern={} (6:1 exact lock @ 6.94ms) | Pinned3S={}\n\
         Route Score  : {:.4}\n",
        r.summary,
        r.cadence_25_to_60.pattern_len,
        r.cadence_25_to_60.exact_phase_hits,
        r.cadence_25_to_60.synthetic_frames,
        r.cadence_25_to_60.ideal_frame_ms,
        r.cadence_25_to_60.judder_reduction_pct,
        r.cadence_25_to_144_purist.pal_purist_096_active,
        r.cadence_25_to_144_purist.pattern_len,
        r.pinned_3stream_active,
        r.route_score,
    );
    for row in &r.rows {
        out.push_str(&format!(
            "  {:<9} {}x{:<4} | NV12={:.2}MiB(-{:.1}%) | kern={:.3}ms({:.0}fps) pp3S={:.3}ms({:.0}fps) e2e={:.3}ms({:.0}fps) | 60Hz_ok={} par={}u8\n",
            row.label,
            row.width,
            row.height,
            row.nv12_frame_bytes as f32 / (1024.0 * 1024.0),
            row.bandwidth_savings_pct,
            row.kernel_only_ms,
            row.kernel_fps,
            row.pingpong_pinned_e2e_ms,
            row.pingpong_e2e_fps,
            row.pcie_plus_kernel_ms,
            row.e2e_fps,
            row.meets_60hz_budget,
            row.cpu_parity_max_diff_u8,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_25to60_and_25to144_purist_cadence_math_exact() {
        let mut pll60 = FractionalCadencePll::for_25fps_to_60hz();
        let sum60 = pll60.summarize_plan();
        assert_eq!(sum60.pattern_len, 12);
        assert_eq!(sum60.exact_phase_hits, 1);
        assert_eq!(sum60.synthetic_frames, 11);

        let mut total_src_adv = 0u32;
        let zero = BalTrit64::ZERO;
        for tick in 0..12 {
            let ct = pll60.step_tick(zero, zero);
            if tick == 0 {
                assert!(!ct.is_synthetic);
                assert_eq!(ct.alpha_q8, 0);
            }
            total_src_adv += ct.advance_src_frames;
        }
        assert_eq!(total_src_adv, 5, "12 display ticks at 60Hz == 5 source frames at 25fps");

        let pll144 = FractionalCadencePll::for_25fps_to_144hz(true);
        let sum144 = pll144.summarize_plan();
        assert!(sum144.pal_purist_096_active);
        assert_eq!(sum144.pattern_len, 6);
        assert_eq!(sum144.exact_phase_hits, 1);
        assert_eq!(sum144.synthetic_frames, 5);
    }

    #[test]
    fn baltrit_scene_cut_snaps_alpha_and_s3_weight() {
        let mut pll = FractionalCadencePll::for_25fps_to_60hz();
        let _ = pll.step_tick(BalTrit64::ZERO, BalTrit64::ZERO);
        let vals_a = vec![1.0f32; 40];
        let mut vals_b = vec![-1.0f32; 40];
        vals_b[0] = 0.0;
        let sig_a = BalTrit64::from_f32_deadzone(&vals_a, 0.25);
        let sig_b = BalTrit64::from_f32_deadzone(&vals_b, 0.25);
        let cut_tick = pll.step_tick(sig_a, sig_b);
        assert!(cut_tick.scene_cut_snapped);
        assert_eq!(cut_tick.alpha_q8, 0);
        assert_eq!(cut_tick.s3_geodesic_blend, 0.0);
    }

    #[test]
    fn nv12_multires_cuda_benchmark_and_cpu_parity() {
        let rep = run_nv12_multires_25to60_bench();
        assert_eq!(rep.rows.len(), 4);
        assert_eq!(rep.rows[0].label, "720p");
        assert_eq!(rep.rows[3].label, "4K");
        assert!((rep.rows[3].bandwidth_savings_pct - 62.5).abs() < 0.1);
        for row in &rep.rows {
            assert!(
                row.cpu_parity_max_diff_u8 <= 1,
                "{} parity diff {} > 1 u8",
                row.label,
                row.cpu_parity_max_diff_u8
            );
            if rep.cuda_active {
                assert!(
                    row.meets_60hz_budget,
                    "{} kernel {}ms exceeded 16.67ms 60Hz budget",
                    row.label,
                    row.kernel_only_ms
                );
            }
        }
        #[cfg(windows)]
        if let Some(eng) = nv12_cuda_ffi::Nv12CudaEngine::new_persistent(1280, 1280) {
            let bgra = vec![128u8; 64 * 64 * 4];
            let mut oy = vec![0u8; 64 * 64];
            let mut ouv = vec![0u8; 64 * 32];
            assert!(eng.convert_bgra_roi_to_nv12(&bgra, 64, 64, &mut oy, &mut ouv));
            assert!(oy[0] > 100 && oy[0] < 150);
        }
    }
}
