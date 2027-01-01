//! Hyper Converter — Stage 2B: Multi-Input Video -> 4K 60 FPS Dolby Vision 8.1 / HDR10 +
//! 24-bit / 96 kHz FLAC + E-AC-3 TV-Compat HEVC `.mp4` Studio Engine.
//!
//! Pure Rust `std` + dynamic CUDA Driver (`nvcuda.dll`) + `ffmpeg`. Zero external crates,
//! zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::ffi::c_void;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::hf_tspline_cuda::CudaMiniRuntime;
use crate::hyper_conv_audio::{
    render_mastered_pcm2496_flac, AudioConvertConfig, Mp4AudioProfile,
};
use crate::hyper_conv_dovi::{
    compute_cll_fall_from_l1, extract_mpegts_hevc_and_pts, hdr10_x265_params,
    hdr10_x265_params_youtube, inject_dovi_p81_into_hevc_annexb, inject_hdr10_sei_into_hevc_annexb,
    inject_mp4_dvcc_box, inject_mp4_hdr10_boxes, linear_nits_to_pq12, wrap_hevc_annexb_to_mpegts,
    PqL1Stats,
};
use crate::hyper_conv_media::{
    discover_media_tools, probe_media, verify_converted_output_with_expected_fps,
};
use crate::hyper_conv_nvenc_direct::{NvEncCodec, NvEncDirectConfig, NvEncDirectSession};
use crate::hyper_conv_nvenc_roi::{hc_e4_build_hevc_roi_summary, hc_e4_build_qp_delta_map_with_faces};
pub use crate::hyper_conv_video_sr::*;
use crate::hyper_vid_framegen::{
    hv_fg_stream_clip_to_yuv420p_1080p, PreOfaCudaBridge, StreamingOfaConfig, FG_OH, FG_OW,
    FG_YUV_FRAME_BYTES,
};
use crate::hyperwin_nv12_cadence::{s3_glome_blend_weight, FractionalCadencePll};

/// Returns 	rue when the host NVIDIA CUDA Driver runtime can initialize.
pub fn hc_cuda_runtime_ready() -> bool {
    CudaMiniRuntime::new().is_ok()
}

struct HyperConvCudaState {
    rt: CudaMiniRuntime,
    module: usize,
    fn_y: usize,
    fn_uv: usize,
    fn_hdr10: usize,
    d_y: [u64; 3],
    d_u: [u64; 3],
    d_v: [u64; 3],
    d_p010: u64,
    alloc_sw: usize,
    alloc_sh: usize,
    alloc_dw: usize,
    alloc_dh: usize,
}

impl HyperConvCudaState {
    fn try_init_hc_cuda(sw: usize, sh: usize, dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes()).ok()?;
        let fn_y = rt.get_fn(module, b"hc_clarity_4k_y_v3\0").ok()?;
        let fn_uv = rt.get_fn(module, b"hc_clarity_4k_uv_v3\0").ok()?;
        let fn_hdr10 = rt.get_fn(module, b"hc_hdr10_bt2087_p010\0").ok()?;
        let y_sz = sw * sh;
        let uv_sz = (sw / 2) * (sh / 2);
        let out_y_bytes = dw * dh * 2;
        let out_uv_bytes = dw * (dh / 2) * 2;
        let mut allocs: Vec<u64> = Vec::with_capacity(10);
        let mut try_a = |bytes: usize| -> Option<u64> {
            let p = rt.alloc_u64(bytes).ok()?;
            allocs.push(p);
            Some(p)
        };
        let (Some(y0), Some(y1), Some(y2), Some(u0), Some(u1), Some(u2), Some(v0), Some(v1), Some(v2), Some(d_p010)) = (
            try_a(y_sz), try_a(y_sz), try_a(y_sz),
            try_a(uv_sz), try_a(uv_sz), try_a(uv_sz),
            try_a(uv_sz), try_a(uv_sz), try_a(uv_sz),
            try_a(out_y_bytes + out_uv_bytes),
        ) else {
            for p in allocs {
                rt.free(p);
            }
            rt.unload_module(module);
            return None;
        };
        let d_y = [y0, y1, y2];
        let d_u = [u0, u1, u2];
        let d_v = [v0, v1, v2];
        Some(Self {
            rt, module, fn_y, fn_uv, fn_hdr10, d_y, d_u, d_v, d_p010,
            alloc_sw: sw, alloc_sh: sh, alloc_dw: dw, alloc_dh: dh,
        })
    }

    fn hc_e1_upload_slot(&self, slot: usize, frame: &[u8], sw: usize, sh: usize) -> Result<(), String> {
        let s = slot.min(2);
        let y_sz = sw * sh;
        let uv_sz = (sw / 2) * (sh / 2);
        self.rt.htod_slice(self.d_y[s], &frame[..y_sz])?;
        self.rt.htod_slice(self.d_u[s], &frame[y_sz..y_sz + uv_sz])?;
        self.rt.htod_slice(self.d_v[s], &frame[y_sz + uv_sz..y_sz + 2 * uv_sz])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_e1_run_slots_v3_dev(
        &self,
        sp: usize,
        sc: usize,
        sn: usize,
        sw: usize,
        sh: usize,
        alpha: f32,
        peak_nits: f32,
        hdr_en: bool,
        film: &GpuFilmFinishParams,
        frame_idx: u32,
    ) -> Result<u64, String> {
        let (ip, ic, in_) = (sp.min(2), sc.min(2), sn.min(2));
        let (mut yp, mut yc, mut yn) = (self.d_y[ip], self.d_y[ic], self.d_y[in_]);
        let (mut up, mut uc, mut un) = (self.d_u[ip], self.d_u[ic], self.d_u[in_]);
        let (mut vp, mut vc, mut vn) = (self.d_v[ip], self.d_v[ic], self.d_v[in_]);
        let (dw, dh) = (self.alloc_dw, self.alloc_dh);
        let out_y_bytes = dw * dh * 2;
        let (mut sw_u, mut sh_u, mut dw_u, mut dh_u) = (sw as u32, sh as u32, dw as u32, dh as u32);
        let (mut alpha_f, mut peak_f, mut hdr_u) = (alpha, peak_nits, 0u32);
        let (mut fk, mut gr, mut vg, mut hl, mut fi) = if film.enabled {
            (film.film_contrast, film.grain_amp, film.vig_str, film.hal_str, frame_idx)
        } else {
            (1.0, 0.0, 0.0, 0.0, 0)
        };
        let (mut wu, mut wv) = if film.enabled { (film.warm_u_bias, film.warm_v_bias) } else { (0.0, 0.0) };
        let mut oy_p = self.d_p010;

        let mut params_y: [*mut c_void; 16] = [
            &mut yp as *mut _ as *mut c_void, &mut yc as *mut _ as *mut c_void,
            &mut yn as *mut _ as *mut c_void, &mut oy_p as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void, &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void, &mut dh_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void, &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void, &mut fk as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void, &mut vg as *mut _ as *mut c_void,
            &mut hl as *mut _ as *mut c_void, &mut fi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_y, [dw_u.div_ceil(16), dh_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params_y)?;
        }

        let (mut cw_u, mut ch_u, mut dcw_u, mut dch_u) = ((sw / 2) as u32, (sh / 2) as u32, (dw / 2) as u32, (dh / 2) as u32);
        let mut sat_f = 1.0f32;
        let mut ouv_p = self.d_p010 + out_y_bytes as u64;

        let mut params_uv: [*mut c_void; 19] = [
            &mut up as *mut _ as *mut c_void, &mut uc as *mut _ as *mut c_void, &mut un as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void, &mut vn as *mut _ as *mut c_void,
            &mut yc as *mut _ as *mut c_void, &mut yn as *mut _ as *mut c_void, &mut ouv_p as *mut _ as *mut c_void,
            &mut cw_u as *mut _ as *mut c_void, &mut ch_u as *mut _ as *mut c_void,
            &mut dcw_u as *mut _ as *mut c_void, &mut dch_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void, &mut sat_f as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void, &mut wv as *mut _ as *mut c_void,
            &mut hl as *mut _ as *mut c_void, &mut vg as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_uv, [dcw_u.div_ceil(16), dch_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params_uv)?;
        }
        if hdr_en {
            let mut p_src_y = self.d_y[ic];
            let mut params_hdr: [*mut c_void; 9] = [
                &mut oy_p as *mut _ as *mut c_void,
                &mut ouv_p as *mut _ as *mut c_void,
                &mut p_src_y as *mut _ as *mut c_void,
                &mut dw_u as *mut _ as *mut c_void,
                &mut dh_u as *mut _ as *mut c_void,
                &mut sw_u as *mut _ as *mut c_void,
                &mut sh_u as *mut _ as *mut c_void,
                &mut peak_f as *mut _ as *mut c_void,
                &mut fi as *mut _ as *mut c_void,
            ];
            unsafe {
                self.rt.launch_kernel(self.fn_hdr10, [dcw_u.div_ceil(16), dch_u.div_ceil(16), 1], [16, 16, 1], 0, &mut params_hdr)?;
            }
        }
        self.rt.sync()?;
        Ok(self.d_p010)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_e1_run_slots_v3(
        &self,
        sp: usize,
        sc: usize,
        sn: usize,
        sw: usize,
        sh: usize,
        alpha: f32,
        peak_nits: f32,
        hdr_en: bool,
        film: &GpuFilmFinishParams,
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let need = self.alloc_dw * self.alloc_dh * 3;
        let d_ptr = self.hc_e1_run_slots_v3_dev(sp, sc, sn, sw, sh, alpha, peak_nits, hdr_en, film, frame_idx)?;
        self.rt.dtoh_slice(&mut out_p010[..need], d_ptr)
    }

    #[cfg(test)]
    fn process_pair_to_p010(
        &self,
        f0: &[u8],
        f1: &[u8],
        sw: usize,
        sh: usize,
        alpha: f32,
        peak_nits: f32,
        hdr_en: bool,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        self.hc_e1_upload_slot(0, f0, sw, sh)?;
        self.hc_e1_upload_slot(1, f1, sw, sh)?;
        self.hc_e1_run_slots_v3(0, 0, 1, sw, sh, alpha, peak_nits, hdr_en, &GpuFilmFinishParams::default(), 0, out_p010)
    }
}

impl Drop for HyperConvCudaState {
    fn drop(&mut self) {
        for p in [
            self.d_y[0], self.d_y[1], self.d_y[2],
            self.d_u[0], self.d_u[1], self.d_u[2],
            self.d_v[0], self.d_v[1], self.d_v[2],
            self.d_p010,
        ] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// CPU fallback parity helper matching the CUDA `p010le` BT.2087+PQ HDR10 / Rec.709 SDR kernel.
#[allow(clippy::too_many_arguments)]
pub fn sr4k_itm_cpu_fallback_dims(
    f0: &[u8],
    f1: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    alpha: f32,
    peak_nits: f32,
    hdr_en: bool,
    out_p010: &mut [u8],
) {
    let y_sz = sw * sh;
    let cw = sw / 2;
    let ch = sh / 2;
    let uv_sz = cw * ch;
    let out_y_bytes = dw * dh * 2;
    for dy in 0..dh {
        let fy = (((dy as f32 + 0.5) * sh as f32) / dh as f32 - 0.5).max(0.0);
        let sy0 = (fy as usize).min(sh.saturating_sub(1));
        let sy1 = (sy0 + 1).min(sh.saturating_sub(1));
        let wy = (fy - sy0 as f32).clamp(0.0, 1.0);
        let dst_row = dy * dw * 2;
        let row0 = sy0 * sw;
        let row1 = sy1 * sw;
        for dx in 0..dw {
            let fx = (((dx as f32 + 0.5) * sw as f32) / dw as f32 - 0.5).max(0.0);
            let sx0 = (fx as usize).min(sw.saturating_sub(1));
            let sx1 = (sx0 + 1).min(sw.saturating_sub(1));
            let wx = (fx - sx0 as f32).clamp(0.0, 1.0);
            let p00 = f0[row0 + sx0] as f32 + (f1[row0 + sx0] as f32 - f0[row0 + sx0] as f32) * alpha;
            let p10 = f0[row0 + sx1] as f32 + (f1[row0 + sx1] as f32 - f0[row0 + sx1] as f32) * alpha;
            let p01 = f0[row1 + sx0] as f32 + (f1[row1 + sx0] as f32 - f0[row1 + sx0] as f32) * alpha;
            let p11 = f0[row1 + sx1] as f32 + (f1[row1 + sx1] as f32 - f0[row1 + sx1] as f32) * alpha;
            let top = p00 + (p10 - p00) * wx;
            let bot = p01 + (p11 - p01) * wx;
            let y_val = top + (bot - top) * wy;
            let y_norm = ((y_val - 16.0) / 219.0).clamp(0.0, 1.0);
            let q10 = (64.0 + y_norm * 876.0).round().clamp(64.0, 940.0) as u16;
            let bytes = (q10 << 6).to_le_bytes();
            let off = dst_row + dx * 2;
            out_p010[off] = bytes[0];
            out_p010[off + 1] = bytes[1];
        }
    }
    let dcw = dw / 2;
    let dch = dh / 2;
    for dy in 0..dch {
        let fy = (((dy as f32 + 0.5) * ch as f32) / dch as f32 - 0.5).max(0.0);
        let sy0 = (fy as usize).min(ch.saturating_sub(1));
        let sy1 = (sy0 + 1).min(ch.saturating_sub(1));
        let wy = (fy - sy0 as f32).clamp(0.0, 1.0);
        let dst_row = out_y_bytes + dy * dcw * 4;
        for dx in 0..dcw {
            let fx = (((dx as f32 + 0.5) * cw as f32) / dcw as f32 - 0.5).max(0.0);
            let sx0 = (fx as usize).min(cw.saturating_sub(1));
            let sx1 = (sx0 + 1).min(cw.saturating_sub(1));
            let wx = (fx - sx0 as f32).clamp(0.0, 1.0);
            let sample_p = |base: usize| -> f32 {
                let s = |x: usize, y: usize| -> f32 {
                    let i = base + y * cw + x;
                    f0[i] as f32 + (f1[i] as f32 - f0[i] as f32) * alpha
                };
                let t = s(sx0, sy0) + (s(sx1, sy0) - s(sx0, sy0)) * wx;
                let b = s(sx0, sy1) + (s(sx1, sy1) - s(sx0, sy1)) * wx;
                t + (b - t) * wy
            };
            let u = (512.0 + (sample_p(y_sz) - 128.0) * 4.0)
                .round()
                .clamp(64.0, 960.0) as u16;
            let v = (512.0 + (sample_p(y_sz + uv_sz) - 128.0) * 4.0)
                .round()
                .clamp(64.0, 960.0) as u16;
            let ub = (u << 6).to_le_bytes();
            let vb = (v << 6).to_le_bytes();
            let off = dst_row + dx * 4;
            out_p010[off] = ub[0];
            out_p010[off + 1] = ub[1];
            out_p010[off + 2] = vb[0];
            out_p010[off + 3] = vb[1];
        }
    }
    if hdr_en {
        let peak_extra = (peak_nits - 203.0).max(0.0);
        for cy in 0..dch {
            for cx in 0..dcw {
                let uv_off = out_y_bytes + (cy * dcw + cx) * 4;
                let u_q = u16::from_le_bytes([out_p010[uv_off], out_p010[uv_off + 1]]) >> 6;
                let v_q = u16::from_le_bytes([out_p010[uv_off + 2], out_p010[uv_off + 3]]) >> 6;
                let cb709 = (u_q as f32 - 512.0) / 896.0;
                let cr709 = (v_q as f32 - 512.0) / 896.0;
                let r_off = 1.5748 * cr709;
                let g_off = -0.18732427 * cb709 - 0.46812427 * cr709;
                let b_off = 1.8556 * cb709;
                let mut cb_sum = 0.0f32;
                let mut cr_sum = 0.0f32;
                for k in 0..4usize {
                    let px = cx * 2 + (k & 1);
                    let py = cy * 2 + (k >> 1);
                    let y_off = (py * dw + px) * 2;
                    let y_q = u16::from_le_bytes([out_p010[y_off], out_p010[y_off + 1]]) >> 6;
                    let y709 = ((y_q as f32 - 64.0) / 876.0).clamp(0.0, 1.0);
                    let r = (y709 + r_off).clamp(0.0, 1.0);
                    let g = (y709 + g_off).clamp(0.0, 1.0);
                    let b = (y709 + b_off).clamp(0.0, 1.0);
                    let rl = if r <= 1e-7 { 0.0 } else { r.powf(2.2) };
                    let gl = if g <= 1e-7 { 0.0 } else { g.powf(2.2) };
                    let bl = if b <= 1e-7 { 0.0 } else { b.powf(2.2) };
                    let r20 = (0.6274039 * rl + 0.3292830 * gl + 0.0433131 * bl).max(0.0);
                    let g20 = (0.0690973 * rl + 0.9195404 * gl + 0.0113623 * bl).max(0.0);
                    let b20 = (0.0163914 * rl + 0.0880133 * gl + 0.8955953 * bl).max(0.0);
                    let y_lin = 0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20;
                    // Stage U3: ITU-R BT.2408 smoothstep knee + local-surround specular boost
                    let knee = ((y_lin - 0.55) / 0.45).clamp(0.0, 1.0);
                    let s_knee = knee * knee * (3.0 - 2.0 * knee);
                    let sx = ((((cx * 2) as f32 + 0.5) * sw as f32) / dw as f32) as isize;
                    let sy = ((((cy * 2) as f32 + 0.5) * sh as f32) / dh as f32) as isize;
                    let sxm = sx.clamp(0, sw as isize - 1) as usize;
                    let sym = sy.clamp(0, sh as isize - 1) as usize;
                    let l_x = (sx - 8).clamp(0, sw as isize - 1) as usize;
                    let r_x = (sx + 8).clamp(0, sw as isize - 1) as usize;
                    let u_y = (sy - 8).clamp(0, sh as isize - 1) as usize;
                    let d_y = (sy + 8).clamp(0, sh as isize - 1) as usize;
                    let surr_avg = (f0[sym * sw + l_x] as f32
                        + f0[sym * sw + r_x] as f32
                        + f0[u_y * sw + sxm] as f32
                        + f0[d_y * sw + sxm] as f32)
                        * 0.25;
                    let y_surr = ((surr_avg - 16.0) / 219.0).clamp(0.0, 1.0);
                    let y_surr_lin = y_surr * y_surr;
                    let local_boost = (0.45 + 0.55 * ((y_lin - y_surr_lin) * 2.0 + 0.25).clamp(0.0, 1.0)).clamp(0.45, 1.0);
                    let spec = 203.0 + peak_extra * s_knee * local_boost;
                    let rp = if r20 * spec <= 1e-3 { 0.0 } else { linear_nits_to_pq12(r20 * spec) as f32 / 4095.0 };
                    let gp = if g20 * spec <= 1e-3 { 0.0 } else { linear_nits_to_pq12(g20 * spec) as f32 / 4095.0 };
                    let bp = if b20 * spec <= 1e-3 { 0.0 } else { linear_nits_to_pq12(b20 * spec) as f32 / 4095.0 };
                    let y_pq = 0.2627 * rp + 0.6780 * gp + 0.0593 * bp;
                    cb_sum += (bp - y_pq) / 1.8814;
                    cr_sum += (rp - y_pq) / 1.4746;
                    let qy = (64.0 + y_pq * 876.0).round().clamp(64.0, 940.0) as u16;
                    let yb = (qy << 6).to_le_bytes();
                    out_p010[y_off] = yb[0];
                    out_p010[y_off + 1] = yb[1];
                }
                let qu = (512.0 + (cb_sum * 0.25) * 896.0).round().clamp(64.0, 960.0) as u16;
                let qv = (512.0 + (cr_sum * 0.25) * 896.0).round().clamp(64.0, 960.0) as u16;
                let ub = (qu << 6).to_le_bytes();
                let vb = (qv << 6).to_le_bytes();
                out_p010[uv_off] = ub[0];
                out_p010[uv_off + 1] = ub[1];
                out_p010[uv_off + 2] = vb[0];
                out_p010[uv_off + 3] = vb[1];
            }
        }
    }
}

/// CPU fallback parity helper matching the CUDA `p010le` ITM kernel (4K convenience wrapper).
pub fn sr4k_itm_cpu_fallback(
    f0: &[u8],
    f1: &[u8],
    sw: usize,
    sh: usize,
    alpha: f32,
    peak_nits: f32,
    hdr_en: bool,
    out_p010: &mut [u8],
) {
    sr4k_itm_cpu_fallback_dims(f0, f1, sw, sh, OUT_4K_W, OUT_4K_H, alpha, peak_nits, hdr_en, out_p010);
}

/// Stage U4: probes 1 luma frame (~20 ms) with Dual-Pole Saliency for live NVENC AQ strength.
fn hc_e4_probe_clip_aq(
    ffmpeg: &Path,
    inp: &Path,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    hdr_en: bool,
) -> u8 {
    let fallback = if hdr_en { 10u8 } else { 9u8 };
    let Ok(out) = hc_cmd_no_window(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(inp)
        .args(["-frames:v", "1", "-an", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        .output()
    else {
        return fallback;
    };
    if !out.status.success() || out.stdout.len() < sw * sh {
        return fallback;
    }
    let roi = hc_e4_build_hevc_roi_summary(&out.stdout[..sw * sh], sw, sh, dw as u32, dh as u32);
    roi.recommended_aq_strength.clamp(8, 12)
}

enum VideoFrameSink {
    DirectNvenc {
        enc: Box<NvEncDirectSession>,
        bs: u32,
        out_w: u32,
        out_h: u32,
        qp_buf: Vec<i8>,
        face_rois: Vec<[f32; 4]>,
    },
    FfmpegPipe {
        write_tx: std::sync::mpsc::SyncSender<Vec<u8>>,
        free_rx: std::sync::mpsc::Receiver<Vec<u8>>,
    },
}

impl VideoFrameSink {
    fn is_direct_nvenc(&self) -> bool {
        matches!(self, Self::DirectNvenc { .. })
    }

    fn set_face_rois(&mut self, faces: &[[f32; 4]]) {
        if let Self::DirectNvenc { face_rois, .. } = self {
            face_rois.clear();
            face_rois.extend_from_slice(faces);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_qp_map<'a>(
        qp_buf: &'a mut Vec<i8>,
        luma: &[u8],
        lw: usize,
        lh: usize,
        faces: &[[f32; 4]],
        out_w: u32,
        out_h: u32,
        bs: u32,
        roi_qp: i8,
        bg_qp: i8,
    ) -> Option<&'a [i8]> {
        let m = hc_e4_build_qp_delta_map_with_faces(luma, lw, lh, faces, out_w, out_h, bs, roi_qp, bg_qp)?;
        qp_buf.clear();
        qp_buf.extend_from_slice(&m);
        Some(qp_buf.as_slice())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_dev_p010(
        &mut self,
        d_p010: u64,
        luma: &[u8],
        lw: usize,
        lh: usize,
        force_idr: bool,
        roi_qp: i8,
        bg_qp: i8,
    ) -> Result<(), String> {
        match self {
            Self::DirectNvenc { enc, bs, out_w, out_h, qp_buf, face_rois } => {
                let qp_opt = if enc.qp_delta_active {
                    Self::build_qp_map(qp_buf, luma, lw, lh, face_rois, *out_w, *out_h, *bs, roi_qp, bg_qp)
                } else {
                    None
                };
                enc.encode_dev_p010(d_p010, qp_opt, force_idr)
            }
            Self::FfmpegPipe { .. } => Err("submit_dev_p010 called on FfmpegPipe".to_string()),
        }
    }

    fn take_host_buf(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::FfmpegPipe { free_rx, .. } => {
                free_rx.recv().map_err(|_| "encoder writer thread terminated early".to_string())
            }
            Self::DirectNvenc { out_w, out_h, .. } => {
                Ok(vec![0u8; (*out_w as usize) * (*out_h as usize) * 3])
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_host_buf(
        &mut self,
        buf: Vec<u8>,
        luma: &[u8],
        lw: usize,
        lh: usize,
        force_idr: bool,
        roi_qp: i8,
        bg_qp: i8,
    ) -> Result<(), String> {
        match self {
            Self::FfmpegPipe { write_tx, .. } => {
                write_tx.send(buf).map_err(|_| "encoder writer queue closed".to_string())
            }
            Self::DirectNvenc { enc, bs, out_w, out_h, qp_buf, face_rois } => {
                let qp_opt = if enc.qp_delta_active {
                    Self::build_qp_map(qp_buf, luma, lw, lh, face_rois, *out_w, *out_h, *bs, roi_qp, bg_qp)
                } else {
                    None
                };
                enc.encode_host_p010(&buf, qp_opt, force_idr)
            }
        }
    }
}

impl VideoP010Sink for VideoFrameSink {
    fn is_direct_nvenc(&self) -> bool {
        VideoFrameSink::is_direct_nvenc(self)
    }

    fn set_face_rois(&mut self, faces: &[[f32; 4]]) {
        VideoFrameSink::set_face_rois(self, faces);
    }

    fn submit_dev_p010(
        &mut self,
        d_p010: u64,
        luma: &[u8],
        lw: usize,
        lh: usize,
        force_idr: bool,
        roi_qp: i8,
        bg_qp: i8,
    ) -> Result<(), String> {
        VideoFrameSink::submit_dev_p010(self, d_p010, luma, lw, lh, force_idr, roi_qp, bg_qp)
    }

    fn take_host_buf(&self) -> Result<Vec<u8>, String> {
        VideoFrameSink::take_host_buf(self)
    }

    fn submit_host_buf(
        &mut self,
        buf: Vec<u8>,
        luma: &[u8],
        lw: usize,
        lh: usize,
        force_idr: bool,
        roi_qp: i8,
        bg_qp: i8,
    ) -> Result<(), String> {
        VideoFrameSink::submit_host_buf(self, buf, luma, lw, lh, force_idr, roi_qp, bg_qp)
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_hevc_encoder(
    ffmpeg: &Path,
    out_hevc: &Path,
    cfg: &VideoConvertConfig,
    fps_num: u32,
    fps_den: u32,
    max_cll: u32,
    max_fall: u32,
    aq_strength: u8,
) -> Result<std::process::Child, String> {
    let hdr_en = cfg.hdr_mode.hc_vid_is_hdr();
    let is_10bit = cfg.hdr_mode.hc_vid_is_10bit();
    let cq_s = cfg.cq.clamp(10, 35).to_string();
    let aq_s = aq_strength.clamp(1, 15).to_string();
    let chroma_qp_s = if hdr_en { "-3" } else { "-2" };
    let fps_s = format!("{}/{}", fps_num, fps_den.max(1));
    let gop = ((fps_num as f64 / fps_den.max(1) as f64).round() as u32).clamp(12, 120);
    let gop_s = gop.to_string();
    let (dw, dh) = cfg.resolution.dims();
    let mut cmd = hc_cmd_no_window(ffmpeg);
    cmd.args([
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "p010le",
        "-s",
        &format!("{}x{}", dw, dh),
        "-r",
        &fps_s,
        "-i",
        "pipe:0",
    ]);

    match cfg.encoder_mode {
        VideoEncoderMode::AdaNvencHevc10 => {
            let prof = if is_10bit { "main10" } else { "main" };
            let pfmt = if is_10bit { "p010le" } else { "nv12" };
            cmd.args([
                "-c:v",
                "hevc_nvenc",
                "-profile:v",
                prof,
                "-pix_fmt",
                pfmt,
                "-preset",
                "p7",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                &cq_s,
                "-b:v",
                "0",
                "-spatial-aq",
                "1",
                "-temporal-aq",
                "1",
                "-aq-strength",
                &aq_s,
                "-rc-lookahead",
                "32",
                "-b_ref_mode",
                "middle",
                "-multipass",
                "fullres",
                "-qp_cb_offset",
                chroma_qp_s,
                "-qp_cr_offset",
                chroma_qp_s,
                "-color_range",
                "tv",
            ]);
            if cfg.hdr_mode == VideoHdrMode::YouTubeHdr10 {
                cmd.args([
                    "-g",
                    &gop_s,
                    "-bf",
                    "2",
                    "-strict_gop",
                    "1",
                    "-forced-idr",
                    "1",
                    "-aud",
                    "1",
                ]);
            }
            if hdr_en {
                cmd.args([
                    "-color_primaries",
                    "bt2020",
                    "-color_trc",
                    "smpte2084",
                    "-colorspace",
                    "bt2020nc",
                ]);
            } else {
                cmd.args([
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                ]);
            }
        }
        VideoEncoderMode::AdaNvencAv1_10 => {
            let pfmt = if is_10bit { "p010le" } else { "nv12" };
            let av1_cq_s = (((cfg.cq as u32) * 63 + 25) / 51 + 5).clamp(18, 48).to_string();
            cmd.args([
                "-c:v",
                "av1_nvenc",
                "-pix_fmt",
                pfmt,
                "-preset",
                "p7",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                &av1_cq_s,
                "-b:v",
                "0",
                "-spatial-aq",
                "1",
                "-temporal-aq",
                "1",
                "-aq-strength",
                &aq_s,
                "-rc-lookahead",
                "32",
                "-b_ref_mode",
                "middle",
                "-multipass",
                "fullres",
                "-color_range",
                "tv",
            ]);
            if cfg.hdr_mode == VideoHdrMode::YouTubeHdr10 {
                cmd.args(["-g", &gop_s, "-strict_gop", "1", "-forced-idr", "1"]);
            }
            if hdr_en {
                cmd.args(["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc"]);
            } else {
                cmd.args(["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]);
            }
        }
        VideoEncoderMode::ArchivalX26510 => {
            let prof = if is_10bit { "main10" } else { "main" };
            let pfmt = if is_10bit { "yuv420p10le" } else { "yuv420p" };
            cmd.args([
                "-c:v",
                "libx265",
                "-profile:v",
                prof,
                "-pix_fmt",
                pfmt,
                "-crf",
                &cq_s,
                "-preset",
                "medium",
                "-color_range",
                "tv",
            ]);
            if hdr_en {
                let x265p = if cfg.hdr_mode == VideoHdrMode::YouTubeHdr10 {
                    hdr10_x265_params_youtube(cfg.peak_nits, max_cll, max_fall, gop)
                } else {
                    hdr10_x265_params(cfg.peak_nits, max_cll, max_fall)
                };
                cmd.args(["-x265-params", &x265p]);
            } else {
                cmd.args([
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                ]);
            }
        }
    }

    let out_fmt = if cfg.encoder_mode == VideoEncoderMode::AdaNvencAv1_10 { "ivf" } else { "mpegts" };
    cmd.args(["-f", out_fmt])
        .arg(out_hevc)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg {} encoder spawn failed: {}", out_fmt, e))
}

fn mux_final_mp4(
    ffmpeg: &Path,
    video_path: &Path,
    flac_path: &Path,
    out_mp4: &Path,
    cfg: &VideoConvertConfig,
    fps_num: u32,
    fps_den: u32,
    trim_audio_to_video: bool,
) -> Result<(), String> {
    let ext = video_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fps_s = format!("{}/{}", fps_num.max(1), fps_den.max(1));
    let mut cmd = hc_cmd_no_window(ffmpeg);
    cmd.args(["-v", "error", "-y"]);
    // Preserve exact container timestamps for .ts (MPEG-TS) and .ivf (AV1) streams.
    if ext != "ts" && ext != "ivf" {
        cmd.args(["-r", &fps_s]);
    }
    cmd.arg("-i")
        .arg(video_path)
        .arg("-i")
        .arg(flac_path)
        .args(["-map", "0:v:0", "-c:v", "copy"]);

    if cfg.encoder_mode == VideoEncoderMode::AdaNvencAv1_10 {
        let bsf = if cfg.hdr_mode.hc_vid_is_hdr() {
            format!(
                "av1_metadata=color_primaries=9:transfer_characteristics=16:matrix_coefficients=9:color_range=tv:chroma_sample_position=vertical:tick_rate={}/{}:num_ticks_per_picture=1",
                fps_num.max(1),
                fps_den.max(1)
            )
        } else {
            format!(
                "av1_metadata=color_primaries=1:transfer_characteristics=1:matrix_coefficients=1:color_range=tv:chroma_sample_position=vertical:tick_rate={}/{}:num_ticks_per_picture=1",
                fps_num.max(1),
                fps_den.max(1)
            )
        };
        cmd.args(["-bsf:v", &bsf]);
    } else if cfg.hdr_mode == VideoHdrMode::DolbyVision81Hdr10 {
        cmd.args([
            "-bsf:v",
            "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0",
            "-tag:v",
            "dvh1",
        ]);
    } else if matches!(cfg.hdr_mode, VideoHdrMode::SamsungHdr10 | VideoHdrMode::YouTubeHdr10) {
        cmd.args([
            "-bsf:v",
            "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0",
            "-tag:v",
            "hvc1",
        ]);
    } else {
        cmd.args([
            "-bsf:v",
            "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-tag:v",
            "hvc1",
        ]);
    }

    match cfg.audio_profile {
        Mp4AudioProfile::Flac2496PlusEac3Compat => {
            cmd.args([
                "-map", "1:a:0",
                "-map", "1:a:0",
                "-c:a:0", "copy",
                "-disposition:a:0", "default",
                "-metadata:s:a:0", "title=FLAC 24-bit 96kHz Master",
                "-c:a:1", "eac3",
                "-ar:a:1", "48000",
                "-b:a:1", "640k",
                "-disposition:a:1", "0",
                "-metadata:s:a:1", "title=Dolby Digital Plus (TV Compat)",
            ]);
        }
        Mp4AudioProfile::Flac2496PlusAc3Compat => {
            cmd.args([
                "-map", "1:a:0",
                "-map", "1:a:0",
                "-c:a:0", "copy",
                "-disposition:a:0", "default",
                "-metadata:s:a:0", "title=FLAC 24-bit 96kHz Master",
                "-c:a:1", "ac3",
                "-ar:a:1", "48000",
                "-b:a:1", "448k",
                "-disposition:a:1", "0",
                "-metadata:s:a:1", "title=Dolby Digital AC-3 (TV Compat)",
            ]);
        }
        Mp4AudioProfile::Flac2496Only => {
            cmd.args([
                "-map", "1:a:0",
                "-c:a:0", "copy",
                "-disposition:a:0", "default",
                "-metadata:s:a:0", "title=FLAC 24-bit 96kHz Master",
            ]);
        }
        Mp4AudioProfile::Alac2496PlusEac3Compat => {
            cmd.args([
                "-map", "1:a:0",
                "-map", "1:a:0",
                "-c:a:0", "alac",
                "-ar:a:0", "96000",
                "-disposition:a:0", "default",
                "-metadata:s:a:0", "title=ALAC 24-bit 96kHz Master",
                "-c:a:1", "eac3",
                "-ar:a:1", "48000",
                "-b:a:1", "640k",
                "-disposition:a:1", "0",
                "-metadata:s:a:1", "title=Dolby Digital Plus (TV Compat)",
            ]);
        }
        Mp4AudioProfile::Aac48k384YouTube => {
            cmd.args([
                "-map", "1:a:0",
                "-c:a:0", "aac",
                "-ar:a:0", "48000",
                "-b:a:0", "384k",
                "-ac:a:0", "2",
                "-disposition:a:0", "default",
                "-metadata:s:a:0", "title=AAC-LC 48kHz 384kbps (YouTube)",
            ]);
        }
    }

    if cfg.audio_profile != Mp4AudioProfile::Aac48k384YouTube {
        cmd.args(["-strict", "experimental"]);
    }
    if trim_audio_to_video {
        cmd.arg("-shortest");
    }
    cmd.args(["-movflags", "+faststart"]).arg(out_mp4);

    let out = cmd.output().map_err(|e| format!("ffmpeg mp4 mux spawn failed: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg mp4 mux failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hc_e1_process_streaming_ofa_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    sw: usize,
    sh: usize,
    src_fps: f64,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    hdr_en: bool,
    cuda_cache: &Option<HyperConvCudaState>,
    pre_ofa_bridge: &mut Option<PreOfaCudaBridge>,
    carry_phase: &mut f64,
    sink: &mut VideoFrameSink,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(bool, f32), String> {
    let (dw, dh) = cfg.resolution.dims();
    let y1080_sz = FG_OW * FG_OH;
    let shutter = match cfg.fps_mode {
        VideoFpsMode::Cinema24Shutter => 0.35f32,
        _ => 0.0f32,
    };
    let ofa_cfg = StreamingOfaConfig {
        target_fps_num: out_fps_num,
        target_fps_den: out_fps_den,
        shutter_strength: shutter,
        enable_pre_ofa_clarity: true,
        enable_bidir_ofa: true,
    };
    let lock = cfg.beat_color_locks.get(clip_idx).copied().unwrap_or_default();
    let (mut slot_prev, mut slot_cur) = (0usize, 1usize);
    let mut prev_yuv = vec![0u8; FG_YUV_FRAME_BYTES];
    let mut has_prev = false;
    let (mut ada_ready, mut roi_gain) = (false, 0.0f32);

    let (nin, _) = hv_fg_stream_clip_to_yuv420p_1080p(
        ffmpeg, inp, sw, sh, src_fps, &lock, &ofa_cfg, pre_ofa_bridge, carry_phase,
        &mut |frame, is_cut| {
            if clip_idx == 0 && !has_prev {
                let roi = hc_e4_build_hevc_roi_summary(&frame[..y1080_sz], FG_OW, FG_OH, dw as u32, dh as u32);
                ada_ready = roi.ada_nvenc_ready;
                roi_gain = roi.est_bitrate_gain_pct;
            }
            if let Some(ref cuda) = cuda_cache {
                cuda.hc_e1_upload_slot(slot_cur, frame, FG_OW, FG_OH)?;
            }
            let use_prev = if is_cut || !has_prev { slot_cur } else { slot_prev };
            let f_prev_ref = if is_cut || !has_prev { frame } else { &prev_yuv[..] };
            let (mut st, _) = measure_l1_and_cut(&f_prev_ref[..y1080_sz], &frame[..y1080_sz], cfg.peak_nits as f32);
            st.scene_refresh = is_cut || l1_stats.is_empty();
            l1_stats.push(st);

            if let Some(ref cuda) = cuda_cache {
                if sink.is_direct_nvenc() {
                    let d_ptr = cuda.hc_e1_run_slots_v3_dev(use_prev, slot_cur, slot_cur, FG_OW, FG_OH, 0.0, cfg.peak_nits as f32, hdr_en, &cfg.film_finish, *frames_out as u32)?;
                    sink.submit_dev_p010(d_ptr, &frame[..y1080_sz], FG_OW, FG_OH, is_cut, -5, 6)?;
                } else {
                    let mut out_buf = sink.take_host_buf()?;
                    cuda.hc_e1_run_slots_v3(use_prev, slot_cur, slot_cur, FG_OW, FG_OH, 0.0, cfg.peak_nits as f32, hdr_en, &cfg.film_finish, *frames_out as u32, &mut out_buf)?;
                    sink.submit_host_buf(out_buf, &frame[..y1080_sz], FG_OW, FG_OH, is_cut, -5, 6)?;
                }
            } else {
                let mut out_buf = sink.take_host_buf()?;
                sr4k_itm_cpu_fallback_dims(f_prev_ref, frame, FG_OW, FG_OH, dw, dh, 0.0, cfg.peak_nits as f32, hdr_en, &mut out_buf);
                sink.submit_host_buf(out_buf, &frame[..y1080_sz], FG_OW, FG_OH, is_cut, -5, 6)?;
            }
            *frames_out += 1;
            if total_est_out > 0 && *frames_out % 5 == 0 {
                let frac = (0.05 + 0.65 * (*frames_out as f64 / total_est_out as f64)).clamp(0.05, 0.70) as f32;
                let fps_now = *frames_out as f64 / t0.elapsed().as_secs_f64().max(0.01);
                on_progress(frac, &format!("Clip {}/{} | {}{} STREAM OFA | {} frames ({:.1} fps)", clip_idx + 1, total_clips, cfg.resolution.short_tag(), hc_fmt_fps_tag(out_fps_num, out_fps_den), *frames_out, fps_now));
            }
            prev_yuv.copy_from_slice(frame);
            has_prev = true;
            slot_prev = slot_cur;
            slot_cur = (slot_cur + 1) % 3;
            Ok(())
        },
    )?;
    *frames_in += nin;
    Ok((ada_ready, roi_gain))
}

/// Returns `true` when the input video stream already uses HDR10 PQ, HLG, or BT.2020 primaries.
pub fn is_source_hdr_stream(vp: &crate::hyper_conv_media::VideoStreamProbe) -> bool {
    let trc = vp.color_transfer.to_ascii_lowercase();
    let pri = vp.color_primaries.to_ascii_lowercase();
    trc == "smpte2084" || trc == "arib-std-b67" || pri == "bt2020" || vp.has_dovi
}

/// Stage A3: smart gate deciding whether a clip should pass through 1080p Ada Optical Flow.
pub fn hc_should_use_stream_ofa(
    vp: &crate::hyper_conv_media::VideoStreamProbe,
    out_fps_f64: f64,
    cfg: &VideoConvertConfig,
) -> bool {
    if !cfg.stream_ada_ofa
        || !matches!(cfg.fps_mode, VideoFpsMode::Smooth60AdaOfa | VideoFpsMode::Cinema24Shutter)
        || is_source_hdr_stream(vp)
    {
        return false;
    }
    let sw = (vp.width as usize).max(2) & !1;
    let sh = (vp.height as usize).max(2) & !1;
    if sw > FG_OW || sh > FG_OH || (vp.fps_f64() - out_fps_f64).abs() <= 1.0 {
        return false;
    }
    if cfg.force_ada_ofa {
        return true;
    }
    // Auto gate: skip 1080p BGRA->8-bit-YUV round-trip on heavily compressed sub-720p web rips
    sw >= 1280 && sh >= 720 && (vp.bit_rate == 0 || vp.bit_rate >= 1_500_000)
}

/// Measures `PqL1Stats` & `BalTrit64` scene cut directly from a 10-bit `P010LE` PQ luma plane.
fn measure_l1_and_cut_p010(prev_y10: &[u8], cur_y10: &[u8]) -> (PqL1Stats, bool) {
    let px_count = (cur_y10.len() / 2).max(1);
    let stride = (px_count / 2048).max(1);
    let read_q10 = |buf: &[u8], idx: usize| -> u16 {
        let o = idx * 2;
        if o + 1 < buf.len() {
            u16::from_le_bytes([buf[o], buf[o + 1]]) >> 6
        } else {
            64
        }
    };
    let q10_to_pq12 = |q: u16| -> u16 {
        (((q.saturating_sub(64) as u32) * 4095) / 876).min(4095) as u16
    };
    let mut min_q = 940u16;
    let mut max_q = 64u16;
    let mut sum_q = 0u64;
    let mut diff_sum = 0u64;
    let mut samples = 0u64;
    let mut diff_probe = [0.0f32; 64];
    let mut i = 0usize;
    while i < px_count {
        let cq = read_q10(cur_y10, i);
        let pq = if prev_y10.is_empty() { cq } else { read_q10(prev_y10, i) };
        min_q = min_q.min(cq);
        max_q = max_q.max(cq);
        sum_q += cq as u64;
        let d = (cq as i32 - pq as i32).abs();
        diff_sum += d as u64;
        if (samples as usize) < 64 {
            diff_probe[samples as usize] = d as f32 / 1023.0;
        }
        samples += 1;
        i += stride;
    }
    let avg_q = (sum_q / samples.max(1)) as u16;
    let mean_diff = diff_sum as f32 / samples.max(1) as f32;
    let bt = BalTrit64::from_f32_deadzone(&diff_probe, 0.14);
    let scene_cut = mean_diff > 136.0 || bt.pos.count_ones() > 42;
    let stats = PqL1Stats {
        min_pq: q10_to_pq12(min_q),
        max_pq: q10_to_pq12(max_q),
        avg_pq: q10_to_pq12(avg_q),
        scene_refresh: scene_cut,
    };
    (stats, scene_cut)
}

/// Stage U3: Native 10-bit `P010LE` GPU 4x4 Catmull-Rom T-Spline scaler for already-HDR10 sources.
struct Hdr10P010CudaScaler {
    rt: CudaMiniRuntime,
    module: usize,
    fn_y: usize,
    fn_uv: usize,
    d_in_y: u64,
    d_in_uv: u64,
    d_p010: u64,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
}

impl Hdr10P010CudaScaler {
    fn try_init(sw: usize, sh: usize, dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_hdr10_scaler(sw, sh, dw, dh)
    }

    fn try_init_hdr10_scaler(sw: usize, sh: usize, dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_CLARITY_4K_PTX.as_bytes()).ok()?;
        let (Ok(fn_y), Ok(fn_uv)) = (
            rt.get_fn(module, b"hc_clarity_p010_hdr_y\0"),
            rt.get_fn(module, b"hc_clarity_p010_hdr_uv\0"),
        ) else {
            rt.unload_module(module);
            return None;
        };
        let _ = (fn_y, fn_uv);
        let mut allocs: Vec<u64> = Vec::with_capacity(3);
        let mut try_a = |bytes: usize| -> Option<u64> {
            let p = rt.alloc_u64(bytes).ok()?;
            allocs.push(p);
            Some(p)
        };
        let (Some(d_in_y), Some(d_in_uv), Some(d_p010)) = (
            try_a(sw * sh * 2),
            try_a(sw * (sh / 2) * 2),
            try_a(dw * dh * 3),
        ) else {
            for p in allocs {
                rt.free(p);
            }
            rt.unload_module(module);
            return None;
        };
        Some(Self { rt, module, fn_y, fn_uv, d_in_y, d_in_uv, d_p010, sw, sh, dw, dh })
    }

    fn upscale_p010_dev(&self, src: &[u8]) -> Result<u64, String> {
        let sy_b = self.sw * self.sh * 2;
        let suv_b = self.sw * (self.sh / 2) * 2;
        let dy_b = self.dw * self.dh * 2;
        self.rt.htod_slice(self.d_in_y, &src[..sy_b])?;
        self.rt.htod_slice(self.d_in_uv, &src[sy_b..sy_b + suv_b])?;
        let (mut p_iy, mut p_oy) = (self.d_in_y, self.d_p010);
        let (mut sw_u, mut sh_u, mut dw_u, mut dh_u) = (self.sw as u32, self.sh as u32, self.dw as u32, self.dh as u32);
        let mut py: [*mut c_void; 6] = [
            &mut p_iy as *mut _ as *mut c_void, &mut p_oy as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void, &mut sh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void, &mut dh_u as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_y, [dw_u.div_ceil(16), dh_u.div_ceil(16), 1], [16, 16, 1], 0, &mut py)?;
        }
        let (mut p_iuv, mut p_ouv) = (self.d_in_uv, self.d_p010 + dy_b as u64);
        let (mut cw_u, mut ch_u, mut dcw_u, mut dch_u) = ((self.sw / 2) as u32, (self.sh / 2) as u32, (self.dw / 2) as u32, (self.dh / 2) as u32);
        let mut puv: [*mut c_void; 6] = [
            &mut p_iuv as *mut _ as *mut c_void, &mut p_ouv as *mut _ as *mut c_void,
            &mut cw_u as *mut _ as *mut c_void, &mut ch_u as *mut _ as *mut c_void,
            &mut dcw_u as *mut _ as *mut c_void, &mut dch_u as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_uv, [dcw_u.div_ceil(16), dch_u.div_ceil(16), 1], [16, 16, 1], 0, &mut puv)?;
        }
        self.rt.sync()?;
        Ok(self.d_p010)
    }

    fn upscale_p010(&self, src: &[u8], dst: &mut [u8]) -> Result<(), String> {
        let need = self.dw * self.dh * 3;
        let d_ptr = self.upscale_p010_dev(src)?;
        self.rt.dtoh_slice(&mut dst[..need], d_ptr)
    }
}

impl Drop for Hdr10P010CudaScaler {
    fn drop(&mut self) {
        for p in [self.d_in_y, self.d_in_uv, self.d_p010] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

#[allow(clippy::too_many_arguments)]
fn hc_e1_process_hdr_passthrough_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    sw: usize,
    sh: usize,
    fps_num: u32,
    fps_den: u32,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    sink: &mut VideoFrameSink,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(bool, f32, bool, Option<Hdr10P010CudaScaler>), String> {
    let (dw, dh) = cfg.resolution.dims();
    let gpu_scaler = if sw < dw || sh < dh {
        Hdr10P010CudaScaler::try_init(sw, sh, dw, dh)
    } else {
        None
    };
    let use_gpu_scale = gpu_scaler.is_some();
    let dec_bytes = if use_gpu_scale { sw * sh * 3 } else { dw * dh * 3 };
    let y10_bytes = dw * dh * 2;
    let vf = if use_gpu_scale {
        "zscale=t=smpte2084:p=bt2020:m=bt2020nc:r=tv,format=p010le".to_string()
    } else {
        format!(
            "zscale=w={}:h={}:f=spline36:t=smpte2084:p=bt2020:m=bt2020nc:r=tv,format=p010le",
            dw, dh
        )
    };
    let fps_s = format!("{}/{}", fps_num.max(1), fps_den.max(1));
    let mut dec = hc_cmd_no_window(ffmpeg)
        .args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"])
        .arg(inp)
        .args(["-an", "-vf", &vf, "-fps_mode", "cfr", "-r", &fps_s, "-f", "rawvideo", "-pix_fmt", "p010le", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg hdr10 passthrough decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing hdr10 decoder stdout".to_string())?;
    let (dec_tx, dec_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(3);
    let th_dec = thread::spawn(move || loop {
        let mut f = vec![0u8; dec_bytes];
        if dec_out.read_exact(&mut f).is_err() || dec_tx.send(f).is_err() {
            break;
        }
    });

    let Ok(mut cur_frame) = dec_rx.recv() else {
        let _ = th_dec.join();
        let _ = dec.wait();
        return Ok((false, 0.0, use_gpu_scale, gpu_scaler));
    };
    *frames_in += 1;
    let mut prev_y10: Vec<u8> = Vec::new();
    let mut pll = FractionalCadencePll::new(fps_num.max(1), fps_den.max(1), out_fps_num, out_fps_den);
    let mut eof = false;
    let mut src_luma8 = vec![128u8; 32 * 24];

    loop {
        let (mut st, cut) = measure_l1_and_cut_p010(&prev_y10, &cur_frame[..(if use_gpu_scale { sw * sh * 2 } else { y10_bytes })]);
        st.scene_refresh = cut || l1_stats.is_empty();
        l1_stats.push(st);
        let cur_y10_slice = &cur_frame[..(if use_gpu_scale { sw * sh * 2 } else { y10_bytes })];
        if prev_y10.len() != cur_y10_slice.len() {
            prev_y10.resize(cur_y10_slice.len(), 0);
        }
        prev_y10.copy_from_slice(cur_y10_slice);
        let (lw, lh) = if use_gpu_scale { (sw, sh) } else { (dw, dh) };
        for ty in 0..24usize {
            let sy = ((ty * lh) / 24).min(lh - 1);
            for tx in 0..32usize {
                let sx = ((tx * lw) / 32).min(lw - 1);
                let o = (sy * lw + sx) * 2;
                let y10 = u16::from_le_bytes([cur_y10_slice[o], cur_y10_slice[o + 1]]) >> 8;
                src_luma8[ty * 32 + tx] = y10 as u8;
            }
        }
        if let Some(ref sc) = gpu_scaler {
            if sink.is_direct_nvenc() {
                let d_ptr = sc.upscale_p010_dev(&cur_frame)?;
                sink.submit_dev_p010(d_ptr, &src_luma8, 32, 24, cut, -5, 6)?;
            } else {
                let mut out_buf = sink.take_host_buf()?;
                sc.upscale_p010(&cur_frame, &mut out_buf)?;
                sink.submit_host_buf(out_buf, &src_luma8, 32, 24, cut, -5, 6)?;
            }
        } else {
            let mut out_buf = sink.take_host_buf()?;
            out_buf.copy_from_slice(&cur_frame);
            sink.submit_host_buf(out_buf, &src_luma8, 32, 24, cut, -5, 6)?;
        }
        *frames_out += 1;
        if total_est_out > 0 && *frames_out % 5 == 0 {
            let frac = (0.05 + 0.65 * (*frames_out as f64 / total_est_out as f64)).clamp(0.05, 0.70) as f32;
            let fps_now = *frames_out as f64 / t0.elapsed().as_secs_f64().max(0.01);
            on_progress(
                frac,
                &format!(
                    "Clip {}/{} | {}{} {} | {} frames ({:.1} fps)",
                    clip_idx + 1,
                    total_clips,
                    cfg.resolution.short_tag(),
                    hc_fmt_fps_tag(out_fps_num, out_fps_den),
                    if use_gpu_scale { "HDR10-GPU-SR" } else { "HDR10-NATIVE" },
                    *frames_out,
                    fps_now
                ),
            );
        }
        let native_exact = cfg.fps_mode == VideoFpsMode::PuristNativeFps
            && hc_fps_ratios_match(fps_num, fps_den, out_fps_num, out_fps_den);
        let steps = if native_exact {
            1
        } else {
            let curr_sig = if cut { BalTrit64 { pos: u64::MAX, neg: 0 } } else { BalTrit64 { pos: 0, neg: 0 } };
            pll.step_tick(BalTrit64 { pos: 0, neg: 0 }, curr_sig).advance_src_frames
        };
        for _ in 0..steps {
            match dec_rx.recv() {
                Ok(next_f) => {
                    cur_frame = next_f;
                    *frames_in += 1;
                }
                Err(_) => {
                    eof = true;
                    break;
                }
            }
        }
        if eof {
            break;
        }
    }
    drop(dec_rx);
    let _ = th_dec.join();
    let _ = dec.wait();
    Ok((true, 0.0, use_gpu_scale, gpu_scaler))
}

fn hc_e1_process_single_clip(
    ffmpeg: &Path,
    clip_idx: usize,
    total_clips: usize,
    inp: &Path,
    sw: usize,
    sh: usize,
    fps_num: u32,
    fps_den: u32,
    out_fps_num: u32,
    out_fps_den: u32,
    cfg: &VideoConvertConfig,
    hdr_en: bool,
    src_is_hdr: bool,
    cuda_cache: &Option<HyperConvCudaState>,
    sink: &mut VideoFrameSink,
    l1_stats: &mut Vec<PqL1Stats>,
    frames_in: &mut u64,
    frames_out: &mut u64,
    total_est_out: u64,
    t0: Instant,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(bool, f32), String> {
    let frame_bytes = sw * sh * 3 / 2;
    let y_sz = sw * sh;
    let fps_s = format!("{}/{}", fps_num.max(1), fps_den.max(1));
    let mut dec_cmd = hc_cmd_no_window(ffmpeg);
    dec_cmd.args(["-v", "error", "-threads", "0", "-copyts", "-start_at_zero", "-i"]).arg(inp).arg("-an");
    if src_is_hdr && !hdr_en {
        dec_cmd.args([
            "-vf",
            "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p",
        ]);
    }
    let mut dec = dec_cmd
        .args(["-fps_mode", "cfr", "-r", &fps_s, "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg video decode spawn failed: {}", e))?;
    let mut dec_out = dec.stdout.take().ok_or_else(|| "missing decoder stdout".to_string())?;

    let (dec_tx, dec_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
    let th_dec = thread::spawn(move || loop {
        let mut f = vec![0u8; frame_bytes];
        if dec_out.read_exact(&mut f).is_err() || dec_tx.send(f).is_err() {
            break;
        }
    });

    let Ok(mut prev_frame) = dec_rx.recv() else {
        let _ = th_dec.join();
        let _ = dec.wait();
        return Ok((false, 0.0));
    };
    *frames_in += 1;

    let (dw, dh) = cfg.resolution.dims();
    let (mut ada_ready, mut roi_gain) = (false, 0.0f32);
    if clip_idx == 0 {
        let roi = hc_e4_build_hevc_roi_summary(&prev_frame[..y_sz], sw, sh, dw as u32, dh as u32);
        ada_ready = roi.ada_nvenc_ready;
        roi_gain = roi.est_bitrate_gain_pct;
    }

    let mut pll = FractionalCadencePll::new(fps_num.max(1), fps_den.max(1), out_fps_num, out_fps_den);
    let mut cur_loaded = true;
    let mut cur_frame = match dec_rx.recv() {
        Ok(f) => {
            *frames_in += 1;
            f
        }
        Err(_) => {
            cur_loaded = false;
            prev_frame.clone()
        }
    };

    let (mut slot_prev, mut slot0, mut slot1) = (0usize, 0usize, 1usize);
    if let Some(ref cuda) = cuda_cache {
        cuda.hc_e1_upload_slot(slot0, &prev_frame, sw, sh)?;
        cuda.hc_e1_upload_slot(slot1, &cur_frame, sw, sh)?;
    }

    let native_exact = cfg.fps_mode == VideoFpsMode::PuristNativeFps
        && hc_fps_ratios_match(fps_num, fps_den, out_fps_num, out_fps_den);
    let emit_frame = |sink: &mut VideoFrameSink, sp: usize, s0: usize, s1: usize, f0: &[u8], f1: &[u8], alpha: f32, cut: bool, fi: u32, stats_vec: &mut Vec<PqL1Stats>| -> Result<(), String> {
        let a = if cut || native_exact {
            0.0
        } else {
            s3_glome_blend_weight(alpha)
        };
        let (st, _) = measure_l1_and_cut(&f0[..y_sz], &f1[..y_sz], cfg.peak_nits as f32);
        let mut st_mut = st;
        st_mut.scene_refresh = cut || stats_vec.is_empty();
        stats_vec.push(st_mut);

        if let Some(ref cuda) = cuda_cache {
            let eff_p = if cut { s0 } else { sp };
            if sink.is_direct_nvenc() {
                let d_ptr = cuda.hc_e1_run_slots_v3_dev(eff_p, s0, s1, sw, sh, a, cfg.peak_nits as f32, hdr_en, &cfg.film_finish, fi)?;
                sink.submit_dev_p010(d_ptr, &f1[..y_sz], sw, sh, cut, -5, 6)?;
            } else {
                let mut out_buf = sink.take_host_buf()?;
                cuda.hc_e1_run_slots_v3(eff_p, s0, s1, sw, sh, a, cfg.peak_nits as f32, hdr_en, &cfg.film_finish, fi, &mut out_buf)?;
                sink.submit_host_buf(out_buf, &f1[..y_sz], sw, sh, cut, -5, 6)?;
            }
        } else {
            let mut out_buf = sink.take_host_buf()?;
            sr4k_itm_cpu_fallback_dims(f0, f1, sw, sh, dw, dh, a, cfg.peak_nits as f32, hdr_en, &mut out_buf);
            sink.submit_host_buf(out_buf, &f1[..y_sz], sw, sh, cut, -5, 6)?;
        }
        Ok(())
    };

    if native_exact {
        emit_frame(sink, slot0, slot0, slot0, &prev_frame, &prev_frame, 0.0, true, *frames_out as u32, l1_stats)?;
        *frames_out += 1;
        if cur_loaded {
            loop {
                let (_, cut) = measure_l1_and_cut(&prev_frame[..y_sz], &cur_frame[..y_sz], cfg.peak_nits as f32);
                emit_frame(sink, slot_prev, slot1, slot1, &cur_frame, &cur_frame, 0.0, cut, *frames_out as u32, l1_stats)?;
                *frames_out += 1;
                std::mem::swap(&mut prev_frame, &mut cur_frame);
                slot_prev = slot0;
                slot0 = slot1;
                slot1 = (slot1 + 1) % 3;
                let Ok(next_f) = dec_rx.recv() else { break };
                cur_frame = next_f;
                if let Some(ref cuda) = cuda_cache {
                    cuda.hc_e1_upload_slot(slot1, &cur_frame, sw, sh)?;
                }
                *frames_in += 1;
            }
        }
    } else {
        loop {
            let (_, cut) = measure_l1_and_cut(&prev_frame[..y_sz], &cur_frame[..y_sz], cfg.peak_nits as f32);
            let curr_sig = if cut { BalTrit64 { pos: u64::MAX, neg: 0 } } else { BalTrit64 { pos: 0, neg: 0 } };
            let tick = pll.step_tick(BalTrit64 { pos: 0, neg: 0 }, curr_sig);
            emit_frame(sink, slot_prev, slot0, slot1, &prev_frame, &cur_frame, tick.alpha, cut, *frames_out as u32, l1_stats)?;
            *frames_out += 1;

            if total_est_out > 0 && *frames_out % 5 == 0 {
                let frac = (0.05 + 0.65 * (*frames_out as f64 / total_est_out as f64)).clamp(0.05, 0.70) as f32;
                let fps_now = *frames_out as f64 / t0.elapsed().as_secs_f64().max(0.01);
                on_progress(
                    frac,
                    &format!(
                        "Clip {}/{} | {}{} {} | {} frames ({:.1} fps)",
                        clip_idx + 1, total_clips, cfg.resolution.short_tag(), hc_fmt_fps_tag(out_fps_num, out_fps_den), if cuda_cache.is_some() { "CUDA" } else { "CPU" }, *frames_out, fps_now
                    ),
                );
            }

            let mut eof = false;
            for _ in 0..tick.advance_src_frames {
                std::mem::swap(&mut prev_frame, &mut cur_frame);
                slot_prev = slot0;
                slot0 = slot1;
                slot1 = (slot1 + 1) % 3;
                if !cur_loaded {
                    eof = true;
                    break;
                }
                match dec_rx.recv() {
                    Ok(next_f) => {
                        cur_frame = next_f;
                        if let Some(ref cuda) = cuda_cache {
                            cuda.hc_e1_upload_slot(slot1, &cur_frame, sw, sh)?;
                        }
                        *frames_in += 1;
                    }
                    Err(_) => {
                        cur_loaded = false;
                        cur_frame.clone_from(&prev_frame);
                        if let Some(ref cuda) = cuda_cache {
                            let _ = cuda.hc_e1_upload_slot(slot1, &cur_frame, sw, sh);
                        }
                    }
                }
            }
            if eof {
                break;
            }
        }
    }
    drop(dec_rx);
    let _ = th_dec.join();
    let _ = dec.wait();
    Ok((ada_ready, roi_gain))
}

struct VideoSinkHandles {
    sink: VideoFrameSink,
    video_path: PathBuf,
    enc_child: Option<std::process::Child>,
    enc_err_buf: Arc<Mutex<String>>,
    th_enc_err: Option<thread::JoinHandle<()>>,
    th_writer: Option<thread::JoinHandle<Result<(), String>>>,
}

fn hc_vid_probe_inputs(
    inputs: &[PathBuf],
    cfg: &VideoConvertConfig,
) -> Result<(Vec<crate::hyper_conv_media::MediaProbeInfo>, u64, u32, u32), String> {
    let mut probes = Vec::with_capacity(inputs.len());
    let mut total_est_out = 0u64;
    for inp in inputs {
        let p = probe_media(inp)?;
        if p.video.is_none() {
            return Err(format!("No video stream found in {}", inp.display()));
        }
        let est_fps = match cfg.fps_mode {
            VideoFpsMode::PuristNativeFps => {
                p.video.as_ref().map(|v| v.fps_f64()).unwrap_or(60.0).max(1.0)
            }
            VideoFpsMode::Cinema24Shutter => 24.0,
            _ => 60.0,
        };
        total_est_out += (p.duration_s * est_fps).ceil() as u64;
        probes.push(p);
    }
    let (out_fps_num, out_fps_den) = match cfg.fps_mode {
        VideoFpsMode::PuristNativeFps => {
            let v0 = probes[0].video.as_ref().ok_or_else(|| "missing video probe".to_string())?;
            v0.effective_fps_ratio()
        }
        VideoFpsMode::Cinema24Shutter => (24, 1),
        _ => (60, 1),
    };
    Ok((probes, total_est_out, out_fps_num, out_fps_den))
}

#[allow(clippy::too_many_arguments)]
fn hc_vid_open_sink(
    ffmpeg: &Path,
    raw_hevc: &Path,
    cfg: &VideoConvertConfig,
    dw: usize,
    dh: usize,
    out_fps_num: u32,
    out_fps_den: u32,
    aq_strength: u8,
    hdr_en: bool,
) -> Result<VideoSinkHandles, String> {
    let is_av1 = cfg.encoder_mode == VideoEncoderMode::AdaNvencAv1_10;
    let is_10bit = cfg.hdr_mode.hc_vid_is_10bit();
    if cfg.encoder_mode != VideoEncoderMode::ArchivalX26510 && is_10bit {
        let codec = if is_av1 { NvEncCodec::Av1 } else { NvEncCodec::Hevc };
        let nv_cfg = NvEncDirectConfig {
            codec,
            width: dw as u32,
            height: dh as u32,
            fps_num: out_fps_num,
            fps_den: out_fps_den,
            is_10bit,
            hdr_bt2020_pq: hdr_en,
            cq: cfg.cq,
            aq_strength,
            youtube_strict_gop: cfg.hdr_mode == VideoHdrMode::YouTubeHdr10,
            enable_qp_delta_map: true,
        };
        if let Ok(enc) = NvEncDirectSession::open(raw_hevc, nv_cfg) {
            return Ok(VideoSinkHandles {
                sink: VideoFrameSink::DirectNvenc {
                    enc: Box::new(enc),
                    bs: codec.block_size(),
                    out_w: dw as u32,
                    out_h: dh as u32,
                    qp_buf: Vec::new(),
                    face_rois: Vec::new(),
                },
                video_path: raw_hevc.to_path_buf(),
                enc_child: None,
                enc_err_buf: Arc::new(Mutex::new(String::new())),
                th_enc_err: None,
                th_writer: None,
            });
        }
    }
    let pipe_path = if is_av1 {
        raw_hevc.to_path_buf()
    } else {
        raw_hevc.with_extension("ts")
    };
    let mut enc = spawn_hevc_encoder(
        ffmpeg, &pipe_path, cfg, out_fps_num, out_fps_den, cfg.peak_nits, 250, aq_strength,
    )?;
    let mut enc_in = enc.stdin.take().ok_or_else(|| "missing encoder stdin".to_string())?;
    let enc_err_pipe = enc.stderr.take();
    let enc_err_buf = Arc::new(Mutex::new(String::new()));
    let ee_c = Arc::clone(&enc_err_buf);
    let th_enc_err = Some(thread::spawn(move || {
        if let Some(mut e) = enc_err_pipe {
            let mut s = String::new();
            let _ = e.read_to_string(&mut s);
            if let Ok(mut g) = ee_c.lock() {
                *g = s;
            }
        }
    }));
    let out_frame_bytes = dw * dh * 3;
    let (write_tx, write_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(3);
    let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(3);
    for _ in 0..3 {
        let _ = free_tx.send(vec![0u8; out_frame_bytes]);
    }
    let th_writer = Some(thread::spawn(move || -> Result<(), String> {
        while let Ok(buf) = write_rx.recv() {
            enc_in
                .write_all(&buf)
                .map_err(|e| format!("hevc pipe write failed: {}", e))?;
            let _ = free_tx.send(buf);
        }
        let _ = enc_in.flush();
        Ok(())
    }));
    Ok(VideoSinkHandles {
        sink: VideoFrameSink::FfmpegPipe { write_tx, free_rx },
        video_path: pipe_path,
        enc_child: Some(enc),
        enc_err_buf,
        th_enc_err,
        th_writer,
    })
}

fn hc_vid_finish_sink(handles: VideoSinkHandles) -> Result<(u64, Vec<u64>, PathBuf), String> {
    let vpath = handles.video_path;
    match handles.sink {
        VideoFrameSink::DirectNvenc { mut enc, .. } => {
            let st = enc.finish()?;
            Ok((st.qp_roi_frames, st.hevc_au_pts, vpath))
        }
        VideoFrameSink::FfmpegPipe { write_tx, .. } => {
            drop(write_tx);
            if let Some(th) = handles.th_writer {
                let res = th.join().map_err(|_| "writer thread panicked".to_string())?;
                res?;
            }
            if let Some(mut enc) = handles.enc_child {
                let enc_status = enc.wait().map_err(|e| format!("encoder wait failed: {}", e))?;
                if let Some(te) = handles.th_enc_err {
                    let _ = te.join();
                }
                if !enc_status.success() {
                    let msg = handles.enc_err_buf.lock().map(|g| g.clone()).unwrap_or_default();
                    return Err(format!("video encoder failed: {}", msg.trim()));
                }
            }
            Ok((0, Vec::new(), vpath))
        }
    }
}

fn hc_vid_select_sr_choice(
    cfg: &VideoConvertConfig,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    src_is_hdr: bool,
) -> AutoSrChoice {
    match cfg.sr_mode {
        VideoSrMode::RtxVsrGpu => {
            let (ok, _) = hc_vsr_hypersat_gate(sw, sh, dw, dh, src_is_hdr, true);
            if ok {
                AutoSrChoice::RtxVsr
            } else if hc_esr_runtime_ready() && !src_is_hdr {
                AutoSrChoice::RealEsrgan
            } else {
                AutoSrChoice::AnalyticCuda
            }
        }
        VideoSrMode::CascadedUltra => {
            if hc_esr_runtime_ready() && !src_is_hdr && (dw > sw || dh > sh) {
                AutoSrChoice::RealEsrgan
            } else {
                AutoSrChoice::AnalyticCuda
            }
        }
        VideoSrMode::RealEsrganGpu => {
            if hc_esr_runtime_ready() && !src_is_hdr {
                AutoSrChoice::RealEsrgan
            } else {
                AutoSrChoice::AnalyticCuda
            }
        }
        VideoSrMode::AutoSmart => {
            let vsr_active = !src_is_hdr
                && (dw > sw || dh > sh)
                && (360..=1080).contains(&sh)
                && hc_vsr_runtime_active_cached();
            hc_vsr_pareto_select_engine(sw, sh, dw, dh, src_is_hdr, vsr_active, hc_esr_runtime_ready())
        }
        VideoSrMode::AnalyticCuda => AutoSrChoice::AnalyticCuda,
    }
}

#[allow(clippy::too_many_arguments)]
fn hc_vid_finalize_metadata_and_mux(
    ffmpeg: &Path,
    raw_video: &Path,
    dovi_hevc: &Path,
    master_flac: &Path,
    output_mp4: &Path,
    cfg: &VideoConvertConfig,
    is_av1: bool,
    hdr_en: bool,
    l1_stats: &[PqL1Stats],
    hevc_au_pts: &[u64],
    out_fps_num: u32,
    out_fps_den: u32,
    trim_audio_to_video: bool,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(u64, u32, u32), String> {
    let raw_is_ts = raw_video
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("ts"))
        .unwrap_or(false);
    let tmp_extracted = dovi_hevc.with_extension("pipe_raw.hevc");
    let mux_ts = dovi_hevc.with_extension("mux_exact.ts");

    let (video_for_mux, dovi_rpus, max_cll, max_fall) = if is_av1 {
        let (cll, fall) = if hdr_en {
            compute_cll_fall_from_l1(l1_stats, cfg.peak_nits)
        } else {
            (0, 0)
        };
        (raw_video, 0, cll, fall)
    } else if cfg.hdr_mode == VideoHdrMode::DolbyVision81Hdr10 {
        let (annexb_src, pts_ref) = if raw_is_ts {
            let p = extract_mpegts_hevc_and_pts(raw_video, &tmp_extracted, out_fps_num, out_fps_den)?;
            (tmp_extracted.as_path(), p)
        } else {
            (raw_video, hevc_au_pts.to_vec())
        };
        on_progress(0.76, "Streaming Dolby Vision Profile 8.1 RPU NALs...");
        let inj = inject_dovi_p81_into_hevc_annexb(annexb_src, l1_stats, cfg.peak_nits, dovi_hevc)?;
        wrap_hevc_annexb_to_mpegts(dovi_hevc, &pts_ref, out_fps_num, out_fps_den, &mux_ts)?;
        (mux_ts.as_path(), inj.rpus_injected, inj.max_cll_nits, inj.max_fall_nits)
    } else if hdr_en {
        if cfg.encoder_mode == VideoEncoderMode::AdaNvencHevc10 {
            let (annexb_src, pts_ref) = if raw_is_ts {
                let p = extract_mpegts_hevc_and_pts(raw_video, &tmp_extracted, out_fps_num, out_fps_den)?;
                (tmp_extracted.as_path(), p)
            } else {
                (raw_video, hevc_au_pts.to_vec())
            };
            on_progress(0.76, "Injecting HDR10 MDCV/CLLI PREFIX_SEI NALs...");
            let (_seis, cll, fall) =
                inject_hdr10_sei_into_hevc_annexb(annexb_src, l1_stats, cfg.peak_nits, dovi_hevc)?;
            wrap_hevc_annexb_to_mpegts(dovi_hevc, &pts_ref, out_fps_num, out_fps_den, &mux_ts)?;
            (mux_ts.as_path(), 0, cll, fall)
        } else {
            let (cll, fall) = compute_cll_fall_from_l1(l1_stats, cfg.peak_nits);
            if raw_is_ts {
                (raw_video, 0, cll, fall)
            } else {
                wrap_hevc_annexb_to_mpegts(raw_video, hevc_au_pts, out_fps_num, out_fps_den, &mux_ts)?;
                (mux_ts.as_path(), 0, cll, fall)
            }
        }
    } else if raw_is_ts {
        (raw_video, 0, 0, 0)
    } else {
        wrap_hevc_annexb_to_mpegts(raw_video, hevc_au_pts, out_fps_num, out_fps_den, &mux_ts)?;
        (mux_ts.as_path(), 0, 0, 0)
    };
    on_progress(0.93, "Muxing video + audio + faststart MP4...");
    mux_final_mp4(ffmpeg, video_for_mux, master_flac, output_mp4, cfg, out_fps_num, out_fps_den, trim_audio_to_video)?;
    if !is_av1 && cfg.hdr_mode == VideoHdrMode::DolbyVision81Hdr10 {
        inject_mp4_dvcc_box(output_mp4, 9)?;
    } else if hdr_en {
        inject_mp4_hdr10_boxes(output_mp4, cfg.peak_nits, max_cll, max_fall)?;
    }
    Ok((dovi_rpus, max_cll, max_fall))
}

#[allow(clippy::too_many_arguments)]
fn hc_vid_ensure_cuda_cache(
    cuda_cache: &mut Option<HyperConvCudaState>,
    kept_cuda_caches: &mut Vec<HyperConvCudaState>,
    c_sw: usize,
    c_sh: usize,
    dw: usize,
    dh: usize,
    cuda_used: &mut bool,
) {
    if cuda_cache
        .as_ref()
        .map(|c| c.alloc_sw != c_sw || c.alloc_sh != c_sh || c.alloc_dw != dw || c.alloc_dh != dh)
        .unwrap_or(true)
    {
        if let Some(old) = cuda_cache.take() {
            kept_cuda_caches.push(old);
        }
        *cuda_cache = HyperConvCudaState::try_init_hc_cuda(c_sw, c_sh, dw, dh);
    }
    if cuda_cache.is_some() {
        *cuda_used = true;
    }
}

/// Converts one or more input videos (merging sequentially when multiple) into a single
/// 4K 60 FPS Dolby Vision Profile 8.1 / HDR10 + 24-bit/96 kHz FLAC + E-AC-3 TV-Compat `.mp4`.
pub fn convert_videos_to_4k60_mp4(
    inputs: &[PathBuf],
    external_audio: Option<&Path>,
    output_mp4: &Path,
    cfg: &VideoConvertConfig,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<VideoConvertReport, String> {
    if inputs.is_empty() {
        return Err("No video inputs provided".to_string());
    }
    let t0 = Instant::now();
    let tools = discover_media_tools()?;
    let hdr_en = cfg.hdr_mode.hc_vid_is_hdr();
    if let Some(parent) = output_mp4.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
        }
    }
    static WORK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let work_id = WORK_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("hyper_conv_work_{}_{}", std::process::id(), work_id));
    let _ = std::fs::create_dir_all(&work_dir);
    struct WorkDirGuard(PathBuf);
    impl Drop for WorkDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _work_guard = WorkDirGuard(work_dir.clone());
    let is_av1 = cfg.encoder_mode == VideoEncoderMode::AdaNvencAv1_10;
    let raw_hevc = work_dir.join(format!("video_base.{}", if is_av1 { "ivf" } else { "hevc" }));
    let dovi_hevc = work_dir.join("video_dovi.hevc");
    let master_flac = work_dir.join("audio_master_2496.flac");

    let (probes, total_est_out, out_fps_num, out_fps_den) = hc_vid_probe_inputs(inputs, cfg)?;
    let fps_disp = hc_fmt_fps_tag(out_fps_num, out_fps_den);
    on_progress(
        0.02,
        &format!(
            "Starting parallel 24/96 FLAC mastering & {} {}fps {} encoder...",
            cfg.resolution.short_tag(),
            fps_disp,
            if is_av1 { "AV1" } else { "HEVC" }
        ),
    );
    let audio_inputs = inputs.to_vec();
    let audio_ext = external_audio.map(Path::to_path_buf);
    let audio_out = master_flac.clone();
    let audio_cfg = AudioConvertConfig {
        air_mode: cfg.audio_air_mode,
        flac_level: 5,
        target_rate_hz: 96_000,
        preserve_metadata: false,
    };
    let th_audio = thread::spawn(move || {
        render_mastered_pcm2496_flac(&audio_inputs, audio_ext.as_deref(), &audio_out, &audio_cfg, &mut |_, _| {})
    });

    let (dw, dh) = cfg.resolution.dims();
    let aq_strength = if let Some(v0) = probes[0].video.as_ref() {
        hc_e4_probe_clip_aq(&tools.ffmpeg, &inputs[0], (v0.width as usize).max(2) & !1, (v0.height as usize).max(2) & !1, dw, dh, hdr_en)
    } else if hdr_en { 10 } else { 9 };

    let mut cuda_cache: Option<HyperConvCudaState> = None;
    let mut pre_ofa_bridge: Option<PreOfaCudaBridge> = None;
    let (mut kept_vsr_engines, mut kept_vsr_convs) = (Vec::new(), Vec::new());
    let (mut kept_hdr_scalers, mut kept_cuda_caches) = (Vec::new(), Vec::new());

    // Declared AFTER CUDA caches so Rust's reverse drop order finishes/unregisters DirectNvenc FIRST on `?` errors.
    let mut handles = hc_vid_open_sink(&tools.ffmpeg, &raw_hevc, cfg, dw, dh, out_fps_num, out_fps_den, aq_strength, hdr_en)?;
    let direct_nvenc_zero_copy = handles.sink.is_direct_nvenc();
    let out_fps_f64 = out_fps_num as f64 / out_fps_den.max(1) as f64;
    let mut opt_ctrl = SceneOptController::new(cfg.peak_nits);
    let online_auditor = if direct_nvenc_zero_copy { GpuArtifactAuditor::try_init(dw, dh) } else { None };

    let (mut l1_stats, mut frames_in, mut frames_out) = (Vec::new(), 0u64, 0u64);
    let (mut cuda_used, mut vsr_used, mut vsr_confirmed_active, mut esrgan_used) = (false, false, false, false);
    let (mut hypertsr_frames, mut ofa_10bit_frames) = (0u64, 0u64);
    let (mut faces_restored, mut presr_frames_cleaned) = (0u64, 0u64);
    let (mut cascaded_vsr_used, mut strobe_flashes_guarded, mut deinterlaced) = (false, 0u64, false);
    let (mut ada_nvenc_ready, mut est_roi_gain_pct, mut carry_phase) = (false, 0.0f32, 0.0f64);

    for (clip_idx, (inp, pr)) in inputs.iter().zip(probes.iter()).enumerate() {
        let vp = pr.video.as_ref().ok_or_else(|| "missing video probe".to_string())?;
        let src_is_hdr = is_source_hdr_stream(vp);
        let (sw, sh) = ((vp.width as usize).max(2) & !1, (vp.height as usize).max(2) & !1);
        opt_ctrl.set_lowres_concert_mode(sh <= 480);
        let sr_choice = hc_vid_select_sr_choice(cfg, sw, sh, dw, dh, src_is_hdr);
        let (src_fps_num, src_fps_den) = vp.effective_fps_ratio();
        let (ada_r, roi_g) = if src_is_hdr && hdr_en {
            let (a, g, used_gpu, kept_sc) = hc_e1_process_hdr_passthrough_clip(
                &tools.ffmpeg, clip_idx, inputs.len(), inp, sw, sh, src_fps_num, src_fps_den,
                out_fps_num, out_fps_den, cfg, &mut handles.sink, &mut l1_stats,
                &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
            )?;
            cuda_used |= used_gpu;
            if let Some(sc) = kept_sc { kept_hdr_scalers.push(sc); }
            (a, g)
        } else if sr_choice == AutoSrChoice::RtxVsr {
            match hc_e1_process_vsr_clip(
                &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                out_fps_num, out_fps_den, cfg, hdr_en, &mut handles.sink, &mut opt_ctrl,
                &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
            ) {
                Ok(out) => {
                    vsr_used = true;
                    vsr_confirmed_active |= out.vsr_confirmed_active;
                    cuda_used |= out.cuda_used;
                    hypertsr_frames += out.hypertsr_frames;
                    ofa_10bit_frames += out.ofa_10bit_frames;
                    faces_restored += out.faces_restored;
                    presr_frames_cleaned += out.presr_frames_cleaned;
                    strobe_flashes_guarded += out.strobe_flashes_guarded;
                    deinterlaced |= out.deinterlaced;
                    if let Some(e) = out.kept_vsr_engine { kept_vsr_engines.push(e); }
                    (false, 0.0)
                }
                Err(e) => {
                    on_progress(0.06, &format!("RTX VSR fallback ({})", e));
                    if hc_esr_runtime_ready() {
                        let out = hc_e1_process_esrgan_clip(
                            &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                            out_fps_num, out_fps_den, cfg, hdr_en, &mut handles.sink, &mut opt_ctrl,
                            &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                        )?;
                        esrgan_used = true;
                        cuda_used |= out.cuda_used;
                        cascaded_vsr_used |= out.cascaded_vsr_used;
                        hypertsr_frames += out.hypertsr_frames;
                        ofa_10bit_frames += out.ofa_10bit_frames;
                        faces_restored += out.faces_restored;
                        presr_frames_cleaned += out.presr_frames_cleaned;
                        strobe_flashes_guarded += out.strobe_flashes_guarded;
                        deinterlaced |= out.deinterlaced;
                        if let Some(gc) = out.kept_vsr_conv { kept_vsr_convs.push(gc); }
                        if let Some(s2) = out.kept_stage2_vsr { kept_vsr_engines.push(s2); }
                        (false, 0.0)
                    } else {
                        match hc_e1_process_analytic_ultra_clip(
                            &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                            out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &mut handles.sink, &mut opt_ctrl,
                            &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                        ) {
                            Ok(out) => {
                                cuda_used |= out.cuda_used;
                                hypertsr_frames += out.hypertsr_frames;
                                ofa_10bit_frames += out.ofa_10bit_frames;
                                faces_restored += out.faces_restored;
                                presr_frames_cleaned += out.presr_frames_cleaned;
                                strobe_flashes_guarded += out.strobe_flashes_guarded;
                                deinterlaced |= out.deinterlaced;
                                if let Some(gc) = out.kept_vsr_conv { kept_vsr_convs.push(gc); }
                                (false, 0.0)
                            }
                            Err(_) => {
                                let clip_needs_ofa = hc_should_use_stream_ofa(vp, out_fps_f64, cfg);
                                let (c_sw, c_sh) = if clip_needs_ofa { (FG_OW, FG_OH) } else { (sw, sh) };
                                hc_vid_ensure_cuda_cache(&mut cuda_cache, &mut kept_cuda_caches, c_sw, c_sh, dw, dh, &mut cuda_used);
                                hc_e1_process_single_clip(
                                    &tools.ffmpeg, clip_idx, inputs.len(), inp, sw, sh, src_fps_num, src_fps_den,
                                    out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &cuda_cache, &mut handles.sink,
                                    &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                                )?
                            }
                        }
                    }
                }
            }
        } else if sr_choice == AutoSrChoice::RealEsrgan {
            match hc_e1_process_esrgan_clip(
                &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                out_fps_num, out_fps_den, cfg, hdr_en, &mut handles.sink, &mut opt_ctrl,
                &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
            ) {
                Ok(out) => {
                    esrgan_used = true;
                    cuda_used |= out.cuda_used;
                    cascaded_vsr_used |= out.cascaded_vsr_used;
                    hypertsr_frames += out.hypertsr_frames;
                    ofa_10bit_frames += out.ofa_10bit_frames;
                    faces_restored += out.faces_restored;
                    presr_frames_cleaned += out.presr_frames_cleaned;
                    strobe_flashes_guarded += out.strobe_flashes_guarded;
                    deinterlaced |= out.deinterlaced;
                    if let Some(gc) = out.kept_vsr_conv { kept_vsr_convs.push(gc); }
                    if let Some(s2) = out.kept_stage2_vsr { kept_vsr_engines.push(s2); }
                    (false, 0.0)
                }
                Err(e) => {
                    on_progress(0.06, &format!("Real-ESRGAN DML fallback to Analytic Ultra 2.0 ({})", e));
                    match hc_e1_process_analytic_ultra_clip(
                        &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                        out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &mut handles.sink, &mut opt_ctrl,
                        &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                    ) {
                        Ok(out) => {
                            cuda_used |= out.cuda_used;
                            hypertsr_frames += out.hypertsr_frames;
                            ofa_10bit_frames += out.ofa_10bit_frames;
                            faces_restored += out.faces_restored;
                            presr_frames_cleaned += out.presr_frames_cleaned;
                            strobe_flashes_guarded += out.strobe_flashes_guarded;
                            deinterlaced |= out.deinterlaced;
                            if let Some(gc) = out.kept_vsr_conv { kept_vsr_convs.push(gc); }
                            (false, 0.0)
                        }
                        Err(_) => {
                            let clip_needs_ofa = hc_should_use_stream_ofa(vp, out_fps_f64, cfg);
                            let (c_sw, c_sh) = if clip_needs_ofa { (FG_OW, FG_OH) } else { (sw, sh) };
                            hc_vid_ensure_cuda_cache(&mut cuda_cache, &mut kept_cuda_caches, c_sw, c_sh, dw, dh, &mut cuda_used);
                            hc_e1_process_single_clip(
                                &tools.ffmpeg, clip_idx, inputs.len(), inp, sw, sh, src_fps_num, src_fps_den,
                                out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &cuda_cache, &mut handles.sink,
                                &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                            )?
                        }
                    }
                }
            }
        } else {
            match hc_e1_process_analytic_ultra_clip(
                &tools.ffmpeg, clip_idx, inputs.len(), inp, vp, pr.duration_s, pr.size_bytes,
                out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &mut handles.sink, &mut opt_ctrl,
                &online_auditor, &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
            ) {
                Ok(out) => {
                    cuda_used |= out.cuda_used;
                    hypertsr_frames += out.hypertsr_frames;
                    ofa_10bit_frames += out.ofa_10bit_frames;
                    faces_restored += out.faces_restored;
                    presr_frames_cleaned += out.presr_frames_cleaned;
                    strobe_flashes_guarded += out.strobe_flashes_guarded;
                    deinterlaced |= out.deinterlaced;
                    if let Some(gc) = out.kept_vsr_conv { kept_vsr_convs.push(gc); }
                    (false, 0.0)
                }
                Err(_) => {
                    let clip_needs_ofa = hc_should_use_stream_ofa(vp, out_fps_f64, cfg);
                    let (c_sw, c_sh) = if clip_needs_ofa { (FG_OW, FG_OH) } else { (sw, sh) };
                    hc_vid_ensure_cuda_cache(&mut cuda_cache, &mut kept_cuda_caches, c_sw, c_sh, dw, dh, &mut cuda_used);
                    if clip_needs_ofa {
                        hc_e1_process_streaming_ofa_clip(
                            &tools.ffmpeg, clip_idx, inputs.len(), inp, sw, sh, vp.fps_f64(), out_fps_num, out_fps_den,
                            cfg, hdr_en, &cuda_cache, &mut pre_ofa_bridge, &mut carry_phase, &mut handles.sink,
                            &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                        )?
                    } else {
                        hc_e1_process_single_clip(
                            &tools.ffmpeg, clip_idx, inputs.len(), inp, sw, sh, src_fps_num, src_fps_den,
                            out_fps_num, out_fps_den, cfg, hdr_en, src_is_hdr, &cuda_cache, &mut handles.sink,
                            &mut l1_stats, &mut frames_in, &mut frames_out, total_est_out, t0, on_progress,
                        )?
                    }
                }
            }
        };
        if clip_idx == 0 {
            ada_nvenc_ready = ada_r;
            est_roi_gain_pct = roi_g;
        }
    }

    // Finish encoder FIRST so all registered CUDA pointers drain safely before dropping engines.
    let (qp_roi_frames, hevc_au_pts, encoded_video_path) = hc_vid_finish_sink(handles)?;
    drop(kept_vsr_engines);
    drop(kept_vsr_convs);
    drop(kept_hdr_scalers);
    drop(kept_cuda_caches);
    drop(cuda_cache);

    // Wait for parallel audio mastering BEFORE muxing so master_flac is guaranteed complete!
    on_progress(0.84, "Collecting parallel 24-bit / 96 kHz FLAC master...");
    let audio_report = th_audio.join().map_err(|_| "parallel audio mastering thread panicked".to_string())??;

    let video_dur_s = (frames_out as f64) / out_fps_f64.max(1.0);
    let audio_dur_s = probe_media(&master_flac).ok().map(|p| p.duration_s).unwrap_or(0.0);
    let trim_audio_to_video = video_dur_s > 0.05 && audio_dur_s > video_dur_s + 0.10;
    let (dovi_rpus, max_cll, max_fall) = hc_vid_finalize_metadata_and_mux(
        &tools.ffmpeg, &encoded_video_path, &dovi_hevc, &master_flac, output_mp4, cfg,
        is_av1, hdr_en, &l1_stats, &hevc_au_pts, out_fps_num, out_fps_den, trim_audio_to_video, on_progress,
    )?;
    on_progress(0.96, "Verifying output with ffprobe + GPU visual audit...");
    let mut verify = verify_converted_output_with_expected_fps(output_mp4, Some(out_fps_f64))?;
    hc_append_gpu_audit_check(&mut verify, output_mp4, 4);
    let _ = std::fs::remove_dir_all(&work_dir);
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-4);
    let output_bytes = std::fs::metadata(output_mp4).map(|m| m.len()).unwrap_or(0);
    on_progress(1.0, &verify.summary);

    Ok(VideoConvertReport {
        output: output_mp4.to_path_buf(), inputs_count: inputs.len(), frames_in, frames_out,
        out_w: dw as u32, out_h: dh as u32, out_fps: out_fps_num as f64 / out_fps_den.max(1) as f64,
        hdr_mode: cfg.hdr_mode.label().to_string(), dovi_rpus_injected: dovi_rpus,
        max_cll_nits: max_cll, max_fall_nits: max_fall, cuda_used, vsr_used, vsr_confirmed_active,
        esrgan_used, direct_nvenc_zero_copy, codec_name: if is_av1 { "av1".into() } else { "hevc".into() },
        qp_roi_frames, hypertsr_frames, ofa_10bit_frames,
        online_audit_ticks: opt_ctrl.online_audit_ticks, online_audit_fixes: opt_ctrl.online_audit_fixes,
        faces_restored, presr_frames_cleaned, cascaded_vsr_used, strobe_flashes_guarded, deinterlaced,
        ada_nvenc_ready, est_roi_gain_pct, elapsed_s, avg_fps: frames_out as f64 / elapsed_s,
        output_bytes, audio_report, verify,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const OUT_Y_BYTES: usize = OUT_4K_W * OUT_4K_H * 2;
    const OUT_UV_BYTES: usize = OUT_4K_W * (OUT_4K_H / 2) * 2;

    #[test]
    fn cuda_ptx_loads_on_host_if_gpu_present() {
        if let Some(st) = HyperConvCudaState::try_init_hc_cuda(64, 64, OUT_4K_W, OUT_4K_H) {
            let f0 = vec![128u8; 64 * 64 * 3 / 2];
            let mut out = vec![0u8; OUT_Y_BYTES + OUT_UV_BYTES];
            let res_hdr = st.process_pair_to_p010(&f0, &f0, 64, 64, 0.0, 1000.0, true, &mut out);
            assert!(res_hdr.is_ok(), "cuda hdr kernel failed: {:?}", res_hdr.err());
            let res_sdr = st.process_pair_to_p010(&f0, &f0, 64, 64, 0.0, 100.0, false, &mut out);
            assert!(res_sdr.is_ok(), "cuda sdr kernel failed: {:?}", res_sdr.err());
        }
        if let Some(st1080) = HyperConvCudaState::try_init_hc_cuda(64, 64, OUT_1080P_W, OUT_1080P_H) {
            let f0 = vec![128u8; 64 * 64 * 3 / 2];
            let mut out = vec![0u8; OUT_1080P_W * OUT_1080P_H * 3];
            let res_1080 = st1080.process_pair_to_p010(&f0, &f0, 64, 64, 0.0, 100.0, false, &mut out);
            assert!(res_1080.is_ok(), "cuda 1080p kernel failed: {:?}", res_1080.err());
        }
        assert_eq!(VideoResolutionMode::Res1080p.dims(), (1920, 1080));
        assert_eq!(VideoResolutionMode::Res4K.dims(), (3840, 2160));
        assert_eq!(VideoResolutionMode::Res1080p.next_hc_res_mode(), VideoResolutionMode::Res4K);
        assert_eq!(VideoFpsMode::Smooth60AdaOfa.next_hc_video_mode(), VideoFpsMode::PuristNativeFps);
        assert_eq!(VideoFpsMode::PuristNativeFps.next_hc_video_mode(), VideoFpsMode::Cinema24Shutter);
        assert_eq!(VideoFpsMode::Cinema24Shutter.next_hc_video_mode(), VideoFpsMode::Cinema60Blend);
        assert_eq!(VideoFpsMode::Cinema60Blend.next_hc_video_mode(), VideoFpsMode::Smooth60AdaOfa);
        assert_eq!(VideoFpsMode::PuristNativeFps.hc_vid_cli_tag(), "native");
        assert_eq!(VideoFpsMode::Cinema24Shutter.hc_vid_cli_tag(), "24");
        assert!(hc_fps_ratios_match(30_000, 1001, 30_000, 1001));
        assert!(!hc_fps_ratios_match(24_000, 1001, 30_000, 1001));
        assert_eq!(hc_fmt_fps_tag(30_000, 1001), "29.97");
        assert_eq!(hc_fmt_fps_tag(60, 1), "60");
        if let Some(st1080) = HyperConvCudaState::try_init_hc_cuda(64, 64, OUT_1080P_W, OUT_1080P_H) {
            let f0 = vec![128u8; 64 * 64 * 3 / 2];
            let mut out = vec![0u8; OUT_1080P_W * OUT_1080P_H * 3];
            let film = crate::hyper_vid_physics::CinemaLookPreset::Film35mm.hv_phys_gpu_finish_params();
            let _ = st1080.hc_e1_upload_slot(0, &f0, 64, 64);
            let _ = st1080.hc_e1_upload_slot(1, &f0, 64, 64);
            let _ = st1080.hc_e1_upload_slot(2, &f0, 64, 64);
            assert!(st1080.hc_e1_run_slots_v3(0, 1, 2, 64, 64, 0.5, 1000.0, true, &film, 1, &mut out).is_ok());
        }
    }

    #[test]
    fn video_color_modes_cycle_and_flags_match() {
        let mut m = VideoHdrMode::DolbyVision81Hdr10;
        assert!(m.hc_vid_is_hdr());
        assert!(m.hc_vid_is_10bit());
        assert_eq!(m.hc_vid_cli_tag(), "dovi81");

        m = m.next_hc_video_mode();
        assert_eq!(m, VideoHdrMode::YouTubeHdr10);
        assert!(m.hc_vid_is_hdr());
        assert!(m.hc_vid_is_10bit());
        assert_eq!(m.hc_vid_cli_tag(), "yt_hdr10");

        m = m.next_hc_video_mode();
        assert_eq!(m, VideoHdrMode::SamsungHdr10);
        assert!(m.hc_vid_is_hdr());
        assert!(m.hc_vid_is_10bit());
        assert_eq!(m.hc_vid_cli_tag(), "hdr10");

        m = m.next_hc_video_mode();
        assert_eq!(m, VideoHdrMode::SdrRec709HighQ);
        assert!(!m.hc_vid_is_hdr());
        assert!(m.hc_vid_is_10bit());
        assert_eq!(m.hc_vid_cli_tag(), "sdr10");

        m = m.next_hc_video_mode();
        assert_eq!(m, VideoHdrMode::StandardSdr8Bit);
        assert!(!m.hc_vid_is_hdr());
        assert!(!m.hc_vid_is_10bit());
        assert_eq!(m.hc_vid_cli_tag(), "sdr8");

        m = m.next_hc_video_mode();
        assert_eq!(m, VideoHdrMode::DolbyVision81Hdr10);

        let yt = VideoConvertConfig::youtube_4k60_hdr10_preset();
        assert_eq!(yt.resolution, VideoResolutionMode::Res4K);
        assert_eq!(yt.hdr_mode, VideoHdrMode::YouTubeHdr10);
        assert_eq!(yt.fps_mode, VideoFpsMode::Smooth60AdaOfa);
        assert_eq!(yt.encoder_mode, VideoEncoderMode::AdaNvencHevc10);
        assert_eq!(yt.audio_profile, Mp4AudioProfile::Aac48k384YouTube);
        assert_eq!(yt.peak_nits, 1000);
        assert_eq!(yt.cq, 15);
    }

    #[test]
    fn hdr10_bt2087_gpu_and_cpu_match_without_bleeding() {
        let (sw, sh, dw, dh) = (16usize, 8usize, 16usize, 8usize);
        let y_sz = sw * sh;
        let uv_sz = (sw / 2) * (sh / 2);
        let mut frame = vec![0u8; y_sz + 2 * uv_sz];
        // 4 vertical color stripes: Black, Saturated Red (R'=0.90,G'=0.10,B'=0.10), Diffuse White, Green
        let ys: [u8; 4] = [16, 75, 235, 160];
        let us: [u8; 4] = [128, 107, 128, 60];
        let vs: [u8; 4] = [128, 218, 128, 45];
        for y in 0..sh {
            for x in 0..sw {
                let s = x / 4;
                frame[y * sw + x] = ys[s];
            }
        }
        for y in 0..(sh / 2) {
            for x in 0..(sw / 2) {
                let s = x / 2;
                frame[y_sz + y * (sw / 2) + x] = us[s];
                frame[y_sz + uv_sz + y * (sw / 2) + x] = vs[s];
            }
        }
        let mut cpu_out = vec![0u8; dw * dh * 3];
        sr4k_itm_cpu_fallback_dims(&frame, &frame, sw, sh, dw, dh, 0.0, 1000.0, true, &mut cpu_out);
        let read_y = |buf: &[u8], x: usize, y: usize| u16::from_le_bytes([buf[(y * dw + x) * 2], buf[(y * dw + x) * 2 + 1]]) >> 6;
        let read_u = |buf: &[u8], cx: usize, cy: usize| {
            let o = dw * dh * 2 + (cy * (dw / 2) + cx) * 4;
            u16::from_le_bytes([buf[o], buf[o + 1]]) >> 6
        };
        let read_v = |buf: &[u8], cx: usize, cy: usize| {
            let o = dw * dh * 2 + (cy * (dw / 2) + cx) * 4;
            u16::from_le_bytes([buf[o + 2], buf[o + 3]]) >> 6
        };
        assert_eq!((read_y(&cpu_out, 0, 2), read_u(&cpu_out, 0, 1), read_v(&cpu_out, 0, 1)), (64, 512, 512));
        assert!((584..=620).contains(&read_v(&cpu_out, 2, 1)), "CPU red V={}", read_v(&cpu_out, 2, 1));
        assert!((read_u(&cpu_out, 4, 1) as i32 - 512).abs() <= 1 && (read_v(&cpu_out, 4, 1) as i32 - 512).abs() <= 1);
        assert!(read_v(&cpu_out, 4, 1) <= 513, "white stripe bled red!");

        if let Some(st) = HyperConvCudaState::try_init_hc_cuda(sw, sh, dw, dh) {
            let mut gpu_out = vec![0u8; dw * dh * 3];
            st.process_pair_to_p010(&frame, &frame, sw, sh, 0.0, 1000.0, true, &mut gpu_out).expect("gpu hdr10");
            for &(cx, label) in &[(0usize, "black"), (2, "red"), (4, "white"), (6, "green")] {
                let dy = (read_y(&gpu_out, cx * 2, 2) as i32 - read_y(&cpu_out, cx * 2, 2) as i32).abs();
                let du = (read_u(&gpu_out, cx, 1) as i32 - read_u(&cpu_out, cx, 1) as i32).abs();
                let dv = (read_v(&gpu_out, cx, 1) as i32 - read_v(&cpu_out, cx, 1) as i32).abs();
                assert!(dy <= 2 && du <= 2 && dv <= 2, "{}: gpu/cpu drift dy={} du={} dv={}", label, dy, du, dv);
            }
        }
    }

    #[test]
    fn source_hdr_detector_identifies_pq_hlg_and_sdr() {
        let mut v = crate::hyper_conv_media::VideoStreamProbe::default();
        v.color_primaries = "bt709".to_string();
        v.color_transfer = "bt709".to_string();
        assert!(!is_source_hdr_stream(&v));
        v.color_transfer = "smpte2084".to_string();
        assert!(is_source_hdr_stream(&v));
        v.color_transfer = "arib-std-b67".to_string();
        assert!(is_source_hdr_stream(&v));
        v.color_transfer = "bt709".to_string();
        v.color_primaries = "bt2020".to_string();
        assert!(is_source_hdr_stream(&v));
    }

    #[test]
    fn smart_ofa_gate_skips_low_res_and_respects_force_and_off() {
        let mut cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
        let mut vp = crate::hyper_conv_media::VideoStreamProbe {
            width: 640,
            height: 360,
            fps_num: 24000,
            fps_den: 1001,
            bit_rate: 458_832,
            color_primaries: "bt709".to_string(),
            color_transfer: "bt709".to_string(),
            ..Default::default()
        };
        assert!(!hc_should_use_stream_ofa(&vp, 60.0, &cfg), "360p low-bitrate must bypass OFA in AUTO");
        cfg.force_ada_ofa = true;
        assert!(hc_should_use_stream_ofa(&vp, 60.0, &cfg), "force_ada_ofa must allow 360p");
        cfg.force_ada_ofa = false;
        vp.width = 1280;
        vp.height = 720;
        vp.bit_rate = 4_000_000;
        assert!(hc_should_use_stream_ofa(&vp, 60.0, &cfg), "720p 4Mbps should use OFA in AUTO");
        vp.bit_rate = 800_000;
        assert!(!hc_should_use_stream_ofa(&vp, 60.0, &cfg), "low-bitrate 720p should bypass OFA");
        vp.bit_rate = 4_000_000;
        cfg.stream_ada_ofa = false;
        assert!(!hc_should_use_stream_ofa(&vp, 60.0, &cfg), "stream_ada_ofa=false must disable OFA");
    }

    #[test]
    fn measure_l1_detects_scene_cut() {
        let a = vec![20u8; 4096];
        let b: Vec<u8> = (0..4096).map(|i| (180 + (i % 60)) as u8).collect();
        let (st, cut) = measure_l1_and_cut(&a, &b, 1000.0);
        assert!(cut);
        assert!(st.max_pq > st.min_pq);
    }

    #[test]
    fn analytic_ultra2_e2e_4k60_hdr_smoke() {
        let Ok(tools) = discover_media_tools() else { return; };
        if !hc_cuda_runtime_ready() { return; }
        let dir = std::env::temp_dir().join(format!("hc_au2_e2e_vid_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let inp = dir.join("src_480p.mp4");
        let out = dir.join("out_4k60_au2.mp4");
        let ok_gen = hc_cmd_no_window(&tools.ffmpeg)
            .args([
                "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=854x480:rate=30:duration=0.6",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "900k",
                "-c:a", "aac", "-b:a", "128k",
            ])
            .arg(&inp)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok_gen {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let mut cfg = VideoConvertConfig::youtube_4k60_hdr10_preset();
        cfg.sr_mode = VideoSrMode::AnalyticCuda;
        cfg.presr_mode = VideoPreSrMode::ForceOn;
        cfg.stream_ada_ofa = true;
        cfg.face_restore_mode = VideoFaceRestoreMode::Off;
        let rep = convert_videos_to_4k60_mp4(&[inp], None, &out, &cfg, &mut |_, _| {})
            .expect("analytic ultra 2.0 e2e 4k60 hdr10");
        println!(
            "AU2_E2E_VID|cuda={}|zc={}|frames={}/{}|fps={:.1}|ofa10={}|tsr={}|presr={}|aud_ticks={}|aud_fixes={}|verify={}|{}",
            rep.cuda_used, rep.direct_nvenc_zero_copy, rep.frames_in, rep.frames_out,
            rep.avg_fps, rep.ofa_10bit_frames, rep.hypertsr_frames, rep.presr_frames_cleaned,
            rep.online_audit_ticks, rep.online_audit_fixes, rep.verify.all_passed, rep.verify.summary
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(rep.cuda_used, "must use CUDA");
        assert!(rep.presr_frames_cleaned > 0, "Pre-SR must clean frames");
        assert!(rep.ofa_10bit_frames > 0, "Ada OFA 10-bit must run");
        assert!(rep.online_audit_ticks > 0 || !rep.direct_nvenc_zero_copy, "online GPU audit must run on zero-copy NVENC");
        assert!(rep.verify.all_passed, "verify failed: {}", rep.verify.summary);
    }
}

use crate::hyper_conv_media::hc_cmd_no_window;
