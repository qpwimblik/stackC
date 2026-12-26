//! Split VSR & Real-ESRGAN 4K 10-bit P010 CUDA PTX kernels and runners.
//!
//! Leaf module (`fan_out = 1` -> `stackc::hf_tspline_cuda`, `cycles = 0`, zero `.unwrap()` outside `#[cfg(test)]`).

use std::ffi::c_void;

use stackc::hf_tspline_cuda::CudaMiniRuntime;

/// Split CUDA PTX module containing Real-ESRGAN 4x and RTX VSR R10G10B10A2 -> 4K P010LE kernels.
pub use crate::hyper_pic_clarity_vsr_ptx::HC_VSR_ESRGAN_4K_PTX;

/// Stage E2: Reusable CUDA PTX converter from Real-ESRGAN 4x RGB24 into 4K/1080p 10-bit `P010LE`
/// using contiguous `d_p010` (`dw*dh*3`) for zero-copy Direct NVENC encoding.
pub struct EsrganRgbToP010Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_esr: usize,
    stream: usize,
    d_prev: u64,
    d_cur: u64,
    d_p010: u64,
    alloc_rgb_bytes: usize,
    alloc_dw: usize,
    alloc_dh: usize,
    has_prev: bool,
}

impl EsrganRgbToP010Cuda {
    pub fn try_init(ew: usize, eh: usize, dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_esrgan_p010(ew, eh, dw, dh)
    }

    fn try_init_esrgan_p010(ew: usize, eh: usize, dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_VSR_ESRGAN_4K_PTX.as_bytes()).ok()?;
        let fn_esr = rt.get_fn(module, b"hc_esrgan_rgb4x_to_p010_4k\0").ok()?;
        let stream = rt.create_stream().unwrap_or(0);
        let rgb_bytes = ew.max(4) * eh.max(4) * 3;
        let d_prev = rt.alloc_u64(rgb_bytes).ok()?;
        let d_cur = rt.alloc_u64(rgb_bytes).ok()?;
        let d_p010 = rt.alloc_u64(dw.max(16) * dh.max(16) * 3).ok()?;
        Some(Self {
            rt, module, fn_esr, stream, d_prev, d_cur, d_p010,
            alloc_rgb_bytes: rgb_bytes, alloc_dw: dw.max(16), alloc_dh: dh.max(16), has_prev: false,
        })
    }

    pub fn d_p010_ptr(&self) -> u64 {
        self.d_p010
    }

    pub fn d_rgb_prev_ptr(&self) -> u64 {
        self.d_prev
    }

    pub fn d_rgb_cur_ptr(&self) -> u64 {
        self.d_cur
    }

    pub fn upload_next_rgb(&mut self, rgb24: &[u8], ew: usize, eh: usize) -> Result<(), String> {
        let need = ew * eh * 3;
        if rgb24.len() < need || need > self.alloc_rgb_bytes {
            return Err("upload_next_rgb buffer mismatch".to_string());
        }
        std::mem::swap(&mut self.d_prev, &mut self.d_cur);
        self.rt.htod_slice(self.d_cur, &rgb24[..need])?;
        self.has_prev = true;
        Ok(())
    }

    pub fn upload_initial_pair(&mut self, rgb_prev: &[u8], rgb_cur: &[u8], ew: usize, eh: usize) -> Result<(), String> {
        let need = ew * eh * 3;
        if rgb_prev.len() < need || rgb_cur.len() < need || need > self.alloc_rgb_bytes {
            return Err("upload_initial_pair buffer mismatch".to_string());
        }
        self.rt.htod_slice(self.d_prev, &rgb_prev[..need])?;
        self.rt.htod_slice(self.d_cur, &rgb_cur[..need])?;
        self.has_prev = true;
        Ok(())
    }

    pub fn reset_prev(&mut self) {
        self.has_prev = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_device_p010(
        &self, ew: usize, eh: usize, dw: usize, dh: usize, alpha: f32, temp_str: f32, peak_nits: f32,
        hdr_en: bool, gain_rgb: [f32; 3], contrast_rgb: [f32; 3], mean_rgb: [f32; 3], frame_idx: u32,
    ) -> Result<u64, String> {
        self.esrgan_render_device_p010(ew, eh, dw, dh, alpha, temp_str, peak_nits, hdr_en, gain_rgb, contrast_rgb, mean_rgb, frame_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn esrgan_render_device_p010(
        &self,
        ew: usize,
        eh: usize,
        dw: usize,
        dh: usize,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
    ) -> Result<u64, String> {
        if dw > self.alloc_dw || dh > self.alloc_dh {
            return Err("render_to_device_p010 buffer mismatch".to_string());
        }
        let mut p_prev = if self.has_prev { self.d_prev } else { 0u64 };
        let mut p_cur = self.d_cur;
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (dw * dh * 2) as u64;
        let (mut ew_u, mut eh_u, mut dw_u, mut dh_u) = (ew as u32, eh as u32, dw as u32, dh as u32);
        let (mut alpha_f, mut temp_f, mut peak_f) = (alpha, temp_str, peak_nits);
        let mut hdr_u = if hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (gain_rgb[0], gain_rgb[1], gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (contrast_rgb[0], contrast_rgb[1], contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (mean_rgb[0], mean_rgb[1], mean_rgb[2]);
        let mut fi = frame_idx;
        let mut params: [*mut c_void; 22] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut ew_u as *mut _ as *mut c_void,
            &mut eh_u as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut temp_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 22-param PTX signature; device buffers match ew*eh*3 and contiguous P010LE dw*dh*3.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_esr, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(self.d_p010)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert_to_p010(
        &self,
        ew: usize,
        eh: usize,
        dw: usize,
        dh: usize,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let need = dw * dh * 3;
        if out_p010.len() < need {
            return Err("convert_to_p010 buffer mismatch".to_string());
        }
        let d_ptr = self.render_to_device_p010(
            ew, eh, dw, dh, alpha, temp_str, peak_nits, hdr_en,
            gain_rgb, contrast_rgb, mean_rgb, frame_idx,
        )?;
        self.rt.dtoh_slice(&mut out_p010[..need], d_ptr)
    }
}

impl Drop for EsrganRgbToP010Cuda {
    fn drop(&mut self) {
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [self.d_prev, self.d_cur, self.d_p010] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

fn esr_cpu_pq_oetf(l: f32) -> f32 {
    if l <= 1.0e-7 {
        return 0.0;
    }
    let y = l.clamp(1.0e-7, 1.0).powf(0.15930176);
    let num = 0.8359375 + 18.8515625 * y;
    let den = 1.0 + 18.6875 * y;
    (num / den).max(1.0e-7).powf(78.84375).clamp(0.0, 1.0)
}

/// CPU parity fallback for `EsrganRgbToP010Cuda::convert_to_p010` when CUDA is unavailable.
#[allow(clippy::too_many_arguments)]
pub fn hc_esr_rgb4x_to_p010_cpu_fallback(
    rgb_prev: Option<&[u8]>,
    rgb_cur: &[u8],
    ew: usize,
    eh: usize,
    dw: usize,
    dh: usize,
    alpha: f32,
    temp_str: f32,
    peak_nits: f32,
    hdr_en: bool,
    gain_rgb: [f32; 3],
    contrast_rgb: [f32; 3],
    mean_rgb: [f32; 3],
    out_p010: &mut [u8],
) {
    let dy_b = dw * dh * 2;
    let duv_b = dw * (dh / 2) * 2;
    if ew == 0 || eh == 0 || dw < 2 || dh < 2 || rgb_cur.len() < ew * eh * 3 || out_p010.len() < dy_b + duv_b {
        return;
    }
    let sample = |buf: &[u8], ox: usize, oy: usize| -> [f32; 3] {
        let fx = (((ox as f32) + 0.5) * (ew as f32) / (dw as f32) - 0.5).max(0.0);
        let fy = (((oy as f32) + 0.5) * (eh as f32) / (dh as f32) - 0.5).max(0.0);
        let x0 = (fx.floor() as usize).min(ew - 1);
        let y0 = (fy.floor() as usize).min(eh - 1);
        let x1 = (x0 + 1).min(ew - 1);
        let y1 = (y0 + 1).min(eh - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let o00 = (y0 * ew + x0) * 3;
        let o10 = (y0 * ew + x1) * 3;
        let o01 = (y1 * ew + x0) * 3;
        let o11 = (y1 * ew + x1) * 3;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            out[c] = buf[o00 + c] as f32 * w00
                + buf[o10 + c] as f32 * w10
                + buf[o01 + c] as f32 * w01
                + buf[o11 + c] as f32 * w11;
        }
        out
    };
    let peak_d = (peak_nits - 203.0).max(0.0);
    let cadence_on = rgb_prev.is_some() && alpha > 0.001 && alpha < 0.999;
    let temp_on = rgb_prev.is_some() && !cadence_on && temp_str > 0.001;
    let (cw, ch) = (dw / 2, dh / 2);
    for qy in 0..ch {
        for qx in 0..cw {
            let (mut cb_acc, mut cr_acc) = (0.0f32, 0.0f32);
            for q in 0..4usize {
                let ox = qx * 2 + (q & 1);
                let oy = qy * 2 + (q >> 1);
                let mut rgb = sample(rgb_cur, ox, oy);
                if let Some(prev) = rgb_prev {
                    if prev.len() >= ew * eh * 3 {
                        if cadence_on {
                            let p = sample(prev, ox, oy);
                            for c in 0..3 {
                                rgb[c] = p[c] + (rgb[c] - p[c]) * alpha;
                            }
                        } else if temp_on {
                            let p = sample(prev, ox, oy);
                            let diff = ((rgb[0] - p[0]).abs() + (rgb[1] - p[1]).abs() + (rgb[2] - p[2]).abs()) / 3.0;
                            let w = ((18.0 - diff) / 18.0).clamp(0.0, 1.0) * temp_str;
                            for c in 0..3 {
                                rgb[c] += (p[c] - rgb[c]) * w;
                            }
                        }
                    }
                }
                for c in 0..3 {
                    let v = rgb[c] / 255.0;
                    rgb[c] = (((v - mean_rgb[c]) * contrast_rgb[c] + mean_rgb[c]) * gain_rgb[c]).clamp(0.0, 1.0);
                }
                let (yq, cb, cr) = if hdr_en {
                    let lin = |x: f32| if x <= 1.0e-7 { 0.0 } else { x.powf(2.2) };
                    let (rl, gl, bl) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
                    let mut r20 = (0.6274039 * rl + 0.3292830 * gl + 0.0433131 * bl).max(0.0);
                    let mut g20 = (0.0690973 * rl + 0.9195404 * gl + 0.0113623 * bl).max(0.0);
                    let mut b20 = (0.0163914 * rl + 0.0880133 * gl + 0.8955953 * bl).max(0.0);
                    let y20 = 0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20;
                    let t = ((y20 - 0.55) / 0.35).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    let gain = (203.0 + peak_d * s) / 10_000.0;
                    r20 = (r20 * gain).min(1.0);
                    g20 = (g20 * gain).min(1.0);
                    b20 = (b20 * gain).min(1.0);
                    let (rp, gp, bp) = (esr_cpu_pq_oetf(r20), esr_cpu_pq_oetf(g20), esr_cpu_pq_oetf(b20));
                    let yp = 0.2627 * rp + 0.6780 * gp + 0.0593 * bp;
                    (yp, (bp - yp) / 1.8814, (rp - yp) / 1.4746)
                } else {
                    let y7 = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    let cb = -0.11457211 * rgb[0] - 0.38542789 * rgb[1] + 0.5 * rgb[2];
                    let cr = 0.5 * rgb[0] - 0.45415291 * rgb[1] - 0.04584709 * rgb[2];
                    (y7, cb, cr)
                };
                cb_acc += cb;
                cr_acc += cr;
                let y10 = ((64.0 + yq * 876.0).round() as i32).clamp(64, 940) as u16;
                let yo = (oy * dw + ox) * 2;
                out_p010[yo..yo + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
            }
            let cb10 = ((512.0 + (cb_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let cr10 = ((512.0 + (cr_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let uvo = dy_b + (qy * cw + qx) * 4;
            out_p010[uvo..uvo + 2].copy_from_slice(&(cb10 << 6).to_le_bytes());
            out_p010[uvo + 2..uvo + 4].copy_from_slice(&(cr10 << 6).to_le_bytes());
        }
    }
}

/// Stage V3: Zero-copy D3D11 `R10G10B10A2` -> CUDA contiguous 10-bit `P010LE` converter
/// with async stream, contiguous 1048B GPU stats/histogram/saliency reducer, Curved Ada OFA,
/// and cadence-unified recursive HyperTSR 3.0 (`d_tsr_hist[2]` + `d_tsr_age[2]`).
pub struct VsrR10ToP010Cuda {
    rt: CudaMiniRuntime,
    module: usize,
    fn_stats: usize,
    fn_stats_v2: usize,
    fn_vsr: usize,
    fn_vsr_v2: usize,
    fn_tsr3_fuse: usize,
    stream: usize,
    d_r10: [u64; 2],
    d_tsr_hist: [u64; 2],
    d_tsr_age: [u64; 2],
    d_stats_all: u64,
    d_stats: u64,
    d_hist: u64,
    d_luma: u64,
    d_p010: u64,
    dw: usize,
    dh: usize,
    prev_slot: usize,
    cur_slot: usize,
    has_cur: bool,
    has_prev: bool,
    tsr_hist_cur: std::cell::Cell<usize>,
    tsr_hist_prev: std::cell::Cell<usize>,
    tsr_has_cur: std::cell::Cell<bool>,
    tsr_has_prev: std::cell::Cell<bool>,
    tsr_dirty: std::cell::Cell<bool>,
    cu_d3d_res: Option<usize>,
}

/// Parameters for `VsrR10ToP010Cuda::render_v2_to_device_p010` (leaf struct, no external crate deps).
#[derive(Clone, Copy, Debug)]
pub struct VsrV2RenderParams {
    pub d_flow_fwd: u64,
    pub d_cost_fwd: u64,
    pub d_flow_bwd: u64,
    pub d_cost_bwd: u64,
    pub d_flow_prev: u64,
    pub grid_w: u32,
    pub grid_h: u32,
    pub flow_stride: u32,
    pub cost_stride: u32,
    pub alpha: f32,
    pub tsr_str: f32,
    pub tsr_gamma: f32,
    pub tsr_s3_knee: f32,
    pub tsr_cas: f32,
    pub peak_nits: f32,
    pub knee_start: f32,
    pub knee_inv_w: f32,
    pub sat_roll: f32,
    pub micro_str: f32,
    pub hdr_en: bool,
    pub gain_rgb: [f32; 3],
    pub contrast_rgb: [f32; 3],
    pub mean_rgb: [f32; 3],
    pub frame_idx: u32,
}

impl VsrR10ToP010Cuda {
    pub fn try_init(dw: usize, dh: usize) -> Option<Self> {
        Self::try_init_vsr_r10_p010(dw, dh)
    }

    fn try_init_vsr_r10_p010(dw: usize, dh: usize) -> Option<Self> {
        let rt = CudaMiniRuntime::new().ok()?;
        let module = rt.load_ptx_module(HC_VSR_ESRGAN_4K_PTX.as_bytes()).ok()?;
        let fn_stats = rt.get_fn(module, b"hc_r10_frame_stats\0").ok()?;
        let fn_stats_v2 = rt.get_fn(module, b"hc_r10_frame_stats_v2\0").ok()?;
        let fn_vsr = rt.get_fn(module, b"hc_vsr_r10_to_p010_4k\0").ok()?;
        let fn_vsr_v2 = rt.get_fn(module, b"hc_vsr_r10_to_p010_4k_v2\0").ok()?;
        let fn_tsr3_fuse = rt.get_fn(module, b"hc_hypertsr3_fuse_r10\0").ok()?;
        let stream = rt.create_stream().unwrap_or(0);
        let px = dw.max(16) * dh.max(16);
        let r10_bytes = px * 4;
        let d_r10_0 = rt.alloc_u64(r10_bytes).ok()?;
        let d_r10_1 = rt.alloc_u64(r10_bytes).ok()?;
        let d_th_0 = rt.alloc_u64(r10_bytes).ok()?;
        let d_th_1 = rt.alloc_u64(r10_bytes).ok()?;
        let d_ta_0 = rt.alloc_u64(px).ok()?;
        let d_ta_1 = rt.alloc_u64(px).ok()?;
        let d_stats_all = rt.alloc_u64(1048).ok()?;
        let d_stats = d_stats_all;
        let d_hist = d_stats_all + 24;
        let d_luma = d_stats_all + 280;
        let d_p010 = rt.alloc_u64(px * 3).ok()?;
        Some(Self {
            rt,
            module,
            fn_stats,
            fn_stats_v2,
            fn_vsr,
            fn_vsr_v2,
            fn_tsr3_fuse,
            stream,
            d_r10: [d_r10_0, d_r10_1],
            d_tsr_hist: [d_th_0, d_th_1],
            d_tsr_age: [d_ta_0, d_ta_1],
            d_stats_all,
            d_stats,
            d_hist,
            d_luma,
            d_p010,
            dw: dw.max(16),
            dh: dh.max(16),
            prev_slot: 0,
            cur_slot: 0,
            has_cur: false,
            has_prev: false,
            tsr_hist_cur: std::cell::Cell::new(0),
            tsr_hist_prev: std::cell::Cell::new(0),
            tsr_has_cur: std::cell::Cell::new(false),
            tsr_has_prev: std::cell::Cell::new(false),
            tsr_dirty: std::cell::Cell::new(false),
            cu_d3d_res: None,
        })
    }

    pub fn d_p010_ptr(&self) -> u64 {
        self.d_p010
    }

    pub fn d_r10_prev_ptr(&self) -> u64 {
        if self.has_prev && self.prev_slot != self.cur_slot {
            self.d_r10[self.prev_slot]
        } else {
            0
        }
    }

    pub fn d_r10_cur_ptr(&self) -> u64 {
        self.d_r10[self.cur_slot]
    }

    pub fn next_write_r10_ptr(&self) -> u64 {
        if !self.has_cur {
            self.d_r10[0]
        } else {
            self.d_r10[self.cur_slot ^ 1]
        }
    }

    pub fn commit_written_r10_v2(&mut self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        if !self.has_cur {
            self.prev_slot = 0;
            self.cur_slot = 0;
            self.has_cur = true;
            self.has_prev = false;
        } else {
            let next = self.cur_slot ^ 1;
            self.prev_slot = self.cur_slot;
            self.cur_slot = next;
            self.has_prev = true;
        }
        self.tsr_dirty.set(true);
        self.compute_cur_stats_v2()
    }

    pub fn render_v2_to_host_p010(&self, p: &VsrV2RenderParams, out_p010: &mut [u8]) -> Result<(), String> {
        let need = self.dw * self.dh * 3;
        if out_p010.len() < need {
            return Err("render_v2_to_host_p010 buffer too small".to_string());
        }
        let d_ptr = self.render_v2_to_device_p010(p)?;
        self.rt.dtoh_slice(&mut out_p010[..need], d_ptr)
    }

    /// Registers a `D3D11_USAGE_DEFAULT` `R10G10B10A2` texture for zero-copy VRAM->CUDA transfers.
    ///
    /// # Safety
    /// `d3d11_tex` must be a valid `ID3D11Texture2D*` kept alive until `unregister_d3d11_output()` is called.
    pub unsafe fn register_d3d11_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.register_d3d11_vsr_output(d3d11_tex)
    }

    unsafe fn register_d3d11_vsr_output(&mut self, d3d11_tex: *mut c_void) -> bool {
        self.unregister_d3d11_output();
        match self.rt.d3d11_register_resource(d3d11_tex) {
            Ok(res) => {
                self.cu_d3d_res = Some(res);
                true
            }
            Err(_) => false,
        }
    }

    /// Explicitly unregisters the D3D11 graphics resource BEFORE releasing the D3D11 device/texture.
    pub fn unregister_d3d11_output(&mut self) {
        if let Some(res) = self.cu_d3d_res.take() {
            self.rt.d3d11_unregister_resource(res);
        }
    }

    pub fn has_zero_copy_d3d11(&self) -> bool {
        self.cu_d3d_res.is_some()
    }

    pub fn reset_prev(&mut self) {
        self.has_prev = false;
        self.tsr_has_cur.set(false);
        self.tsr_has_prev.set(false);
        self.tsr_dirty.set(true);
    }

    /// Zero-copy `BalTrit64` static-frame reuse: keeps `cur_slot` holding the last upscaled frame
    /// without any GPU transfer or slot regression.
    pub fn reuse_prev_slot(&mut self) {
        self.has_prev = false;
    }

    fn compute_cur_stats(&self) -> Result<[f32; 6], String> {
        let mut p_r10 = self.d_r10[self.cur_slot];
        let mut p_out = self.d_stats;
        let mut w_u = self.dw as u32;
        let mut h_u = self.dh as u32;
        let mut params: [*mut c_void; 4] = [
            &mut p_r10 as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 4-param PTX signature; d_stats is 6x f32 (24 bytes).
        unsafe {
            self.rt.launch_kernel(self.fn_stats, [1, 1, 1], [32, 24, 1], 0, &mut params)?;
        }
        self.rt.sync()?;
        let mut raw = [0u8; 24];
        self.rt.dtoh_slice(&mut raw, self.d_stats)?;
        let mut out = [0.0f32; 6];
        for i in 0..6 {
            out[i] = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        }
        Ok(out)
    }

    fn compute_cur_stats_v2(&self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let mut p_r10 = self.d_r10[self.cur_slot];
        let mut p_sums = self.d_stats;
        let mut p_hist = self.d_hist;
        let mut p_luma = self.d_luma;
        let mut w_u = self.dw as u32;
        let mut h_u = self.dh as u32;
        let mut params: [*mut c_void; 6] = [
            &mut p_r10 as *mut _ as *mut c_void,
            &mut p_sums as *mut _ as *mut c_void,
            &mut p_hist as *mut _ as *mut c_void,
            &mut p_luma as *mut _ as *mut c_void,
            &mut w_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Exact 6-param PTX signature; d_stats=24B, d_hist=256B, d_luma=768B.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_stats_v2, [1, 1, 1], [32, 24, 1], 0, self.stream, &mut params)?;
        }
        let mut raw_all = [0u8; 1048];
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        // Single contiguous 1048B PCIe DtoH transfer instead of 3 separate calls.
        self.rt.dtoh_slice(&mut raw_all, self.d_stats_all)?;
        let mut sums = [0.0f32; 6];
        for i in 0..6 {
            let o = i * 4;
            sums[i] = f32::from_le_bytes([raw_all[o], raw_all[o + 1], raw_all[o + 2], raw_all[o + 3]]);
        }
        let mut hist = [0u32; 64];
        for i in 0..64 {
            let o = 24 + i * 4;
            hist[i] = u32::from_le_bytes([raw_all[o], raw_all[o + 1], raw_all[o + 2], raw_all[o + 3]]);
        }
        let mut luma = [0u8; 768];
        luma.copy_from_slice(&raw_all[280..1048]);
        Ok((sums, hist, luma))
    }

    /// Copies the registered D3D11 texture in VRAM and returns `(sums[6], hist[64], luma_32x24)`.
    pub fn ingest_from_d3d11_v2(&mut self) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let cu_res = self
            .cu_d3d_res
            .ok_or_else(|| "d3d11 output texture not registered with CUDA".to_string())?;
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.d3d11_copy_subresource_to_dev_on_stream(
            cu_res,
            self.d_r10[next],
            self.dw * 4,
            self.dh,
            self.stream,
        )?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.tsr_dirty.set(true);
        self.compute_cur_stats_v2()
    }

    /// Copies the registered D3D11 `R10G10B10A2` texture inside VRAM into `d_r10[next]` and returns 6 RGB sums.
    pub fn ingest_from_d3d11(&mut self) -> Result<[f32; 6], String> {
        let cu_res = self
            .cu_d3d_res
            .ok_or_else(|| "d3d11 output texture not registered with CUDA".to_string())?;
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt
            .d3d11_copy_subresource_to_dev(cu_res, self.d_r10[next], self.dw * 4, self.dh)?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats()
    }

    /// Host-buffer fallback returning v2 `(sums, hist, luma_32x24)`.
    pub fn ingest_from_host_r10_v2(&mut self, r10_bytes: &[u8]) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("ingest_from_host_r10_v2 buffer too small".to_string());
        }
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.htod_slice(self.d_r10[next], &r10_bytes[..need])?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.tsr_dirty.set(true);
        self.compute_cur_stats_v2()
    }

    /// Host-buffer fallback for frame 0 returning v2 `(sums, hist, luma_32x24)`.
    pub fn upload_first_host_r10_v2(&mut self, r10_bytes: &[u8]) -> Result<([f32; 6], [u32; 64], [u8; 768]), String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("upload_first_host_r10_v2 buffer too small".to_string());
        }
        self.prev_slot = 0;
        self.cur_slot = 0;
        self.has_cur = true;
        self.has_prev = false;
        self.tsr_has_cur.set(false);
        self.tsr_has_prev.set(false);
        self.tsr_dirty.set(true);
        self.rt.htod_slice(self.d_r10[0], &r10_bytes[..need])?;
        self.compute_cur_stats_v2()
    }

    /// Host-buffer fallback when CUDA-D3D11 interop is unavailable.
    pub fn ingest_from_host_r10(&mut self, r10_bytes: &[u8]) -> Result<[f32; 6], String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("ingest_from_host_r10 buffer too small".to_string());
        }
        let next = self.cur_slot ^ 1;
        let had_cur = self.has_cur;
        self.rt.htod_slice(self.d_r10[next], &r10_bytes[..need])?;
        if had_cur {
            self.prev_slot = self.cur_slot;
            self.has_prev = true;
        }
        self.cur_slot = next;
        self.has_cur = true;
        self.compute_cur_stats()
    }

    /// Uploads an initial single R10G10B10A2 frame without marking a prior frame valid.
    pub fn upload_first_host_r10(&mut self, r10_bytes: &[u8]) -> Result<[f32; 6], String> {
        let need = self.dw * self.dh * 4;
        if r10_bytes.len() < need {
            return Err("upload_first_host_r10 buffer too small".to_string());
        }
        self.prev_slot = 0;
        self.cur_slot = 0;
        self.has_cur = true;
        self.has_prev = false;
        self.rt.htod_slice(self.d_r10[0], &r10_bytes[..need])?;
        self.compute_cur_stats()
    }

    /// Marks the current slot as the first valid frame (used for `ingest_from_d3d11` frame 0).
    pub fn mark_frame0_ready(&mut self) {
        self.prev_slot = self.cur_slot;
        self.has_cur = true;
        self.has_prev = false;
    }

    /// Stages 2+3+4 zero-copy render into contiguous `d_p010` (`dw*dh*3`), returning `CUdeviceptr`.
    /// Runs cadence-unified recursive HyperTSR 3.0 fusion ONCE per newly committed frame.
    pub fn render_v2_to_device_p010(&self, p: &VsrV2RenderParams) -> Result<u64, String> {
        let use_tsr3 = p.tsr_str > 0.001;
        if use_tsr3 && self.tsr_dirty.get() {
            let had_th = self.tsr_has_cur.get();
            let cur_th = self.tsr_hist_cur.get();
            let next_th = if !had_th { 0 } else { cur_th ^ 1 };
            let mut pr_cur = self.d_r10[self.cur_slot];
            let mut pr_hi = if had_th { self.d_tsr_hist[cur_th] } else { 0u64 };
            let mut pr_ai = if had_th { self.d_tsr_age[cur_th] } else { 0u64 };
            let mut pr_ho = self.d_tsr_hist[next_th];
            let mut pr_ao = self.d_tsr_age[next_th];
            let mut pr_ff = p.d_flow_fwd;
            let mut pr_cf = p.d_cost_fwd;
            let mut pr_fb = p.d_flow_bwd;
            let mut pr_cb = p.d_cost_bwd;
            let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
            let (mut gw_u, mut gh_u) = (p.grid_w, p.grid_h);
            let (mut fs_u, mut cs_u) = (p.flow_stride, p.cost_stride);
            let mut has_h = u32::from(had_th);
            let mut tsr_s = p.tsr_str;
            let mut tsr_g = if p.tsr_gamma > 0.1 { p.tsr_gamma } else { 1.15 };
            let mut s3_k = if p.tsr_s3_knee > 0.1 { p.tsr_s3_knee } else { 0.86 };
            let mut tsr_c = p.tsr_cas.clamp(0.0, 0.40);
            let mut tsr_params: [*mut c_void; 20] = [
                &mut pr_cur as *mut _ as *mut c_void,
                &mut pr_hi as *mut _ as *mut c_void,
                &mut pr_ai as *mut _ as *mut c_void,
                &mut pr_ho as *mut _ as *mut c_void,
                &mut pr_ao as *mut _ as *mut c_void,
                &mut pr_ff as *mut _ as *mut c_void,
                &mut pr_cf as *mut _ as *mut c_void,
                &mut pr_fb as *mut _ as *mut c_void,
                &mut pr_cb as *mut _ as *mut c_void,
                &mut dw_u as *mut _ as *mut c_void,
                &mut dh_u as *mut _ as *mut c_void,
                &mut gw_u as *mut _ as *mut c_void,
                &mut gh_u as *mut _ as *mut c_void,
                &mut fs_u as *mut _ as *mut c_void,
                &mut cs_u as *mut _ as *mut c_void,
                &mut has_h as *mut _ as *mut c_void,
                &mut tsr_s as *mut _ as *mut c_void,
                &mut tsr_g as *mut _ as *mut c_void,
                &mut s3_k as *mut _ as *mut c_void,
                &mut tsr_c as *mut _ as *mut c_void,
            ];
            let g_tsr = [dw_u.div_ceil(16), dh_u.div_ceil(16), 1];
            // SAFETY: Exact 20-param PTX signature matching hc_hypertsr3_fuse_r10.
            unsafe {
                self.rt.launch_kernel_on_stream(self.fn_tsr3_fuse, g_tsr, [16, 16, 1], 0, self.stream, &mut tsr_params)?;
            }
            if had_th {
                self.tsr_hist_prev.set(cur_th);
                self.tsr_has_prev.set(true);
            }
            self.tsr_hist_cur.set(next_th);
            self.tsr_has_cur.set(true);
            self.tsr_dirty.set(false);
        }

        let (mut p_prev, mut p_cur, mut tsr_f) = if use_tsr3 && self.tsr_has_cur.get() {
            let pp = if self.tsr_has_prev.get() {
                self.d_tsr_hist[self.tsr_hist_prev.get()]
            } else if self.has_prev && self.prev_slot != self.cur_slot {
                self.d_r10[self.prev_slot]
            } else {
                0u64
            };
            (pp, self.d_tsr_hist[self.tsr_hist_cur.get()], 0.0f32)
        } else {
            let pp = if self.has_prev && self.prev_slot != self.cur_slot {
                self.d_r10[self.prev_slot]
            } else {
                0u64
            };
            (pp, self.d_r10[self.cur_slot], p.tsr_str)
        };
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (self.dw * self.dh * 2) as u64;
        let mut p_ff = p.d_flow_fwd;
        let mut p_cf = p.d_cost_fwd;
        let mut p_fb = p.d_flow_bwd;
        let mut p_cb = p.d_cost_bwd;
        let mut p_fp = p.d_flow_prev;
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let (mut gw_u, mut gh_u) = (p.grid_w, p.grid_h);
        let (mut fs_u, mut cs_u) = (p.flow_stride, p.cost_stride);
        let (mut alpha_f, mut peak_f) = (p.alpha, p.peak_nits);
        let (mut ks_f, mut kiw_f, mut sr_f, mut ms_f) = (p.knee_start, p.knee_inv_w, p.sat_roll, p.micro_str);
        let mut hdr_u = if p.hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (p.gain_rgb[0], p.gain_rgb[1], p.gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (p.contrast_rgb[0], p.contrast_rgb[1], p.contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (p.mean_rgb[0], p.mean_rgb[1], p.mean_rgb[2]);
        let mut fi = p.frame_idx;
        let mut params: [*mut c_void; 33] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut p_ff as *mut _ as *mut c_void,
            &mut p_cf as *mut _ as *mut c_void,
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_cb as *mut _ as *mut c_void,
            &mut p_fp as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut gw_u as *mut _ as *mut c_void,
            &mut gh_u as *mut _ as *mut c_void,
            &mut fs_u as *mut _ as *mut c_void,
            &mut cs_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut tsr_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut ks_f as *mut _ as *mut c_void,
            &mut kiw_f as *mut _ as *mut c_void,
            &mut sr_f as *mut _ as *mut c_void,
            &mut ms_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 33-param PTX signature matching hc_vsr_r10_to_p010_4k_v2.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_vsr_v2, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        Ok(self.d_p010)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn convert_to_p010(
        &self,
        alpha: f32,
        temp_str: f32,
        peak_nits: f32,
        hdr_en: bool,
        gain_rgb: [f32; 3],
        contrast_rgb: [f32; 3],
        mean_rgb: [f32; 3],
        frame_idx: u32,
        out_p010: &mut [u8],
    ) -> Result<(), String> {
        let need = self.dw * self.dh * 3;
        if out_p010.len() < need {
            return Err("vsr convert_to_p010 output too small".to_string());
        }
        let mut p_prev = if self.has_prev && self.prev_slot != self.cur_slot {
            self.d_r10[self.prev_slot]
        } else {
            0u64
        };
        let mut p_cur = self.d_r10[self.cur_slot];
        let mut p_oy = self.d_p010;
        let mut p_ouv = self.d_p010 + (self.dw * self.dh * 2) as u64;
        let (mut dw_u, mut dh_u) = (self.dw as u32, self.dh as u32);
        let (mut alpha_f, mut temp_f, mut peak_f) = (alpha, temp_str, peak_nits);
        let mut hdr_u = if hdr_en { 1u32 } else { 0u32 };
        let (mut gr, mut gg, mut gb) = (gain_rgb[0], gain_rgb[1], gain_rgb[2]);
        let (mut cr, mut cg, mut cb) = (contrast_rgb[0], contrast_rgb[1], contrast_rgb[2]);
        let (mut mr, mut mg, mut mb) = (mean_rgb[0], mean_rgb[1], mean_rgb[2]);
        let mut fi = frame_idx;
        let mut params: [*mut c_void; 20] = [
            &mut p_prev as *mut _ as *mut c_void,
            &mut p_cur as *mut _ as *mut c_void,
            &mut p_oy as *mut _ as *mut c_void,
            &mut p_ouv as *mut _ as *mut c_void,
            &mut dw_u as *mut _ as *mut c_void,
            &mut dh_u as *mut _ as *mut c_void,
            &mut alpha_f as *mut _ as *mut c_void,
            &mut temp_f as *mut _ as *mut c_void,
            &mut peak_f as *mut _ as *mut c_void,
            &mut hdr_u as *mut _ as *mut c_void,
            &mut gr as *mut _ as *mut c_void,
            &mut gg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void,
            &mut cg as *mut _ as *mut c_void,
            &mut cb as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut mg as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void,
            &mut fi as *mut _ as *mut c_void,
        ];
        let grid = [(dw_u / 2).div_ceil(16), (dh_u / 2).div_ceil(16), 1];
        // SAFETY: Exact 20-param PTX signature; device buffers match dw*dh*4 and contiguous P010LE dw*dh*3.
        unsafe {
            self.rt.launch_kernel_on_stream(self.fn_vsr, grid, [16, 16, 1], 0, self.stream, &mut params)?;
        }
        if self.stream != 0 {
            self.rt.await_cuda_stream(self.stream)?;
        } else {
            self.rt.sync()?;
        }
        self.rt.dtoh_slice(&mut out_p010[..need], self.d_p010)
    }
}

impl Drop for VsrR10ToP010Cuda {
    fn drop(&mut self) {
        self.unregister_d3d11_output();
        if self.stream != 0 {
            self.rt.destroy_stream(self.stream);
        }
        for p in [
            self.d_r10[0], self.d_r10[1],
            self.d_tsr_hist[0], self.d_tsr_hist[1],
            self.d_tsr_age[0], self.d_tsr_age[1],
            self.d_stats_all, self.d_p010,
        ] {
            self.rt.free(p);
        }
        self.rt.unload_module(self.module);
    }
}

/// CPU parity fallback for `VsrR10ToP010Cuda::convert_to_p010`.
#[allow(clippy::too_many_arguments)]
pub fn hc_vsr_r10_to_p010_cpu_fallback(
    r10_prev: Option<&[u8]>,
    r10_cur: &[u8],
    dw: usize,
    dh: usize,
    alpha: f32,
    temp_str: f32,
    peak_nits: f32,
    hdr_en: bool,
    gain_rgb: [f32; 3],
    contrast_rgb: [f32; 3],
    mean_rgb: [f32; 3],
    out_p010: &mut [u8],
) {
    let dy_b = dw * dh * 2;
    let duv_b = dw * (dh / 2) * 2;
    if dw < 2 || dh < 2 || r10_cur.len() < dw * dh * 4 || out_p010.len() < dy_b + duv_b {
        return;
    }
    let read_rgb = |buf: &[u8], idx: usize| -> [f32; 3] {
        let o = idx * 4;
        let w = u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        [
            (w & 1023) as f32 / 1023.0,
            ((w >> 10) & 1023) as f32 / 1023.0,
            ((w >> 20) & 1023) as f32 / 1023.0,
        ]
    };
    let peak_d = (peak_nits - 203.0).max(0.0);
    let cadence_on = r10_prev.is_some() && alpha > 0.001 && alpha < 0.999;
    let temp_on = r10_prev.is_some() && !cadence_on && temp_str > 0.001;
    let (cw, ch) = (dw / 2, dh / 2);
    for qy in 0..ch {
        for qx in 0..cw {
            let (mut cb_acc, mut cr_acc) = (0.0f32, 0.0f32);
            for q in 0..4usize {
                let ox = qx * 2 + (q & 1);
                let oy = qy * 2 + (q >> 1);
                let idx = oy * dw + ox;
                let mut rgb = read_rgb(r10_cur, idx);
                if let Some(prev) = r10_prev {
                    if prev.len() >= dw * dh * 4 {
                        if cadence_on {
                            let p = read_rgb(prev, idx);
                            for c in 0..3 {
                                rgb[c] = p[c] + (rgb[c] - p[c]) * alpha;
                            }
                        } else if temp_on {
                            let p = read_rgb(prev, idx);
                            let diff = ((rgb[0] - p[0]).abs() + (rgb[1] - p[1]).abs() + (rgb[2] - p[2]).abs()) / 3.0;
                            let w = ((0.07 - diff) / 0.07).clamp(0.0, 1.0) * temp_str;
                            for c in 0..3 {
                                rgb[c] += (p[c] - rgb[c]) * w;
                            }
                        }
                    }
                }
                for c in 0..3 {
                    rgb[c] = (((rgb[c] - mean_rgb[c]) * contrast_rgb[c] + mean_rgb[c]) * gain_rgb[c]).clamp(0.0, 1.0);
                }
                let (yq, cb, cr) = if hdr_en {
                    let lin = |x: f32| if x <= 1.0e-7 { 0.0 } else { x.powf(2.2) };
                    let (rl, gl, bl) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
                    let mut r20 = (0.6274039 * rl + 0.3292830 * gl + 0.0433131 * bl).max(0.0);
                    let mut g20 = (0.0690973 * rl + 0.9195404 * gl + 0.0113623 * bl).max(0.0);
                    let mut b20 = (0.0163914 * rl + 0.0880133 * gl + 0.8955953 * bl).max(0.0);
                    let y20 = 0.2627 * r20 + 0.6780 * g20 + 0.0593 * b20;
                    let t = ((y20 - 0.55) / 0.35).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    let gain = (203.0 + peak_d * s) / 10_000.0;
                    r20 = (r20 * gain).min(1.0);
                    g20 = (g20 * gain).min(1.0);
                    b20 = (b20 * gain).min(1.0);
                    let (rp, gp, bp) = (esr_cpu_pq_oetf(r20), esr_cpu_pq_oetf(g20), esr_cpu_pq_oetf(b20));
                    let yp = 0.2627 * rp + 0.6780 * gp + 0.0593 * bp;
                    (yp, (bp - yp) / 1.8814, (rp - yp) / 1.4746)
                } else {
                    let y7 = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                    let cb = -0.11457211 * rgb[0] - 0.38542789 * rgb[1] + 0.5 * rgb[2];
                    let cr = 0.5 * rgb[0] - 0.45415291 * rgb[1] - 0.04584709 * rgb[2];
                    (y7, cb, cr)
                };
                cb_acc += cb;
                cr_acc += cr;
                let y10 = ((64.0 + yq * 876.0).round() as i32).clamp(64, 940) as u16;
                let yo = (oy * dw + ox) * 2;
                out_p010[yo..yo + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
            }
            let cb10 = ((512.0 + (cb_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let cr10 = ((512.0 + (cr_acc * 0.25) * 896.0).round() as i32).clamp(64, 960) as u16;
            let uvo = dy_b + (qy * cw + qx) * 4;
            out_p010[uvo..uvo + 2].copy_from_slice(&(cb10 << 6).to_le_bytes());
            out_p010[uvo + 2..uvo + 4].copy_from_slice(&(cr10 << 6).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clarity_esrgan_rgb4x_to_p010_colors_and_gpu_cpu_parity() {
        let (ew, eh, dw, dh) = (8usize, 2usize, 8usize, 2usize);
        // 4 swatches x 2px wide: black, saturated red (230,26,26), diffuse white (255,255,255), mid gray (128,128,128)
        let swatches: [[u8; 3]; 4] = [
            [0, 0, 0],
            [230, 26, 26],
            [255, 255, 255],
            [128, 128, 128],
        ];
        let mut rgb = vec![0u8; ew * eh * 3];
        for y in 0..eh {
            for x in 0..ew {
                let c = swatches[x / 2];
                let o = (y * ew + x) * 3;
                rgb[o..o + 3].copy_from_slice(&c);
            }
        }
        let mut cpu_out = vec![0u8; dw * dh * 3];
        hc_esr_rgb4x_to_p010_cpu_fallback(
            None,
            &rgb,
            ew,
            eh,
            dw,
            dh,
            1.0,
            0.0,
            1000.0,
            true,
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            &mut cpu_out,
        );
        let y_q = |buf: &[u8], q: usize| u16::from_le_bytes([buf[q * 4], buf[q * 4 + 1]]) >> 6;
        let u_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + q * 4;
            u16::from_le_bytes([buf[off], buf[off + 1]]) >> 6
        };
        let v_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + q * 4;
            u16::from_le_bytes([buf[off + 2], buf[off + 3]]) >> 6
        };
        assert_eq!((y_q(&cpu_out, 0), u_q(&cpu_out, 0), v_q(&cpu_out, 0)), (64, 512, 512), "cpu black");
        assert!((584..=620).contains(&v_q(&cpu_out, 1)), "cpu red V10={}", v_q(&cpu_out, 1));
        assert!((u_q(&cpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&cpu_out, 2) as i32 - 512).abs() <= 1, "cpu white");
        assert!(y_q(&cpu_out, 2) >= 700, "cpu white Y10={}", y_q(&cpu_out, 2));

        if let Some(mut gpu) = EsrganRgbToP010Cuda::try_init(ew, eh, dw, dh) {
            gpu.upload_next_rgb(&rgb, ew, eh).expect("upload rgb");
            gpu.reset_prev();
            let mut gpu_out = vec![0u8; dw * dh * 3];
            gpu.convert_to_p010(
                ew, eh, dw, dh, 1.0, 0.0, 1000.0, true,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0,
                &mut gpu_out,
            )
            .expect("gpu esrgan rgb->p010 hdr");
            assert_eq!((y_q(&gpu_out, 0), u_q(&gpu_out, 0), v_q(&gpu_out, 0)), (64, 512, 512), "gpu black");
            assert!((584..=620).contains(&v_q(&gpu_out, 1)), "gpu red V10={}", v_q(&gpu_out, 1));
            assert!((u_q(&gpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&gpu_out, 2) as i32 - 512).abs() <= 1, "gpu white");
            for q in 0..4 {
                assert!((y_q(&gpu_out, q) as i32 - y_q(&cpu_out, q) as i32).abs() <= 4, "HDR Y mismatch q={}", q);
                assert!((u_q(&gpu_out, q) as i32 - u_q(&cpu_out, q) as i32).abs() <= 3, "HDR U mismatch q={}", q);
                assert!((v_q(&gpu_out, q) as i32 - v_q(&cpu_out, q) as i32).abs() <= 3, "HDR V mismatch q={}", q);
            }
            // Also verify SDR Rec.709 path
            let mut gpu_sdr = vec![0u8; dw * dh * 3];
            let mut cpu_sdr = vec![0u8; dw * dh * 3];
            hc_esr_rgb4x_to_p010_cpu_fallback(
                None, &rgb, ew, eh, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_sdr,
            );
            gpu.convert_to_p010(
                ew, eh, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_sdr,
            )
            .expect("gpu esrgan rgb->p010 sdr");
            for q in 0..4 {
                assert!((y_q(&gpu_sdr, q) as i32 - y_q(&cpu_sdr, q) as i32).abs() <= 4, "SDR Y mismatch q={}", q);
                assert!((u_q(&gpu_sdr, q) as i32 - u_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR U mismatch q={}", q);
                assert!((v_q(&gpu_sdr, q) as i32 - v_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR V mismatch q={}", q);
            }
            println!(
                "ESRGAN_PTX_OK|hdr_black=({},{},{})|hdr_red=({},{},{})|hdr_white=({},{},{})|sdr_red=({},{},{})",
                y_q(&gpu_out, 0), u_q(&gpu_out, 0), v_q(&gpu_out, 0),
                y_q(&gpu_out, 1), u_q(&gpu_out, 1), v_q(&gpu_out, 1),
                y_q(&gpu_out, 2), u_q(&gpu_out, 2), v_q(&gpu_out, 2),
                y_q(&gpu_sdr, 1), u_q(&gpu_sdr, 1), v_q(&gpu_sdr, 1),
            );
        }
    }

    #[test]
    fn clarity_vsr_r10_to_p010_colors_and_gpu_cpu_parity() {
        let (dw, dh) = (16usize, 16usize);
        let pack_r10 = |r: u32, g: u32, b: u32| -> [u8; 4] {
            let w = (r & 1023) | ((g & 1023) << 10) | ((b & 1023) << 20) | (3u32 << 30);
            w.to_le_bytes()
        };
        // 4 swatches x 4px wide: black, saturated red (230,26,26), diffuse white, mid gray
        let swatches: [[u8; 4]; 4] = [
            pack_r10(0, 0, 0),
            pack_r10(923, 104, 104),
            pack_r10(1023, 1023, 1023),
            pack_r10(512, 512, 512),
        ];
        let mut r10 = vec![0u8; dw * dh * 4];
        for y in 0..dh {
            for x in 0..dw {
                let o = (y * dw + x) * 4;
                r10[o..o + 4].copy_from_slice(&swatches[x / 4]);
            }
        }
        let mut cpu_out = vec![0u8; dw * dh * 3];
        hc_vsr_r10_to_p010_cpu_fallback(
            None, &r10, dw, dh, 1.0, 0.0, 1000.0, true,
            [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_out,
        );
        // Sample center quad of each 4px swatch (chroma indices 0, 2, 4, 6)
        let cq = [0usize, 2usize, 4usize, 6usize];
        let y_q = |buf: &[u8], q: usize| {
            let px = cq[q] * 2;
            u16::from_le_bytes([buf[px * 2], buf[px * 2 + 1]]) >> 6
        };
        let u_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + cq[q] * 4;
            u16::from_le_bytes([buf[off], buf[off + 1]]) >> 6
        };
        let v_q = |buf: &[u8], q: usize| {
            let off = dw * dh * 2 + cq[q] * 4;
            u16::from_le_bytes([buf[off + 2], buf[off + 3]]) >> 6
        };
        assert_eq!((y_q(&cpu_out, 0), u_q(&cpu_out, 0), v_q(&cpu_out, 0)), (64, 512, 512), "cpu r10 black");
        assert!((584..=620).contains(&v_q(&cpu_out, 1)), "cpu r10 red V10={}", v_q(&cpu_out, 1));
        assert!((u_q(&cpu_out, 2) as i32 - 512).abs() <= 1 && (v_q(&cpu_out, 2) as i32 - 512).abs() <= 1, "cpu r10 white");
        assert!(y_q(&cpu_out, 2) >= 700, "cpu r10 white Y10={}", y_q(&cpu_out, 2));

        if let Some(mut gpu) = VsrR10ToP010Cuda::try_init(dw, dh) {
            let stats = gpu.upload_first_host_r10(&r10).expect("upload r10 & stats");
            // Mean R across 4 equal swatches: (0 + 923/1023 + 1.0 + 512/1023)/4 ~ 0.6007 -> sum * 768 ~ 461
            let mean_r = stats[0] / 768.0;
            assert!((mean_r - 0.6007).abs() < 0.05, "r10 stats mean_r={}", mean_r);

            let mut gpu_hdr = vec![0u8; dw * dh * 3];
            gpu.convert_to_p010(
                1.0, 0.0, 1000.0, true,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_hdr,
            )
            .expect("gpu r10->p010 hdr");
            assert_eq!((y_q(&gpu_hdr, 0), u_q(&gpu_hdr, 0), v_q(&gpu_hdr, 0)), (64, 512, 512), "gpu r10 black");
            assert!((584..=620).contains(&v_q(&gpu_hdr, 1)), "gpu r10 red V10={}", v_q(&gpu_hdr, 1));
            for q in 0..4 {
                assert!((y_q(&gpu_hdr, q) as i32 - y_q(&cpu_out, q) as i32).abs() <= 4, "HDR Y mismatch q={}", q);
                assert!((u_q(&gpu_hdr, q) as i32 - u_q(&cpu_out, q) as i32).abs() <= 3, "HDR U mismatch q={}", q);
                assert!((v_q(&gpu_hdr, q) as i32 - v_q(&cpu_out, q) as i32).abs() <= 3, "HDR V mismatch q={}", q);
            }
            let mut gpu_sdr = vec![0u8; dw * dh * 3];
            let mut cpu_sdr = vec![0u8; dw * dh * 3];
            hc_vsr_r10_to_p010_cpu_fallback(
                None, &r10, dw, dh, 1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], &mut cpu_sdr,
            );
            gpu.convert_to_p010(
                1.0, 0.0, 100.0, false,
                [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 0, &mut gpu_sdr,
            )
            .expect("gpu r10->p010 sdr");
            for q in 0..4 {
                assert!((y_q(&gpu_sdr, q) as i32 - y_q(&cpu_sdr, q) as i32).abs() <= 4, "SDR Y mismatch q={}", q);
                assert!((u_q(&gpu_sdr, q) as i32 - u_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR U mismatch q={}", q);
                assert!((v_q(&gpu_sdr, q) as i32 - v_q(&cpu_sdr, q) as i32).abs() <= 2, "SDR V mismatch q={}", q);
            }
            println!(
                "VSR_R10_PTX_OK|mean_r={:.3}|hdr_black=({},{},{})|hdr_red=({},{},{})|hdr_white=({},{},{})|sdr_red=({},{},{})",
                mean_r,
                y_q(&gpu_hdr, 0), u_q(&gpu_hdr, 0), v_q(&gpu_hdr, 0),
                y_q(&gpu_hdr, 1), u_q(&gpu_hdr, 1), v_q(&gpu_hdr, 1),
                y_q(&gpu_hdr, 2), u_q(&gpu_hdr, 2), v_q(&gpu_hdr, 2),
                y_q(&gpu_sdr, 1), u_q(&gpu_sdr, 1), v_q(&gpu_sdr, 1),
            );
            // Verify v2 stats reducer (histogram + 32x24 luma) and unified v2 PTX kernel!
            let (_s2, hist, luma) = gpu.upload_first_host_r10_v2(&r10).expect("upload r10 v2");
            let h_sum: u32 = hist.iter().sum();
            assert_eq!(h_sum, 768, "hist64 total must equal 32x24=768");
            assert!(luma.iter().any(|&v| v == 0) && luma.iter().any(|&v| v == 255));
            let vp = VsrV2RenderParams {
                d_flow_fwd: 0, d_cost_fwd: 0, d_flow_bwd: 0, d_cost_bwd: 0, d_flow_prev: 0,
                grid_w: 0, grid_h: 0, flow_stride: 0, cost_stride: 0,
                alpha: 1.0, tsr_str: 0.20, tsr_gamma: 1.15, tsr_s3_knee: 0.86, tsr_cas: 0.16, peak_nits: 1000.0,
                knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0028,
                hdr_en: true, gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0],
                mean_rgb: [0.5, 0.5, 0.5], frame_idx: 1,
            };
            let d_p010 = gpu.render_v2_to_device_p010(&vp).expect("render v2 device p010");
            assert_ne!(d_p010, 0);
            assert_eq!(d_p010, gpu.d_p010_ptr());
            let mut v2_hdr = vec![0u8; dw * dh * 3];
            gpu.rt.dtoh_slice(&mut v2_hdr, d_p010).expect("dtoh v2");
            assert_eq!((y_q(&v2_hdr, 0), u_q(&v2_hdr, 0), v_q(&v2_hdr, 0)), (64, 512, 512), "v2 black");
            assert!((580..=620).contains(&v_q(&v2_hdr, 1)), "v2 red V10={}", v_q(&v2_hdr, 1));
            assert!((u_q(&v2_hdr, 2) as i32 - 512).abs() <= 1 && (v_q(&v2_hdr, 2) as i32 - 512).abs() <= 1, "v2 white");
            println!("VSR_V2_PTX_OK|hist_sum={}|red=({},{},{})|white=({},{},{})",
                h_sum,
                y_q(&v2_hdr, 1), u_q(&v2_hdr, 1), v_q(&v2_hdr, 1),
                y_q(&v2_hdr, 2), u_q(&v2_hdr, 2), v_q(&v2_hdr, 2));
            // Exercise continuous bilinear OFA flow path for both alpha=0.5 (cadence) and alpha=0.0 (HyperTSR).
            let mut r10_next = r10.clone();
            for y in 0..dh {
                for x in 0..dw {
                    let sx = (x + 2).min(dw - 1);
                    let so = (y * dw + sx) * 4;
                    let doff = (y * dw + x) * 4;
                    r10_next[doff..doff + 4].copy_from_slice(&r10[so..so + 4]);
                }
            }
            let _ = gpu.ingest_from_host_r10_v2(&r10_next).expect("ingest shifted frame");
            let (gw, gh) = (4u32, 4u32);
            let fstride = gw * 4;
            let cstride = gw;
            let mut flow_f = vec![0u8; (fstride * gh) as usize];
            let mut flow_b = vec![0u8; (fstride * gh) as usize];
            let mut flow_p = vec![0u8; (fstride * gh) as usize];
            let cost = vec![8u8; (cstride * gh) as usize];
            for i in 0..((gw * gh) as usize) {
                let fx: i16 = -64; // -2.0 px in S10.5
                let bx: i16 = 64;
                flow_f[i * 4..i * 4 + 2].copy_from_slice(&fx.to_le_bytes());
                flow_b[i * 4..i * 4 + 2].copy_from_slice(&bx.to_le_bytes());
                flow_p[i * 4..i * 4 + 2].copy_from_slice(&fx.to_le_bytes());
            }
            let d_ff = gpu.rt.alloc_u64(flow_f.len()).expect("d_ff");
            let d_fb = gpu.rt.alloc_u64(flow_b.len()).expect("d_fb");
            let d_fp = gpu.rt.alloc_u64(flow_p.len()).expect("d_fp");
            let d_cf = gpu.rt.alloc_u64(cost.len()).expect("d_cf");
            let d_cb = gpu.rt.alloc_u64(cost.len()).expect("d_cb");
            let _ = gpu.rt.htod_slice(d_ff, &flow_f);
            let _ = gpu.rt.htod_slice(d_fb, &flow_b);
            let _ = gpu.rt.htod_slice(d_fp, &flow_p);
            let _ = gpu.rt.htod_slice(d_cf, &cost);
            let _ = gpu.rt.htod_slice(d_cb, &cost);
            for test_a in [0.5f32, 0.0f32] {
                let vp_flow = VsrV2RenderParams {
                    d_flow_fwd: d_ff, d_cost_fwd: d_cf, d_flow_bwd: d_fb, d_cost_bwd: d_cb, d_flow_prev: d_fp,
                    grid_w: gw, grid_h: gh, flow_stride: fstride, cost_stride: cstride,
                    alpha: test_a, tsr_str: 0.20, tsr_gamma: 1.15, tsr_s3_knee: 0.86, tsr_cas: 0.16, peak_nits: 1000.0,
                    knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0018,
                    hdr_en: true, gain_rgb: [1.0, 1.0, 1.0], contrast_rgb: [1.0, 1.0, 1.0],
                    mean_rgb: [0.5, 0.5, 0.5], frame_idx: 2,
                };
                let dp = gpu.render_v2_to_device_p010(&vp_flow).expect("render v2 with OFA");
                let mut out_f = vec![0u8; dw * dh * 3];
                gpu.rt.dtoh_slice(&mut out_f, dp).expect("dtoh v2 flow");
                for px in 0..(dw * dh) {
                    let y10 = u16::from_le_bytes([out_f[px * 2], out_f[px * 2 + 1]]) >> 6;
                    assert!((64..=940).contains(&y10), "out of legal range y10={} at alpha={}", y10, test_a);
                }
            }
            for p in [d_ff, d_fb, d_fp, d_cf, d_cb] { gpu.rt.free(p); }
        }
    }

    #[test]
    fn hypertsr3_recursive_multiframe_noise_reduction_and_cadence_unity() {
        let (dw, dh) = (32usize, 32usize);
        let Some(mut gpu) = VsrR10ToP010Cuda::try_init(dw, dh) else {
            return;
        };
        let pack_r10 = |v: u32| -> [u8; 4] {
            let c = v.min(1023);
            (c | (c << 10) | (c << 20) | (3u32 << 30)).to_le_bytes()
        };
        let mk_noisy = |amp: i32, seed: u32| -> Vec<u8> {
            let mut buf = vec![0u8; dw * dh * 4];
            for y in 0..dh {
                for x in 0..dw {
                    let h = ((x as u32).wrapping_mul(374761393).wrapping_add((y as u32).wrapping_mul(668265263)).wrapping_add(seed.wrapping_mul(1274126177)))
                        .wrapping_mul(2654435761);
                    let n = ((h >> 24) as i32) % (amp * 2 + 1) - amp;
                    let v = (512 + n).clamp(0, 1023) as u32;
                    let o = (y * dw + x) * 4;
                    buf[o..o + 4].copy_from_slice(&pack_r10(v));
                }
            }
            buf
        };
        let variance_y10 = |p010: &[u8]| -> f64 {
            let n = dw * dh;
            let mut sum = 0.0f64;
            let mut sum2 = 0.0f64;
            for i in 0..n {
                let y = (u16::from_le_bytes([p010[i * 2], p010[i * 2 + 1]]) >> 6) as f64;
                sum += y;
                sum2 += y * y;
            }
            let mu = sum / n as f64;
            (sum2 / n as f64 - mu * mu).max(0.0)
        };

        let mut p_out = vec![0u8; dw * dh * 3];
        let mut var_f0 = 0.0f64;
        let mut var_f5 = 0.0f64;
        let mut var_cadence = 0.0f64;
        for f in 0..6u32 {
            let frame = mk_noisy(18, f + 1);
            if f == 0 {
                let _ = gpu.upload_first_host_r10_v2(&frame).expect("upload f0");
            } else {
                let _ = gpu.ingest_from_host_r10_v2(&frame).expect("ingest");
            }
            let vp = VsrV2RenderParams {
                d_flow_fwd: 0, d_cost_fwd: 0, d_flow_bwd: 0, d_cost_bwd: 0, d_flow_prev: 0,
                grid_w: 0, grid_h: 0, flow_stride: 0, cost_stride: 0,
                alpha: 1.0, tsr_str: 0.34, tsr_gamma: 1.25, tsr_s3_knee: 0.84, tsr_cas: 0.10,
                peak_nits: 1000.0, knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0,
                hdr_en: false, gain_rgb: [1.0; 3], contrast_rgb: [1.0; 3], mean_rgb: [0.5; 3], frame_idx: f,
            };
            gpu.render_v2_to_host_p010(&vp, &mut p_out).expect("render native");
            let v = variance_y10(&p_out);
            if f == 0 { var_f0 = v; }
            if f == 5 {
                var_f5 = v;
                // Emit interpolated cadence frame (alpha=0.5) WITHOUT re-running fusion
                let vp_cad = VsrV2RenderParams { alpha: 0.5, ..vp };
                gpu.render_v2_to_host_p010(&vp_cad, &mut p_out).expect("render cadence");
                var_cadence = variance_y10(&p_out);
            }
        }
        println!(
            "HYPERTSR3_VIDEO_OK|var_f0={:.2}|var_f5={:.2}|var_cadence={:.2}|noise_drop={:.1}%",
            var_f0, var_f5, var_cadence, (1.0 - var_f5 / var_f0.max(1e-6)) * 100.0
        );
        assert!(var_f5 < var_f0 * 0.65, "expected recursive multi-frame denoising: f0={} f5={}", var_f0, var_f5);
        assert!(var_cadence <= var_f0 * 0.70, "cadence frame should stay TSR-stabilized: cad={} f0={}", var_cadence, var_f0);
        // Verify scene-cut reset clears recursive history cleanly
        gpu.reset_prev();
        let black = vec![0u8; dw * dh * 4];
        let _ = gpu.ingest_from_host_r10_v2(&black).expect("cut black");
        let vp_cut = VsrV2RenderParams {
            d_flow_fwd: 0, d_cost_fwd: 0, d_flow_bwd: 0, d_cost_bwd: 0, d_flow_prev: 0,
            grid_w: 0, grid_h: 0, flow_stride: 0, cost_stride: 0,
            alpha: 1.0, tsr_str: 0.34, tsr_gamma: 1.15, tsr_s3_knee: 0.86, tsr_cas: 0.16,
            peak_nits: 1000.0, knee_start: 0.55, knee_inv_w: 1.0 / 0.35, sat_roll: 0.14, micro_str: 0.0,
            hdr_en: false, gain_rgb: [1.0; 3], contrast_rgb: [1.0; 3], mean_rgb: [0.5; 3], frame_idx: 6,
        };
        gpu.render_v2_to_host_p010(&vp_cut, &mut p_out).expect("render cut");
        let y_cut = u16::from_le_bytes([p_out[0], p_out[1]]) >> 6;
        assert_eq!(y_cut, 64, "scene-cut reset must drop prior history immediately");
    }

}
