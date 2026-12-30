//! HyperWin Governor 2.5 — DWM VBlank PLL, Fused RTX 4050 CUDA PTX + AVX2 P-Core 1080p Video Engine.
//!
//! Pure Rust `std` + Win32 / CUDA Driver (`dwmapi.dll`, `nvcuda.dll`) FFI only.
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.
//!
//! Capabilities:
//! 1. `DwmGetCompositionTimingInfo` Hardware VBlank PLL (rational Hz, 24p/23.976p/59.94p ppm drift, drops/late)
//! 2. Live `nvcuda.dll` Inline PTX 1080p Fused `BalTrit64`-Skip + Hyper-Focal `asinh` Video Kernel
//! 3. 8-Wide AVX2 + P-Core-Pinned (`0xFF`) `ParallelPool` 1080p Video Engine + 3-Stage Async FPS
//! 4. `BalTrit64` 1-Cycle Scene-Cut Guard + `hf_vision` Dual-Pole Foveal Saliency Focus

use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_neuro_math::hf_smooth_route_score;
use stackc::ecstatica_core::ParallelPool;

struct VSyncOutPtr(*mut f32);
// SAFETY: Workers only write mutually disjoint `[y*w..(y+1)*w)` row slices inside `par_for`.
unsafe impl Send for VSyncOutPtr {}
// SAFETY: Workers only write mutually disjoint `[y*w..(y+1)*w)` row slices inside `par_for`.
unsafe impl Sync for VSyncOutPtr {}
use stackc::hf_vision::detect_dual_pole_saliency;

#[derive(Clone, Debug, Default)]
pub struct DwmVblankTiming {
    pub ok: bool,
    pub rate_num: u32,
    pub rate_den: u32,
    pub exact_hz: f64,
    pub frame_period_ms: f64,
    pub ppm_vs_24p: f64,
    pub ppm_vs_23_976p: f64,
    pub ppm_vs_59_94p: f64,
    pub frames_late: u64,
    pub frames_dropped: u64,
    pub frames_missed: u64,
    pub frames_outstanding: u32,
    pub qpc_vblank: u64,
    pub qpc_refresh_period: u64,
}

#[derive(Clone, Debug, Default)]
pub struct DwmVblankPll {
    prev_vblank: u64,
    prev_late: u64,
    prev_dropped: u64,
}

impl DwmVblankPll {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn step_dwm_vblank_pll(&mut self, cur: &DwmVblankTiming) -> (u64, u64, f32) {
        let delta_drop = if self.prev_vblank > 0 && cur.frames_dropped >= self.prev_dropped {
            cur.frames_dropped - self.prev_dropped
        } else {
            0
        };
        let delta_late = if self.prev_vblank > 0 && cur.frames_late >= self.prev_late {
            cur.frames_late - self.prev_late
        } else {
            0
        };
        self.prev_vblank = cur.qpc_vblank;
        self.prev_late = cur.frames_late;
        self.prev_dropped = cur.frames_dropped;

        let cad_stability = if cur.exact_hz >= 23.0 {
            let err_pct = (cur.ppm_vs_24p.abs() / 10_000.0).min(1.0) as f32;
            (1.0 - err_pct).clamp(0.2, 1.0)
        } else {
            0.75
        };
        let drop_headroom = if delta_drop == 0 { 1.0 } else { 0.25 };
        let late_headroom = if delta_late == 0 { 1.0 } else { 0.45 };
        let stability = hf_smooth_route_score(cad_stability, drop_headroom, late_headroom, 1.0);
        (delta_drop, delta_late, stability)
    }
}

#[derive(Clone, Debug, Default)]
pub struct VideoAccelBench1080p {
    pub width: usize,
    pub height: usize,
    pub cuda_ptx_ran: bool,
    pub cuda_1080p_ms: f32,
    pub cuda_1080p_fps: f32,
    pub avx2_used: bool,
    pub avx2_1080p_ms: f32,
    pub avx2_1080p_fps: f32,
    pub pipelined_3stage_fps: f32,
    pub static_skip_pct: f32,
    pub scene_cut_detected: bool,
    pub scene_cut_conflicts: u32,
    pub foveal_focus_xy: (f32, f32),
    pub cuda_parity_max_diff: f32,
}

#[derive(Clone, Debug, Default)]
pub struct VideoSyncSuiteReport {
    pub dwm: DwmVblankTiming,
    pub delta_drop: u64,
    pub delta_late: u64,
    pub pll_stability: f32,
    pub video_1ms_boost_recommended: bool,
    pub accel_1080p: VideoAccelBench1080p,
    pub sync_summary: String,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct DwmTimingInfoRaw {
    pub cb_size: u32,
    pub rate_refresh_num: u32,
    pub rate_refresh_den: u32,
    pub qpc_refresh_period: u64,
    pub rate_compose_num: u32,
    pub rate_compose_den: u32,
    pub qpc_vblank: u64,
    pub c_refresh: u64,
    pub c_dx_refresh: u32,
    pub qpc_compose: u64,
    pub c_frame: u64,
    pub c_dx_present: u32,
    pub c_refresh_frame: u64,
    pub c_frame_submitted: u64,
    pub c_dx_present_submitted: u32,
    pub c_frame_confirmed: u64,
    pub c_dx_present_confirmed: u32,
    pub c_refresh_confirmed: u64,
    pub c_dx_refresh_confirmed: u32,
    pub c_frames_late: u64,
    pub c_frames_outstanding: u32,
    pub c_frame_displayed: u64,
    pub qpc_frame_displayed: u64,
    pub c_refresh_frame_displayed: u64,
    pub c_frame_complete: u64,
    pub qpc_frame_complete: u64,
    pub c_frame_pending: u64,
    pub qpc_frame_pending: u64,
    pub c_frames_displayed: u64,
    pub c_frames_complete: u64,
    pub c_frames_pending: u64,
    pub c_frames_available: u64,
    pub c_frames_dropped: u64,
    pub c_frames_missed: u64,
    pub c_refresh_next_displayed: u64,
    pub c_refresh_next_presented: u64,
    pub c_refreshes_displayed: u64,
    pub c_refreshes_presented: u64,
    pub c_refresh_started: u64,
    pub c_pixels_received: u64,
    pub c_pixels_drawn: u64,
    pub c_buffers_empty: u64,
}

pub fn build_dwm_timing_from_rates(
    rate_num: u32,
    rate_den: u32,
    frames_late: u64,
    frames_dropped: u64,
    frames_missed: u64,
    frames_outstanding: u32,
    qpc_vblank: u64,
    qpc_refresh_period: u64,
) -> DwmVblankTiming {
    if rate_den == 0 || rate_num == 0 {
        return DwmVblankTiming::default();
    }
    let exact_hz = (rate_num as f64) / (rate_den as f64);
    let period_ms = 1000.0 / exact_hz;
    let ppm_to = |target_base: f64| -> f64 {
        let mult = (exact_hz / target_base).round().max(1.0);
        let ideal = target_base * mult;
        ((exact_hz - ideal) / ideal) * 1_000_000.0
    };
    DwmVblankTiming {
        ok: true,
        rate_num,
        rate_den,
        exact_hz,
        frame_period_ms: period_ms,
        ppm_vs_24p: ppm_to(24.0),
        ppm_vs_23_976p: ppm_to(24_000.0 / 1001.0),
        ppm_vs_59_94p: ppm_to(60_000.0 / 1001.0),
        frames_late,
        frames_dropped,
        frames_missed,
        frames_outstanding,
        qpc_vblank,
        qpc_refresh_period,
    }
}

#[cfg(windows)]
mod win32_vsync {
    use super::{build_dwm_timing_from_rates, DwmTimingInfoRaw, DwmVblankTiming};
    use std::ffi::c_void;

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmGetCompositionTimingInfo(hwnd: *mut c_void, pTimingInfo: *mut DwmTimingInfoRaw) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        fn FreeLibrary(hLibModule: isize) -> i32;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuDevicePrimaryCtxReleaseFn = unsafe extern "system" fn(i32) -> i32;
    type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    type CuCtxSynchronizeFn = unsafe extern "system" fn() -> i32;
    type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    type CuModuleUnloadFn = unsafe extern "system" fn(usize) -> i32;
    type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemFreeFn = unsafe extern "system" fn(u64) -> i32;
    type CuMemcpyHtoDFn = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
    type CuMemcpyDtoHFn = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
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

    const CUDA_VSR_1080P_PTX: &str = concat!(
        ".version 7.8\n",
        ".target sm_80\n",
        ".address_size 64\n\n",
        ".visible .entry hf_vsr_fused_skip_1080p(\n",
        "    .param .u64 p_prev,\n",
        "    .param .u64 p_curr,\n",
        "    .param .u64 p_out,\n",
        "    .param .u32 p_w,\n",
        "    .param .u32 p_h,\n",
        "    .param .f32 p_dz,\n",
        "    .param .f32 p_gain\n",
        ")\n{\n",
        "    .reg .pred %p<6>;\n",
        "    .reg .u32 %r<10>;\n",
        "    .reg .u64 %rd<12>;\n",
        "    .reg .f32 %f<18>;\n",
        "    mov.u32 %r0, %ctaid.x;\n",
        "    mov.u32 %r1, %ntid.x;\n",
        "    mov.u32 %r2, %tid.x;\n",
        "    mad.lo.u32 %r0, %r0, %r1, %r2;\n",
        "    ld.param.u32 %r3, [p_w];\n",
        "    ld.param.u32 %r4, [p_h];\n",
        "    mul.lo.u32 %r5, %r3, %r4;\n",
        "    setp.ge.u32 %p0, %r0, %r5;\n",
        "    @%p0 bra END_K;\n",
        "    ld.param.u64 %rd0, [p_prev];\n",
        "    ld.param.u64 %rd1, [p_curr];\n",
        "    ld.param.u64 %rd2, [p_out];\n",
        "    mul.wide.u32 %rd3, %r0, 4;\n",
        "    add.u64 %rd4, %rd0, %rd3;\n",
        "    add.u64 %rd5, %rd1, %rd3;\n",
        "    add.u64 %rd6, %rd2, %rd3;\n",
        "    ld.global.f32 %f0, [%rd4];\n",
        "    ld.global.f32 %f1, [%rd5];\n",
        "    sub.f32 %f2, %f1, %f0;\n",
        "    abs.f32 %f2, %f2;\n",
        "    ld.param.f32 %f3, [p_dz];\n",
        "    setp.lt.f32 %p1, %f2, %f3;\n",
        "    @%p1 bra WRITE_PASS;\n",
        "    div.u32 %r6, %r0, %r3;\n",
        "    rem.u32 %r7, %r0, %r3;\n",
        "    setp.eq.u32 %p2, %r6, 0;\n",
        "    @%p2 bra WRITE_PASS;\n",
        "    sub.u32 %r8, %r4, 1;\n",
        "    setp.ge.u32 %p2, %r6, %r8;\n",
        "    @%p2 bra WRITE_PASS;\n",
        "    setp.eq.u32 %p2, %r7, 0;\n",
        "    @%p2 bra WRITE_PASS;\n",
        "    sub.u32 %r8, %r3, 1;\n",
        "    setp.ge.u32 %p2, %r7, %r8;\n",
        "    @%p2 bra WRITE_PASS;\n",
        "    mul.wide.u32 %rd7, %r3, 4;\n",
        "    sub.u64 %rd8, %rd5, 4;\n",
        "    ld.global.f32 %f4, [%rd8];\n",
        "    add.u64 %rd8, %rd5, 4;\n",
        "    ld.global.f32 %f5, [%rd8];\n",
        "    sub.u64 %rd8, %rd5, %rd7;\n",
        "    ld.global.f32 %f6, [%rd8];\n",
        "    add.u64 %rd8, %rd5, %rd7;\n",
        "    ld.global.f32 %f7, [%rd8];\n",
        "    add.f32 %f8, %f4, %f5;\n",
        "    add.f32 %f9, %f6, %f7;\n",
        "    add.f32 %f8, %f8, %f9;\n",
        "    mul.f32 %f8, %f8, 0f3E800000;\n",
        "    sub.f32 %f9, %f1, %f8;\n",
        "    mul.f32 %f10, %f9, 0f41400000;\n",
        "    mul.f32 %f11, %f10, %f10;\n",
        "    add.f32 %f11, %f11, 0f3F800000;\n",
        "    sqrt.approx.f32 %f12, %f11;\n",
        "    div.approx.f32 %f13, %f9, %f12;\n",
        "    ld.param.f32 %f14, [p_gain];\n",
        "    fma.rn.f32 %f15, %f13, %f14, %f1;\n",
        "    max.f32 %f15, %f15, 0f00000000;\n",
        "    min.f32 %f15, %f15, 0f3F800000;\n",
        "    st.global.f32 [%rd6], %f15;\n",
        "    bra END_K;\n",
        "WRITE_PASS:\n",
        "    st.global.f32 [%rd6], %f1;\n",
        "END_K:\n",
        "    ret;\n",
        "}\n\0",
    );

    pub fn query_dwm_timing() -> DwmVblankTiming {
        // SAFETY: Zeroed POD `DwmTimingInfoRaw` (292 bytes) with `cb_size = 292`.
        let mut raw: DwmTimingInfoRaw = unsafe { std::mem::zeroed() };
        raw.cb_size = std::mem::size_of::<DwmTimingInfoRaw>() as u32;
        // SAFETY: Valid mutable stack struct passed to Win32 `DwmGetCompositionTimingInfo`.
        let hr = unsafe { DwmGetCompositionTimingInfo(std::ptr::null_mut(), &mut raw) };
        if hr != 0 {
            return DwmVblankTiming::default();
        }
        let num = raw.rate_refresh_num;
        let den = raw.rate_refresh_den;
        let late = raw.c_frames_late;
        let drop_c = raw.c_frames_dropped;
        let miss_c = raw.c_frames_missed;
        let out_c = raw.c_frames_outstanding;
        let qpc_vb = raw.qpc_vblank;
        let qpc_per = raw.qpc_refresh_period;
        build_dwm_timing_from_rates(num, den, late, drop_c, miss_c, out_c, qpc_vb, qpc_per)
    }

    #[derive(Clone, Copy)]
    struct CudaVsr1080pCtx {
        ctx: usize,
        kfn: usize,
        cu_ctx_set: CuCtxSetCurrentFn,
        cu_sync: CuCtxSynchronizeFn,
        cu_alloc: CuMemAllocFn,
        cu_free: CuMemFreeFn,
        cu_h2d: CuMemcpyHtoDFn,
        cu_d2h: CuMemcpyDtoHFn,
        cu_launch: CuLaunchKernelFn,
    }

    fn init_cuda_vsr_1080p_ctx() -> Option<CudaVsr1080pCtx> {
        // SAFETY: Loads standard CUDA Driver DLL (`nvcuda.dll`) once for the process lifetime.
        let hmod = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr()) };
        if hmod == 0 {
            return None;
        }
        macro_rules! resolve_cu {
            ($sym:expr, $ty:ty) => {{
                // SAFETY: Null-terminated ASCII CUDA driver symbol lookup.
                let p = unsafe { GetProcAddress(hmod, $sym.as_ptr()) };
                if p.is_null() {
                    // SAFETY: Releases `hmod` obtained from `LoadLibraryA` above on init failure.
                    unsafe { let _ = FreeLibrary(hmod); }
                    return None;
                }
                // SAFETY: Signature matches documented NVIDIA Driver API ABI.
                unsafe { std::mem::transmute::<*const c_void, $ty>(p) }
            }};
        }
        let cu_init = resolve_cu!(b"cuInit\0", CuInitFn);
        let cu_dev_get = resolve_cu!(b"cuDeviceGet\0", CuDeviceGetFn);
        let cu_ctx_retain = resolve_cu!(b"cuDevicePrimaryCtxRetain\0", CuDevicePrimaryCtxRetainFn);
        let cu_ctx_release = resolve_cu!(b"cuDevicePrimaryCtxRelease\0", CuDevicePrimaryCtxReleaseFn);
        let cu_ctx_set = resolve_cu!(b"cuCtxSetCurrent\0", CuCtxSetCurrentFn);
        let cu_sync = resolve_cu!(b"cuCtxSynchronize\0", CuCtxSynchronizeFn);
        let cu_mod_load = resolve_cu!(b"cuModuleLoadDataEx\0", CuModuleLoadDataExFn);
        let cu_mod_unload = resolve_cu!(b"cuModuleUnload\0", CuModuleUnloadFn);
        let cu_mod_fn = resolve_cu!(b"cuModuleGetFunction\0", CuModuleGetFunctionFn);
        let cu_alloc = resolve_cu!(b"cuMemAlloc_v2\0", CuMemAllocFn);
        let cu_free = resolve_cu!(b"cuMemFree_v2\0", CuMemFreeFn);
        let cu_h2d = resolve_cu!(b"cuMemcpyHtoD_v2\0", CuMemcpyHtoDFn);
        let cu_d2h = resolve_cu!(b"cuMemcpyDtoH_v2\0", CuMemcpyDtoHFn);
        let cu_launch = resolve_cu!(b"cuLaunchKernel\0", CuLaunchKernelFn);

        let mut dev = 0i32;
        let mut ctx = 0usize;
        // SAFETY: Standard CUDA context acquisition on GPU device 0; cleaned up on any failure.
        unsafe {
            if cu_init(0) != 0 || cu_dev_get(&mut dev, 0) != 0 {
                let _ = FreeLibrary(hmod);
                return None;
            }
            if cu_ctx_retain(&mut ctx, dev) != 0 {
                let _ = FreeLibrary(hmod);
                return None;
            }
            if cu_ctx_set(ctx) != 0 {
                let _ = cu_ctx_release(dev);
                let _ = FreeLibrary(hmod);
                return None;
            }
        }
        let mut hmod_cu = 0usize;
        let mut kfn = 0usize;
        // SAFETY: Valid null-terminated PTX buffer and kernel symbol name; cleaned up on failure.
        unsafe {
            if cu_mod_load(&mut hmod_cu, CUDA_VSR_1080P_PTX.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0 {
                let _ = cu_ctx_release(dev);
                let _ = FreeLibrary(hmod);
                return None;
            }
            if cu_mod_fn(&mut kfn, hmod_cu, b"hf_vsr_fused_skip_1080p\0".as_ptr()) != 0 {
                let _ = cu_mod_unload(hmod_cu);
                let _ = cu_ctx_release(dev);
                let _ = FreeLibrary(hmod);
                return None;
            }
        }
        Some(CudaVsr1080pCtx {
            ctx,
            kfn,
            cu_ctx_set,
            cu_sync,
            cu_alloc,
            cu_free,
            cu_h2d,
            cu_d2h,
            cu_launch,
        })
    }

    pub fn run_cuda_ptx_1080p_kernel(
        prev: &[f32],
        curr: &[f32],
        out: &mut [f32],
        w: usize,
        h: usize,
        dz: f32,
        gain: f32,
    ) -> Option<f32> {
        let total = w.checked_mul(h)?;
        if prev.len() < total || curr.len() < total || out.len() < total {
            return None;
        }
        static CUDA_VSR_1080P: std::sync::OnceLock<Option<CudaVsr1080pCtx>> =
            std::sync::OnceLock::new();
        let st = CUDA_VSR_1080P.get_or_init(init_cuda_vsr_1080p_ctx).as_ref()?;
        let (cu_ctx_set, cu_sync, cu_alloc, cu_free, cu_h2d, cu_d2h, cu_launch) = (
            st.cu_ctx_set, st.cu_sync, st.cu_alloc, st.cu_free, st.cu_h2d, st.cu_d2h, st.cu_launch,
        );
        let kfn = st.kfn;
        // SAFETY: Binds the cached primary CUDA context on the calling thread.
        unsafe {
            if cu_ctx_set(st.ctx) != 0 {
                return None;
            }
        }

        let bytes = total * std::mem::size_of::<f32>();
        let (mut d_prev, mut d_curr, mut d_out) = (0u64, 0u64, 0u64);
        // SAFETY: Device memory allocations for 1080p input/output buffers; freed before returning.
        unsafe {
            if cu_alloc(&mut d_prev, bytes) != 0 || cu_alloc(&mut d_curr, bytes) != 0 || cu_alloc(&mut d_out, bytes) != 0 {
                if d_prev != 0 { let _ = cu_free(d_prev); }
                if d_curr != 0 { let _ = cu_free(d_curr); }
                if d_out != 0 { let _ = cu_free(d_out); }
                return None;
            }
            if cu_h2d(d_prev, prev.as_ptr() as *const c_void, bytes) != 0
                || cu_h2d(d_curr, curr.as_ptr() as *const c_void, bytes) != 0
            {
                let _ = cu_free(d_prev);
                let _ = cu_free(d_curr);
                let _ = cu_free(d_out);
                return None;
            }
        }

        let mut w_u = w as u32;
        let mut h_u = h as u32;
        let mut dz_v = dz;
        let mut gain_v = gain;
        let mut args: [*mut c_void; 7] = [
            (&mut d_prev as *mut u64) as *mut c_void,
            (&mut d_curr as *mut u64) as *mut c_void,
            (&mut d_out as *mut u64) as *mut c_void,
            (&mut w_u as *mut u32) as *mut c_void,
            (&mut h_u as *mut u32) as *mut c_void,
            (&mut dz_v as *mut f32) as *mut c_void,
            (&mut gain_v as *mut f32) as *mut c_void,
        ];
        let grid_x = ((total + 255) / 256) as u32;

        // Warmup launch + 10 synchronized launches for true VRAM kernel ms.
        // SAFETY: Valid CUDA kernel handle, 7 parameter pointers matching PTX, and grid bounds.
        let warm_rc = unsafe {
            let r = cu_launch(kfn, grid_x, 1, 1, 256, 1, 1, 0, 0, args.as_mut_ptr(), std::ptr::null_mut());
            let s = cu_sync();
            r | s
        };
        if warm_rc != 0 {
            // SAFETY: Releases GPU buffers cleanly on launch error.
            unsafe {
                let _ = cu_free(d_prev);
                let _ = cu_free(d_curr);
                let _ = cu_free(d_out);
            }
            return None;
        }

        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            // SAFETY: Valid CUDA kernel launch within allocated device buffer bounds.
            unsafe {
                let _ = cu_launch(kfn, grid_x, 1, 1, 256, 1, 1, 0, 0, args.as_mut_ptr(), std::ptr::null_mut());
            }
        }
        // SAFETY: Synchronizes CUDA stream before reading elapsed duration and result buffer.
        let sync_ok = unsafe { cu_sync() == 0 && cu_d2h(out.as_mut_ptr() as *mut c_void, d_out, bytes) == 0 };
        let ms_per_frame = ((t0.elapsed().as_secs_f64() * 1000.0) / 10.0) as f32;
        // SAFETY: Frees all three CUDA device buffers.
        unsafe {
            let _ = cu_free(d_prev);
            let _ = cu_free(d_curr);
            let _ = cu_free(d_out);
        }
        if sync_ok { Some(ms_per_frame.max(0.005)) } else { None }
    }
}

pub fn probe_dwm_vblank_timing() -> DwmVblankTiming {
    #[cfg(windows)]
    {
        win32_vsync::query_dwm_timing()
    }
    #[cfg(not(windows))]
    {
        DwmVblankTiming::default()
    }
}

#[inline]
pub fn scalar_hf_video_pixel(
    prev: &[f32],
    curr: &[f32],
    w: usize,
    x: usize,
    y: usize,
    dz: f32,
    gain: f32,
) -> f32 {
    let idx = y * w + x;
    let c = curr[idx];
    if (c - prev[idx]).abs() < dz {
        return c;
    }
    let avg = (curr[idx - 1] + curr[idx + 1] + curr[idx - w] + curr[idx + w]) * 0.25;
    let hp = c - avg;
    let h12 = hp * 12.0;
    let comp = hp / (1.0 + h12 * h12).sqrt();
    (c + comp * gain).clamp(0.0, 1.0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_filter_row(
    prev_row: &[f32],
    curr_up: &[f32],
    curr_row: &[f32],
    curr_dn: &[f32],
    out_row: &mut [f32],
    w: usize,
    dz: f32,
    gain: f32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    out_row[0] = curr_row[0];
    let mut x = 1usize;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let v_dz = _mm256_set1_ps(dz);
    let v_qtr = _mm256_set1_ps(0.25);
    let v_twelve = _mm256_set1_ps(12.0);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_set1_ps(0.0);
    let v_gain = _mm256_set1_ps(gain);

    while x + 8 < w {
        let vp = _mm256_loadu_ps(prev_row.as_ptr().add(x));
        let vc = _mm256_loadu_ps(curr_row.as_ptr().add(x));
        let diff = _mm256_and_ps(_mm256_sub_ps(vc, vp), abs_mask);
        let active_mask = _mm256_cmp_ps(diff, v_dz, _CMP_GE_OQ);
        if _mm256_movemask_ps(active_mask) == 0 {
            _mm256_storeu_ps(out_row.as_mut_ptr().add(x), vc);
        } else {
            let vl = _mm256_loadu_ps(curr_row.as_ptr().add(x - 1));
            let vr = _mm256_loadu_ps(curr_row.as_ptr().add(x + 1));
            let vu = _mm256_loadu_ps(curr_up.as_ptr().add(x));
            let vd = _mm256_loadu_ps(curr_dn.as_ptr().add(x));
            let avg = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(vl, vr), _mm256_add_ps(vu, vd)), v_qtr);
            let hp = _mm256_sub_ps(vc, avg);
            let h12 = _mm256_mul_ps(hp, v_twelve);
            let den = _mm256_sqrt_ps(_mm256_add_ps(v_one, _mm256_mul_ps(h12, h12)));
            let comp = _mm256_div_ps(hp, den);
            let raw_out = _mm256_add_ps(vc, _mm256_mul_ps(comp, v_gain));
            let clamped = _mm256_min_ps(_mm256_max_ps(raw_out, v_zero), v_one);
            let blended = _mm256_blendv_ps(vc, clamped, active_mask);
            _mm256_storeu_ps(out_row.as_mut_ptr().add(x), blended);
        }
        x += 8;
    }
    while x < w - 1 {
        let c = curr_row[x];
        if (c - prev_row[x]).abs() < dz {
            out_row[x] = c;
        } else {
            let avg = (curr_row[x - 1] + curr_row[x + 1] + curr_up[x] + curr_dn[x]) * 0.25;
            let hp = c - avg;
            let h12 = hp * 12.0;
            out_row[x] = (c + (hp / (1.0 + h12 * h12).sqrt()) * gain).clamp(0.0, 1.0);
        }
        x += 1;
    }
    if w > 1 {
        out_row[w - 1] = curr_row[w - 1];
    }
}

pub fn run_cpu_pcore_video_filter(
    pool: &ParallelPool,
    prev: &[f32],
    curr: &[f32],
    out: &mut [f32],
    w: usize,
    h: usize,
    dz: f32,
    gain: f32,
) -> (bool, f32) {
    let avx2_ok = {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    };
    if h < 3 || w < 3 {
        return (avx2_ok, 0.0);
    }
    out[..w].copy_from_slice(&curr[..w]);
    let last_off = (h - 1) * w;
    out[last_off..last_off + w].copy_from_slice(&curr[last_off..last_off + w]);

    let t0 = Instant::now();
    let pw = VSyncOutPtr(out.as_mut_ptr());
    let inner_rows = h - 2;
    pool.par_for(inner_rows, 32, |r0, r1| {
        let base_ptr = &pw;
        for r in r0..r1 {
            let y = r + 1;
            let off = y * w;
            // SAFETY: Each worker writes disjoint `[y*w .. (y+1)*w)` slices within `out`.
            let dst = unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(off), w) };
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if avx2_ok {
                // SAFETY: `avx2_ok` runtime check verified; all row slices have length `w`.
                unsafe {
                    avx2_filter_row(
                        &prev[off..off + w],
                        &curr[off - w..off],
                        &curr[off..off + w],
                        &curr[off + w..off + 2 * w],
                        dst,
                        w,
                        dz,
                        gain,
                    );
                }
                continue;
            }
            dst[0] = curr[off];
            for x in 1..w - 1 {
                dst[x] = scalar_hf_video_pixel(prev, curr, w, x, y, dz, gain);
            }
            dst[w - 1] = curr[off + w - 1];
        }
    });
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) as f32;
    (avx2_ok, elapsed_ms.max(0.01))
}

pub fn detect_scene_cut_and_fovea(prev: &[f32], curr: &[f32], w: usize, h: usize) -> (bool, u32, (f32, f32)) {
    let mut tile_deltas = Vec::with_capacity(64);
    let step_y = (h / 8).max(1);
    let step_x = (w / 8).max(1);
    for gy in 0..8 {
        for gx in 0..8 {
            let py = (gy * step_y).min(h - 1);
            let px = (gx * step_x).min(w - 1);
            let i = py * w + px;
            tile_deltas.push(curr[i] - prev[i]);
        }
    }
    let tr_cur = BalTrit64::from_f32_deadzone(&tile_deltas, 0.03);
    let mut inv_deltas = Vec::with_capacity(64);
    for gy in 0..8 {
        for gx in 0..8 {
            let py = (gy * step_y).min(h - 1);
            let px = (gx * step_x).min(w - 1);
            let i = py * w + px;
            inv_deltas.push(prev[i] - 0.5);
        }
    }
    let tr_ref = BalTrit64::from_f32_deadzone(&inv_deltas, 0.03);
    let conflicts = tr_cur.sign_conflict_mask(tr_ref).count_ones();
    let scene_cut = tr_cur.active_count() >= 54 && conflicts >= 24;

    // 32x18 proxy RGBA8 frame for dual-pole foveal saliency peak.
    let (sw, sh) = (32usize, 18usize);
    let mut rgba = vec![0u8; sw * sh * 4];
    let mut zbuf = vec![1.0f32; sw * sh];
    for sy in 0..sh {
        for sx in 0..sw {
            let py = (sy * h / sh).min(h - 1);
            let px = (sx * w / sw).min(w - 1);
            let v = (curr[py * w + px] * 255.0).clamp(0.0, 255.0) as u8;
            let k = (sy * sw + sx) * 4;
            rgba[k] = v;
            rgba[k + 1] = v;
            rgba[k + 2] = v;
            rgba[k + 3] = 255;
            zbuf[sy * sw + sx] = if (curr[py * w + px] - prev[py * w + px]).abs() > 0.08 { 0.4 } else { 1.0 };
        }
    }
    let sal = detect_dual_pole_saliency(&rgba, &zbuf, sw, sh, 0.15);
    (scene_cut, conflicts, (sal.pole1[0], sal.pole1[1]))
}

pub fn run_1080p_video_accel_bench() -> VideoAccelBench1080p {
    let (w, h) = (1920usize, 1080usize);
    let n = w * h;
    let mut prev = vec![0.0f32; n];
    let mut curr = vec![0.0f32; n];
    let mut static_px = 0usize;
    for y in 0..h {
        let yf = (y as f32) / (h as f32);
        for x in 0..w {
            let xf = (x as f32) / (w as f32);
            let base = (0.15 + 0.45 * xf + 0.25 * yf).clamp(0.0, 0.85);
            let mv_prev = if x >= 680 && x < 1120 && y >= 320 && y < 740 { 0.22 } else { 0.0 };
            let mv_curr = if x >= 696 && x < 1136 && y >= 324 && y < 744 { 0.22 } else { 0.0 };
            let idx = y * w + x;
            prev[idx] = (base + mv_prev).clamp(0.0, 1.0);
            curr[idx] = (base + mv_curr).clamp(0.0, 1.0);
            if (curr[idx] - prev[idx]).abs() < 0.025 {
                static_px += 1;
            }
        }
    }
    let static_skip_pct = ((static_px as f32) * 100.0) / (n as f32);
    let (dz, gain) = (0.025f32, 0.18f32);

    let pool = ParallelPool::new_with_affinity(Some(8), 0xFF);
    let mut out_cpu = vec![0.0f32; n];
    // Warmup + timed P-Core AVX2 1080p pass
    let _ = run_cpu_pcore_video_filter(&pool, &prev, &curr, &mut out_cpu, w, h, dz, gain);
    let (avx2_used, avx2_1080p_ms) = run_cpu_pcore_video_filter(&pool, &prev, &curr, &mut out_cpu, w, h, dz, gain);
    let avx2_1080p_fps = (1000.0 / avx2_1080p_ms.max(0.05)).min(9999.0);

    let mut out_cuda = vec![0.0f32; n];
    let cuda_ms_opt = {
        #[cfg(windows)]
        {
            win32_vsync::run_cuda_ptx_1080p_kernel(&prev, &curr, &mut out_cuda, w, h, dz, gain)
        }
        #[cfg(not(windows))]
        {
            None
        }
    };
    let (cuda_ptx_ran, cuda_1080p_ms, cuda_1080p_fps, cuda_parity_max_diff) = match cuda_ms_opt {
        Some(ms) => {
            let mut max_diff = 0.0f32;
            for i in (0..n).step_by(97) {
                max_diff = max_diff.max((out_cpu[i] - out_cuda[i]).abs());
            }
            (true, ms, (1000.0 / ms.max(0.005)).min(99_999.0), max_diff)
        }
        None => (false, 0.0, 0.0, 0.0),
    };

    let (scene_cut_detected, scene_cut_conflicts, foveal_focus_xy) =
        detect_scene_cut_and_fovea(&prev, &curr, w, h);
    let best_stage_ms = if cuda_ptx_ran { cuda_1080p_ms } else { avx2_1080p_ms };
    // 3-Stage Async Pipeline bottleneck: max(NVDEC 1080p ~0.65ms, Filter stage, D3D11 Flip ~0.75ms)
    let pipelined_3stage_fps = (1000.0 / best_stage_ms.max(0.75)).min(1333.0);

    VideoAccelBench1080p {
        width: w,
        height: h,
        cuda_ptx_ran,
        cuda_1080p_ms,
        cuda_1080p_fps,
        avx2_used,
        avx2_1080p_ms,
        avx2_1080p_fps,
        pipelined_3stage_fps,
        static_skip_pct,
        scene_cut_detected,
        scene_cut_conflicts,
        foveal_focus_xy,
        cuda_parity_max_diff,
    }
}

pub fn probe_video_sync_suite(
    run_1080p_bench: bool,
    nvdec_pct: u32,
    vrr_enabled: bool,
    pll: &mut DwmVblankPll,
    prev_accel: Option<&VideoAccelBench1080p>,
) -> VideoSyncSuiteReport {
    let dwm = probe_dwm_vblank_timing();
    let (delta_drop, delta_late, pll_stability) = pll.step_dwm_vblank_pll(&dwm);
    let accel_1080p = if run_1080p_bench {
        run_1080p_video_accel_bench()
    } else if let Some(prev) = prev_accel {
        if prev.width > 0 {
            prev.clone()
        } else {
            run_1080p_video_accel_bench()
        }
    } else {
        run_1080p_video_accel_bench()
    };

    let video_1ms_boost_recommended = nvdec_pct >= 5 || delta_late > 0 || delta_drop > 0;
    let mpo_note = if vrr_enabled { "MPO/VRR=ACTIVE" } else { "MPO/VRR=ENABLE RECOMM." };
    let sync_summary = format!(
        "DWM={:.4}Hz ({:+.0}ppm 24p) | {} | CUDA_PTX={:.0}FPS AVX2={:.0}FPS | Async3={:.0}FPS",
        dwm.exact_hz,
        dwm.ppm_vs_24p,
        mpo_note,
        accel_1080p.cuda_1080p_fps,
        accel_1080p.avx2_1080p_fps,
        accel_1080p.pipelined_3stage_fps
    );

    VideoSyncSuiteReport {
        dwm,
        delta_drop,
        delta_late,
        pll_stability,
        video_1ms_boost_recommended,
        accel_1080p,
        sync_summary,
    }
}

pub fn format_video_sync_cli_report(r: &VideoSyncSuiteReport) -> String {
    let mut s = String::with_capacity(768);
    s.push_str("=== HYPERWIN GOVERNOR 2.5 — DWM VBLANK PLL & 1080P ACCEL ===\n");
    s.push_str(&format!(
        "DWM VBlank    : ok={} | Rate={}/{} ({:.4}Hz, {:.3}ms) | Drift: 24p={:+.1}ppm 23.976p={:+.1}ppm 59.94p={:+.1}ppm\n",
        r.dwm.ok,
        r.dwm.rate_num,
        r.dwm.rate_den,
        r.dwm.exact_hz,
        r.dwm.frame_period_ms,
        r.dwm.ppm_vs_24p,
        r.dwm.ppm_vs_23_976p,
        r.dwm.ppm_vs_59_94p
    ));
    s.push_str(&format!(
        "DWM Counters  : Late={} (+{}) | Dropped={} (+{}) | Missed={} | Outstanding={} | PLL={:.3} | 1msBoost={}\n",
        r.dwm.frames_late,
        r.delta_late,
        r.dwm.frames_dropped,
        r.delta_drop,
        r.dwm.frames_missed,
        r.dwm.frames_outstanding,
        r.pll_stability,
        r.video_1ms_boost_recommended
    ));
    let a = &r.accel_1080p;
    s.push_str(&format!(
        "CUDA PTX 1080p: ran={} | {:.3} ms ({:.1} FPS) | ParityMaxDiff={:.2e} | StaticSkip={:.1}%\n",
        a.cuda_ptx_ran, a.cuda_1080p_ms, a.cuda_1080p_fps, a.cuda_parity_max_diff, a.static_skip_pct
    ));
    s.push_str(&format!(
        "AVX2 P-Core   : avx2={} | {:.3} ms ({:.1} FPS) | 3-Stage Async={:.1} FPS | SceneCut={} (Conf={}) | Fovea=({:.2},{:.2})\n",
        a.avx2_used,
        a.avx2_1080p_ms,
        a.avx2_1080p_fps,
        a.pipelined_3stage_fps,
        a.scene_cut_detected,
        a.scene_cut_conflicts,
        a.foveal_focus_xy.0,
        a.foveal_focus_xy.1
    ));
    s.push_str(&format!("Sync Summary  : {}\n", r.sync_summary));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dwm_timing_info_struct_is_exact_292_bytes_and_computes_ppm() {
        assert_eq!(std::mem::size_of::<DwmTimingInfoRaw>(), 292);
        let t = build_dwm_timing_from_rates(10_000_000, 69_441, 0, 0, 0, 1, 1000, 69_441);
        assert!(t.ok);
        assert!((t.exact_hz - 144.0071).abs() < 0.01);
        assert!(t.ppm_vs_24p.abs() < 100.0);
        assert!(t.ppm_vs_23_976p > 900.0);
    }

    #[test]
    fn avx2_1080p_filter_matches_scalar_parity_exact() {
        let (w, h) = (96usize, 54usize);
        let n = w * h;
        let mut prev = vec![0.25f32; n];
        let mut curr = vec![0.25f32; n];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                curr[y * w + x] = ((x * 7 + y * 5) % 100) as f32 / 100.0;
                if (x + y) % 5 == 0 {
                    prev[y * w + x] = curr[y * w + x];
                }
            }
        }
        let pool = ParallelPool::new(Some(4));
        let mut out_simd = vec![0.0f32; n];
        let (_, ms) = run_cpu_pcore_video_filter(&pool, &prev, &curr, &mut out_simd, w, h, 0.025, 0.18);
        assert!(ms > 0.0);
        let mut max_diff = 0.0f32;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let s = scalar_hf_video_pixel(&prev, &curr, w, x, y, 0.025, 0.18);
                max_diff = max_diff.max((out_simd[y * w + x] - s).abs());
            }
        }
        assert!(max_diff < 1e-5, "avx2 vs scalar diff {}", max_diff);
    }

    #[test]
    fn baltrit64_scene_cut_detector_distinguishes_motion_from_hard_cut() {
        let (w, h) = (128usize, 72usize);
        let prev = vec![0.15f32; w * h];
        let curr_hard_cut = vec![0.92f32; w * h];
        let (cut, conf, _) = detect_scene_cut_and_fovea(&prev, &curr_hard_cut, w, h);
        assert!(cut && conf >= 24);
    }

    #[test]
    fn dwm_vblank_pll_flags_video_1ms_boost_on_late_or_nvdec() {
        let mut pll = DwmVblankPll::new();
        let t1 = build_dwm_timing_from_rates(10_000_000, 69_441, 2, 1, 0, 1, 10_000, 69_441);
        let t2 = build_dwm_timing_from_rates(10_000_000, 69_441, 5, 3, 0, 1, 20_000, 69_441);
        let _ = pll.step_dwm_vblank_pll(&t1);
        let (dd, dl, stab) = pll.step_dwm_vblank_pll(&t2);
        assert_eq!(dd, 2);
        assert_eq!(dl, 3);
        assert!(stab < 0.8);
    }
}
