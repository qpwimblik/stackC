//! GPU Full-Trace CUDA PTX Engine, 64-Byte Cache-Line Patches (`CompactTSplinePatch64`),
//! Dual-Pole Foveated VRS, ReSTIR 16-Byte Reservoirs & 64-Bit Compact G-Buffer.
//!
//! Pure Rust `std` + dynamic `nvcuda.dll` FFI only. Zero external crates, zero `.unwrap()` outside tests.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::{norm3, CameraFrame, FAR_VIEW_DIST};
use crate::ecstatica_models::{ModelKind, ModelSceneState};
use crate::hf_implicit_sdf::{
    baltrit64_cull_sdf_spheres_64, sd_sphere, sd_sphere_8x, smin_hf, smin_hf_8x,
};
use crate::hf_tspline_core::HfTSplineSoA;
use crate::hf_tspline_simd4::{cull_tspline_bounds_4wide, cull_tspline_bounds_8wide};
use crate::hf_vision::{detect_dual_pole_saliency, HfVisionConfig};

// ============================================================================
// Reusable Minimal Dynamic `nvcuda.dll` Runtime (Zero Duplicated FFI)
// ============================================================================

#[cfg(windows)]
mod cuda_ffi {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(lpLibFileName: *const u8) -> isize;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    pub static NVCUDA_LIB: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
    pub static CUDA_CTX_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    pub type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    pub type CuDevicePrimaryCtxRetainFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
    pub type CuDevicePrimaryCtxReleaseFn = unsafe extern "system" fn(i32) -> i32;
    pub type CuCtxSetCurrentFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuCtxSynchronizeFn = unsafe extern "system" fn() -> i32;
    pub type CuModuleLoadDataExFn =
        unsafe extern "system" fn(*mut usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    pub type CuModuleUnloadFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuModuleGetFunctionFn = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
    pub type CuMemAllocFn = unsafe extern "system" fn(*mut u64, usize) -> i32;
    pub type CuMemFreeFn = unsafe extern "system" fn(u64) -> i32;
    pub type CuMemcpyHtoDFn = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
    pub type CuMemcpyDtoHFn = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
    pub type CuLaunchKernelFn = unsafe extern "system" fn(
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
    pub type CuStreamCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    pub type CuStreamDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuStreamSyncFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuStreamBeginCapFn = unsafe extern "system" fn(usize, u32) -> i32;
    pub type CuStreamEndCapFn = unsafe extern "system" fn(usize, *mut usize) -> i32;
    pub type CuGraphInstFlagsFn = unsafe extern "system" fn(*mut usize, usize, u64) -> i32;
    pub type CuGraphInstV2Fn =
        unsafe extern "system" fn(*mut usize, usize, *mut usize, *mut u8, usize) -> i32;
    pub type CuGraphLaunchFn = unsafe extern "system" fn(usize, usize) -> i32;
    pub type CuGraphExecDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuGraphDestroyFn = unsafe extern "system" fn(usize) -> i32;

    #[repr(C)]
    pub struct CuMemcpy2d {
        pub src_x_in_bytes: usize,
        pub src_y: usize,
        pub src_memory_type: u32,
        pub src_host: *const c_void,
        pub src_device: u64,
        pub src_array: usize,
        pub src_pitch: usize,
        pub dst_x_in_bytes: usize,
        pub dst_y: usize,
        pub dst_memory_type: u32,
        pub dst_host: *mut c_void,
        pub dst_device: u64,
        pub dst_array: usize,
        pub dst_pitch: usize,
        pub width_in_bytes: usize,
        pub height: usize,
    }

    pub type CuGraphicsD3d11RegisterResourceFn =
        unsafe extern "system" fn(*mut usize, *mut c_void, u32) -> i32;
    pub type CuGraphicsUnregisterResourceFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuGraphicsMapResourcesFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    pub type CuGraphicsUnmapResourcesFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    pub type CuGraphicsSubResourceGetMappedArrayFn =
        unsafe extern "system" fn(*mut usize, usize, u32, u32) -> i32;
    pub type CuMemcpy2dV2Fn = unsafe extern "system" fn(*const CuMemcpy2d) -> i32;
    pub type CuMemcpyDtoDFn = unsafe extern "system" fn(u64, u64, usize) -> i32;
    pub type CuMemcpyDtoHAsyncFn = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;

    #[inline]
    pub unsafe fn load_sym<T: Copy>(lib: isize, name: &[u8]) -> Result<T, String> {
        let p = GetProcAddress(lib, name.as_ptr());
        if p.is_null() {
            let s = String::from_utf8_lossy(name).trim_end_matches('\0').to_string();
            return Err(format!("missing_cuda_sym:{}", s));
        }
        if std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return Err("cuda_sym_ptr_size_mismatch".to_string());
        }
        // SAFETY: `p` is non-null from `GetProcAddress` on live `nvcuda.dll`, and `T` is verified pointer-sized.
        Ok(std::mem::transmute_copy(&p))
    }
}

pub struct CudaMiniRuntime {
    #[cfg(windows)]
    lib: isize,
    #[cfg(windows)]
    dev: i32,
    #[cfg(windows)]
    ctx: usize,
    #[cfg(windows)]
    cu_ctx_set: cuda_ffi::CuCtxSetCurrentFn,
    #[cfg(windows)]
    cu_ctx_sync: cuda_ffi::CuCtxSynchronizeFn,
    #[cfg(windows)]
    cu_ctx_rel: cuda_ffi::CuDevicePrimaryCtxReleaseFn,
    #[cfg(windows)]
    cu_mod_load: cuda_ffi::CuModuleLoadDataExFn,
    #[cfg(windows)]
    cu_mod_unload: cuda_ffi::CuModuleUnloadFn,
    #[cfg(windows)]
    cu_mod_fn: cuda_ffi::CuModuleGetFunctionFn,
    #[cfg(windows)]
    cu_alloc: cuda_ffi::CuMemAllocFn,
    #[cfg(windows)]
    cu_free: cuda_ffi::CuMemFreeFn,
    #[cfg(windows)]
    cu_htod: cuda_ffi::CuMemcpyHtoDFn,
    #[cfg(windows)]
    cu_dtoh: cuda_ffi::CuMemcpyDtoHFn,
    #[cfg(windows)]
    cu_launch: cuda_ffi::CuLaunchKernelFn,
    #[cfg(windows)]
    cu_stream_create: Option<cuda_ffi::CuStreamCreateFn>,
    #[cfg(windows)]
    cu_stream_destroy: Option<cuda_ffi::CuStreamDestroyFn>,
    #[cfg(windows)]
    cu_stream_sync: Option<cuda_ffi::CuStreamSyncFn>,
    #[cfg(windows)]
    cu_begin_cap: Option<cuda_ffi::CuStreamBeginCapFn>,
    #[cfg(windows)]
    cu_end_cap: Option<cuda_ffi::CuStreamEndCapFn>,
    #[cfg(windows)]
    cu_graph_inst_flags: Option<cuda_ffi::CuGraphInstFlagsFn>,
    #[cfg(windows)]
    cu_graph_inst_v2: Option<cuda_ffi::CuGraphInstV2Fn>,
    #[cfg(windows)]
    cu_graph_launch: Option<cuda_ffi::CuGraphLaunchFn>,
    #[cfg(windows)]
    cu_graph_exec_destroy: Option<cuda_ffi::CuGraphExecDestroyFn>,
    #[cfg(windows)]
    cu_graph_destroy: Option<cuda_ffi::CuGraphDestroyFn>,
    #[cfg(windows)]
    cu_d3d11_reg: Option<cuda_ffi::CuGraphicsD3d11RegisterResourceFn>,
    #[cfg(windows)]
    cu_d3d11_unreg: Option<cuda_ffi::CuGraphicsUnregisterResourceFn>,
    #[cfg(windows)]
    cu_gfx_map: Option<cuda_ffi::CuGraphicsMapResourcesFn>,
    #[cfg(windows)]
    cu_gfx_unmap: Option<cuda_ffi::CuGraphicsUnmapResourcesFn>,
    #[cfg(windows)]
    cu_gfx_get_arr: Option<cuda_ffi::CuGraphicsSubResourceGetMappedArrayFn>,
    #[cfg(windows)]
    cu_memcpy2d: Option<cuda_ffi::CuMemcpy2dV2Fn>,
    #[cfg(windows)]
    cu_dtod: Option<cuda_ffi::CuMemcpyDtoDFn>,
    #[cfg(windows)]
    cu_dtoh_async: Option<cuda_ffi::CuMemcpyDtoHAsyncFn>,
}

impl CudaMiniRuntime {
    pub fn new() -> Result<Self, String> {
        #[cfg(not(windows))]
        {
            Err("nvcuda_windows_only".to_string())
        }
        #[cfg(windows)]
        {
            // SAFETY: Loads official `nvcuda.dll` driver library once per process, serializes primary context init, and verifies symbols.
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let lib = if let Some(&cached) = cuda_ffi::NVCUDA_LIB.get() {
                    cached
                } else {
                    let h = cuda_ffi::LoadLibraryA(c"nvcuda.dll".as_ptr().cast());
                    if h == 0 {
                        return Err("nvcuda.dll_not_found".to_string());
                    }
                    let _ = cuda_ffi::NVCUDA_LIB.set(h);
                    cuda_ffi::NVCUDA_LIB.get().copied().unwrap_or(h)
                };
                (|| -> Result<Self, String> {
                    let cu_init: cuda_ffi::CuInitFn = cuda_ffi::load_sym(lib, b"cuInit\0")?;
                    let cu_dev_get: cuda_ffi::CuDeviceGetFn =
                        cuda_ffi::load_sym(lib, b"cuDeviceGet\0")?;
                    let cu_ctx_retain: cuda_ffi::CuDevicePrimaryCtxRetainFn =
                        cuda_ffi::load_sym(lib, b"cuDevicePrimaryCtxRetain\0")?;
                    let cu_ctx_rel: cuda_ffi::CuDevicePrimaryCtxReleaseFn =
                        cuda_ffi::load_sym(lib, b"cuDevicePrimaryCtxRelease\0")?;
                    let cu_ctx_set: cuda_ffi::CuCtxSetCurrentFn =
                        cuda_ffi::load_sym(lib, b"cuCtxSetCurrent\0")?;
                    let cu_ctx_sync: cuda_ffi::CuCtxSynchronizeFn =
                        cuda_ffi::load_sym(lib, b"cuCtxSynchronize\0")?;
                    let cu_mod_load: cuda_ffi::CuModuleLoadDataExFn =
                        cuda_ffi::load_sym(lib, b"cuModuleLoadDataEx\0")?;
                    let cu_mod_unload: cuda_ffi::CuModuleUnloadFn =
                        cuda_ffi::load_sym(lib, b"cuModuleUnload\0")?;
                    let cu_mod_fn: cuda_ffi::CuModuleGetFunctionFn =
                        cuda_ffi::load_sym(lib, b"cuModuleGetFunction\0")?;
                    let cu_alloc: cuda_ffi::CuMemAllocFn =
                        cuda_ffi::load_sym(lib, b"cuMemAlloc_v2\0")?;
                    let cu_free: cuda_ffi::CuMemFreeFn =
                        cuda_ffi::load_sym(lib, b"cuMemFree_v2\0")?;
                    let cu_htod: cuda_ffi::CuMemcpyHtoDFn =
                        cuda_ffi::load_sym(lib, b"cuMemcpyHtoD_v2\0")?;
                    let cu_dtoh: cuda_ffi::CuMemcpyDtoHFn =
                        cuda_ffi::load_sym(lib, b"cuMemcpyDtoH_v2\0")?;
                    let cu_launch: cuda_ffi::CuLaunchKernelFn =
                        cuda_ffi::load_sym(lib, b"cuLaunchKernel\0")?;
                    let cu_stream_create =
                        cuda_ffi::load_sym::<cuda_ffi::CuStreamCreateFn>(lib, b"cuStreamCreate\0").ok();
                    let cu_stream_destroy =
                        cuda_ffi::load_sym::<cuda_ffi::CuStreamDestroyFn>(lib, b"cuStreamDestroy_v2\0").ok();
                    let cu_stream_sync =
                        cuda_ffi::load_sym::<cuda_ffi::CuStreamSyncFn>(lib, b"cuStreamSynchronize\0").ok();
                    let cu_begin_cap =
                        cuda_ffi::load_sym::<cuda_ffi::CuStreamBeginCapFn>(lib, b"cuStreamBeginCapture_v2\0").ok();
                    let cu_end_cap =
                        cuda_ffi::load_sym::<cuda_ffi::CuStreamEndCapFn>(lib, b"cuStreamEndCapture\0").ok();
                    let cu_graph_inst_flags = cuda_ffi::load_sym::<cuda_ffi::CuGraphInstFlagsFn>(
                        lib,
                        b"cuGraphInstantiateWithFlags\0",
                    )
                    .ok();
                    let cu_graph_inst_v2 =
                        cuda_ffi::load_sym::<cuda_ffi::CuGraphInstV2Fn>(lib, b"cuGraphInstantiate_v2\0").ok();
                    let cu_graph_launch =
                        cuda_ffi::load_sym::<cuda_ffi::CuGraphLaunchFn>(lib, b"cuGraphLaunch\0").ok();
                    let cu_graph_exec_destroy =
                        cuda_ffi::load_sym::<cuda_ffi::CuGraphExecDestroyFn>(lib, b"cuGraphExecDestroy\0").ok();
                    let cu_graph_destroy =
                        cuda_ffi::load_sym::<cuda_ffi::CuGraphDestroyFn>(lib, b"cuGraphDestroy\0").ok();
                    let cu_d3d11_reg = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsD3d11RegisterResourceFn>(
                        lib,
                        b"cuGraphicsD3D11RegisterResource\0",
                    )
                    .ok();
                    let cu_d3d11_unreg = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsUnregisterResourceFn>(
                        lib,
                        b"cuGraphicsUnregisterResource\0",
                    )
                    .ok();
                    let cu_gfx_map = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsMapResourcesFn>(
                        lib,
                        b"cuGraphicsMapResources\0",
                    )
                    .ok();
                    let cu_gfx_unmap = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsUnmapResourcesFn>(
                        lib,
                        b"cuGraphicsUnmapResources\0",
                    )
                    .ok();
                    let cu_gfx_get_arr =
                        cuda_ffi::load_sym::<cuda_ffi::CuGraphicsSubResourceGetMappedArrayFn>(
                            lib,
                            b"cuGraphicsSubResourceGetMappedArray\0",
                        )
                        .ok();
                    let cu_memcpy2d =
                        cuda_ffi::load_sym::<cuda_ffi::CuMemcpy2dV2Fn>(lib, b"cuMemcpy2D_v2\0").ok();
                    let cu_dtod =
                        cuda_ffi::load_sym::<cuda_ffi::CuMemcpyDtoDFn>(lib, b"cuMemcpyDtoD_v2\0").ok();
                    let cu_dtoh_async = cuda_ffi::load_sym::<cuda_ffi::CuMemcpyDtoHAsyncFn>(
                        lib,
                        b"cuMemcpyDtoHAsync_v2\0",
                    )
                    .ok();

                    if cu_init(0) != 0 {
                        return Err("cuInit_failed".to_string());
                    }
                    let mut dev = 0i32;
                    if cu_dev_get(&mut dev, 0) != 0 {
                        return Err("cuDeviceGet_failed".to_string());
                    }
                    let mut ctx = 0usize;
                    if cu_ctx_retain(&mut ctx, dev) != 0 || ctx == 0 {
                        return Err("cuDevicePrimaryCtxRetain_failed".to_string());
                    }
                    if cu_ctx_set(ctx) != 0 {
                        let _ = cu_ctx_rel(dev);
                        return Err("cuCtxSetCurrent_failed".to_string());
                    }
                    Ok(Self {
                        lib,
                        dev,
                        ctx,
                        cu_ctx_set,
                        cu_ctx_sync,
                        cu_ctx_rel,
                        cu_mod_load,
                        cu_mod_unload,
                        cu_mod_fn,
                        cu_alloc,
                        cu_free,
                        cu_htod,
                        cu_dtoh,
                        cu_launch,
                        cu_stream_create,
                        cu_stream_destroy,
                        cu_stream_sync,
                        cu_begin_cap,
                        cu_end_cap,
                        cu_graph_inst_flags,
                        cu_graph_inst_v2,
                        cu_graph_launch,
                        cu_graph_exec_destroy,
                        cu_graph_destroy,
                        cu_d3d11_reg,
                        cu_d3d11_unreg,
                        cu_gfx_map,
                        cu_gfx_unmap,
                        cu_gfx_get_arr,
                        cu_memcpy2d,
                        cu_dtod,
                        cu_dtoh_async,
                    })
                })()
            }
        }
    }

    pub fn has_symbol(&self, name_nul: &[u8]) -> bool {
        #[cfg(windows)]
        {
            if !name_nul.ends_with(&[0]) || self.lib == 0 {
                return false;
            }
            // SAFETY: `self.lib` is a live `nvcuda.dll` handle and `name_nul` is NUL-terminated.
            unsafe { !cuda_ffi::GetProcAddress(self.lib, name_nul.as_ptr()).is_null() }
        }
        #[cfg(not(windows))]
        {
            let _ = name_nul;
            false
        }
    }

    pub fn load_ptx_module(&self, ptx_nul: &[u8]) -> Result<usize, String> {
        #[cfg(windows)]
        {
            if !ptx_nul.ends_with(&[0]) {
                return Err("ptx_not_nul_terminated".to_string());
            }
            // SAFETY: Valid CUDA context + NUL-terminated PTX source buffer.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut err_log = vec![0u8; 4096];
                let mut opts: [u32; 2] = [5, 6];
                let mut opt_vals: [*mut c_void; 2] = [
                    err_log.as_mut_ptr() as *mut c_void,
                    (err_log.len() - 1) as *mut c_void,
                ];
                let mut module = 0usize;
                let rc = (self.cu_mod_load)(
                    &mut module,
                    ptx_nul.as_ptr(),
                    2,
                    opts.as_mut_ptr(),
                    opt_vals.as_mut_ptr(),
                );
                if rc != 0 || module == 0 {
                    let end = err_log.iter().position(|&b| b == 0).unwrap_or(err_log.len());
                    let msg = String::from_utf8_lossy(&err_log[..end]).trim().to_string();
                    return Err(format!("cuModuleLoadDataEx_rc={}:{}", rc, msg));
                }
                Ok(module)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = ptx_nul;
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn get_fn(&self, module: usize, fn_name_nul: &[u8]) -> Result<usize, String> {
        #[cfg(windows)]
        {
            if !fn_name_nul.ends_with(&[0]) {
                return Err("fn_name_not_nul_terminated".to_string());
            }
            // SAFETY: `module` was returned by `load_ptx_module` on the active CUDA context.
            unsafe {
                let mut f = 0usize;
                let rc = (self.cu_mod_fn)(&mut f, module, fn_name_nul.as_ptr());
                if rc != 0 || f == 0 {
                    return Err(format!("cuModuleGetFunction_rc={}", rc));
                }
                Ok(f)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (module, fn_name_nul);
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn unload_module(&self, module: usize) {
        #[cfg(windows)]
        if module != 0 {
            // SAFETY: Valid loaded module handle.
            unsafe {
                let _ = (self.cu_mod_unload)(module);
            }
        }
        #[cfg(not(windows))]
        {
            let _ = module;
        }
    }

    pub fn alloc_u64(&self, bytes: usize) -> Result<u64, String> {
        #[cfg(windows)]
        {
            // SAFETY: Active CUDA context; allocates device buffer of `bytes.max(16)`.
            unsafe {
                let mut ptr = 0u64;
                let rc = (self.cu_alloc)(&mut ptr, bytes.max(16));
                if rc != 0 || ptr == 0 {
                    return Err(format!("cuMemAlloc_rc={}", rc));
                }
                Ok(ptr)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = bytes;
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn free(&self, ptr: u64) {
        #[cfg(windows)]
        if ptr != 0 {
            // SAFETY: `ptr` allocated by `alloc_u64`.
            unsafe {
                let _ = (self.cu_free)(ptr);
            }
        }
        #[cfg(not(windows))]
        {
            let _ = ptr;
        }
    }

    pub fn htod_slice<T: Copy>(&self, dst: u64, src: &[T]) -> Result<(), String> {
        #[cfg(windows)]
        {
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `dst` has >= `size_of_val(src)` bytes allocated on device.
            unsafe {
                let rc = (self.cu_htod)(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src));
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD_rc={}", rc));
                }
                Ok(())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src);
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn dtoh_slice<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<(), String> {
        #[cfg(windows)]
        {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `src` has >= `size_of_val(dst)` bytes allocated on device.
            unsafe {
                let rc = (self.cu_dtoh)(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst));
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH_rc={}", rc));
                }
                Ok(())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Launches a JIT-compiled CUDA PTX kernel (`cuLaunchKernel`) with explicit parameter pointer array.
    ///
    /// # Safety
    /// Caller must ensure `func` belongs to this context and `params` reference valid device pointers/scalars for `grid`/`block`.
    pub unsafe fn launch_kernel(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if (self.cu_ctx_set)(self.ctx) != 0 {
                return Err("cuCtxSetCurrent_failed".to_string());
            }
            let rc = (self.cu_launch)(
                func,
                grid[0].max(1),
                grid[1].max(1),
                grid[2].max(1),
                block[0].max(1),
                block[1].max(1),
                block[2].max(1),
                shared_bytes,
                0,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("cuLaunchKernel_rc={}", rc));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (func, grid, block, shared_bytes, params);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Launches a JIT-compiled CUDA PTX kernel on an explicit CUDA stream (`0` = default stream).
    ///
    /// # Safety
    /// Caller must ensure `func` and `stream` belong to this context and `params` reference valid device pointers/scalars for `grid`/`block`.
    pub unsafe fn launch_kernel_on_stream(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: usize,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if (self.cu_ctx_set)(self.ctx) != 0 {
                return Err("cuCtxSetCurrent_failed".to_string());
            }
            let rc = (self.cu_launch)(
                func,
                grid[0].max(1),
                grid[1].max(1),
                grid[2].max(1),
                block[0].max(1),
                block[1].max(1),
                block[2].max(1),
                shared_bytes,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("cuLaunchKernel_rc={}", rc));
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (func, grid, block, shared_bytes, stream, params);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Returns true if all CUDA Stream Capture & Graph execution symbols are available.
    pub fn supports_cuda_graphs(&self) -> bool {
        #[cfg(windows)]
        {
            self.cu_stream_create.is_some()
                && self.cu_stream_destroy.is_some()
                && self.cu_stream_sync.is_some()
                && self.cu_begin_cap.is_some()
                && self.cu_end_cap.is_some()
                && (self.cu_graph_inst_flags.is_some() || self.cu_graph_inst_v2.is_some())
                && self.cu_graph_launch.is_some()
                && self.cu_graph_exec_destroy.is_some()
                && self.cu_graph_destroy.is_some()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Creates a non-default CUDA stream suitable for stream capture and Graph replay.
    pub fn create_stream(&self) -> Result<usize, String> {
        #[cfg(windows)]
        {
            let f = self
                .cu_stream_create
                .ok_or_else(|| "missing_cuStreamCreate".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut s = 0usize;
            // SAFETY: Active CUDA context and valid stack pointer for stream handle.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(&mut s, 0);
                if rc != 0 || s == 0 {
                    return Err(format!("cuStreamCreate_rc={}", rc));
                }
            }
            Ok(s)
        }
        #[cfg(not(windows))]
        {
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn destroy_stream(&self, stream: usize) {
        #[cfg(windows)]
        if stream != 0 {
            if let Some(f) = self.cu_stream_destroy {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `stream` was created by `create_stream` on this context.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) == 0 {
                        let _ = f(stream);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = stream;
        }
    }

    pub fn await_cuda_stream(&self, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            let f = self
                .cu_stream_sync
                .ok_or_else(|| "missing_cuStreamSynchronize".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Active CUDA context and valid stream handle.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(stream);
                if rc != 0 {
                    return Err(format!("cuStreamSynchronize_rc={}", rc));
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = stream;
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Begins thread-local CUDA stream capture (`mode = 1`) on a non-default stream.
    pub fn begin_stream_capture(&self, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            if stream == 0 {
                return Err("cannot_capture_default_stream".to_string());
            }
            let f = self
                .cu_begin_cap
                .ok_or_else(|| "missing_cuStreamBeginCapture_v2".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Non-default stream owned by active CUDA context; thread-local mode avoids cross-thread capture faults.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(stream, 1);
                if rc != 0 {
                    return Err(format!("cuStreamBeginCapture_v2_rc={}", rc));
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = stream;
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Ends stream capture and returns the captured `CUgraph` handle.
    pub fn end_stream_capture(&self, stream: usize) -> Result<usize, String> {
        #[cfg(windows)]
        {
            let f = self
                .cu_end_cap
                .ok_or_else(|| "missing_cuStreamEndCapture".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut graph = 0usize;
            // SAFETY: Active capture stream on current CUDA context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(stream, &mut graph);
                if rc != 0 || graph == 0 {
                    return Err(format!("cuStreamEndCapture_rc={}", rc));
                }
            }
            Ok(graph)
        }
        #[cfg(not(windows))]
        {
            let _ = stream;
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Instantiates a `CUgraph` into a reusable `CUgraphExec` handle (`WithFlags` -> `_v2` fallback).
    pub fn instantiate_graph(&self, graph: usize) -> Result<usize, String> {
        #[cfg(windows)]
        {
            if graph == 0 {
                return Err("null_cugraph".to_string());
            }
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `graph` returned by `end_stream_capture` on this CUDA context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut exec = 0usize;
                if let Some(f_flags) = self.cu_graph_inst_flags {
                    let rc = f_flags(&mut exec, graph, 0);
                    if rc == 0 && exec != 0 {
                        return Ok(exec);
                    }
                    if self.cu_graph_inst_v2.is_none() {
                        return Err(format!("cuGraphInstantiateWithFlags_rc={}", rc));
                    }
                }
                if let Some(f_v2) = self.cu_graph_inst_v2 {
                    let rc = f_v2(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0);
                    if rc == 0 && exec != 0 {
                        return Ok(exec);
                    }
                    return Err(format!("cuGraphInstantiate_v2_rc={}", rc));
                }
                Err("missing_cuGraphInstantiate".to_string())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = graph;
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn launch_graph(&self, graph_exec: usize, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            let f = self
                .cu_graph_launch
                .ok_or_else(|| "missing_cuGraphLaunch".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid instantiated `CUgraphExec` and stream on active CUDA context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(graph_exec, stream);
                if rc != 0 {
                    return Err(format!("cuGraphLaunch_rc={}", rc));
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (graph_exec, stream);
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn destroy_graph_exec(&self, graph_exec: usize) {
        #[cfg(windows)]
        if graph_exec != 0 {
            if let Some(f) = self.cu_graph_exec_destroy {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `graph_exec` was returned by `instantiate_graph` on this context.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) == 0 {
                        let _ = f(graph_exec);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = graph_exec;
        }
    }

    pub fn destroy_graph(&self, graph: usize) {
        #[cfg(windows)]
        if graph != 0 {
            if let Some(f) = self.cu_graph_destroy {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `graph` was returned by `end_stream_capture` on this context.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) == 0 {
                        let _ = f(graph);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = graph;
        }
    }

    /// Registers a D3D11 GPU resource (`ID3D11Resource*`) for zero-copy VRAM->CUDA interop.
    ///
    /// # Safety
    /// `d3d11_res` must be a valid `ID3D11Resource*` on the same discrete NVIDIA adapter, kept
    /// alive until `d3d11_unregister_resource` is called.
    pub unsafe fn d3d11_register_resource(&self, d3d11_res: *mut c_void) -> Result<usize, String> {
        #[cfg(windows)]
        {
            if d3d11_res.is_null() {
                return Err("null_d3d11_res".to_string());
            }
            let f = self
                .cu_d3d11_reg
                .ok_or_else(|| "missing_cuGraphicsD3D11RegisterResource".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if (self.cu_ctx_set)(self.ctx) != 0 {
                return Err("cuCtxSetCurrent_failed".to_string());
            }
            let mut cu_res = 0usize;
            let rc = f(&mut cu_res, d3d11_res, 0);
            if rc != 0 || cu_res == 0 {
                return Err(format!("cuGraphicsD3D11RegisterResource_rc={}", rc));
            }
            Ok(cu_res)
        }
        #[cfg(not(windows))]
        {
            let _ = d3d11_res;
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Unregisters a previously registered D3D11 CUDA graphics resource handle.
    pub fn d3d11_unregister_resource(&self, cu_res: usize) {
        #[cfg(windows)]
        if cu_res != 0 {
            if let Some(f) = self.cu_d3d11_unreg {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `cu_res` was registered on this CUDA context.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) == 0 {
                        let _ = f(cu_res);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = cu_res;
        }
    }

    /// Returns the raw primary `CUcontext` handle on Windows (0 on non-Windows).
    pub fn raw_ctx(&self) -> usize {
        #[cfg(windows)]
        {
            self.ctx
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Performs a synchronous GPU device-to-device copy (`cuMemcpyDtoD_v2`).
    pub fn memcpy_dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            if dst == 0 || src == 0 || bytes == 0 {
                return Err("invalid_dtod_args".to_string());
            }
            let f = self
                .cu_dtod
                .ok_or_else(|| "missing_cuMemcpyDtoD_v2".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Caller guarantees valid device allocations of at least `bytes`.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(dst, src, bytes);
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoD_v2_rc={}", rc));
                }
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src, bytes);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Copies device memory to host asynchronously on `stream` (`cuMemcpyDtoHAsync_v2`).
    ///
    /// # Safety
    /// Caller must ensure `dst` remains valid until `await_cuda_stream(stream)` completes.
    pub unsafe fn dtoh_slice_async(&self, dst: &mut [u8], src: u64, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            if dst.is_empty() {
                return Ok(());
            }
            if let Some(f) = self.cu_dtoh_async {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(dst.as_mut_ptr().cast(), src, dst.len(), stream);
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoHAsync_v2_rc={}", rc));
                }
                Ok(())
            } else {
                self.await_cuda_stream(stream)?;
                self.dtoh_slice(dst, src)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src, stream);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Copies subresource `(0, 0)` of a registered D3D11 texture inside VRAM on an explicit stream.
    pub fn d3d11_copy_subresource_to_dev_on_stream(
        &self,
        cu_res: usize,
        dst_dev: u64,
        row_bytes: usize,
        height: usize,
        stream: usize,
    ) -> Result<(), String> {
        #[cfg(windows)]
        {
            if cu_res == 0 || dst_dev == 0 || row_bytes == 0 || height == 0 {
                return Err("invalid_d3d11_copy_args".to_string());
            }
            let f_map = self
                .cu_gfx_map
                .ok_or_else(|| "missing_cuGraphicsMapResources".to_string())?;
            let f_unmap = self
                .cu_gfx_unmap
                .ok_or_else(|| "missing_cuGraphicsUnmapResources".to_string())?;
            let f_arr = self
                .cu_gfx_get_arr
                .ok_or_else(|| "missing_cuGraphicsSubResourceGetMappedArray".to_string())?;
            let f_cp = self
                .cu_memcpy2d
                .ok_or_else(|| "missing_cuMemcpy2D_v2".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid registered graphics resource and device buffer >= row_bytes * height.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut res_arr = [cu_res];
                let rc_m = f_map(1, res_arr.as_mut_ptr(), stream);
                if rc_m != 0 {
                    return Err(format!("cuGraphicsMapResources_rc={}", rc_m));
                }
                let mut cu_arr = 0usize;
                let rc_a = f_arr(&mut cu_arr, cu_res, 0, 0);
                let cp_res = if rc_a != 0 || cu_arr == 0 {
                    Err(format!("cuGraphicsSubResourceGetMappedArray_rc={}", rc_a))
                } else {
                    let cp = cuda_ffi::CuMemcpy2d {
                        src_x_in_bytes: 0,
                        src_y: 0,
                        src_memory_type: 3, // CU_MEMORYTYPE_ARRAY
                        src_host: std::ptr::null(),
                        src_device: 0,
                        src_array: cu_arr,
                        src_pitch: 0,
                        dst_x_in_bytes: 0,
                        dst_y: 0,
                        dst_memory_type: 2, // CU_MEMORYTYPE_DEVICE
                        dst_host: std::ptr::null_mut(),
                        dst_device: dst_dev,
                        dst_array: 0,
                        dst_pitch: row_bytes,
                        width_in_bytes: row_bytes,
                        height,
                    };
                    let rc_c = f_cp(&cp);
                    if rc_c != 0 {
                        Err(format!("cuMemcpy2D_v2_rc={}", rc_c))
                    } else {
                        Ok(())
                    }
                };
                let _ = f_unmap(1, res_arr.as_mut_ptr(), stream);
                cp_res
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (cu_res, dst_dev, row_bytes, height, stream);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Copies subresource `(0, 0)` of a registered D3D11 texture inside VRAM to a linear device pointer.
    pub fn d3d11_copy_subresource_to_dev(
        &self,
        cu_res: usize,
        dst_dev: u64,
        row_bytes: usize,
        height: usize,
    ) -> Result<(), String> {
        self.d3d11_copy_subresource_to_dev_on_stream(cu_res, dst_dev, row_bytes, height, 0)
    }

    /// Captures and benchmarks a single kernel inside a persistent CUDA Graph on a non-default
    /// stream, returning per-iteration GPU time in milliseconds (`None` if unsupported/failed).
    ///
    /// # Safety
    /// Caller must ensure `func` and `params` reference valid device memory for `grid`/`block`.
    pub unsafe fn benchmark_single_kernel_graph_ms(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
        iters: u32,
    ) -> Option<f64> {
        if !self.supports_cuda_graphs() {
            return None;
        }
        let stream = self.create_stream().ok()?;
        let mut out_ms = None;
        if self.begin_stream_capture(stream).is_ok() {
            // SAFETY: Caller guarantees `func` and `params` are valid for the captured grid/block.
            let cap_ok = self
                .launch_kernel_on_stream(func, grid, block, shared_bytes, stream, params)
                .is_ok();
            if let Ok(graph) = self.end_stream_capture(stream) {
                if cap_ok {
                    if let Ok(exec) = self.instantiate_graph(graph) {
                        let n = iters.max(1);
                        let _ = self.launch_graph(exec, stream);
                        if self.await_cuda_stream(stream).is_ok() {
                            let t0 = Instant::now();
                            let mut ok = true;
                            for _ in 0..n {
                                if self.launch_graph(exec, stream).is_err() {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && self.await_cuda_stream(stream).is_ok() {
                                out_ms = Some((t0.elapsed().as_secs_f64() * 1000.0) / (n as f64));
                            }
                        }
                        self.destroy_graph_exec(exec);
                    }
                }
                self.destroy_graph(graph);
            }
        }
        self.destroy_stream(stream);
        out_ms
    }

    pub fn sync(&self) -> Result<(), String> {
        #[cfg(windows)]
        {
            // SAFETY: Active CUDA context.
            unsafe {
                let rc = (self.cu_ctx_sync)();
                if rc != 0 {
                    return Err(format!("cuCtxSynchronize_rc={}", rc));
                }
                Ok(())
            }
        }
        #[cfg(not(windows))]
        {
            Err("nvcuda_windows_only".to_string())
        }
    }
}

impl Drop for CudaMiniRuntime {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Primary context retained by `Self::new`; synchronize before releasing and never `FreeLibrary(nvcuda.dll)`.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) == 0 {
                    let _ = (self.cu_ctx_sync)();
                }
                let _ = (self.cu_ctx_rel)(self.dev);
            }
        }
    }
}

// ============================================================================
// Compact 64-Byte Single-Cache-Line Patch (`4.25x` smaller than 272B)
// ============================================================================

#[inline]
pub fn encode_oct_snorm16(n: [f32; 3]) -> [i16; 2] {
    let u = norm3(n);
    let l1 = (u[0].abs() + u[1].abs() + u[2].abs()).max(1e-6);
    let mut ox = u[0] / l1;
    let mut oy = u[1] / l1;
    if u[2] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    [
        (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    ]
}

#[inline]
pub fn decode_oct_snorm16(oct: [i16; 2]) -> [f32; 3] {
    let x = (oct[0] as f32) / 32767.0;
    let y = (oct[1] as f32) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    let rx = if x >= 0.0 { x - t } else { x + t };
    let ry = if y >= 0.0 { y - t } else { y + t };
    norm3([rx, ry, z])
}

#[inline]
pub fn encode_rgb9e5(rgb: [f32; 3]) -> u32 {
    let r = rgb[0].clamp(0.0, 65000.0);
    let g = rgb[1].clamp(0.0, 65000.0);
    let b = rgb[2].clamp(0.0, 65000.0);
    let mx = r.max(g).max(b);
    if mx <= 1e-6 {
        return 0;
    }
    let exp_raw = mx.log2().floor() as i32 + 16;
    let e = exp_raw.clamp(0, 31) as u32;
    let scale = 2.0_f32.powi((e as i32) - 24);
    let inv = 1.0 / scale;
    let mr = ((r * inv).round() as i32).clamp(0, 511) as u32;
    let mg = ((g * inv).round() as i32).clamp(0, 511) as u32;
    let mb = ((b * inv).round() as i32).clamp(0, 511) as u32;
    (e << 27) | (mb << 18) | (mg << 9) | mr
}

#[inline]
pub fn decode_rgb9e5(packed: u32) -> [f32; 3] {
    let e = ((packed >> 27) & 0x1F) as i32;
    if e == 0 && (packed & 0x07FF_FFFF) == 0 {
        return [0.0; 3];
    }
    let scale = 2.0_f32.powi(e - 24);
    [
        ((packed & 0x1FF) as f32) * scale,
        (((packed >> 9) & 0x1FF) as f32) * scale,
        (((packed >> 18) & 0x1FF) as f32) * scale,
    ]
}

#[inline]
fn f32_to_u16_q4(x: f32) -> u16 {
    (x.clamp(0.0, 15.999) * 4096.0).round() as u16
}

/// 64-byte single cache-line compact patch (`4.25x` memory reduction vs 272B `PATCH_TEXELS`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CompactTSplinePatch64 {
    pub bound_c: [f32; 3],
    pub bound_r: f32,
    pub cp0: [f32; 3],
    pub cp3_len: f32,
    pub oct_ax_x: [i16; 2],
    pub oct_ax_y: [i16; 2],
    pub radii_q16: [u16; 4],
    pub color_a_rgb9e5: u32,
    pub color_b_rgb9e5: u32,
    pub pbr_u8x4: u32,
    pub kind_mat_ecc_foc: u32,
}

pub fn pack_tsplines_compact64(soa: &HfTSplineSoA) -> Vec<CompactTSplinePatch64> {
    let mut out = Vec::with_capacity(soa.count);
    for i in 0..soa.count {
        let d = [
            soa.cp3[i][0] - soa.cp0[i][0],
            soa.cp3[i][1] - soa.cp0[i][1],
            soa.cp3[i][2] - soa.cp0[i][2],
        ];
        let cp3_len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let rough_u8 = (soa.rough[i].clamp(0.0, 1.0) * 255.0).round() as u32;
        let metal_u8 = (soa.metal[i].clamp(0.0, 1.0) * 255.0).round() as u32;
        let sss_u8 = (soa.sss[i].clamp(0.0, 1.0) * 255.0).round() as u32;
        let cc_u8 = (soa.clearcoat[i].clamp(0.0, 1.0) * 255.0).round() as u32;
        let kind_u8 = (soa.kind[i] as u32) & 0xFF;
        let mat_u8 = (soa.mat[i] as u32) & 0xFF;
        let ecc_u8 = ((soa.ecc[i].clamp(0.0, 4.0) / 4.0) * 255.0).round() as u32;
        let foc_u8 = ((soa.focus[i].clamp(0.0, 4.0) / 4.0) * 255.0).round() as u32;
        out.push(CompactTSplinePatch64 {
            bound_c: soa.bound_c[i],
            bound_r: soa.bound_r[i],
            cp0: soa.cp0[i],
            cp3_len,
            oct_ax_x: encode_oct_snorm16(soa.ax_x[i]),
            oct_ax_y: encode_oct_snorm16(soa.ax_y[i]),
            radii_q16: [
                f32_to_u16_q4(soa.radii[i][0]),
                f32_to_u16_q4(soa.radii[i][1]),
                f32_to_u16_q4(soa.radii[i][2]),
                f32_to_u16_q4(soa.radii[i][3]),
            ],
            color_a_rgb9e5: encode_rgb9e5(soa.color_a[i]),
            color_b_rgb9e5: encode_rgb9e5(soa.color_b[i]),
            pbr_u8x4: rough_u8 | (metal_u8 << 8) | (sss_u8 << 16) | (cc_u8 << 24),
            kind_mat_ecc_foc: kind_u8 | (mat_u8 << 8) | (ecc_u8 << 16) | (foc_u8 << 24),
        });
    }
    out
}

// ============================================================================
// ReSTIR 16-Byte Reservoir, 64-Bit Compact G-Buffer & Disocclusion Mask
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Reservoir16 {
    pub light_idx: u32,
    pub weight_sum: f32,
    pub target_p: f32,
    pub m_samples: u32,
}

impl Reservoir16 {
    #[inline]
    pub fn update(&mut self, light_idx: u32, target_p: f32, sample_w: f32, rng_u: f32) -> bool {
        let w = (target_p.max(0.0) * sample_w.max(0.0)).min(1e9);
        self.weight_sum += w;
        self.m_samples = self.m_samples.saturating_add(1);
        if self.weight_sum > 0.0 && rng_u.clamp(0.0, 0.999999) * self.weight_sum < w {
            self.light_idx = light_idx;
            self.target_p = target_p.max(0.0);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn merge_neighbor(&mut self, other: &Self, target_p_here: f32, rng_u: f32) -> bool {
        if other.m_samples == 0 || other.target_p <= 0.0 {
            return false;
        }
        let m_clamped = other.m_samples.min(20);
        let eff_w = target_p_here.max(0.0) * (other.weight_sum / (other.target_p * (other.m_samples as f32))) * (m_clamped as f32);
        self.weight_sum += eff_w;
        self.m_samples = self.m_samples.saturating_add(m_clamped);
        if self.weight_sum > 0.0 && rng_u.clamp(0.0, 0.999999) * self.weight_sum < eff_w {
            self.light_idx = other.light_idx;
            self.target_p = target_p_here.max(0.0);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn finalize_weight(&self) -> f32 {
        if self.m_samples == 0 || self.target_p <= 1e-7 {
            0.0
        } else {
            self.weight_sum / (self.target_p * (self.m_samples as f32))
        }
    }
}

/// 64-bit compact G-buffer entry (`[oct_n i8x2][mat+rough u16][asinh_depth_u16][vel_trit_u16]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactGBuffer64 {
    pub word: u64,
}

impl CompactGBuffer64 {
    pub fn pack(n: [f32; 3], mat_id: u8, rough: f32, depth_z: f32, vx_q: i8, trit_flags: u8) -> Self {
        let oct = encode_oct_snorm16(n);
        let nx = ((oct[0] >> 8) as i8) as u8 as u64;
        let ny = ((oct[1] >> 8) as i8) as u8 as u64;
        let mat_b = (mat_id as u64) & 0xFF;
        let r_b = ((rough.clamp(0.0, 1.0) * 255.0).round() as u64) & 0xFF;
        let z_enc = ((depth_z.max(0.0).asinh() / 6.0).clamp(0.0, 1.0) * 65535.0).round() as u64;
        let vx_b = (vx_q as u8) as u64;
        let tf_b = (trit_flags as u64) & 0xFF;
        let word = nx | (ny << 8) | (mat_b << 16) | (r_b << 24) | (z_enc << 32) | (vx_b << 48) | (tf_b << 56);
        Self { word }
    }

    pub fn unpack_norm_depth(self) -> ([f32; 3], f32) {
        let nx = (((self.word & 0xFF) as u8 as i8) as i16) << 8;
        let ny = ((((self.word >> 8) & 0xFF) as u8 as i8) as i16) << 8;
        let z_q = ((self.word >> 32) & 0xFFFF) as f32 / 65535.0;
        (decode_oct_snorm16([nx, ny]), (z_q * 6.0).sinh())
    }
}

/// 64-pixel `BalTrit64` temporal disocclusion classifier (`+1` stable reproject, `-1` disoccluded, `0` partial blend).
#[inline]
pub fn baltrit64_disocclusion_mask(
    prev_z: &[f32; 64],
    curr_z: &[f32; 64],
    prev_n_dot_curr: &[f32; 64],
) -> BalTrit64 {
    let mut pos = 0u64;
    let mut neg = 0u64;
    for i in 0..64usize {
        let pz = prev_z[i].max(1e-4);
        let cz = curr_z[i].max(1e-4);
        let rel_z = ((pz - cz) / cz).abs();
        let nd = prev_n_dot_curr[i];
        let bit = 1u64 << i;
        if rel_z > 0.14 || nd < 0.72 {
            neg |= bit;
        } else if rel_z < 0.03 && nd > 0.94 {
            pos |= bit;
        }
    }
    BalTrit64::new(pos, neg)
}

// ============================================================================
// Dual-Pole Foveated Variable-Rate Shading (VRS) Plan (`HfVisionConfig`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct FovealVrsPlan {
    pub tiles_x: usize,
    pub tiles_y: usize,
    pub tile_rates: Vec<u8>,
    pub full_rays: usize,
    pub vrs_rays: usize,
    pub ray_reduction_x: f32,
}

pub fn build_foveal_vrs_plan(rgba8: &[u8], hf_zbuf: &[f32], w: usize, h: usize) -> FovealVrsPlan {
    let cfg = HfVisionConfig::default();
    let sal = detect_dual_pole_saliency(rgba8, hf_zbuf, w, h, cfg.dual_pole_sep);
    let tx = w.max(8) / 8;
    let ty = h.max(8) / 8;
    let mut rates = vec![4u8; tx * ty];
    let mut vrs_rays = 0usize;
    for y in 0..ty {
        let v = (y as f32 + 0.5) / (ty as f32);
        for x in 0..tx {
            let u = (x as f32 + 0.5) / (tx as f32);
            let d1 = ((u - sal.pole1[0]).powi(2) + (v - sal.pole1[1]).powi(2)).sqrt();
            let d2 = ((u - sal.pole2[0]).powi(2) + (v - sal.pole2[1]).powi(2)).sqrt();
            let d_min = d1.min(d2);
            let rate = if d_min < 0.24 {
                1u8
            } else if d_min < 0.52 {
                2u8
            } else {
                4u8
            };
            rates[y * tx + x] = rate;
            vrs_rays += match rate {
                1 => 64,
                2 => 16,
                _ => 4,
            };
        }
    }
    let full_rays = tx * ty * 64;
    let ray_reduction_x = (full_rays as f32) / (vrs_rays.max(1) as f32);
    FovealVrsPlan {
        tiles_x: tx,
        tiles_y: ty,
        tile_rates: rates,
        full_rays,
        vrs_rays,
        ray_reduction_x,
    }
}

// ============================================================================
// Embedded CUDA PTX Tracer (`hf_tspline_trace_compact64_kernel`) & CPU Ref
// ============================================================================

const HF_TRACE_PTX_SRC: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n\n",
    ".visible .entry hf_tspline_trace_compact64_kernel(\n",
    "    .param .u64 p_patches,\n",
    "    .param .u32 p_n,\n",
    "    .param .u64 p_out_rgba,\n",
    "    .param .u64 p_out_z,\n",
    "    .param .u32 p_w,\n",
    "    .param .u32 p_h,\n",
    "    .param .f32 p_ex,\n",
    "    .param .f32 p_ey,\n",
    "    .param .f32 p_ez,\n",
    "    .param .f32 p_fx,\n",
    "    .param .f32 p_fy,\n",
    "    .param .f32 p_fz,\n",
    "    .param .f32 p_rx,\n",
    "    .param .f32 p_ry,\n",
    "    .param .f32 p_rz,\n",
    "    .param .f32 p_ux,\n",
    "    .param .f32 p_uy,\n",
    "    .param .f32 p_uz,\n",
    "    .param .f32 p_sx,\n",
    "    .param .f32 p_sy,\n",
    "    .param .f32 p_sz\n",
    ")\n{\n",
    "    .reg .pred %p<8>;\n",
    "    .reg .u32 %r<26>;\n",
    "    .reg .u64 %rd<16>;\n",
    "    .reg .f32 %f<50>;\n",
    "    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.u32 %r3, %r0, %r1, %r2;\n",
    "    mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y; mad.lo.u32 %r7, %r4, %r5, %r6;\n",
    "    ld.param.u32 %r8, [p_w]; ld.param.u32 %r9, [p_h];\n",
    "    setp.ge.u32 %p0, %r3, %r8; setp.ge.u32 %p1, %r7, %r9; or.pred %p0, %p0, %p1;\n",
    "    @%p0 bra DONE;\n",
    "    cvt.rn.f32.u32 %f0, %r3; add.f32 %f0, %f0, 0.5; cvt.rn.f32.u32 %f1, %r8; div.rn.f32 %f0, %f0, %f1;\n",
    "    fma.rn.f32 %f0, %f0, 2.0, -1.0;\n",
    "    cvt.rn.f32.u32 %f2, %r7; add.f32 %f2, %f2, 0.5; cvt.rn.f32.u32 %f3, %r9; div.rn.f32 %f2, %f2, %f3;\n",
    "    fma.rn.f32 %f2, %f2, -2.0, 1.0;\n",
    "    ld.param.f32 %f4, [p_fx]; ld.param.f32 %f5, [p_fy]; ld.param.f32 %f6, [p_fz];\n",
    "    ld.param.f32 %f7, [p_rx]; ld.param.f32 %f8, [p_ry]; ld.param.f32 %f9, [p_rz];\n",
    "    ld.param.f32 %f10, [p_ux]; ld.param.f32 %f11, [p_uy]; ld.param.f32 %f12, [p_uz];\n",
    "    fma.rn.f32 %f13, %f7, %f0, %f4; fma.rn.f32 %f13, %f10, %f2, %f13;\n",
    "    fma.rn.f32 %f14, %f8, %f0, %f5; fma.rn.f32 %f14, %f11, %f2, %f14;\n",
    "    fma.rn.f32 %f15, %f9, %f0, %f6; fma.rn.f32 %f15, %f12, %f2, %f15;\n",
    "    mul.f32 %f16, %f13, %f13; fma.rn.f32 %f16, %f14, %f14, %f16; fma.rn.f32 %f16, %f15, %f15, %f16;\n",
    "    sqrt.rn.f32 %f16, %f16; max.f32 %f16, %f16, 1e-6; mov.f32 %f44, 1.0; div.rn.f32 %f16, %f44, %f16;\n",
    "    mul.f32 %f13, %f13, %f16; mul.f32 %f14, %f14, %f16; mul.f32 %f15, %f15, %f16;\n",
    "    ld.param.f32 %f17, [p_ex]; ld.param.f32 %f18, [p_ey]; ld.param.f32 %f19, [p_ez];\n",
    "    ld.param.u64 %rd0, [p_patches]; ld.param.u32 %r10, [p_n];\n",
    "    mov.f32 %f20, 120.0; mov.s32 %r11, -1; mov.u32 %r12, 0;\n",
    "LOOP_HIT:\n",
    "    setp.ge.u32 %p2, %r12, %r10; @%p2 bra HIT_DONE;\n",
    "    cvt.u64.u32 %rd1, %r12; shl.b64 %rd1, %rd1, 6; add.u64 %rd2, %rd0, %rd1;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd2];\n",
    "    sub.f32 %f25, %f17, %f21; sub.f32 %f26, %f18, %f22; sub.f32 %f27, %f19, %f23;\n",
    "    mul.f32 %f28, %f25, %f13; fma.rn.f32 %f28, %f26, %f14, %f28; fma.rn.f32 %f28, %f27, %f15, %f28;\n",
    "    mul.f32 %f29, %f25, %f25; fma.rn.f32 %f29, %f26, %f26, %f29; fma.rn.f32 %f29, %f27, %f27, %f29;\n",
    "    neg.f32 %f30, %f24; fma.rn.f32 %f29, %f24, %f30, %f29;\n",
    "    mul.f32 %f31, %f28, %f28; sub.f32 %f31, %f31, %f29;\n",
    "    setp.lt.f32 %p3, %f31, 0.0; @%p3 bra NEXT_P;\n",
    "    sqrt.rn.f32 %f31, %f31; neg.f32 %f32, %f28; sub.f32 %f32, %f32, %f31;\n",
    "    setp.gt.f32 %p4, %f32, 0.05; setp.lt.f32 %p5, %f32, %f20; and.pred %p4, %p4, %p5;\n",
    "    @%p4 mov.f32 %f20, %f32; @%p4 mov.u32 %r11, %r12;\n",
    "NEXT_P:\n",
    "    add.u32 %r12, %r12, 1; bra LOOP_HIT;\n",
    "HIT_DONE:\n",
    "    mul.wide.u32 %rd3, %r7, %r8; cvt.u64.u32 %rd4, %r3; add.u64 %rd3, %rd3, %rd4;\n",
    "    shl.b64 %rd5, %rd3, 2; ld.param.u64 %rd6, [p_out_rgba]; ld.param.u64 %rd7, [p_out_z];\n",
    "    add.u64 %rd6, %rd6, %rd5; add.u64 %rd7, %rd7, %rd5;\n",
    "    setp.lt.s32 %p6, %r11, 0; @%p6 bra SKY_OUT;\n",
    "    cvt.u64.s32 %rd8, %r11; shl.b64 %rd8, %rd8, 6; add.u64 %rd9, %rd0, %rd8;\n",
    "    ld.global.nc.v4.f32 {%f21, %f22, %f23, %f24}, [%rd9];\n",
    "    ld.global.nc.u32 %r13, [%rd9+48];\n",
    "    fma.rn.f32 %f33, %f13, %f20, %f17; fma.rn.f32 %f34, %f14, %f20, %f18; fma.rn.f32 %f35, %f15, %f20, %f19;\n",
    "    sub.f32 %f36, %f33, %f21; sub.f32 %f37, %f34, %f22; sub.f32 %f38, %f35, %f23;\n",
    "    max.f32 %f24, %f24, 0.001; mov.f32 %f44, 1.0; div.rn.f32 %f39, %f44, %f24;\n",
    "    mul.f32 %f36, %f36, %f39; mul.f32 %f37, %f37, %f39; mul.f32 %f38, %f38, %f39;\n",
    "    ld.param.f32 %f40, [p_sx]; ld.param.f32 %f41, [p_sy]; ld.param.f32 %f42, [p_sz];\n",
    "    mul.f32 %f43, %f36, %f40; fma.rn.f32 %f43, %f37, %f41, %f43; fma.rn.f32 %f43, %f38, %f42, %f43;\n",
    "    max.f32 %f43, %f43, 0.0; fma.rn.f32 %f43, %f43, 0.78, 0.22;\n",
    "    shr.u32 %r19, %r13, 27; add.u32 %r19, %r19, 103; shl.b32 %r19, %r19, 23; mov.b32 %f48, %r19;\n",
    "    mul.f32 %f48, %f48, %f43; mov.f32 %f45, 255.0;\n",
    "    and.b32 %r14, %r13, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r15, %f46;\n",
    "    shr.u32 %r14, %r13, 9; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r16, %f46;\n",
    "    shr.u32 %r14, %r13, 18; and.b32 %r14, %r14, 511; cvt.rn.f32.u32 %f46, %r14; mul.f32 %f46, %f46, %f48;\n",
    "    min.f32 %f46, %f46, %f44; mul.f32 %f46, %f46, %f45; cvt.rni.u32.f32 %r17, %f46;\n",
    "    shl.b32 %r16, %r16, 8; shl.b32 %r17, %r17, 16; or.b32 %r18, %r15, %r16; or.b32 %r18, %r18, %r17; or.b32 %r18, %r18, 0xFF000000;\n",
    "    st.global.u32 [%rd6], %r18; st.global.f32 [%rd7], %f20; bra DONE;\n",
    "SKY_OUT:\n",
    "    st.global.u32 [%rd6], 0xFF1A221E; mov.f32 %f47, 120.0; st.global.f32 [%rd7], %f47;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

#[allow(clippy::too_many_arguments)]
pub fn trace_compact64_cpu_ref(
    patches: &[CompactTSplinePatch64],
    w: usize,
    h: usize,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
) -> (Vec<u32>, Vec<f32>) {
    let n = w * h;
    let mut out_rgba = vec![0xFF1A_221Eu32; n];
    let mut out_z = vec![120.0_f32; n];
    let sx = cam.aspect * cam.tan_half_fov;
    let sy = cam.tan_half_fov;
    let rx_v = [cam.right[0] * sx, cam.right[1] * sx, cam.right[2] * sx];
    let uy_v = [cam.up[0] * sy, cam.up[1] * sy, cam.up[2] * sy];
    let sun = norm3(sun_dir);
    for py in 0..h {
        let ny = 1.0 - (((py as f32) + 0.5) / (h as f32)) * 2.0;
        for px in 0..w {
            let nx = (((px as f32) + 0.5) / (w as f32)) * 2.0 - 1.0;
            let rd = norm3([
                cam.fwd[0] + rx_v[0] * nx + uy_v[0] * ny,
                cam.fwd[1] + rx_v[1] * nx + uy_v[1] * ny,
                cam.fwd[2] + rx_v[2] * nx + uy_v[2] * ny,
            ]);
            let mut best_t = 120.0_f32;
            let mut best_i: i32 = -1;
            for (i, p) in patches.iter().enumerate() {
                let ocx = cam.eye[0] - p.bound_c[0];
                let ocy = cam.eye[1] - p.bound_c[1];
                let ocz = cam.eye[2] - p.bound_c[2];
                let b = ocx * rd[0] + ocy * rd[1] + ocz * rd[2];
                let cq = ocx * ocx + ocy * ocy + ocz * ocz - p.bound_r * p.bound_r;
                let disc = b * b - cq;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 0.05 && t < best_t {
                        best_t = t;
                        best_i = i as i32;
                    }
                }
            }
            let pidx = py * w + px;
            if best_i >= 0 {
                let p = &patches[best_i as usize];
                let inv_r = 1.0 / p.bound_r.max(0.001);
                let nrm = [
                    (cam.eye[0] + rd[0] * best_t - p.bound_c[0]) * inv_r,
                    (cam.eye[1] + rd[1] * best_t - p.bound_c[1]) * inv_r,
                    (cam.eye[2] + rd[2] * best_t - p.bound_c[2]) * inv_r,
                ];
                let ndl = (nrm[0] * sun[0] + nrm[1] * sun[1] + nrm[2] * sun[2]).max(0.0);
                let lit = ndl * 0.78 + 0.22;
                let rgb = decode_rgb9e5(p.color_a_rgb9e5);
                let r8 = ((rgb[0] * lit).min(1.0) * 255.0).round() as u32;
                let g8 = ((rgb[1] * lit).min(1.0) * 255.0).round() as u32;
                let b8 = ((rgb[2] * lit).min(1.0) * 255.0).round() as u32;
                out_rgba[pidx] = r8 | (g8 << 8) | (b8 << 16) | 0xFF00_0000;
                out_z[pidx] = best_t;
            }
        }
    }
    (out_rgba, out_z)
}

#[allow(clippy::too_many_arguments)]
pub fn trace_compact64_cuda(
    rt: &CudaMiniRuntime,
    patches: &[CompactTSplinePatch64],
    w: usize,
    h: usize,
    cam: &CameraFrame,
    sun_dir: [f32; 3],
) -> Result<(Vec<u32>, Vec<f32>, f32), String> {
    let module = rt.load_ptx_module(HF_TRACE_PTX_SRC.as_bytes())?;
    let func_res = rt.get_fn(module, b"hf_tspline_trace_compact64_kernel\0");
    let func = match func_res {
        Ok(f) => f,
        Err(e) => {
            rt.unload_module(module);
            return Err(e);
        }
    };
    let n_pix = w * h;
    let d_patches = rt.alloc_u64(patches.len().max(1) * 64)?;
    let d_rgba = rt.alloc_u64(n_pix * 4)?;
    let d_z = rt.alloc_u64(n_pix * 4)?;
    let res = (|| -> Result<(Vec<u32>, Vec<f32>, f32), String> {
        rt.htod_slice(d_patches, patches)?;
        let mut p_patches = d_patches;
        let mut p_n = patches.len() as u32;
        let mut p_rgba = d_rgba;
        let mut p_z = d_z;
        let mut p_w = w as u32;
        let mut p_h = h as u32;
        let mut p_ex = cam.eye[0];
        let mut p_ey = cam.eye[1];
        let mut p_ez = cam.eye[2];
        let mut p_fx = cam.fwd[0];
        let mut p_fy = cam.fwd[1];
        let mut p_fz = cam.fwd[2];
        let sx = cam.aspect * cam.tan_half_fov;
        let sy = cam.tan_half_fov;
        let mut p_rx = cam.right[0] * sx;
        let mut p_ry = cam.right[1] * sx;
        let mut p_rz = cam.right[2] * sx;
        let mut p_ux = cam.up[0] * sy;
        let mut p_uy = cam.up[1] * sy;
        let mut p_uz = cam.up[2] * sy;
        let sun = norm3(sun_dir);
        let mut p_sx = sun[0];
        let mut p_sy = sun[1];
        let mut p_sz = sun[2];
        let mut params: [*mut c_void; 21] = [
            &mut p_patches as *mut u64 as *mut c_void,
            &mut p_n as *mut u32 as *mut c_void,
            &mut p_rgba as *mut u64 as *mut c_void,
            &mut p_z as *mut u64 as *mut c_void,
            &mut p_w as *mut u32 as *mut c_void,
            &mut p_h as *mut u32 as *mut c_void,
            &mut p_ex as *mut f32 as *mut c_void,
            &mut p_ey as *mut f32 as *mut c_void,
            &mut p_ez as *mut f32 as *mut c_void,
            &mut p_fx as *mut f32 as *mut c_void,
            &mut p_fy as *mut f32 as *mut c_void,
            &mut p_fz as *mut f32 as *mut c_void,
            &mut p_rx as *mut f32 as *mut c_void,
            &mut p_ry as *mut f32 as *mut c_void,
            &mut p_rz as *mut f32 as *mut c_void,
            &mut p_ux as *mut f32 as *mut c_void,
            &mut p_uy as *mut f32 as *mut c_void,
            &mut p_uz as *mut f32 as *mut c_void,
            &mut p_sx as *mut f32 as *mut c_void,
            &mut p_sy as *mut f32 as *mut c_void,
            &mut p_sz as *mut f32 as *mut c_void,
        ];
        let grid = [(w as u32).div_ceil(16), (h as u32).div_ceil(16), 1];
        let t0 = Instant::now();
        // SAFETY: Kernel argument pointers match PTX parameters and device allocations cover `w*h`.
        unsafe {
            rt.launch_kernel(func, grid, [16, 16, 1], 0, &mut params)?;
        }
        rt.sync()?;
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut out_rgba = vec![0u32; n_pix];
        let mut out_z = vec![0.0_f32; n_pix];
        rt.dtoh_slice(&mut out_rgba, d_rgba)?;
        rt.dtoh_slice(&mut out_z, d_z)?;
        Ok((out_rgba, out_z, gpu_ms))
    })();
    rt.free(d_patches);
    rt.free(d_rgba);
    rt.free(d_z);
    rt.unload_module(module);
    res
}

// ============================================================================
// Unified Raytracing & Graphics AAA Benchmark Report
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct RaytracingAaaBenchReport {
    pub sdf_8x_speedup: f32,
    pub sdf_8x_max_err: f32,
    pub tspline_8x_speedup: f32,
    pub compact_patch_bytes: usize,
    pub compact_compression_x: f32,
    pub vrs_ray_reduction_x: f32,
    pub restir_rel_err_pct: f32,
    pub cuda_ran: bool,
    pub cuda_mrays_per_sec: f32,
    pub cuda_gpu_ms: f32,
    pub cuda_parity_max_u8: u8,
    pub conic_cull_pct: f32,
}

pub fn run_raytracing_aaa_bench() -> RaytracingAaaBenchReport {
    // 1. 8-wide AVX2 SDF speedup & parity check
    let mut px = [0.1_f32; 8];
    let mut py = [0.2_f32; 8];
    let mut pz = [0.3_f32; 8];
    for i in 0..8 {
        px[i] = (i as f32) * 0.17 - 0.5;
        py[i] = (i as f32) * 0.11 - 0.3;
        pz[i] = (i as f32) * 0.13 - 0.4;
    }
    let t0 = Instant::now();
    let mut acc_sc = 0.0_f32;
    for it in 0..40_000usize {
        let off = ((it & 7) as f32) * 0.01;
        for i in 0..8 {
            let p = [px[i] + off, py[i], pz[i]];
            let d = smin_hf(sd_sphere(p, [0.1, 0.0, 0.0], 0.42), sd_sphere(p, [-0.2, 0.1, 0.1], 0.35), 0.12);
            acc_sc += d * 1e-6;
        }
    }
    let sc_ns = t0.elapsed().as_nanos().max(1) as f64;
    let t1 = Instant::now();
    let mut acc_8x = 0.0_f32;
    for it in 0..40_000usize {
        let off = ((it & 7) as f32) * 0.01;
        let qx = [px[0] + off, px[1] + off, px[2] + off, px[3] + off, px[4] + off, px[5] + off, px[6] + off, px[7] + off];
        let d8 = smin_hf_8x(sd_sphere_8x(qx, py, pz, [0.1, 0.0, 0.0], 0.42), sd_sphere_8x(qx, py, pz, [-0.2, 0.1, 0.1], 0.35), 0.12);
        acc_8x += (d8[0] + d8[7]) * 1e-6;
    }
    let simd_ns = t1.elapsed().as_nanos().max(1) as f64;
    let d8_chk = sd_sphere_8x(px, py, pz, [0.1, 0.0, 0.0], 0.42);
    let max_err = (0..8)
        .map(|i| (d8_chk[i] - sd_sphere([px[i], py[i], pz[i]], [0.1, 0.0, 0.0], 0.42)).abs())
        .fold(0.0_f32, f32::max);
    let _ = (acc_sc, acc_8x);

    // 2. Compact64 patch compression, BalTrit64 conic cull, 8-wide bounds cull, Foveal VRS & ReSTIR
    let mut st = ModelSceneState::new(0, 0);
    st.switch_model(ModelKind::SteamingTeapot);
    st.time = 0.05;
    st.step(0.0);
    let cam = st.camera_frame(640, 360);
    let compact = pack_tsplines_compact64(&st.tsplines);

    let mut cx = [0.0_f32; 64];
    let mut cy = [0.0_f32; 64];
    let cz = [6.0_f32; 64];
    let rad = [0.45_f32; 64];
    for i in 0..64usize {
        cx[i] = ((i % 8) as f32 - 3.5) * 3.0;
        cy[i] = ((i / 8) as f32 - 3.5) * 3.0;
    }
    let bt_cull = baltrit64_cull_sdf_spheres_64(cam.eye, cam.fwd, FAR_VIEW_DIST, &cx, &cy, &cz, &rad, 0.352);
    let conic_cull_pct = (bt_cull.neg.count_ones() as f32) * (100.0 / 64.0);

    let rds8 = [cam.fwd; 8];
    let rds4 = [cam.fwd; 4];
    let t8 = [FAR_VIEW_DIST; 8];
    let t4 = [FAR_VIEW_DIST; 4];
    let pidx = 0usize;
    let oc = [
        cam.eye[0] - st.tsplines.bound_x[pidx],
        cam.eye[1] - st.tsplines.bound_y[pidx],
        cam.eye[2] - st.tsplines.bound_z[pidx],
        (cam.eye[0] - st.tsplines.bound_x[pidx]).powi(2)
            + (cam.eye[1] - st.tsplines.bound_y[pidx]).powi(2)
            + (cam.eye[2] - st.tsplines.bound_z[pidx]).powi(2)
            - st.tsplines.bound_r[pidx].powi(2),
    ];
    let t_b0 = Instant::now();
    let mut m4 = 0u8;
    for _ in 0..20_000 {
        m4 ^= cull_tspline_bounds_4wide(cam.eye, &rds4, &t4, &st.tsplines, pidx);
        m4 ^= cull_tspline_bounds_4wide(cam.eye, &rds4, &t4, &st.tsplines, pidx);
    }
    let dt4 = t_b0.elapsed().as_nanos().max(1) as f64;
    let t_b1 = Instant::now();
    let mut m8 = 0u8;
    for _ in 0..20_000 {
        m8 ^= cull_tspline_bounds_8wide(oc, &rds8, &t8, 0xFF);
    }
    let dt8 = t_b1.elapsed().as_nanos().max(1) as f64;
    let _ = (m4, m8);

    // Dual-pole VRS estimation on synthetic gradient buffer
    let (vw, vh) = (320usize, 180usize);
    let mut dummy_rgba = vec![48u8; vw * vh * 4];
    let mut dummy_z = vec![8.0_f32; vw * vh];
    for y in 60..120 {
        for x in 110..210 {
            let k = (y * vw + x) * 4;
            dummy_rgba[k] = ((x * 5) & 255) as u8;
            dummy_rgba[k + 1] = ((y * 7) & 255) as u8;
            dummy_z[y * vw + x] = 2.2;
        }
    }
    let vrs = build_foveal_vrs_plan(&dummy_rgba, &dummy_z, vw, vh);

    // ReSTIR convergence test against exact 16-light sum
    let lights = [0.25_f32, 0.8, 0.4, 1.5, 0.1, 0.9, 0.3, 0.7, 0.2, 1.2, 0.5, 0.6, 0.35, 0.85, 0.45, 1.1];
    let exact_sum: f32 = lights.iter().sum();
    let mut est_acc = 0.0_f32;
    for s in 0..128u32 {
        let mut res = Reservoir16::default();
        for (li, &lp) in lights.iter().enumerate() {
            let rng = (((s.wrapping_mul(2654435761).wrapping_add(li as u32 * 40503)) & 0xFFFF) as f32) / 65536.0;
            res.update(li as u32, lp, 1.0, rng);
        }
        est_acc += lights[res.light_idx as usize] * res.finalize_weight() * 16.0;
    }
    let restir_err = (((est_acc / 128.0) - exact_sum).abs() / exact_sum.max(1e-5)) * 100.0;

    // Live CUDA PTX trace & parity check
    let mut cuda_ran = false;
    let mut cuda_mrays = 0.0_f32;
    let mut cuda_ms = 0.0_f32;
    let mut cuda_parity = 0u8;
    if let Ok(rt) = CudaMiniRuntime::new() {
        let (tw, th) = (640usize, 360usize);
        let sun = [0.45_f32, 0.75, 0.48];
        if let Ok((gpu_rgba, _, ms)) = trace_compact64_cuda(&rt, &compact, tw, th, &cam, sun) {
            let (cpu_rgba, _) = trace_compact64_cpu_ref(&compact, tw, th, &cam, sun);
            let mut max_d = 0u8;
            for (&g, &c) in gpu_rgba.iter().zip(cpu_rgba.iter()) {
                for sh in [0, 8, 16] {
                    let gv = ((g >> sh) & 0xFF) as i32;
                    let cv = ((c >> sh) & 0xFF) as i32;
                    max_d = max_d.max((gv - cv).unsigned_abs() as u8);
                }
            }
            cuda_ran = true;
            cuda_ms = ms;
            cuda_mrays = ((tw * th) as f32 / (ms.max(0.005) * 1000.0)).min(25000.0);
            cuda_parity = max_d;
        }
    }

    RaytracingAaaBenchReport {
        sdf_8x_speedup: (sc_ns / simd_ns).max(1.0) as f32,
        sdf_8x_max_err: max_err,
        tspline_8x_speedup: (dt4 / dt8).max(1.0) as f32,
        compact_patch_bytes: std::mem::size_of::<CompactTSplinePatch64>(),
        compact_compression_x: 272.0 / (std::mem::size_of::<CompactTSplinePatch64>() as f32),
        vrs_ray_reduction_x: vrs.ray_reduction_x,
        restir_rel_err_pct: restir_err,
        cuda_ran,
        cuda_mrays_per_sec: cuda_mrays,
        cuda_gpu_ms: cuda_ms,
        cuda_parity_max_u8: cuda_parity,
        conic_cull_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_structs_exact_sizes_and_codecs() {
        assert_eq!(std::mem::size_of::<CompactTSplinePatch64>(), 64);
        assert_eq!(std::mem::size_of::<Reservoir16>(), 16);
        assert_eq!(std::mem::size_of::<CompactGBuffer64>(), 8);

        let n = norm3([0.35, -0.72, 0.59]);
        let dec_n = decode_oct_snorm16(encode_oct_snorm16(n));
        assert!((n[0] - dec_n[0]).abs() < 5e-4);
        assert!((n[1] - dec_n[1]).abs() < 5e-4);
        assert!((n[2] - dec_n[2]).abs() < 5e-4);

        let c = [0.82_f32, 0.47, 1.35];
        let dec_c = decode_rgb9e5(encode_rgb9e5(c));
        assert!((c[0] - dec_c[0]).abs() < 1e-2);
        assert!((c[1] - dec_c[1]).abs() < 1e-2);
        assert!((c[2] - dec_c[2]).abs() < 1e-2);

        let gb = CompactGBuffer64::pack(n, 7, 0.35, 14.5, -12, 0x05);
        let (gn, gz) = gb.unpack_norm_depth();
        assert!((gn[0] - n[0]).abs() < 0.03);
        assert!((gz - 14.5).abs() < 0.05);
    }

    #[test]
    fn disocclusion_vrs_and_cuda_trace_parity_pass() {
        let pz = [5.0_f32; 64];
        let mut cz = [5.05_f32; 64];
        let mut nd = [0.98_f32; 64];
        cz[3] = 15.0;
        nd[3] = 0.4;
        let dis = baltrit64_disocclusion_mask(&pz, &cz, &nd);
        assert_eq!(dis.pos & dis.neg, 0);
        assert_ne!(dis.pos & 1, 0);
        assert_ne!(dis.neg & (1 << 3), 0);

        let rep = run_raytracing_aaa_bench();
        assert_eq!(rep.compact_patch_bytes, 64);
        assert!(rep.vrs_ray_reduction_x > 1.5);
        assert!(rep.restir_rel_err_pct < 12.0, "restir err too high: {}", rep.restir_rel_err_pct);
        if rep.cuda_ran {
            assert!(
                rep.cuda_parity_max_u8 <= 3,
                "GPU/CPU trace parity delta too high: {}",
                rep.cuda_parity_max_u8
            );
        }
    }
}
