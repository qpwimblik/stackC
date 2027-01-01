//! GPU Full-Trace CUDA PTX Engine, 64-Byte Cache-Line Patches (`CompactTSplinePatch64`),
//! Dual-Pole Foveated VRS, ReSTIR 16-Byte Reservoirs & 64-Bit Compact G-Buffer.
//!
//! Pure Rust `std` + dynamic `nvcuda.dll` FFI only. Zero external crates, zero `.unwrap()` outside tests.

use std::ffi::c_void;
use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::norm3;
use crate::hf_tspline_core::HfTSplineSoA;
use crate::hf_vision::{detect_dual_pole_saliency, HfVisionConfig};

// ============================================================================
// Reusable Minimal Dynamic `nvcuda.dll` Runtime (Zero Duplicated FFI)
// ============================================================================

#[cfg(windows)]
mod cuda_ffi {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryExA(lpLibFileName: *const u8, hFile: *mut c_void, dwFlags: u32) -> isize;
        pub fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }
    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    pub static NVCUDA_LIB: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
    pub static CUDA_CTX_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    pub static CUDA_CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub type CuInitFn = unsafe extern "system" fn(u32) -> i32;
    pub type CuDriverGetVersionFn = unsafe extern "system" fn(*mut i32) -> i32;
    pub type CuDeviceGetCountFn = unsafe extern "system" fn(*mut i32) -> i32;
    pub type CuDeviceGetFn = unsafe extern "system" fn(*mut i32, i32) -> i32;
    pub type CuDeviceTotalMemFn = unsafe extern "system" fn(*mut usize, i32) -> i32;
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
    pub type CuGraphicsGlRegisterImageFn =
        unsafe extern "system" fn(*mut usize, u32, u32, u32) -> i32;
    pub type CuGraphicsGlRegisterBufferFn =
        unsafe extern "system" fn(*mut usize, u32, u32) -> i32;
    pub type CuTexObjectCreateFn =
        unsafe extern "system" fn(*mut u64, *const c_void, *const c_void, *const c_void) -> i32;
    pub type CuTexObjectDestroyFn = unsafe extern "system" fn(u64) -> i32;
    pub type CuGraphicsUnregisterResourceFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuGraphicsMapResourcesFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    pub type CuGraphicsUnmapResourcesFn = unsafe extern "system" fn(u32, *mut usize, usize) -> i32;
    pub type CuGraphicsSubResourceGetMappedArrayFn =
        unsafe extern "system" fn(*mut usize, usize, u32, u32) -> i32;
    pub type CuMemcpy2dV2Fn = unsafe extern "system" fn(*const CuMemcpy2d) -> i32;
    pub type CuMemcpy2dAsyncV2Fn = unsafe extern "system" fn(*const CuMemcpy2d, usize) -> i32;
    pub type CuMemcpyDtoDFn = unsafe extern "system" fn(u64, u64, usize) -> i32;
    pub type CuMemcpyDtoHAsyncFn = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
    pub type CuMemcpyHtoDAsyncFn =
        unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
    pub type CuMemHostAllocFn = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
    pub type CuMemFreeHostFn = unsafe extern "system" fn(*mut c_void) -> i32;
    pub type CuDeviceGetAttributeFn = unsafe extern "system" fn(*mut i32, u32, i32) -> i32;
    pub type CuLinkCreateV2Fn = unsafe extern "system" fn(u32, *mut u32, *mut *mut c_void, *mut usize) -> i32;
    pub type CuLinkAddDataV2Fn = unsafe extern "system" fn(usize, u32, *const c_void, usize, *const u8, u32, *mut u32, *mut *mut c_void) -> i32;
    pub type CuLinkCompleteFn = unsafe extern "system" fn(usize, *mut *mut c_void, *mut usize) -> i32;
    pub type CuLinkDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuEventCreateFn = unsafe extern "system" fn(*mut usize, u32) -> i32;
    pub type CuEventDestroyFn = unsafe extern "system" fn(usize) -> i32;
    pub type CuEventRecordFn = unsafe extern "system" fn(usize, usize) -> i32;
    pub type CuStreamWaitEventFn = unsafe extern "system" fn(usize, usize, u32) -> i32;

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
    cu_gl_reg_image: Option<cuda_ffi::CuGraphicsGlRegisterImageFn>,
    #[cfg(windows)]
    cu_gl_reg_buf: Option<cuda_ffi::CuGraphicsGlRegisterBufferFn>,
    #[cfg(windows)]
    cu_tex_create: Option<cuda_ffi::CuTexObjectCreateFn>,
    #[cfg(windows)]
    cu_tex_destroy: Option<cuda_ffi::CuTexObjectDestroyFn>,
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
    cu_memcpy2d_async: Option<cuda_ffi::CuMemcpy2dAsyncV2Fn>,
    #[cfg(windows)]
    cu_dtod: Option<cuda_ffi::CuMemcpyDtoDFn>,
    #[cfg(windows)]
    cu_dtoh_async: Option<cuda_ffi::CuMemcpyDtoHAsyncFn>,
    #[cfg(windows)]
    cu_htod_async: Option<cuda_ffi::CuMemcpyHtoDAsyncFn>,
    #[cfg(windows)]
    cu_host_alloc: Option<cuda_ffi::CuMemHostAllocFn>,
    #[cfg(windows)]
    cu_host_free: Option<cuda_ffi::CuMemFreeHostFn>,
    #[cfg(windows)]
    sm_arch: u32,
    #[cfg(windows)]
    driver_ver: i32,
    #[cfg(windows)]
    cu_link_create: Option<cuda_ffi::CuLinkCreateV2Fn>,
    #[cfg(windows)]
    cu_link_add: Option<cuda_ffi::CuLinkAddDataV2Fn>,
    #[cfg(windows)]
    cu_link_complete: Option<cuda_ffi::CuLinkCompleteFn>,
    #[cfg(windows)]
    cu_link_destroy: Option<cuda_ffi::CuLinkDestroyFn>,
    #[cfg(windows)]
    cu_event_create: Option<cuda_ffi::CuEventCreateFn>,
    #[cfg(windows)]
    cu_event_destroy: Option<cuda_ffi::CuEventDestroyFn>,
    #[cfg(windows)]
    cu_event_record: Option<cuda_ffi::CuEventRecordFn>,
    #[cfg(windows)]
    cu_stream_wait_event: Option<cuda_ffi::CuStreamWaitEventFn>,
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
                    let h = cuda_ffi::LoadLibraryExA(
                        c"nvcuda.dll".as_ptr().cast(),
                        std::ptr::null_mut(),
                        cuda_ffi::LOAD_LIBRARY_SEARCH_SYSTEM32,
                    );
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
                    let cu_gl_reg_image = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsGlRegisterImageFn>(
                        lib,
                        b"cuGraphicsGLRegisterImage\0",
                    )
                    .ok();
                    let cu_gl_reg_buf = cuda_ffi::load_sym::<cuda_ffi::CuGraphicsGlRegisterBufferFn>(
                        lib,
                        b"cuGraphicsGLRegisterBuffer\0",
                    )
                    .ok();
                    let cu_tex_create = cuda_ffi::load_sym::<cuda_ffi::CuTexObjectCreateFn>(
                        lib,
                        b"cuTexObjectCreate\0",
                    )
                    .ok();
                    let cu_tex_destroy = cuda_ffi::load_sym::<cuda_ffi::CuTexObjectDestroyFn>(
                        lib,
                        b"cuTexObjectDestroy\0",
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
                    let cu_memcpy2d_async =
                        cuda_ffi::load_sym::<cuda_ffi::CuMemcpy2dAsyncV2Fn>(lib, b"cuMemcpy2DAsync_v2\0").ok();
                    let cu_dtod =
                        cuda_ffi::load_sym::<cuda_ffi::CuMemcpyDtoDFn>(lib, b"cuMemcpyDtoD_v2\0").ok();
                    let cu_dtoh_async = cuda_ffi::load_sym::<cuda_ffi::CuMemcpyDtoHAsyncFn>(
                        lib,
                        b"cuMemcpyDtoHAsync_v2\0",
                    )
                    .ok();
                    let cu_htod_async = cuda_ffi::load_sym::<cuda_ffi::CuMemcpyHtoDAsyncFn>(
                        lib,
                        b"cuMemcpyHtoDAsync_v2\0",
                    )
                    .ok();
                    let cu_host_alloc = cuda_ffi::load_sym::<cuda_ffi::CuMemHostAllocFn>(
                        lib,
                        b"cuMemHostAlloc\0",
                    )
                    .ok();
                    let cu_host_free = cuda_ffi::load_sym::<cuda_ffi::CuMemFreeHostFn>(
                        lib,
                        b"cuMemFreeHost\0",
                    )
                    .ok();
                    let cu_dev_attr = cuda_ffi::load_sym::<cuda_ffi::CuDeviceGetAttributeFn>(
                        lib,
                        b"cuDeviceGetAttribute\0",
                    )
                    .ok();
                    let cu_link_create = cuda_ffi::load_sym::<cuda_ffi::CuLinkCreateV2Fn>(
                        lib,
                        b"cuLinkCreate_v2\0",
                    )
                    .ok();
                    let cu_link_add = cuda_ffi::load_sym::<cuda_ffi::CuLinkAddDataV2Fn>(
                        lib,
                        b"cuLinkAddData_v2\0",
                    )
                    .ok();
                    let cu_link_complete = cuda_ffi::load_sym::<cuda_ffi::CuLinkCompleteFn>(
                        lib,
                        b"cuLinkComplete\0",
                    )
                    .ok();
                    let cu_link_destroy = cuda_ffi::load_sym::<cuda_ffi::CuLinkDestroyFn>(
                        lib,
                        b"cuLinkDestroy\0",
                    )
                    .ok();
                    let cu_event_create = cuda_ffi::load_sym::<cuda_ffi::CuEventCreateFn>(
                        lib,
                        b"cuEventCreate\0",
                    )
                    .ok();
                    let cu_event_destroy = cuda_ffi::load_sym::<cuda_ffi::CuEventDestroyFn>(
                        lib,
                        b"cuEventDestroy_v2\0",
                    )
                    .ok();
                    let cu_event_record = cuda_ffi::load_sym::<cuda_ffi::CuEventRecordFn>(
                        lib,
                        b"cuEventRecord\0",
                    )
                    .ok();
                    let cu_stream_wait_event = cuda_ffi::load_sym::<cuda_ffi::CuStreamWaitEventFn>(
                        lib,
                        b"cuStreamWaitEvent\0",
                    )
                    .ok();

                    if cu_init(0) != 0 {
                        return Err("cuInit_failed".to_string());
                    }
                    let cu_drv_ver = cuda_ffi::load_sym::<cuda_ffi::CuDriverGetVersionFn>(
                        lib,
                        b"cuDriverGetVersion\0",
                    )
                    .ok();
                    let driver_ver = if let Some(f) = cu_drv_ver {
                        let mut dv = 0i32;
                        if f(&mut dv) == 0 { dv } else { 0 }
                    } else {
                        0
                    };
                    let cu_dev_cnt = cuda_ffi::load_sym::<cuda_ffi::CuDeviceGetCountFn>(
                        lib,
                        b"cuDeviceGetCount\0",
                    )
                    .ok();
                    let cu_dev_mem = cuda_ffi::load_sym::<cuda_ffi::CuDeviceTotalMemFn>(
                        lib,
                        b"cuDeviceTotalMem_v2\0",
                    )
                    .ok();
                    let dev_count = if let Some(f) = cu_dev_cnt {
                        let mut c = 0i32;
                        if f(&mut c) == 0 && c > 0 { c.min(16) } else { 1 }
                    } else {
                        1
                    };
                    let mut best_dev = 0i32;
                    let mut best_sm = 0u32;
                    let mut best_mem = 0usize;
                    let mut got_dev = false;
                    for di in 0..dev_count {
                        let mut d = 0i32;
                        if cu_dev_get(&mut d, di) != 0 {
                            continue;
                        }
                        let sm = if let Some(f) = cu_dev_attr {
                            let (mut maj, mut min) = (0i32, 0i32);
                            if f(&mut maj, 75, d) == 0 && f(&mut min, 76, d) == 0 && maj > 0 {
                                (maj * 10 + min) as u32
                            } else {
                                80
                            }
                        } else {
                            80
                        };
                        let mem = if let Some(fm) = cu_dev_mem {
                            let mut m = 0usize;
                            if fm(&mut m, d) == 0 { m } else { 0 }
                        } else {
                            0
                        };
                        if !got_dev || sm > best_sm || (sm == best_sm && mem > best_mem) {
                            best_dev = d;
                            best_sm = sm;
                            best_mem = mem;
                            got_dev = true;
                        }
                    }
                    if !got_dev {
                        return Err("cuDeviceGet_failed".to_string());
                    }
                    let dev = best_dev;
                    let sm_arch = best_sm;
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
                        cu_gl_reg_image,
                        cu_gl_reg_buf,
                        cu_tex_create,
                        cu_tex_destroy,
                        cu_d3d11_unreg,
                        cu_gfx_map,
                        cu_gfx_unmap,
                        cu_gfx_get_arr,
                        cu_memcpy2d,
                        cu_memcpy2d_async,
                        cu_dtod,
                        cu_dtoh_async,
                        cu_htod_async,
                        cu_host_alloc,
                        cu_host_free,
                        sm_arch,
                        driver_ver,
                        cu_link_create,
                        cu_link_add,
                        cu_link_complete,
                        cu_link_destroy,
                        cu_event_create,
                        cu_event_destroy,
                        cu_event_record,
                        cu_stream_wait_event,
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid CUDA context + NUL-terminated PTX source buffer.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let cache_path = cubin_cache_path(self.sm_arch, self.driver_ver, fnv1a64_ptx_bytes(ptx_nul));
                if let Some(ref cp) = cache_path {
                    if let Ok(cubin) = std::fs::read(cp) {
                        if !cubin.is_empty() {
                            let mut module = 0usize;
                            let rc = (self.cu_mod_load)(&mut module, cubin.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut());
                            if rc == 0 && module != 0 {
                                return Ok(module);
                            }
                            let _ = std::fs::remove_file(cp);
                        }
                    }
                }
                if let (Some(lc), Some(la), Some(lcmp), Some(ld)) = (
                    self.cu_link_create,
                    self.cu_link_add,
                    self.cu_link_complete,
                    self.cu_link_destroy,
                ) {
                    let mut link = 0usize;
                    if lc(0, std::ptr::null_mut(), std::ptr::null_mut(), &mut link) == 0 && link != 0 {
                        let add_rc = la(
                            link,
                            1,
                            ptx_nul.as_ptr().cast(),
                            ptx_nul.len(),
                            c"kernel.ptx".as_ptr().cast(),
                            0,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        );
                        let (mut cubin_ptr, mut cubin_sz) = (std::ptr::null_mut::<c_void>(), 0usize);
                        let ok = add_rc == 0 && lcmp(link, &mut cubin_ptr, &mut cubin_sz) == 0 && !cubin_ptr.is_null() && cubin_sz > 0;
                        let cubin_owned = if ok {
                            // SAFETY: `cuLinkComplete` returned non-null `cubin_ptr` of `cubin_sz` bytes valid until `cuLinkDestroy`.
                            Some(std::slice::from_raw_parts(cubin_ptr as *const u8, cubin_sz).to_vec())
                        } else {
                            None
                        };
                        let _ = ld(link);
                        if let Some(cubin) = cubin_owned {
                            if let Some(ref cp) = cache_path {
                                if let Some(parent) = cp.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                let tmp = cp.with_extension(format!("{}.tmp", std::process::id()));
                                if std::fs::write(&tmp, &cubin).is_ok() {
                                    if std::fs::rename(&tmp, cp).is_err() {
                                        let _ = std::fs::remove_file(&tmp);
                                    }
                                }
                            }
                            let mut module = 0usize;
                            let rc = (self.cu_mod_load)(&mut module, cubin.as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut());
                            if rc == 0 && module != 0 {
                                return Ok(module);
                            }
                        }
                    }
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `module` was returned by `load_ptx_module` on the active CUDA context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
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

    #[inline]
    pub fn sm_arch(&self) -> u32 {
        #[cfg(windows)]
        {
            self.sm_arch
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    pub fn unload_module(&self, module: usize) {
        #[cfg(windows)]
        if module != 0 {
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid loaded module handle.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) == 0 {
                    let _ = (self.cu_mod_unload)(module);
                }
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Active CUDA context; allocates device buffer of `bytes.max(16)`.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `ptr` allocated by `alloc_u64`.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) == 0 {
                    let _ = (self.cu_free)(ptr);
                }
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `dst` has >= `size_of_val(src)` bytes allocated on device.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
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
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `src` has >= `size_of_val(dst)` bytes allocated on device.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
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

    /// Allocates portable page-locked host memory (`CU_MEMHOSTALLOC_PORTABLE = 0x01`) for DMA.
    pub fn alloc_pinned_host(&self, bytes: usize) -> Result<*mut u8, String> {
        #[cfg(windows)]
        {
            let f = self.cu_host_alloc.ok_or_else(|| "missing_cuMemHostAlloc".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: Active CUDA context; allocates `bytes.max(16)` portable pinned host bytes.
            let rc = unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                f(&mut ptr, bytes.max(16), 0x01)
            };
            if rc != 0 || ptr.is_null() {
                return Err(format!("cuMemHostAlloc_rc={}", rc));
            }
            Ok(ptr.cast::<u8>())
        }
        #[cfg(not(windows))]
        {
            let _ = bytes;
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Frees page-locked host memory previously returned by `alloc_pinned_host`.
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by `alloc_pinned_host` on this runtime.
    pub unsafe fn free_pinned_host(&self, ptr: *mut u8) {
        #[cfg(windows)]
        if !ptr.is_null() {
            if let Some(f) = self.cu_host_free {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                if (self.cu_ctx_set)(self.ctx) == 0 {
                    let _ = f(ptr.cast::<c_void>());
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = ptr;
        }
    }

    /// Asynchronous host-to-device copy on `stream` (falls back cleanly to `htod_slice` if unavailable).
    ///
    /// # Safety
    /// Caller must ensure `src` remains valid and unmutated until `stream` completes (via `await_cuda_stream`/`sync`),
    /// and `dst` has at least `size_of_val(src)` bytes allocated.
    pub unsafe fn htod_async<T: Copy>(&self, dst: u64, src: &[T], stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            if src.is_empty() {
                return Ok(());
            }
            if stream != 0 {
                if let Some(f) = self.cu_htod_async {
                    let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    // SAFETY: `dst` has >= `size_of_val(src)` bytes allocated; `stream` is valid.
                    let rc = unsafe {
                        if (self.cu_ctx_set)(self.ctx) != 0 {
                            return Err("cuCtxSetCurrent_failed".to_string());
                        }
                        f(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), stream)
                    };
                    if rc != 0 {
                        return Err(format!("cuMemcpyHtoDAsync_rc={}", rc));
                    }
                    return Ok(());
                }
            }
            self.htod_slice(dst, src)
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src, stream);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Asynchronous device-to-host copy on `stream` (falls back cleanly to `dtoh_slice` if unavailable).
    ///
    /// # Safety
    /// Caller must ensure `dst` remains valid and unaccessed until `stream` completes (via `await_cuda_stream`/`sync`),
    /// and `src` has at least `size_of_val(dst)` bytes allocated.
    pub unsafe fn dtoh_async<T: Copy>(&self, dst: &mut [T], src: u64, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            if dst.is_empty() {
                return Ok(());
            }
            if stream != 0 {
                if let Some(f) = self.cu_dtoh_async {
                    let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    // SAFETY: `src` has >= `size_of_val(dst)` bytes allocated; `stream` is valid.
                    let rc = unsafe {
                        if (self.cu_ctx_set)(self.ctx) != 0 {
                            return Err("cuCtxSetCurrent_failed".to_string());
                        }
                        f(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), stream)
                    };
                    if rc != 0 {
                        return Err(format!("cuMemcpyDtoHAsync_rc={}", rc));
                    }
                    return Ok(());
                }
            }
            self.dtoh_slice(dst, src)
        }
        #[cfg(not(windows))]
        {
            let _ = (dst, src, stream);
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
                let rc = f(&mut s, 0); // Default blocking stream (implicit sync with stream 0 HtoD)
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
            {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: Active CUDA context set on this thread before releasing lock.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) != 0 {
                        return Err("cuCtxSetCurrent_failed".to_string());
                    }
                }
            }
            // SAFETY: Valid stream handle synchronized without holding global CUDA_CTX_LOCK.
            let rc = unsafe { f(stream) };
            if rc != 0 {
                return Err(format!("cuStreamSynchronize_rc={}", rc));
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

    pub fn create_event(&self, flags: u32) -> Result<usize, String> {
        #[cfg(windows)]
        {
            let f = self.cu_event_create.ok_or_else(|| "missing_cuEventCreate".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut ev = 0usize;
                let rc = f(&mut ev, flags);
                if rc != 0 || ev == 0 {
                    return Err(format!("cuEventCreate_rc={}", rc));
                }
                Ok(ev)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = flags;
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn destroy_event(&self, ev: usize) {
        #[cfg(windows)]
        if ev != 0 {
            if let Some(f) = self.cu_event_destroy {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) == 0 {
                        let _ = f(ev);
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = ev;
        }
    }

    pub fn record_event(&self, ev: usize, stream: usize) -> Result<(), String> {
        #[cfg(windows)]
        {
            let f = self.cu_event_record.ok_or_else(|| "missing_cuEventRecord".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(ev, stream);
                if rc != 0 {
                    return Err(format!("cuEventRecord_rc={}", rc));
                }
                Ok(())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (ev, stream);
            Err("nvcuda_windows_only".to_string())
        }
    }

    pub fn stream_wait_event(&self, stream: usize, ev: usize, flags: u32) -> Result<(), String> {
        #[cfg(windows)]
        {
            let f = self.cu_stream_wait_event.ok_or_else(|| "missing_cuStreamWaitEvent".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let rc = f(stream, ev, flags);
                if rc != 0 {
                    return Err(format!("cuStreamWaitEvent_rc={}", rc));
                }
                Ok(())
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (stream, ev, flags);
            Err("nvcuda_windows_only".to_string())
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

    /// Unregisters a previously registered D3D11/GL CUDA graphics resource handle.
    pub fn unregister_graphics_resource(&self, cu_res: usize) {
        self.d3d11_unregister_resource(cu_res);
    }

    /// Registers an OpenGL texture/image with CUDA (`cuGraphicsGLRegisterImage`).
    pub fn register_gl_image(&self, gl_image: u32, target: u32, flags: u32) -> Result<usize, String> {
        #[cfg(windows)]
        {
            let f = self.cu_gl_reg_image.ok_or_else(|| "missing_cuGraphicsGLRegisterImage".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid CUDA context and GL object ID owned by caller on the current GL context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut res = 0usize;
                let rc = f(&mut res, gl_image, target, flags);
                if rc != 0 || res == 0 {
                    return Err(format!("cuGraphicsGLRegisterImage_failed:{}", rc));
                }
                Ok(res)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (gl_image, target, flags);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Registers an OpenGL buffer object with CUDA (`cuGraphicsGLRegisterBuffer`).
    pub fn register_gl_buffer(&self, gl_buffer: u32, flags: u32) -> Result<usize, String> {
        #[cfg(windows)]
        {
            let f = self.cu_gl_reg_buf.ok_or_else(|| "missing_cuGraphicsGLRegisterBuffer".to_string())?;
            let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Valid CUDA context and GL buffer ID owned by caller on the current GL context.
            unsafe {
                if (self.cu_ctx_set)(self.ctx) != 0 {
                    return Err("cuCtxSetCurrent_failed".to_string());
                }
                let mut res = 0usize;
                let rc = f(&mut res, gl_buffer, flags);
                if rc != 0 || res == 0 {
                    return Err(format!("cuGraphicsGLRegisterBuffer_failed:{}", rc));
                }
                Ok(res)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (gl_buffer, flags);
            Err("nvcuda_windows_only".to_string())
        }
    }

    /// Returns whether `cuTexObjectCreate`/`cuTexObjectDestroy` are available on the driver.
    pub fn has_tex_object_api(&self) -> bool {
        #[cfg(windows)]
        {
            self.cu_tex_create.is_some() && self.cu_tex_destroy.is_some()
        }
        #[cfg(not(windows))]
        {
            false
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
                    let rc_c = if stream != 0 {
                        if let Some(f_async) = self.cu_memcpy2d_async {
                            f_async(&cp, stream)
                        } else {
                            f_cp(&cp)
                        }
                    } else {
                        f_cp(&cp)
                    };
                    if rc_c != 0 {
                        Err(format!("cuMemcpy2D_rc={}", rc_c))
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

    /// Serializes stream-capture transactions across threads sharing the process primary context.
    pub fn with_capture_lock<T>(&self, f: impl FnOnce() -> T) -> T {
        let _cap_guard = cuda_ffi::CUDA_CAPTURE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f()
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
        let _cap_guard = cuda_ffi::CUDA_CAPTURE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
            {
                let _ctx_guard = cuda_ffi::CUDA_CTX_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: Active CUDA context set on this thread before releasing lock.
                unsafe {
                    if (self.cu_ctx_set)(self.ctx) != 0 {
                        return Err("cuCtxSetCurrent_failed".to_string());
                    }
                }
            }
            // SAFETY: Active thread-local CUDA context synced without blocking other threads on CUDA_CTX_LOCK.
            let rc = unsafe { (self.cu_ctx_sync)() };
            if rc != 0 {
                return Err(format!("cuCtxSynchronize_rc={}", rc));
            }
            Ok(())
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


impl CudaMiniRuntime {
    /// Captures a CUDA Stream Graph around `record` and instantiates its executable handle.
    /// Automatically destroys the temporary graph handle on failure or instantiation error.
    pub fn capture_graph_pair<F>(&self, stream: usize, record: F) -> Result<(usize, usize), String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        if stream == 0 || !self.supports_cuda_graphs() {
            return Err("CUDA Graphs unavailable".to_string());
        }
        #[cfg(windows)]
        let _cap_guard = cuda_ffi::CUDA_CAPTURE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.begin_stream_capture(stream)?;
        let rec_res = record();
        let g = self.end_stream_capture(stream)?;
        if let Err(e) = rec_res {
            self.destroy_graph(g);
            return Err(e);
        }
        match self.instantiate_graph(g) {
            Ok(exec) => Ok((g, exec)),
            Err(e) => {
                self.destroy_graph(g);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_mini_runtime_parallel_threads_safe() {
        if CudaMiniRuntime::new().is_err() {
            return;
        }
        let handles: Vec<_> = (0..4u8)
            .map(|tid| {
                std::thread::spawn(move || -> Result<(), String> {
                    let rt = CudaMiniRuntime::new()?;
                    let stream = rt.create_stream().unwrap_or(0);
                    let len = 4096usize;
                    let src: Vec<u8> = (0..len).map(|i| ((i as u8).wrapping_mul(13)).wrapping_add(tid.wrapping_mul(41))).collect();
                    let mut dst = vec![0u8; len];
                    let dev = rt.alloc_u64(len)?;
                    let pin = rt.alloc_pinned_host(len).ok();
                    if let Some(p) = pin {
                        // SAFETY: `p` was allocated with `len` bytes by `alloc_pinned_host`; stream is awaited before reuse.
                        let pslice = unsafe { std::slice::from_raw_parts_mut(p, len) };
                        pslice.copy_from_slice(&src);
                        unsafe {
                            rt.htod_async(dev, pslice, stream)?;
                            rt.dtoh_async(pslice, dev, stream)?;
                        }
                        if stream != 0 {
                            rt.await_cuda_stream(stream)?;
                        } else {
                            rt.sync()?;
                        }
                        dst.copy_from_slice(pslice);
                        // SAFETY: `p` came from `alloc_pinned_host` on `rt`.
                        unsafe { rt.free_pinned_host(p) };
                    } else {
                        // SAFETY: `src` and `dst` stay live until `await_cuda_stream`/`sync` completes below.
                        unsafe {
                            rt.htod_async(dev, &src, stream)?;
                            rt.dtoh_async(&mut dst, dev, stream)?;
                        }
                        if stream != 0 {
                            rt.await_cuda_stream(stream)?;
                        } else {
                            rt.sync()?;
                        }
                    }
                    rt.sync()?;
                    rt.free(dev);
                    if stream != 0 {
                        rt.destroy_stream(stream);
                    }
                    assert_eq!(dst, src, "parallel CUDA roundtrip mismatch on thread {}", tid);
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            let res = h.join().expect("worker panicked");
            assert!(res.is_ok(), "parallel CUDA worker error: {:?}", res);
        }
    }

    #[test]
    fn test_cuda_cubin_disk_cache_roundtrip_speedup() {
        let rt = match CudaMiniRuntime::new() {
            Ok(r) => r,
            Err(_) => return,
        };
        let ptx = b".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry hf_cubin_noop_test(.param .u64 p) { ret; }\n\0";
        let hash = fnv1a64_ptx_bytes(ptx);
        #[cfg(windows)]
        let cache = cubin_cache_path(rt.sm_arch, rt.driver_ver, hash);
        #[cfg(windows)]
        if let Some(ref p) = cache {
            let _ = std::fs::remove_file(p);
        }
        let t0 = Instant::now();
        let m1 = rt.load_ptx_module(ptx).expect("cold load_ptx_module failed");
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(rt.get_fn(m1, b"hf_cubin_noop_test\0").is_ok());
        rt.unload_module(m1);

        let t1 = Instant::now();
        let m2 = rt.load_ptx_module(ptx).expect("warm cubin load_ptx_module failed");
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(rt.get_fn(m2, b"hf_cubin_noop_test\0").is_ok());
        rt.unload_module(m2);
        #[cfg(windows)]
        {
            if let Some(ref p) = cache {
                assert!(p.exists(), "expected cubin cache file at {}", p.display());
            }
            println!("CUBIN_CACHE|sm={}|cold_ms={:.3}|warm_ms={:.3}", rt.sm_arch, cold_ms, warm_ms);
        }
        #[cfg(not(windows))]
        let _ = (cold_ms, warm_ms, hash);
    }
}

#[cfg(windows)]
fn fnv1a64_ptx_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

#[cfg(windows)]
fn cubin_cache_path(sm_arch: u32, driver_ver: i32, hash: u64) -> Option<std::path::PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(
        std::path::PathBuf::from(base)
            .join("HyperWinGovernor")
            .join("cubin_cache")
            .join(format!("sm{}_d{}_{:016x}.cubin", sm_arch, driver_ver.max(0), hash)),
    )
}

#[cfg(not(windows))]
fn fnv1a64_ptx_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}
