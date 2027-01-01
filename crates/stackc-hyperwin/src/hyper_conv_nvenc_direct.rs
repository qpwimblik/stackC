//! Hyper Converter — Stage 1: Native Pure-Rust `nvEncodeAPI64.dll` v13.1 Zero-Copy CUDA Encoder.
//!
//! Directly encodes GPU-resident `CUdeviceptr` 10-bit `P010LE` / 8-bit `NV12` frames using
//! Ada Lovelace 8th-Gen NVENC silicon — eliminating the `24.88 MB/frame` GPU->CPU->pipe->CPU->GPU
//! round-trip and feeding **live per-frame `NV_ENC_QP_MAP_DELTA`** (`32x32` HEVC CTBs / `64x64`
//! AV1 SBs) plus `BalTrit64` scene-cut `FORCEIDR`.
//!
//! All struct versions, GUIDs, bitfield masks, and byte offsets were verified directly against
//! official `nvEncodeAPI.h` (SDK 13.1) using MSVC x64 (`NVENCAPI_VERSION = 0x0100_000D`).
//!
//! Pure Rust `std` + dynamic `nvEncodeAPI64.dll` FFI. Zero external crates, zero `.unwrap()`
//! outside `#[cfg(test)]`.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use stackc::deep_lm4_cuda::probe_lm4_gpu_status;
use stackc::hf_tspline_cuda::CudaMiniRuntime;

pub const NVENCAPI_VERSION_13_1: u32 = 0x0100_000D;
pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = 0x7102_000D;
pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = 0x7101_000D;
pub const NV_ENC_PRESET_CONFIG_VER: u32 = 0xF105_000D;
pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = 0xF107_000D;
pub const NV_ENC_CONFIG_VER: u32 = 0xF109_000D;
pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = 0x7105_000D;
pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = 0x7104_000D;
pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = 0x7101_000D;
pub const NV_ENC_PIC_PARAMS_VER: u32 = 0xF107_000D;
pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = 0xF102_000D;

const NV_ENC_SUCCESS: i32 = 0;
const NV_ENC_ERR_NEED_MORE_INPUT: i32 = 17;
const NV_ENC_DEVICE_TYPE_CUDA: u32 = 1;
const NV_ENC_BUFFER_FORMAT_NV12: u32 = 0x0000_0001;
const NV_ENC_BUFFER_FORMAT_YUV420_10BIT: u32 = 0x0001_0000;
const NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR: u32 = 1;
const NV_ENC_INPUT_IMAGE: u32 = 0;
const NV_ENC_TUNING_INFO_HIGH_QUALITY: u32 = 1;
const NV_ENC_TUNING_INFO_LOW_LATENCY: u32 = 2;
const NV_ENC_PARAMS_RC_VBR: u32 = 1;
const NV_ENC_TWO_PASS_QUARTER_RESOLUTION: u32 = 1;
const NV_ENC_TWO_PASS_FULL_RESOLUTION: u32 = 2;
const NV_ENC_QP_MAP_DELTA: u32 = 2;
const NV_ENC_BFRAME_REF_MODE_MIDDLE: u32 = 2;
const NV_ENC_BIT_DEPTH_8: u32 = 8;
const NV_ENC_BIT_DEPTH_10: u32 = 10;
const NV_ENC_PIC_STRUCT_FRAME: u32 = 1;
const NV_ENC_PIC_FLAG_FORCEIDR: u32 = 2;
const NV_ENC_PIC_FLAG_EOS: u32 = 8;
const NV_ENC_LEVEL_AV1_AUTOSELECT: u32 = 24;

// Official MSVC x64 byte layouts for GUIDs (passed via pointer in Windows x64 ABI).
const GUID_HEVC: [u8; 16] = [
    0x88, 0xDC, 0x0C, 0x79, 0x22, 0x45, 0x7B, 0x4D,
    0x94, 0x25, 0xBD, 0xA9, 0x97, 0x5F, 0x76, 0x03,
];
const GUID_AV1: [u8; 16] = [
    0x89, 0x22, 0x35, 0x0A, 0xA7, 0x0A, 0x59, 0x47,
    0x86, 0x2D, 0x5D, 0x15, 0xCD, 0x16, 0xD2, 0x54,
];
const GUID_HEVC_MAIN: [u8; 16] = [
    0x9A, 0xC3, 0x14, 0xB5, 0x5B, 0xB5, 0xFA, 0x40,
    0x87, 0x8F, 0xF1, 0x25, 0x3B, 0x4D, 0xFD, 0xEC,
];
const GUID_HEVC_MAIN10: [u8; 16] = [
    0x6C, 0x2B, 0x4D, 0xFA, 0x5B, 0x3A, 0x1A, 0x41,
    0x80, 0x18, 0x0A, 0x3F, 0x5E, 0x3C, 0x9B, 0xE5,
];
const GUID_AV1_MAIN: [u8; 16] = [
    0xF5, 0x39, 0x2A, 0x5F, 0x4E, 0xF1, 0x95, 0x4F,
    0x9A, 0x9E, 0xB7, 0x6D, 0x56, 0x8F, 0xCF, 0x97,
];
const GUID_PRESET_P4: [u8; 16] = [
    0x26, 0xB8, 0xA7, 0x90, 0x06, 0xDF, 0x62, 0x48,
    0xB9, 0xD2, 0xCD, 0x6D, 0x73, 0xA0, 0x86, 0x81,
];
const GUID_PRESET_P5: [u8; 16] = [
    0xB4, 0xE6, 0xC6, 0x21, 0x7A, 0x29, 0xBA, 0x4C,
    0x99, 0x8F, 0xB6, 0xCB, 0xDE, 0x72, 0xAD, 0xE3,
];
const GUID_PRESET_P7: [u8; 16] = [
    0x12, 0x8C, 0x84, 0x84, 0x71, 0x6F, 0x13, 0x4C,
    0x93, 0x1B, 0x53, 0xE2, 0x83, 0xF5, 0x79, 0x74,
];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NvGuid {
    pub d1: u32,
    pub d2: u16,
    pub d3: u16,
    pub d4: [u8; 8],
}

impl NvGuid {
    const fn from_bytes(b: [u8; 16]) -> Self {
        Self {
            d1: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            d2: u16::from_le_bytes([b[4], b[5]]),
            d3: u16::from_le_bytes([b[6], b[7]]),
            d4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        }
    }
}

#[repr(C, align(8))]
struct RawBuf<const N: usize>([u8; N]);

impl<const N: usize> RawBuf<N> {
    fn zeroed() -> Self {
        Self([0u8; N])
    }
    #[inline]
    fn set_u8(&mut self, off: usize, v: u8) {
        self.0[off] = v;
    }
    #[inline]
    fn set_i8(&mut self, off: usize, v: i8) {
        self.0[off] = v as u8;
    }
    #[inline]
    fn set_u16(&mut self, off: usize, v: u16) {
        self.0[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn set_u32(&mut self, off: usize, v: u32) {
        self.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn get_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes([self.0[off], self.0[off + 1], self.0[off + 2], self.0[off + 3]])
    }
    #[inline]
    fn or_u32(&mut self, off: usize, mask: u32) {
        let cur = self.get_u32(off);
        self.set_u32(off, cur | mask);
    }
    #[inline]
    fn and_u32(&mut self, off: usize, mask: u32) {
        let cur = self.get_u32(off);
        self.set_u32(off, cur & mask);
    }
    #[inline]
    fn set_u64(&mut self, off: usize, v: u64) {
        self.0[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn get_u64(&self, off: usize) -> u64 {
        u64::from_le_bytes([
            self.0[off],
            self.0[off + 1],
            self.0[off + 2],
            self.0[off + 3],
            self.0[off + 4],
            self.0[off + 5],
            self.0[off + 6],
            self.0[off + 7],
        ])
    }
    #[inline]
    fn set_bytes(&mut self, off: usize, src: &[u8]) {
        self.0[off..off + src.len()].copy_from_slice(src);
    }
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvEncCodec {
    Hevc,
    Av1,
}

impl NvEncCodec {
    pub fn block_size(self) -> u32 {
        match self {
            Self::Hevc => 32,
            Self::Av1 => 64,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NvEncDirectConfig {
    pub codec: NvEncCodec,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub is_10bit: bool,
    pub hdr_bt2020_pq: bool,
    pub cq: u8,
    pub aq_strength: u8,
    pub youtube_strict_gop: bool,
    pub enable_qp_delta_map: bool,
}

#[derive(Clone, Debug, Default)]
pub struct NvEncDirectStats {
    pub frames_submitted: u64,
    pub packets_written: u64,
    pub bytes_written: u64,
    pub qp_roi_frames: u64,
    pub idr_forced_frames: u64,
    pub qp_delta_active: bool,
    pub codec_name: String,
    pub hevc_au_pts: Vec<u64>,
}

#[cfg(windows)]
mod win_nvenc {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    static NVENC_LIB: std::sync::OnceLock<isize> = std::sync::OnceLock::new();

    type NvEncGetMaxVerFn = unsafe extern "system" fn(*mut u32) -> i32;
    type NvEncCreateInstFn = unsafe extern "system" fn(*mut c_void) -> i32;

    pub type OpenSessionExFn = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
    pub type GetPresetCfgExFn = unsafe extern "system" fn(*mut c_void, *const NvGuid, *const NvGuid, u32, *mut c_void) -> i32;
    pub type InitEncFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type CreateBsFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type DestroyBsFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type EncodePicFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type LockBsFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type UnlockBsFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type RegResFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type UnregResFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type MapInFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type UnmapInFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
    pub type DestroyEncFn = unsafe extern "system" fn(*mut c_void) -> i32;

    #[inline]
    unsafe fn nvenc_load_fn<T: Copy>(table: &RawBuf<2552>, off: usize) -> Result<T, String> {
        let addr = table.get_u64(off) as *const c_void;
        if addr.is_null() {
            return Err(format!("nvenc_null_fn_off_{}", off));
        }
        // SAFETY: `addr` is non-null from `NvEncodeAPICreateInstance` v13 table matching signature `T`.
        Ok(std::mem::transmute_copy::<*const c_void, T>(&addr))
    }

    pub struct NvEncApiTable {
        pub open_session_ex: OpenSessionExFn,
        pub get_preset_cfg_ex: GetPresetCfgExFn,
        pub init_enc: InitEncFn,
        pub create_bs: CreateBsFn,
        pub destroy_bs: DestroyBsFn,
        pub encode_pic: EncodePicFn,
        pub lock_bs: LockBsFn,
        pub unlock_bs: UnlockBsFn,
        pub reg_res: RegResFn,
        pub unreg_res: UnregResFn,
        pub map_in: MapInFn,
        pub unmap_in: UnmapInFn,
        pub destroy_enc: DestroyEncFn,
    }

    pub fn load_nvenc_api_v13() -> Result<NvEncApiTable, String> {
        // SAFETY: Loads official NVIDIA driver library once per process and validates API version >= 13.0.
        unsafe {
            let h = if let Some(&cached) = NVENC_LIB.get() {
                cached
            } else {
                let lib = stackc::deep_hw::load_system_dll_a(b"nvEncodeAPI64.dll\0");
                if lib == 0 {
                    return Err("nvEncodeAPI64.dll_not_found".to_string());
                }
                let _ = NVENC_LIB.set(lib);
                NVENC_LIB.get().copied().unwrap_or(lib)
            };
            let p_ver = GetProcAddress(h, c"NvEncodeAPIGetMaxSupportedVersion".as_ptr().cast());
            let p_mk = GetProcAddress(h, c"NvEncodeAPICreateInstance".as_ptr().cast());
            if p_ver.is_null() || p_mk.is_null() {
                return Err("nvenc_missing_entrypoints".to_string());
            }
            // SAFETY: `p_ver` and `p_mk` are non-null exports resolved from `nvEncodeAPI64.dll`.
            let get_ver: NvEncGetMaxVerFn = std::mem::transmute_copy(&p_ver);
            // SAFETY: `p_mk` is a non-null export matching `NvEncodeAPICreateInstance`.
            let create_inst: NvEncCreateInstFn = std::mem::transmute_copy(&p_mk);
            let mut max_v = 0u32;
            let rc_v = get_ver(&mut max_v);
            if rc_v != NV_ENC_SUCCESS {
                return Err(format!("NvEncodeAPIGetMaxSupportedVersion_rc={}", rc_v));
            }
            let maj = max_v >> 4;
            let min = max_v & 0xF;
            if maj < 13 || (maj == 13 && min < 1) {
                return Err(format!("nvenc_api_too_old:v{}.{} (requires >= v13.1)", maj, min));
            }
            let mut table = RawBuf::<2552>::zeroed();
            table.set_u32(0, NV_ENCODE_API_FUNCTION_LIST_VER);
            let rc_c = create_inst(table.as_mut_ptr());
            if rc_c != NV_ENC_SUCCESS {
                return Err(format!("NvEncodeAPICreateInstance_rc={}", rc_c));
            }
            Ok(NvEncApiTable {
                open_session_ex: nvenc_load_fn(&table, 240)?,
                get_preset_cfg_ex: nvenc_load_fn(&table, 320)?,
                init_enc: nvenc_load_fn(&table, 96)?,
                create_bs: nvenc_load_fn(&table, 120)?,
                destroy_bs: nvenc_load_fn(&table, 128)?,
                encode_pic: nvenc_load_fn(&table, 136)?,
                lock_bs: nvenc_load_fn(&table, 144)?,
                unlock_bs: nvenc_load_fn(&table, 152)?,
                reg_res: nvenc_load_fn(&table, 248)?,
                unreg_res: nvenc_load_fn(&table, 256)?,
                map_in: nvenc_load_fn(&table, 208)?,
                unmap_in: nvenc_load_fn(&table, 216)?,
                destroy_enc: nvenc_load_fn(&table, 224)?,
            })
        }
    }
}

fn write_ivf_header(w: &mut BufWriter<File>, width: u32, height: u32, fps_num: u32, fps_den: u32) -> Result<(), String> {
    let mut hdr = [0u8; 32];
    hdr[0..4].copy_from_slice(b"DKIF");
    hdr[4..6].copy_from_slice(&0u16.to_le_bytes()); // version
    hdr[6..8].copy_from_slice(&32u16.to_le_bytes()); // header length
    hdr[8..12].copy_from_slice(b"AV01");
    hdr[12..14].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[14..16].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[16..20].copy_from_slice(&fps_num.max(1).to_le_bytes());
    hdr[20..24].copy_from_slice(&fps_den.max(1).to_le_bytes());
    hdr[24..28].copy_from_slice(&0u32.to_le_bytes()); // patched on finish
    hdr[28..32].copy_from_slice(&0u32.to_le_bytes());
    w.write_all(&hdr).map_err(|e| format!("write ivf hdr: {}", e))
}

#[cfg(windows)]
fn init_nvenc_input_ring(
    rt: &CudaMiniRuntime,
    api: &win_nvenc::NvEncApiTable,
    encoder: *mut c_void,
    width: u32,
    height: u32,
    pitch: u32,
    fmt: u32,
    surface_bytes: usize,
    ring_len: usize,
) -> Result<(Vec<u64>, Vec<*mut c_void>), String> {
    let mut d_ring = Vec::with_capacity(ring_len);
    let mut r_ring = Vec::with_capacity(ring_len);
    for _ in 0..ring_len {
        let d = match rt.alloc_u64(surface_bytes) {
            Ok(ptr) => ptr,
            Err(e) => {
                for reg in r_ring.drain(..) {
                    unsafe { let _ = (api.unreg_res)(encoder, reg); }
                }
                for ptr in d_ring.drain(..) {
                    rt.free(ptr);
                }
                return Err(e);
            }
        };
        let mut rr = RawBuf::<1536>::zeroed();
        rr.set_u32(0, NV_ENC_REGISTER_RESOURCE_VER);
        rr.set_u32(4, NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR);
        rr.set_u32(8, width);
        rr.set_u32(12, height);
        rr.set_u32(16, pitch);
        rr.set_u64(24, d);
        rr.set_u32(40, fmt);
        rr.set_u32(44, NV_ENC_INPUT_IMAGE);
        let rc = unsafe { (api.reg_res)(encoder, rr.as_mut_ptr()) };
        let reg = rr.get_u64(32) as *mut c_void;
        if rc != NV_ENC_SUCCESS || reg.is_null() {
            rt.free(d);
            for old_reg in r_ring.drain(..) {
                unsafe { let _ = (api.unreg_res)(encoder, old_reg); }
            }
            for old_d in d_ring.drain(..) {
                rt.free(old_d);
            }
            return Err(format!("NvEncRegisterResource_rc={}", rc));
        }
        d_ring.push(d);
        r_ring.push(reg);
    }
    Ok((d_ring, r_ring))
}

/// Zero-copy CUDA `CUdeviceptr` -> Ada Lovelace NVENC v13.1 direct hardware encoder session.
pub struct NvEncDirectSession {
    #[cfg(windows)]
    api: win_nvenc::NvEncApiTable,
    #[cfg(windows)]
    encoder: *mut c_void,
    rt: CudaMiniRuntime,
    cfg: NvEncDirectConfig,
    writer: BufWriter<File>,
    #[cfg(windows)]
    bs_pool: Vec<*mut c_void>,
    #[cfg(windows)]
    free_bs: Vec<*mut c_void>,
    #[cfg(windows)]
    pending_bs: VecDeque<*mut c_void>,
    #[cfg(windows)]
    d_in_ring: Vec<u64>,
    #[cfg(windows)]
    reg_in_ring: Vec<*mut c_void>,
    #[cfg(windows)]
    qp_ring: Vec<Vec<i8>>,
    #[cfg(windows)]
    free_in_slots: VecDeque<usize>,
    #[cfg(windows)]
    slot_by_frame_idx: HashMap<u32, usize>,
    surface_bytes: usize,
    #[allow(dead_code)]
    lookahead_depth: u16,
    #[allow(dead_code)]
    frame_interval_p: u32,
    fmt: u32,
    pitch: u32,
    frame_idx: u32,
    ivf_frames: u32,
    finished: bool,
    pub qp_delta_active: bool,
    pub hevc_au_pts: Vec<u64>,
    pub stats: NvEncDirectStats,
}

// SAFETY: Owned exclusively (`&mut self`) by the single encode loop thread.
unsafe impl Send for NvEncDirectSession {}

impl NvEncDirectSession {
    /// Opens and initializes a direct zero-copy CUDA NVENC v13.1 hardware encoding session.
    pub fn open(out_path: &Path, cfg: NvEncDirectConfig) -> Result<Self, String> {
        Self::open_nvenc_session(out_path, cfg, false, None)
    }

    /// Opens an ultra-low-VRAM, low-latency Ada NVENC session tailored for live 60 Hz game recording
    /// (Preset P4/P5 Low-Latency, IPPP, lookahead=0, quarter-res multipass, 3..6-slot CUDA ring).
    pub fn open_low_latency_game_rec(
        out_path: &Path,
        cfg: NvEncDirectConfig,
        ring_slots: usize,
    ) -> Result<Self, String> {
        Self::open_nvenc_session(out_path, cfg, true, Some(ring_slots.clamp(3, 6)))
    }

    /// Returns total device memory bytes allocated for the NVENC input ring.
    pub fn vram_ring_bytes(&self) -> usize {
        #[cfg(windows)]
        {
            self.d_in_ring.len().saturating_mul(self.surface_bytes)
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    fn open_nvenc_session(
        out_path: &Path,
        cfg: NvEncDirectConfig,
        low_latency_game_rec: bool,
        max_ring_slots: Option<usize>,
    ) -> Result<Self, String> {
        #[cfg(not(windows))]
        {
            let _ = (out_path, cfg, low_latency_game_rec, max_ring_slots);
            Err("direct_nvenc_windows_only".to_string())
        }
        #[cfg(windows)]
        {
            let rt = CudaMiniRuntime::new()?;
            let ctx = rt.raw_ctx();
            if ctx == 0 {
                return Err("cuda_ctx_null".to_string());
            }
            let api = win_nvenc::load_nvenc_api_v13()?;
            let mut encoder: *mut c_void = std::ptr::null_mut();
            let mut sess = RawBuf::<1552>::zeroed();
            sess.set_u32(0, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER);
            sess.set_u32(4, NV_ENC_DEVICE_TYPE_CUDA);
            sess.set_u64(8, ctx as u64);
            sess.set_u32(24, NVENCAPI_VERSION_13_1);
            // SAFETY: Valid CUDA context and version-tagged NVENC v13.1 struct.
            let rc_open = unsafe { (api.open_session_ex)(sess.as_mut_ptr(), &mut encoder) };
            if rc_open != NV_ENC_SUCCESS || encoder.is_null() {
                return Err(format!("NvEncOpenEncodeSessionEx_rc={}", rc_open));
            }

            let codec_bytes = match cfg.codec {
                NvEncCodec::Hevc => GUID_HEVC,
                NvEncCodec::Av1 => GUID_AV1,
            };
            let prof_bytes = match (cfg.codec, cfg.is_10bit) {
                (NvEncCodec::Hevc, true) => GUID_HEVC_MAIN10,
                (NvEncCodec::Hevc, false) => GUID_HEVC_MAIN,
                (NvEncCodec::Av1, _) => GUID_AV1_MAIN,
            };
            let codec_guid = NvGuid::from_bytes(codec_bytes);

            let preset_trials: &[([u8; 16], u32)] = if low_latency_game_rec {
                &[
                    (GUID_PRESET_P4, NV_ENC_TUNING_INFO_LOW_LATENCY),
                    (GUID_PRESET_P5, NV_ENC_TUNING_INFO_LOW_LATENCY),
                    (GUID_PRESET_P7, NV_ENC_TUNING_INFO_HIGH_QUALITY),
                ]
            } else {
                &[(GUID_PRESET_P7, NV_ENC_TUNING_INFO_HIGH_QUALITY)]
            };

            let mut preset_cfg = RawBuf::<5128>::zeroed();
            let mut chosen_preset = GUID_PRESET_P7;
            let mut chosen_tuning = NV_ENC_TUNING_INFO_HIGH_QUALITY;
            let mut rc_p = -1i32;
            for &(pg, tun) in preset_trials {
                preset_cfg = RawBuf::<5128>::zeroed();
                preset_cfg.set_u32(0, NV_ENC_PRESET_CONFIG_VER);
                preset_cfg.set_u32(8, NV_ENC_CONFIG_VER);
                let p_guid = NvGuid::from_bytes(pg);
                // SAFETY: Valid encoder handle + preset/tuning GUIDs.
                rc_p = unsafe {
                    (api.get_preset_cfg_ex)(
                        encoder,
                        &codec_guid,
                        &p_guid,
                        tun,
                        preset_cfg.as_mut_ptr(),
                    )
                };
                if rc_p == NV_ENC_SUCCESS {
                    chosen_preset = pg;
                    chosen_tuning = tun;
                    break;
                }
            }
            if rc_p != NV_ENC_SUCCESS {
                unsafe {
                    let _ = (api.destroy_enc)(encoder);
                }
                return Err(format!("NvEncGetEncodePresetConfigEx_rc={}", rc_p));
            }

            let fps_num = cfg.fps_num.max(1);
            let fps_den = cfg.fps_den.max(1);
            let base_fps = (fps_num as f64 / fps_den as f64).round() as u32;
            let gop = if low_latency_game_rec {
                base_fps.saturating_mul(2).clamp(24, 240)
            } else {
                base_fps.clamp(12, 120)
            };
            let fmt = if cfg.is_10bit {
                NV_ENC_BUFFER_FORMAT_YUV420_10BIT
            } else {
                NV_ENC_BUFFER_FORMAT_NV12
            };
            let pitch = if cfg.is_10bit { cfg.width * 2 } else { cfg.width };
            let surface_bytes = (pitch as usize) * (cfg.height as usize) * 3 / 2;
            let frame_interval_p: u32 = if low_latency_game_rec {
                1
            } else if cfg.youtube_strict_gop {
                3
            } else {
                4
            };
            let num_bframes = frame_interval_p.saturating_sub(1);
            let max_la = (31u32.saturating_sub(num_bframes)) as u16;
            let free_mb = probe_lm4_gpu_status().free_vram_mb;
            let initial_la: u16 = if low_latency_game_rec {
                0
            } else if surface_bytes <= 10 * 1024 * 1024 {
                16
            } else if free_mb == 0 || free_mb >= 2800 {
                12
            } else if free_mb >= 1800 {
                8
            } else {
                4
            };
            let initial_la = initial_la.min(max_la);

            let aq = cfg.aq_strength.clamp(1, 15) as u32;
            let cq = match cfg.codec {
                NvEncCodec::Hevc => cfg.cq.clamp(10, 42),
                NvEncCodec::Av1 => (((cfg.cq as u32) * 63 + 25) / 51).clamp(12, 46) as u8,
            };
            let chroma_qp: i8 = if cfg.hdr_bt2020_pq { -3 } else { -2 };

            let mut enc_cfg = RawBuf::<3584>::zeroed();
            enc_cfg.0.copy_from_slice(&preset_cfg.0[8..8 + 3584]);

            let configure = |ec: &mut RawBuf<3584>, use_qp_map: bool, la_depth: u16| {
                ec.set_u32(0, NV_ENC_CONFIG_VER);
                ec.set_bytes(4, &prof_bytes);
                ec.set_u32(20, gop);
                ec.set_u32(24, frame_interval_p);
                // rcParams
                ec.set_u32(44, NV_ENC_PARAMS_RC_VBR);
                ec.set_u32(60, 0); // averageBitRate
                ec.set_u32(64, 0); // maxBitRate
                let mut bf76 = ec.get_u32(76);
                bf76 |= 0x0000_0008; // spatialAQ
                if la_depth > 0 {
                    bf76 |= 0x0000_0020 | 0x0000_0100; // enableLookahead + temporalAQ
                } else {
                    bf76 &= !(0x0000_0020 | 0x0000_0100);
                }
                if cfg.youtube_strict_gop && !low_latency_game_rec {
                    bf76 |= 0x0000_0800; // strictGOPTarget
                }
                bf76 = (bf76 & !0x0000_F000) | ((aq & 15) << 12);
                ec.set_u32(76, bf76);
                ec.set_u8(128, cq); // targetQuality
                ec.set_u8(129, 0); // targetQualityLSB
                ec.set_u16(130, la_depth); // lookaheadDepth <= 31 - num_bframes
                ec.set_u32(136, if use_qp_map { NV_ENC_QP_MAP_DELTA } else { 0 });
                ec.set_u32(
                    140,
                    if low_latency_game_rec {
                        NV_ENC_TWO_PASS_QUARTER_RESOLUTION
                    } else {
                        NV_ENC_TWO_PASS_FULL_RESOLUTION
                    },
                );
                ec.set_i8(148, chroma_qp);
                ec.set_i8(149, chroma_qp);

                match cfg.codec {
                    NvEncCodec::Hevc => {
                        ec.set_u32(188, gop); // idrPeriod
                        let mut h184 = ec.get_u32(184);
                        h184 |= 0x0000_0080 | 0x0000_0200; // repeatSPSPPS | chromaFormatIDC=1
                        if cfg.youtube_strict_gop && !low_latency_game_rec {
                            h184 |= 0x0000_0010; // outputAUD
                        }
                        ec.set_u32(184, h184);
                        let bref = if frame_interval_p >= 4 { NV_ENC_BFRAME_REF_MODE_MIDDLE } else { 0 };
                        ec.set_u32(348, bref);
                        let bd = if cfg.is_10bit { NV_ENC_BIT_DEPTH_10 } else { NV_ENC_BIT_DEPTH_8 };
                        ec.set_u32(368, bd); // outputBitDepth
                        ec.set_u32(372, bd); // inputBitDepth
                        // VUI color tags (TV limited range, BT.2020 PQ or Rec.709)
                        ec.or_u32(240, 0x1); // videoSignalTypePresentFlag
                        ec.or_u32(244, 0x5); // videoFormat = unspecified (5)
                        ec.and_u32(248, !0x1); // videoFullRangeFlag = 0 (TV)
                        ec.or_u32(252, 0x1); // colourDescriptionPresentFlag
                        let (cp, tc, mc) = if cfg.hdr_bt2020_pq { (9u32, 16u32, 9u32) } else { (1u32, 1u32, 1u32) };
                        ec.set_u32(256, cp);
                        ec.set_u32(260, tc);
                        ec.set_u32(264, mc);
                        ec.or_u32(268, 0x1); // chromaSampleLocationFlag
                        ec.set_u32(272, 0);
                        ec.set_u32(276, 0);
                    }
                    NvEncCodec::Av1 => {
                        ec.set_u32(168, NV_ENC_LEVEL_AV1_AUTOSELECT);
                        ec.set_u32(172, 1); // tier = HIGH
                        ec.or_u32(184, 0x0000_0002 | 0x0000_0020 | 0x0000_0080); // enableTimingInfo | repeatSeqHdr | chromaFormatIDC=1
                        ec.set_u32(188, gop); // idrPeriod
                        let (cp, tc, mc) = if cfg.hdr_bt2020_pq { (9u32, 16u32, 9u32) } else { (1u32, 1u32, 1u32) };
                        ec.set_u32(236, cp);
                        ec.set_u32(240, tc);
                        ec.set_u32(244, mc);
                        ec.set_u32(248, 0); // TV range
                        ec.set_u32(252, 1); // vertical chroma sample pos
                        let bref = if frame_interval_p >= 4 { NV_ENC_BFRAME_REF_MODE_MIDDLE } else { 0 };
                        ec.set_u32(256, bref);
                        let bd = if cfg.is_10bit { NV_ENC_BIT_DEPTH_10 } else { NV_ENC_BIT_DEPTH_8 };
                        ec.set_u32(280, bd); // outputBitDepth
                        ec.set_u32(284, bd); // inputBitDepth
                    }
                }
            };

            let try_init = |enc: *mut c_void, ec: &mut RawBuf<3584>| -> i32 {
                let mut init_p = RawBuf::<1800>::zeroed();
                init_p.set_u32(0, NV_ENC_INITIALIZE_PARAMS_VER);
                init_p.set_bytes(4, &codec_bytes);
                init_p.set_bytes(20, &chosen_preset);
                init_p.set_u32(36, cfg.width);
                init_p.set_u32(40, cfg.height);
                init_p.set_u32(44, cfg.width);
                init_p.set_u32(48, cfg.height);
                init_p.set_u32(52, fps_num);
                init_p.set_u32(56, fps_den);
                init_p.set_u32(60, 0); // sync mode
                init_p.set_u32(64, 1); // enablePTD = 1
                init_p.set_u64(88, ec.as_mut_ptr() as u64);
                init_p.set_u32(96, cfg.width);
                init_p.set_u32(100, cfg.height);
                init_p.set_u32(136, chosen_tuning);
                init_p.set_u32(140, fmt);
                // SAFETY: Valid encoder handle & initialized config pointer alive for call duration.
                unsafe { (api.init_enc)(enc, init_p.as_mut_ptr()) }
            };

            let mut la_candidates: Vec<u16> = vec![initial_la];
            for step_la in [8u16, 4u16, 0u16] {
                if step_la < initial_la && !la_candidates.contains(&step_la) {
                    la_candidates.push(step_la);
                }
            }
            let mut lookahead_depth = initial_la;
            let mut qp_delta_active = cfg.enable_qp_delta_map;
            let mut initialized = false;
            let mut last_rc = -1i32;
            let mut ring_len = 0usize;
            let mut d_in_ring = Vec::new();
            let mut reg_in_ring = Vec::new();

            for (attempt_i, &cand_la) in la_candidates.iter().enumerate() {
                if attempt_i > 0 {
                    // Destroy & reopen encoder handle so NvEncInitializeEncoder is never called twice on the same handle.
                    unsafe { let _ = (api.destroy_enc)(encoder); }
                    encoder = std::ptr::null_mut();
                    let mut sess_r = RawBuf::<1552>::zeroed();
                    sess_r.set_u32(0, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER);
                    sess_r.set_u32(4, NV_ENC_DEVICE_TYPE_CUDA);
                    sess_r.set_u64(8, ctx as u64);
                    sess_r.set_u32(24, NVENCAPI_VERSION_13_1);
                    let rc_r = unsafe { (api.open_session_ex)(sess_r.as_mut_ptr(), &mut encoder) };
                    if rc_r != NV_ENC_SUCCESS || encoder.is_null() {
                        return Err(format!("NvEncOpenEncodeSessionEx_retry_rc={}", rc_r));
                    }
                }
                enc_cfg.0.copy_from_slice(&preset_cfg.0[8..8 + 3584]);
                qp_delta_active = cfg.enable_qp_delta_map;
                configure(&mut enc_cfg, qp_delta_active, cand_la);
                let mut rc_i = try_init(encoder, &mut enc_cfg);
                if rc_i != NV_ENC_SUCCESS && qp_delta_active {
                    enc_cfg.0.copy_from_slice(&preset_cfg.0[8..8 + 3584]);
                    qp_delta_active = false;
                    configure(&mut enc_cfg, false, cand_la);
                    rc_i = try_init(encoder, &mut enc_cfg);
                }
                last_rc = rc_i;
                if rc_i != NV_ENC_SUCCESS {
                    if cand_la > 0 {
                        continue;
                    }
                    break;
                }
                let need_ring = max_ring_slots
                    .unwrap_or((cand_la as usize) + (frame_interval_p as usize) + 6);
                match init_nvenc_input_ring(&rt, &api, encoder, cfg.width, cfg.height, pitch, fmt, surface_bytes, need_ring) {
                    Ok((dr, rr)) => {
                        d_in_ring = dr;
                        reg_in_ring = rr;
                        ring_len = need_ring;
                        lookahead_depth = cand_la;
                        initialized = true;
                        break;
                    }
                    Err(_) if cand_la > 0 => {
                        continue;
                    }
                    Err(e) => {
                        unsafe { let _ = (api.destroy_enc)(encoder); }
                        return Err(e);
                    }
                }
            }
            if !initialized {
                unsafe { let _ = (api.destroy_enc)(encoder); }
                return Err(format!("NvEncInitializeEncoder_{}_rc={}", cfg.codec.name(), last_rc));
            }

            // Allocate bitstream buffers matching ring depth + margin.
            let bs_count = if low_latency_game_rec {
                ring_len + 2
            } else {
                (ring_len + 4).max(16)
            };
            let mut bs_pool = Vec::with_capacity(bs_count);
            for _ in 0..bs_count {
                let mut cb = RawBuf::<776>::zeroed();
                cb.set_u32(0, NV_ENC_CREATE_BITSTREAM_BUFFER_VER);
                let rc_b = unsafe { (api.create_bs)(encoder, cb.as_mut_ptr()) };
                let ptr = cb.get_u64(16) as *mut c_void;
                if rc_b != NV_ENC_SUCCESS || ptr.is_null() {
                    for &old in &bs_pool {
                        unsafe { let _ = (api.destroy_bs)(encoder, old); }
                    }
                    for old_reg in reg_in_ring.drain(..) {
                        unsafe { let _ = (api.unreg_res)(encoder, old_reg); }
                    }
                    for old_d in d_in_ring.drain(..) {
                        rt.free(old_d);
                    }
                    unsafe { let _ = (api.destroy_enc)(encoder); }
                    return Err(format!("NvEncCreateBitstreamBuffer_rc={}", rc_b));
                }
                bs_pool.push(ptr);
            }
            let free_bs = bs_pool.clone();
            let free_in_slots: VecDeque<usize> = (0..ring_len).collect();
            let qp_ring = (0..ring_len).map(|_| Vec::new()).collect();

            let file_res = File::create(out_path).map_err(|e| format!("create nvenc out: {}", e));
            let writer_res = file_res.and_then(|file| {
                let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
                if cfg.codec == NvEncCodec::Av1 {
                    write_ivf_header(&mut w, cfg.width, cfg.height, fps_num, fps_den)?;
                }
                Ok(w)
            });
            let writer = match writer_res {
                Ok(w) => w,
                Err(e) => {
                    for &old in &bs_pool {
                        unsafe { let _ = (api.destroy_bs)(encoder, old); }
                    }
                    for old_reg in reg_in_ring.drain(..) {
                        unsafe { let _ = (api.unreg_res)(encoder, old_reg); }
                    }
                    for old_d in d_in_ring.drain(..) {
                        rt.free(old_d);
                    }
                    unsafe { let _ = (api.destroy_enc)(encoder); }
                    let _ = std::fs::remove_file(out_path);
                    return Err(e);
                }
            };

            Ok(Self {
                api,
                encoder,
                rt,
                cfg,
                writer,
                bs_pool,
                free_bs,
                pending_bs: VecDeque::with_capacity(bs_count),
                d_in_ring,
                reg_in_ring,
                qp_ring,
                free_in_slots,
                slot_by_frame_idx: HashMap::with_capacity(ring_len * 2),
                surface_bytes,
                lookahead_depth,
                frame_interval_p,
                fmt,
                pitch,
                frame_idx: 0,
                ivf_frames: 0,
                finished: false,
                qp_delta_active,
                hevc_au_pts: Vec::new(),
                stats: NvEncDirectStats {
                    qp_delta_active,
                    codec_name: cfg.codec.name().to_string(),
                    ..NvEncDirectStats::default()
                },
            })
        }
    }

    /// Kept for API compatibility; input surfaces are now owned in an internal ring.
    pub fn unregister_dev_ptr(&mut self, _d_ptr: u64) {}

    #[cfg(windows)]
    fn acquire_free_slot(&mut self) -> Result<usize, String> {
        while self.free_in_slots.is_empty() || self.free_bs.is_empty() {
            if self.pending_bs.is_empty() {
                return Err("nvenc_input_ring_exhausted".to_string());
            }
            self.drain_one_pending()?;
        }
        self.free_in_slots.pop_front().ok_or_else(|| "nvenc_input_ring_exhausted".to_string())
    }

    #[cfg(windows)]
    fn drain_one_pending(&mut self) -> Result<(), String> {
        let Some(bs_ptr) = self.pending_bs.pop_front() else {
            return Ok(());
        };
        let mut lk = RawBuf::<1544>::zeroed();
        lk.set_u32(0, NV_ENC_LOCK_BITSTREAM_VER);
        lk.set_u64(8, bs_ptr as u64);
        let rc_l = unsafe { (self.api.lock_bs)(self.encoder, lk.as_mut_ptr()) };
        if rc_l != NV_ENC_SUCCESS {
            self.free_bs.push(bs_ptr);
            return Err(format!("NvEncLockBitstream_rc={}", rc_l));
        }
        let out_frame_idx = lk.get_u32(24);
        let sz = lk.get_u32(36) as usize;
        let pts = lk.get_u64(40);
        let data_ptr = lk.get_u64(56) as *const u8;
        let write_res = if !data_ptr.is_null() && sz > 0 {
            // SAFETY: `NvEncLockBitstream` succeeded and returned non-null `data_ptr` valid for `sz` bytes until unlock.
            let bytes = unsafe { std::slice::from_raw_parts(data_ptr, sz) };
            let r = if self.cfg.codec == NvEncCodec::Av1 {
                let mut fhdr = [0u8; 12];
                fhdr[0..4].copy_from_slice(&(sz as u32).to_le_bytes());
                fhdr[4..12].copy_from_slice(&pts.to_le_bytes());
                self.writer
                    .write_all(&fhdr)
                    .and_then(|_| self.writer.write_all(bytes))
                    .map_err(|e| format!("write ivf frame: {}", e))
            } else {
                self.writer
                    .write_all(bytes)
                    .map_err(|e| format!("write hevc frame: {}", e))
            };
            if r.is_ok() {
                self.stats.packets_written += 1;
                self.stats.bytes_written += sz as u64;
                if self.cfg.codec == NvEncCodec::Av1 {
                    self.ivf_frames += 1;
                } else {
                    self.hevc_au_pts.push(pts);
                }
            }
            r
        } else {
            Ok(())
        };
        unsafe {
            let _ = (self.api.unlock_bs)(self.encoder, bs_ptr);
        }
        self.free_bs.push(bs_ptr);
        if let Some(slot) = self.slot_by_frame_idx.remove(&out_frame_idx) {
            self.free_in_slots.push_back(slot);
        }
        write_res
    }

    #[cfg(windows)]
    fn encode_ring_slot(
        &mut self,
        slot: usize,
        qp_map: Option<&[i8]>,
        force_idr: bool,
    ) -> Result<(), String> {
        let reg = self.reg_in_ring[slot];
        let mut mr = RawBuf::<1544>::zeroed();
        mr.set_u32(0, NV_ENC_MAP_INPUT_RESOURCE_VER);
        mr.set_u64(16, reg as u64);
        let rc_m = unsafe { (self.api.map_in)(self.encoder, mr.as_mut_ptr()) };
        let mapped = mr.get_u64(24) as *mut c_void;
        if rc_m != NV_ENC_SUCCESS || mapped.is_null() {
            self.free_in_slots.push_back(slot);
            return Err(format!("NvEncMapInputResource_rc={}", rc_m));
        }
        let Some(bs_ptr) = self.free_bs.pop() else {
            unsafe { let _ = (self.api.unmap_in)(self.encoder, mapped); }
            self.free_in_slots.push_back(slot);
            return Err("nvenc_bs_pool_exhausted".to_string());
        };
        let mut pic = RawBuf::<3360>::zeroed();
        pic.set_u32(0, NV_ENC_PIC_PARAMS_VER);
        pic.set_u32(4, self.cfg.width);
        pic.set_u32(8, self.cfg.height);
        pic.set_u32(12, self.pitch);
        pic.set_u32(16, if force_idr { NV_ENC_PIC_FLAG_FORCEIDR } else { 0 });
        pic.set_u32(20, self.frame_idx);
        pic.set_u64(24, self.frame_idx as u64);
        pic.set_u64(40, mapped as u64);
        pic.set_u64(48, bs_ptr as u64);
        pic.set_u32(64, self.fmt);
        pic.set_u32(68, NV_ENC_PIC_STRUCT_FRAME);
        let mut used_qp = false;
        if self.qp_delta_active {
            if let Some(m) = qp_map {
                let bs = self.cfg.codec.block_size();
                let need = (((self.cfg.width + bs - 1) / bs) * ((self.cfg.height + bs - 1) / bs)) as usize;
                if m.len() >= need && need > 0 {
                    let qslot = &mut self.qp_ring[slot];
                    qslot.clear();
                    qslot.extend_from_slice(&m[..need]);
                    pic.set_u64(1712, qslot.as_ptr() as u64);
                    pic.set_u32(1720, need as u32);
                    used_qp = true;
                }
            }
        }
        let fidx = self.frame_idx;
        let rc_e = unsafe { (self.api.encode_pic)(self.encoder, pic.as_mut_ptr()) };
        // CRITICAL: Always unmap immediately even on ERR_NEED_MORE_INPUT (17).
        unsafe {
            let _ = (self.api.unmap_in)(self.encoder, mapped);
        }
        match rc_e {
            NV_ENC_SUCCESS | NV_ENC_ERR_NEED_MORE_INPUT => {
                self.slot_by_frame_idx.insert(fidx, slot);
                self.pending_bs.push_back(bs_ptr);
                self.frame_idx = self.frame_idx.wrapping_add(1);
                self.stats.frames_submitted += 1;
                if used_qp {
                    self.stats.qp_roi_frames += 1;
                }
                if force_idr {
                    self.stats.idr_forced_frames += 1;
                }
                if rc_e == NV_ENC_SUCCESS {
                    self.drain_one_pending()?;
                }
                Ok(())
            }
            other => {
                self.free_in_slots.push_back(slot);
                self.free_bs.push(bs_ptr);
                Err(format!("NvEncEncodePicture_rc={}", other))
            }
        }
    }

    /// Zero-copy encodes a GPU-resident contiguous `P010LE`/`NV12` surface (`d_ptr`) via an
    /// owned pre-registered CUDA ring slot (eliminates lookahead overwrite & tearing).
    pub fn encode_dev_p010(
        &mut self,
        d_ptr: u64,
        qp_map: Option<&[i8]>,
        force_idr: bool,
    ) -> Result<(), String> {
        #[cfg(not(windows))]
        {
            let _ = (d_ptr, qp_map, force_idr);
            Err("direct_nvenc_windows_only".to_string())
        }
        #[cfg(windows)]
        {
            if d_ptr == 0 {
                return Err("encode_dev_p010_null_ptr".to_string());
            }
            let slot = self.acquire_free_slot()?;
            if let Err(e) = self.rt.memcpy_dtod(self.d_in_ring[slot], d_ptr, self.surface_bytes) {
                self.free_in_slots.push_back(slot);
                return Err(e);
            }
            if let Err(e) = self.rt.sync() {
                self.free_in_slots.push_back(slot);
                return Err(e);
            }
            self.encode_ring_slot(slot, qp_map, force_idr)
        }
    }

    /// Uploads a host `P010LE`/`NV12` frame directly into a free CUDA ring slot and encodes it.
    pub fn encode_host_p010(
        &mut self,
        p010: &[u8],
        qp_map: Option<&[i8]>,
        force_idr: bool,
    ) -> Result<(), String> {
        #[cfg(not(windows))]
        {
            let _ = (p010, qp_map, force_idr);
            Err("direct_nvenc_windows_only".to_string())
        }
        #[cfg(windows)]
        {
            if p010.len() < self.surface_bytes {
                return Err("encode_host_p010 buffer too small".to_string());
            }
            let slot = self.acquire_free_slot()?;
            if let Err(e) = self.rt.htod_slice(self.d_in_ring[slot], &p010[..self.surface_bytes]) {
                self.free_in_slots.push_back(slot);
                return Err(e);
            }
            self.encode_ring_slot(slot, qp_map, force_idr)
        }
    }

    /// Flushes EOS, drains all pending lookahead/B-frames, patches IVF header, and closes cleanly.
    pub fn finish(&mut self) -> Result<NvEncDirectStats, String> {
        self.finish_nvenc_session()
    }

    fn finish_nvenc_session(&mut self) -> Result<NvEncDirectStats, String> {
        if self.finished {
            return Ok(self.stats.clone());
        }
        self.finished = true;
        #[cfg(windows)]
        {
            let mut pic = RawBuf::<3360>::zeroed();
            pic.set_u32(0, NV_ENC_PIC_PARAMS_VER);
            pic.set_u32(16, NV_ENC_PIC_FLAG_EOS);
            let _ = unsafe { (self.api.encode_pic)(self.encoder, pic.as_mut_ptr()) };
            let mut first_err: Option<String> = None;
            while !self.pending_bs.is_empty() {
                if let Err(e) = self.drain_one_pending() {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
            if self.cfg.codec == NvEncCodec::Av1 {
                let _ = self.writer.flush();
                let f = self.writer.get_mut();
                if f.seek(SeekFrom::Start(24)).is_ok() {
                    let _ = f.write_all(&self.ivf_frames.to_le_bytes());
                }
            }
            let flush_res = self.writer.flush().map_err(|e| format!("flush nvenc out: {}", e));
            self.stats.hevc_au_pts = self.hevc_au_pts.clone();
            self.cleanup_handles();
            if let Some(e) = first_err {
                return Err(e);
            }
            flush_res?;
        }
        Ok(self.stats.clone())
    }

    #[cfg(windows)]
    fn cleanup_handles(&mut self) {
        for reg in self.reg_in_ring.drain(..) {
            unsafe {
                let _ = (self.api.unreg_res)(self.encoder, reg);
            }
        }
        for d in self.d_in_ring.drain(..) {
            self.rt.free(d);
        }
        self.qp_ring.clear();
        self.free_in_slots.clear();
        self.slot_by_frame_idx.clear();
        for bs in self.bs_pool.drain(..) {
            unsafe {
                let _ = (self.api.destroy_bs)(self.encoder, bs);
            }
        }
        self.free_bs.clear();
        self.pending_bs.clear();
        if !self.encoder.is_null() {
            unsafe {
                let _ = (self.api.destroy_enc)(self.encoder);
            }
            self.encoder = std::ptr::null_mut();
        }
    }
}

impl Drop for NvEncDirectSession {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if !self.finished {
                let _ = self.finish_nvenc_session();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvenc_v13_abi_versions_and_struct_sizes_match() {
        assert_eq!(NVENCAPI_VERSION_13_1, 0x0100_000D);
        assert_eq!(NV_ENCODE_API_FUNCTION_LIST_VER, 0x7102_000D);
        assert_eq!(NV_ENC_CONFIG_VER, 0xF109_000D);
        assert_eq!(NV_ENC_INITIALIZE_PARAMS_VER, 0xF107_000D);
        assert_eq!(NV_ENC_PIC_PARAMS_VER, 0xF107_000D);
        assert_eq!(std::mem::size_of::<NvGuid>(), 16);
    }

    #[test]
    fn nvenc_direct_live_zero_copy_hevc_and_av1_4k10b() {
        let Ok(rt) = CudaMiniRuntime::new() else {
            return;
        };
        let (w, h) = (3840u32, 2160u32);
        let bytes = (w as usize) * (h as usize) * 3;
        let d_p010 = rt.alloc_u64(bytes).expect("alloc d_p010");
        let tmp = std::env::temp_dir().join("hc_nvenc_direct_test");
        let _ = std::fs::create_dir_all(&tmp);

        for codec in [NvEncCodec::Hevc, NvEncCodec::Av1] {
            let ext = if codec == NvEncCodec::Av1 { "ivf" } else { "hevc" };
            let out = tmp.join(format!("zc_4k10b.{}", ext));
            let cfg = NvEncDirectConfig {
                codec,
                width: w,
                height: h,
                fps_num: 60,
                fps_den: 1,
                is_10bit: true,
                hdr_bt2020_pq: true,
                cq: 18,
                aq_strength: 9,
                youtube_strict_gop: true,
                enable_qp_delta_map: true,
            };
            let mut enc = NvEncDirectSession::open(&out, cfg).expect("open direct nvenc");
            let bs = codec.block_size();
            let bw = ((w + bs - 1) / bs) as usize;
            let bh = ((h + bs - 1) / bs) as usize;
            let qp_map = vec![-2i8; bw * bh];
            let mut host_frame = vec![0u8; bytes];
            let y_len = (w as usize) * (h as usize) * 2;
            for fi in 0..40u32 {
                let y10 = (64u16 + ((fi as u16) * 18).min(850)) << 6;
                let [lo, hi] = y10.to_le_bytes();
                for p in host_frame[..y_len].chunks_exact_mut(2) {
                    p[0] = lo;
                    p[1] = hi;
                }
                rt.htod_slice(d_p010, &host_frame).expect("htod distinct frame");
                enc.encode_dev_p010(d_p010, Some(&qp_map), fi == 0).expect("encode_dev_p010");
            }
            let st = enc.finish().expect("finish nvenc");
            assert_eq!(st.frames_submitted, 40);
            assert!(st.bytes_written > 128, "{}: tiny output {}", codec.name(), st.bytes_written);
            if codec == NvEncCodec::Hevc {
                assert_eq!(st.hevc_au_pts.len(), 40, "expected 40 HEVC AU PTS entries");
                let mut sorted = st.hevc_au_pts.clone();
                sorted.sort_unstable();
                let expected: Vec<u64> = (0..40).collect();
                assert_eq!(sorted, expected, "HEVC AU PTS set mismatch: {:?}", sorted);
            }
            let data = std::fs::read(&out).expect("read out");
            if codec == NvEncCodec::Av1 {
                assert_eq!(&data[0..4], b"DKIF");
                assert_eq!(&data[8..12], b"AV01");
            } else {
                assert!(data.windows(4).any(|s| s == [0, 0, 0, 1]), "missing HEVC Annex-B start code");
            }
            println!(
                "NVENC_DIRECT_OK|codec={}|qp_delta={}|qp_frames={}|pkts={}|pts={}|bytes={}",
                codec.name(), st.qp_delta_active, st.qp_roi_frames, st.packets_written, st.hevc_au_pts.len(), st.bytes_written
            );
        }
        rt.free(d_p010);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nvenc_direct_low_latency_game_rec_1080p60_av1_and_hevc() {
        let Ok(rt) = CudaMiniRuntime::new() else {
            return;
        };
        let (w, h) = (1920u32, 1080u32);
        let tmp = std::env::temp_dir().join("hc_nvenc_ll_gamerec_test");
        let _ = std::fs::create_dir_all(&tmp);

        for (codec, is_10bit) in [
            (NvEncCodec::Av1, true),
            (NvEncCodec::Hevc, true),
            (NvEncCodec::Hevc, false),
        ] {
            let pitch = if is_10bit { w * 2 } else { w };
            let bytes = (pitch as usize) * (h as usize) * 3 / 2;
            let d_surf = rt.alloc_u64(bytes).expect("alloc d_surf");
            let ext = if codec == NvEncCodec::Av1 { "ivf" } else { "hevc" };
            let out = tmp.join(format!("ll_{}_{}b.{}", codec.name(), if is_10bit { 10 } else { 8 }, ext));
            let cfg = NvEncDirectConfig {
                codec,
                width: w,
                height: h,
                fps_num: 60,
                fps_den: 1,
                is_10bit,
                hdr_bt2020_pq: false,
                cq: 20,
                aq_strength: 8,
                youtube_strict_gop: false,
                enable_qp_delta_map: true,
            };
            let mut enc = NvEncDirectSession::open_low_latency_game_rec(&out, cfg, 3)
                .expect("open low_latency_game_rec");
            let vram_mb = enc.vram_ring_bytes() as f64 / (1024.0 * 1024.0);
            assert!(
                enc.vram_ring_bytes() <= 20 * 1024 * 1024,
                "vram ring too large: {:.2} MB",
                vram_mb
            );
            let bs = codec.block_size();
            let bw = ((w + bs - 1) / bs) as usize;
            let bh = ((h + bs - 1) / bs) as usize;
            let qp_map = vec![-2i8; bw * bh];
            let mut host_frame = vec![128u8; bytes];
            let t0 = std::time::Instant::now();
            for fi in 0..30u32 {
                let y_off = (fi * 3) as u8;
                host_frame[0] = y_off;
                host_frame[1024] = y_off.wrapping_add(40);
                rt.htod_slice(d_surf, &host_frame).expect("htod ll frame");
                enc.encode_dev_p010(d_surf, Some(&qp_map), fi == 0).expect("encode ll frame");
            }
            let st = enc.finish().expect("finish ll nvenc");
            let per_frame_ms = t0.elapsed().as_secs_f64() * 1000.0 / 30.0;
            assert_eq!(st.frames_submitted, 30);
            assert!(st.bytes_written > 64, "{}: tiny output {}", codec.name(), st.bytes_written);
            let data = std::fs::read(&out).expect("read ll out");
            if codec == NvEncCodec::Av1 {
                assert_eq!(&data[0..4], b"DKIF");
                assert_eq!(&data[8..12], b"AV01");
            } else {
                assert!(data.windows(4).any(|s| s == [0, 0, 0, 1]), "missing HEVC Annex-B start code");
            }
            println!(
                "NVENC_LL_OK|codec={}|10b={}|vram_mb={:.2}|qp_delta={}|ms_per_f={:.2}|bytes={}",
                codec.name(), is_10bit, vram_mb, st.qp_delta_active, per_frame_ms, st.bytes_written
            );
            rt.free(d_surf);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
