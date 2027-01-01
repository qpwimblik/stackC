//! Stage RT-1: Zero-Dependency Native `nvapi64.dll` DRS & DLSS 4 Transformer Override Engine.
//!
//! Directly queries and optionally updates NVIDIA Driver Profile Settings (DRS) via
//! `nvapi_QueryInterface` for:
//! - DLSS 4 Super Resolution Override (`0x10E41E01`) + Preset K (`0x10E41DF3 = 0x0B`)
//! - DLSS 4 Ray Reconstruction Override (`0x10E41E02`) + Preset K (`0x10E41DF7 = 0x0B`)
//! - DLSS 4 Frame Generation Override (`0x10E41E03 = 1`)
//! - Shader Cache Enable (`0x00198FFF = 1`) & Size (`0x00AC8497`)
//! - Per-Game Resizable BAR (`0x000F00BA = 1`), Pre-Render Limit (`0x007BA09E = 1`),
//!   and Texture LOD Bias (`0x00738E8F = -0.5`)
//!
//! Anti-cheat safe: zero DLL injection into games, zero game-binary modification.
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::ffi::c_void;
use std::path::Path;

pub use stackc::hf_linalg_ext::exact_hypervolume_3d;
pub use stackc::hf_vision::measure_tile_seam_ratio;

// ============================================================================
// 1. Verified NVAPI QueryInterface & DRS Setting IDs
// ============================================================================

pub const NVAPI_INITIALIZE: u32 = 0x0150_E828;
pub const NVAPI_UNLOAD: u32 = 0xD22B_DD7E;
pub const NVAPI_DRS_CREATE_SESSION: u32 = 0x0694_D52E;
pub const NVAPI_DRS_DESTROY_SESSION: u32 = 0xDAD9_CFF8;
pub const NVAPI_DRS_LOAD_SETTINGS: u32 = 0x375D_BD6B;
pub const NVAPI_DRS_SAVE_SETTINGS: u32 = 0xFCBC_7E14;
pub const NVAPI_DRS_GET_BASE_PROFILE: u32 = 0xDA84_66A0;
pub const NVAPI_DRS_FIND_PROFILE_BY_NAME: u32 = 0x7E4A_9A0B;
pub const NVAPI_DRS_FIND_APPLICATION_BY_NAME: u32 = 0xEEE5_66B2;
pub const NVAPI_DRS_CREATE_PROFILE: u32 = 0xCC17_6068;
pub const NVAPI_DRS_CREATE_APPLICATION: u32 = 0x4347_A9DE;
pub const NVAPI_DRS_DELETE_PROFILE_SETTING: u32 = 0xE4A2_6362;
pub const NVAPI_DRS_GET_SETTING: u32 = 0x73BF_8338;
pub const NVAPI_DRS_SET_SETTING: u32 = 0x577D_D202;

pub const NVAPI_OK: i32 = 0;
pub const NVAPI_SETTING_NOT_FOUND_IN_PROFILE: i32 = -160;
pub const NVAPI_ACCESS_DENIED: i32 = -163;

pub const DRS_NGX_DLSS_SR_OVERRIDE: u32 = 0x10E4_1E01;
pub const DRS_NGX_DLSS_RR_OVERRIDE: u32 = 0x10E4_1E02;
pub const DRS_NGX_DLSS_FG_OVERRIDE: u32 = 0x10E4_1E03;
pub const DRS_NGX_DLSS_SR_PRESET: u32 = 0x10E4_1DF3;
pub const DRS_NGX_DLSS_SR_SCALING_RATIO: u32 = 0x10E4_1DF5;
pub const DRS_NGX_DLSS_SR_MODE: u32 = 0x10AF_B768;
pub const DRS_DLSS_SR_MODE_CUSTOM: u32 = 5;
pub const DRS_NGX_DLSS_RR_MODE: u32 = 0x10BD_9423;
pub const DRS_NGX_DLSS_FORCE_DLAA: u32 = 0x10E4_1DF4;
pub const DRS_NGX_DLSS_RR_PRESET: u32 = 0x10E4_1DF7;
pub const DRS_NGX_DLSS_FG_PRESET: u32 = 0x10E4_1DF1;
pub const DRS_DLSS_PRESET_J: u32 = 0x0000_000A;
pub const DRS_DLSS_PRESET_K: u32 = 0x0000_000B;
pub const DRS_DLSS_PRESET_L: u32 = 0x0000_000C;
pub const DRS_DLSS_PRESET_M: u32 = 0x0000_000D;
pub const DRS_DLSS_PRESET_LATEST: u32 = 0x00FF_FFFF;

pub const DRS_VSYNC_MODE: u32 = 0x00A8_79CF;
pub const DRS_VSYNC_FORCE_ON: u32 = 0x4781_4940;
pub const DRS_LOW_LATENCY_MODE: u32 = 0x0005_F543;
pub const DRS_LLM_ON: u32 = 1;
pub const DRS_FRL_V3: u32 = 0x1083_5002;
pub const DRS_POWER_MANAGEMENT_MODE: u32 = 0x1057_EB71;
pub const DRS_PSTATE_PREFER_MAX_PERF: u32 = 1;

pub const DRS_RBAR_ENABLE: u32 = 0x000F_00BA;
pub const DRS_SHADER_CACHE_ENABLE: u32 = 0x0019_8FFF;
pub const DRS_SHADER_CACHE_SIZE: u32 = 0x00AC_8497;
pub const DRS_SHADER_CACHE_UNLIMITED: u32 = 0xFFFF_FFFF;
pub const DRS_PRERENDER_LIMIT: u32 = 0x007B_A09E;
pub const DRS_LOD_BIAS_ADJUST: u32 = 0x0073_8E8F;
pub const DRS_LOD_BIAS_NEG_HALF: u32 = (-4i32) as u32;
pub const DRS_ANISO_MODE_SELECTOR: u32 = 0x10D2_BB16;
pub const DRS_ANISO_MODE_LEVEL: u32 = 0x101E_61A9;
pub const DRS_TEXFILTER_NO_NEG_LODBIAS: u32 = 0x0019_BB68;

const NVDRS_DWORD_TYPE: u32 = 0;
const NVAPI_UNICODE_STRING_MAX: usize = 2048;
const NVDRS_BINARY_UNION_BYTES: usize = 4100;

/// Exact ABI layout for `NVDRS_SETTING_V1` (12,320 bytes, `version = 0x0001_3020`).
#[repr(C)]
pub struct NvDrsSettingV1 {
    pub version: u32,
    pub setting_name: [u16; NVAPI_UNICODE_STRING_MAX],
    pub setting_id: u32,
    pub setting_type: u32,
    pub setting_location: u32,
    pub is_current_predefined: u32,
    pub is_predefined_valid: u32,
    pub predefined_raw: [u8; NVDRS_BINARY_UNION_BYTES],
    pub current_raw: [u8; NVDRS_BINARY_UNION_BYTES],
}

impl NvDrsSettingV1 {
    pub fn version_val() -> u32 {
        (std::mem::size_of::<Self>() as u32) | (1u32 << 16)
    }

    pub fn new_query(setting_id: u32) -> Self {
        Self::new_dword(setting_id, 0)
    }

    pub fn new_dword(setting_id: u32, val: u32) -> Self {
        let mut s = Self {
            version: Self::version_val(),
            setting_name: [0u16; NVAPI_UNICODE_STRING_MAX],
            setting_id,
            setting_type: NVDRS_DWORD_TYPE,
            setting_location: 0,
            is_current_predefined: 0,
            is_predefined_valid: 0,
            predefined_raw: [0u8; NVDRS_BINARY_UNION_BYTES],
            current_raw: [0u8; NVDRS_BINARY_UNION_BYTES],
        };
        let b = val.to_le_bytes();
        s.current_raw[0..4].copy_from_slice(&b);
        s
    }

    #[inline]
    pub fn current_u32(&self) -> u32 {
        u32::from_le_bytes([
            self.current_raw[0],
            self.current_raw[1],
            self.current_raw[2],
            self.current_raw[3],
        ])
    }
}

/// Exact ABI layout for `NVDRS_APPLICATION_V1` used by `NvAPI_DRS_FindApplicationByName`.
#[repr(C)]
struct NvDrsApplicationV1 {
    version: u32,
    is_predefined: u32,
    app_name: [u16; NVAPI_UNICODE_STRING_MAX],
    user_friendly_name: [u16; NVAPI_UNICODE_STRING_MAX],
    launcher: [u16; NVAPI_UNICODE_STRING_MAX],
}

impl NvDrsApplicationV1 {
    fn new_zeroed() -> Self {
        Self {
            version: (std::mem::size_of::<Self>() as u32) | (1u32 << 16),
            is_predefined: 0,
            app_name: [0u16; NVAPI_UNICODE_STRING_MAX],
            user_friendly_name: [0u16; NVAPI_UNICODE_STRING_MAX],
            launcher: [0u16; NVAPI_UNICODE_STRING_MAX],
        }
    }
}

/// Exact ABI layout for `NVDRS_PROFILE_V1` (4,116 bytes, `version = 0x0001_1014`).
#[repr(C)]
pub struct NvDrsProfileV1 {
    pub version: u32,
    pub profile_name: [u16; NVAPI_UNICODE_STRING_MAX],
    pub gpu_support: u32,
    pub is_predefined: u32,
    pub num_of_apps: u32,
    pub num_of_settings: u32,
}

impl NvDrsProfileV1 {
    pub fn version_val() -> u32 {
        (std::mem::size_of::<Self>() as u32) | (1u32 << 16)
    }

    pub fn new_named(name: &str) -> Self {
        let mut p = Self {
            version: Self::version_val(),
            profile_name: [0u16; NVAPI_UNICODE_STRING_MAX],
            gpu_support: 0x0000_0001, // NVDRS_GPU_SUPPORT_GEFORCE
            is_predefined: 0,
            num_of_apps: 0,
            num_of_settings: 0,
        };
        for (i, u) in name.encode_utf16().take(NVAPI_UNICODE_STRING_MAX - 1).enumerate() {
            p.profile_name[i] = u;
        }
        p
    }
}

// ============================================================================
// 2. NGX DLSS 4 Payload Scanner
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct NgxDlss4Inventory {
    pub models_root_exists: bool,
    pub dlss_sr_ok: bool,
    pub dlss_rr_ok: bool,
    pub dlss_fg_ok: bool,
    pub dlss_override_ok: bool,
    pub sl_dlss_override_ok: bool,
    pub sl_dlss_d_override_ok: bool,
    pub sl_dlss_g_override_ok: bool,
    pub sl_reflex_override_ok: bool,
    pub present_count: usize,
    pub dlss45_gen2_ok: bool,
    pub max_dlss_model_mb: f32,
}

fn find_max_dlss_model_mb(models_root: &Path) -> f32 {
    let ver_root = models_root.join("dlss").join("versions");
    let Ok(vers) = std::fs::read_dir(&ver_root) else {
        return 0.0;
    };
    let mut max_bytes = 0u64;
    for ver in vers.flatten() {
        let files_dir = ver.path().join("files");
        let Ok(files) = std::fs::read_dir(&files_dir) else {
            continue;
        };
        for f in files.flatten() {
            if let Ok(meta) = f.metadata() {
                if meta.is_file() && meta.len() > max_bytes {
                    max_bytes = meta.len();
                }
            }
        }
    }
    (max_bytes as f32) / (1024.0 * 1024.0)
}

/// Probes `C:\ProgramData\NVIDIA\NGX\models\` for installed DLSS 4 / 4.5 override payloads.
pub fn probe_ngx_dlss4_payloads() -> NgxDlss4Inventory {
    let root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models");
    if !root.exists() {
        return NgxDlss4Inventory::default();
    }
    let has = |sub: &str| root.join(sub).exists();
    let max_mb = find_max_dlss_model_mb(root);
    let mut inv = NgxDlss4Inventory {
        models_root_exists: true,
        dlss_sr_ok: has("dlss"),
        dlss_rr_ok: has("dlssd"),
        dlss_fg_ok: has("dlssg"),
        dlss_override_ok: has("dlss_override"),
        sl_dlss_override_ok: has("sl_dlss_override_0"),
        sl_dlss_d_override_ok: has("sl_dlss_d_override_0"),
        sl_dlss_g_override_ok: has("sl_dlss_g_override_0"),
        sl_reflex_override_ok: has("sl_reflex_override_0"),
        present_count: 0,
        dlss45_gen2_ok: max_mb >= 60.0,
        max_dlss_model_mb: max_mb,
    };
    let flags = [
        inv.dlss_sr_ok,
        inv.dlss_rr_ok,
        inv.dlss_fg_ok,
        inv.dlss_override_ok,
        inv.sl_dlss_override_ok,
        inv.sl_dlss_d_override_ok,
        inv.sl_dlss_g_override_ok,
        inv.sl_reflex_override_ok,
    ];
    inv.present_count = flags.iter().filter(|&&f| f).count();
    inv
}

/// Exact mathematically optimal texture mipmap LOD bias `log2(s)` quantized to NVDRS `1/8` steps.
#[inline]
pub fn exact_dlss_lod_bias_steps(scale_pct: u32) -> (i32, f32) {
    let s = (scale_pct.clamp(33, 100) as f32) / 100.0;
    let steps = (8.0 * s.log2()).round().clamp(-16.0, 0.0) as i32;
    (steps, (steps as f32) * 0.125)
}

/// Ada-aware optimal DLSS Transformer preset selection (`K` for high scale, `M`/`L` for DLSS 4.5).
#[inline]
pub fn select_ada_optimal_dlss_preset(scale_pct: u32, dlss45_gen2_ok: bool) -> (u32, &'static str) {
    let s = scale_pct.clamp(33, 100);
    if s >= 65 {
        (DRS_DLSS_PRESET_K, "K_AdaFastTransformer")
    } else if s >= 46 {
        if dlss45_gen2_ok {
            (DRS_DLSS_PRESET_M, "M_DLSS45_BalancedPerf")
        } else {
            (DRS_DLSS_PRESET_K, "K_AdaFastTransformer")
        }
    } else if dlss45_gen2_ok {
        (DRS_DLSS_PRESET_L, "L_DLSS45_UltraPerf4K")
    } else {
        (DRS_DLSS_PRESET_K, "K_AdaFastTransformer")
    }
}

// ============================================================================
// 3. Dynamic `nvapi64.dll` RAII DRS Session
// ============================================================================

#[cfg(windows)]
mod nvapi_ffi {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetProcAddress(module: isize, name: *const u8) -> *const c_void;
    }

    pub type QueryInterfaceFn = unsafe extern "C" fn(u32) -> *const c_void;
    pub type InitializeFn = unsafe extern "C" fn() -> i32;
    pub type DrsCreateSessionFn = unsafe extern "C" fn(*mut usize) -> i32;
    pub type DrsDestroySessionFn = unsafe extern "C" fn(usize) -> i32;
    pub type DrsLoadSettingsFn = unsafe extern "C" fn(usize) -> i32;
    pub type DrsSaveSettingsFn = unsafe extern "C" fn(usize) -> i32;
    pub type DrsGetBaseProfileFn = unsafe extern "C" fn(usize, *mut usize) -> i32;
    pub type DrsFindProfileByNameFn = unsafe extern "C" fn(usize, *const u16, *mut usize) -> i32;
    pub type DrsFindAppByNameFn =
        unsafe extern "C" fn(usize, *const u16, *mut usize, *mut NvDrsApplicationV1) -> i32;
    pub type DrsCreateProfileFn =
        unsafe extern "C" fn(usize, *mut NvDrsProfileV1, *mut usize) -> i32;
    pub type DrsCreateAppFn =
        unsafe extern "C" fn(usize, usize, *mut NvDrsApplicationV1) -> i32;
    pub type DrsDeleteSettingFn = unsafe extern "C" fn(usize, usize, u32) -> i32;
    pub type DrsGetSettingFn =
        unsafe extern "C" fn(usize, usize, u32, *mut NvDrsSettingV1) -> i32;
    pub type DrsSetSettingFn = unsafe extern "C" fn(usize, usize, *mut NvDrsSettingV1) -> i32;

    /// SAFETY: `qi` must be a valid `nvapi_QueryInterface` symbol from live `nvapi64.dll`.
    pub unsafe fn resolve<T: Copy>(qi: QueryInterfaceFn, id: u32, label: &str) -> Result<T, String> {
        let ptr = qi(id);
        if ptr.is_null() {
            return Err(format!("nvapi_missing:{label}"));
        }
        if std::mem::size_of::<T>() != std::mem::size_of::<*const c_void>() {
            return Err("nvapi_ptr_size_mismatch".to_string());
        }
        // SAFETY: `ptr` is non-null from `nvapi_QueryInterface` and matches `T` pointer size.
        Ok(std::mem::transmute_copy(&ptr))
    }

    pub fn to_nv_unicode(s: &str) -> [u16; NVAPI_UNICODE_STRING_MAX] {
        let mut buf = [0u16; NVAPI_UNICODE_STRING_MAX];
        for (i, u) in s.encode_utf16().take(NVAPI_UNICODE_STRING_MAX - 1).enumerate() {
            buf[i] = u;
        }
        buf
    }
}

pub struct NvApiDrsSession {
    #[cfg(windows)]
    session: usize,
    #[cfg(windows)]
    base_profile: usize,
    #[cfg(windows)]
    destroy: nvapi_ffi::DrsDestroySessionFn,
    #[cfg(windows)]
    save: nvapi_ffi::DrsSaveSettingsFn,
    #[cfg(windows)]
    find_profile: Option<nvapi_ffi::DrsFindProfileByNameFn>,
    #[cfg(windows)]
    find_app: Option<nvapi_ffi::DrsFindAppByNameFn>,
    #[cfg(windows)]
    create_profile: Option<nvapi_ffi::DrsCreateProfileFn>,
    #[cfg(windows)]
    create_app: Option<nvapi_ffi::DrsCreateAppFn>,
    #[cfg(windows)]
    delete_setting_fn: Option<nvapi_ffi::DrsDeleteSettingFn>,
    #[cfg(windows)]
    get_setting: nvapi_ffi::DrsGetSettingFn,
    #[cfg(windows)]
    set_setting: nvapi_ffi::DrsSetSettingFn,
}

impl NvApiDrsSession {
    pub fn connect_drs() -> Result<Self, String> {
        #[cfg(not(windows))]
        {
            Err("nvapi_windows_only".to_string())
        }
        #[cfg(windows)]
        {
            // SAFETY: Dynamically loads official NVIDIA driver library `nvapi64.dll` ONCE per process
            // (never calls `NvAPI_Unload()` so cached driver state stays valid for all threads).
            unsafe {
                static NVAPI_QI: std::sync::OnceLock<Result<nvapi_ffi::QueryInterfaceFn, String>> =
                    std::sync::OnceLock::new();
                let qi = match NVAPI_QI.get_or_init(|| {
                    let lib = stackc::deep_hw::load_system_dll_a(b"nvapi64.dll\0");
                    if lib == 0 {
                        return Err("nvapi64_not_found".to_string());
                    }
                    let qi_raw = nvapi_ffi::GetProcAddress(lib, c"nvapi_QueryInterface".as_ptr().cast());
                    if qi_raw.is_null() {
                        return Err("nvapi_QueryInterface_missing".to_string());
                    }
                    // SAFETY: `qi_raw` is non-null exported `nvapi_QueryInterface` with C ABI signature.
                    let qi: nvapi_ffi::QueryInterfaceFn = std::mem::transmute_copy(&qi_raw);
                    let init: nvapi_ffi::InitializeFn =
                        nvapi_ffi::resolve(qi, NVAPI_INITIALIZE, "Initialize")?;
                    let rc_init = init();
                    if rc_init != NVAPI_OK {
                        return Err(format!("NvAPI_Initialize_rc={rc_init}"));
                    }
                    Ok(qi)
                }) {
                    Ok(q) => *q,
                    Err(e) => return Err(e.clone()),
                };
                let create: nvapi_ffi::DrsCreateSessionFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_CREATE_SESSION, "DRS_CreateSession")?;
                let destroy: nvapi_ffi::DrsDestroySessionFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_DESTROY_SESSION, "DRS_DestroySession")?;
                let load: nvapi_ffi::DrsLoadSettingsFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_LOAD_SETTINGS, "DRS_LoadSettings")?;
                let save: nvapi_ffi::DrsSaveSettingsFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_SAVE_SETTINGS, "DRS_SaveSettings")?;
                let get_base: nvapi_ffi::DrsGetBaseProfileFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_GET_BASE_PROFILE, "DRS_GetBaseProfile")?;
                let get_setting: nvapi_ffi::DrsGetSettingFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_GET_SETTING, "DRS_GetSetting")?;
                let set_setting: nvapi_ffi::DrsSetSettingFn =
                    nvapi_ffi::resolve(qi, NVAPI_DRS_SET_SETTING, "DRS_SetSetting")?;
                let find_profile = nvapi_ffi::resolve(qi, NVAPI_DRS_FIND_PROFILE_BY_NAME, "FindProfile").ok();
                let find_app = nvapi_ffi::resolve(qi, NVAPI_DRS_FIND_APPLICATION_BY_NAME, "FindApp").ok();
                let create_profile = nvapi_ffi::resolve(qi, NVAPI_DRS_CREATE_PROFILE, "CreateProfile").ok();
                let create_app = nvapi_ffi::resolve(qi, NVAPI_DRS_CREATE_APPLICATION, "CreateApp").ok();
                let delete_setting_fn = nvapi_ffi::resolve(qi, NVAPI_DRS_DELETE_PROFILE_SETTING, "DeleteSetting").ok();

                let mut session: usize = 0;
                let rc_s = create(&mut session);
                if rc_s != NVAPI_OK {
                    return Err(format!("DRS_CreateSession_rc={rc_s}"));
                }
                let rc_l = load(session);
                if rc_l != NVAPI_OK {
                    let _ = destroy(session);
                    return Err(format!("DRS_LoadSettings_rc={rc_l}"));
                }
                let mut base_profile: usize = 0;
                let rc_b = get_base(session, &mut base_profile);
                if rc_b != NVAPI_OK {
                    let _ = destroy(session);
                    return Err(format!("DRS_GetBaseProfile_rc={rc_b}"));
                }
                Ok(Self {
                    session,
                    base_profile,
                    destroy,
                    save,
                    find_profile,
                    find_app,
                    create_profile,
                    create_app,
                    delete_setting_fn,
                    get_setting,
                    set_setting,
                })
            }
        }
    }

    pub fn get_dword(&self, profile: usize, setting_id: u32) -> Result<Option<u32>, i32> {
        #[cfg(windows)]
        {
            let mut st = Box::new(NvDrsSettingV1::new_query(setting_id));
            // SAFETY: Valid active session & heap-allocated `NvDrsSettingV1` with exact version header.
            let rc = unsafe { (self.get_setting)(self.session, profile, setting_id, &mut *st) };
            if rc == NVAPI_OK {
                Ok(Some(st.current_u32()))
            } else if rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
                Ok(None)
            } else {
                Err(rc)
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (profile, setting_id);
            Ok(None)
        }
    }

    pub fn set_dword(&self, profile: usize, setting_id: u32, val: u32) -> i32 {
        #[cfg(windows)]
        {
            let mut st = Box::new(NvDrsSettingV1::new_dword(setting_id, val));
            // SAFETY: Valid active session & heap-allocated `NvDrsSettingV1`.
            unsafe { (self.set_setting)(self.session, profile, &mut *st) }
        }
        #[cfg(not(windows))]
        {
            let _ = (profile, setting_id, val);
            -1
        }
    }

    pub fn find_app_profile(&self, exe_name: &str) -> Option<usize> {
        #[cfg(windows)]
        {
            let find_app = self.find_app?;
            let wname = nvapi_ffi::to_nv_unicode(exe_name);
            let mut app = Box::new(NvDrsApplicationV1::new_zeroed());
            let mut prof: usize = 0;
            // SAFETY: Valid session and exact `NVDRS_APPLICATION_V1` heap struct.
            let rc = unsafe { find_app(self.session, wname.as_ptr(), &mut prof, &mut *app) };
            if rc == NVAPI_OK && prof != 0 {
                return Some(prof);
            }
            None
        }
        #[cfg(not(windows))]
        {
            let _ = exe_name;
            None
        }
    }

    pub fn find_profile_by_name(&self, profile_name: &str) -> Option<usize> {
        #[cfg(windows)]
        {
            let find_p = self.find_profile?;
            let wname = nvapi_ffi::to_nv_unicode(profile_name);
            let mut prof: usize = 0;
            // SAFETY: Valid active session and null-terminated UTF-16 profile name.
            let rc = unsafe { find_p(self.session, wname.as_ptr(), &mut prof) };
            if rc == NVAPI_OK && prof != 0 {
                Some(prof)
            } else {
                None
            }
        }
        #[cfg(not(windows))]
        {
            let _ = profile_name;
            None
        }
    }

    /// Finds an isolated per-game DRS profile for `exe_name`, or creates a new profile and
    /// attaches `exe_name`. Never falls back silently to the global Base Profile.
    pub fn find_or_create_app_profile(&self, exe_name: &str, profile_label: &str) -> Result<usize, i32> {
        if let Some(p) = self.find_app_profile(exe_name) {
            return Ok(p);
        }
        if let Some(p) = self.find_profile_by_name(profile_label) {
            return Ok(p);
        }
        #[cfg(windows)]
        {
            let mk_prof = self.create_profile.ok_or(-1)?;
            let mk_app = self.create_app.ok_or(-1)?;
            let mut prof_desc = Box::new(NvDrsProfileV1::new_named(profile_label));
            let mut prof_h: usize = 0;
            // SAFETY: Valid active session and heap-allocated `NvDrsProfileV1`.
            let rc_p = unsafe { mk_prof(self.session, &mut *prof_desc, &mut prof_h) };
            if rc_p != NVAPI_OK || prof_h == 0 {
                return Err(if rc_p != 0 { rc_p } else { -1 });
            }
            let mut app = Box::new(NvDrsApplicationV1::new_zeroed());
            app.app_name = nvapi_ffi::to_nv_unicode(exe_name);
            app.user_friendly_name = nvapi_ffi::to_nv_unicode(profile_label);
            // SAFETY: Valid newly-created profile handle and heap-allocated `NvDrsApplicationV1`.
            let rc_a = unsafe { mk_app(self.session, prof_h, &mut *app) };
            if rc_a != NVAPI_OK {
                return Err(rc_a);
            }
            Ok(prof_h)
        }
        #[cfg(not(windows))]
        {
            let _ = (exe_name, profile_label);
            Err(-1)
        }
    }

    /// Removes a setting from a profile (treats "not found" as `NVAPI_OK`).
    pub fn delete_setting(&self, profile: usize, setting_id: u32) -> i32 {
        #[cfg(windows)]
        {
            let Some(del_fn) = self.delete_setting_fn else {
                return -1;
            };
            // SAFETY: Valid active session and profile handle.
            let rc = unsafe { del_fn(self.session, profile, setting_id) };
            if rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
                NVAPI_OK
            } else {
                rc
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (profile, setting_id);
            -1
        }
    }

    pub fn snapshot_profile_settings(&self, profile: usize, ids: &[u32]) -> Vec<(u32, Option<u32>)> {
        ids.iter()
            .map(|&id| (id, self.get_dword(profile, id).ok().flatten()))
            .collect()
    }

    pub fn restore_profile_settings(&self, profile: usize, snap: &[(u32, Option<u32>)]) -> i32 {
        let mut last_rc = NVAPI_OK;
        for &(id, val_opt) in snap {
            let rc = match val_opt {
                Some(v) => self.set_dword(profile, id, v),
                None => self.delete_setting(profile, id),
            };
            if rc != NVAPI_OK {
                last_rc = rc;
            }
        }
        last_rc
    }

    pub fn base_profile(&self) -> usize {
        #[cfg(windows)]
        {
            self.base_profile
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    pub fn save_settings(&self) -> i32 {
        #[cfg(windows)]
        // SAFETY: Valid active DRS session handle.
        unsafe {
            (self.save)(self.session)
        }
        #[cfg(not(windows))]
        {
            -1
        }
    }
}

impl Drop for NvApiDrsSession {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: Session handle is owned uniquely and released once on drop; process-global NVAPI stays initialized.
        unsafe {
            let _ = (self.destroy)(self.session);
        }
    }
}

// ============================================================================
// 4. Audit, Opt-In Apply & Portable `.nip` Profile Export
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct NvApiRtAuditReport {
    pub nvapi_loaded: bool,
    pub ngx: NgxDlss4Inventory,
    pub ngx_full: NgxFullStackVersions,
    pub sr_override: Option<u32>,
    pub rr_override: Option<u32>,
    pub fg_override: Option<u32>,
    pub fg_preset: Option<u32>,
    pub sr_preset: Option<u32>,
    pub rr_preset: Option<u32>,
    pub sr_mode: Option<u32>,
    pub sr_scaling_ratio: Option<u32>,
    pub shader_cache_enable: Option<u32>,
    pub shader_cache_size: Option<u32>,
    pub prerender_limit: Option<u32>,
    pub power_mgmt_mode: Option<u32>,
    pub vsync_mode: Option<u32>,
    pub frl_v3: Option<u32>,
    pub rbar_enable: Option<u32>,
    pub neg_lod_bias_clamp: Option<u32>,
    pub aniso_level: Option<u32>,
    pub err_msg: String,
}

pub fn audit_nvapi_rt_drs_state() -> NvApiRtAuditReport {
    let ngx = probe_ngx_dlss4_payloads();
    let ngx_full = probe_ngx_full_stack_versions();
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtAuditReport {
                nvapi_loaded: false,
                ngx,
                ngx_full,
                err_msg: e,
                ..Default::default()
            };
        }
    };
    let bp = sess.base_profile();
    let mut err = String::new();
    let mut read_id = |id: u32| -> Option<u32> {
        match sess.get_dword(bp, id) {
            Ok(v) => v,
            Err(rc) => {
                if err.is_empty() {
                    err = format!("DRS_GetSetting(0x{id:08X})_rc={rc}");
                }
                None
            }
        }
    };
    NvApiRtAuditReport {
        nvapi_loaded: true,
        ngx,
        ngx_full,
        sr_override: read_id(DRS_NGX_DLSS_SR_OVERRIDE),
        rr_override: read_id(DRS_NGX_DLSS_RR_OVERRIDE),
        fg_override: read_id(DRS_NGX_DLSS_FG_OVERRIDE),
        fg_preset: read_id(DRS_NGX_DLSS_FG_PRESET),
        sr_preset: read_id(DRS_NGX_DLSS_SR_PRESET),
        rr_preset: read_id(DRS_NGX_DLSS_RR_PRESET),
        sr_mode: read_id(DRS_NGX_DLSS_SR_MODE),
        sr_scaling_ratio: read_id(DRS_NGX_DLSS_SR_SCALING_RATIO),
        shader_cache_enable: read_id(DRS_SHADER_CACHE_ENABLE),
        shader_cache_size: read_id(DRS_SHADER_CACHE_SIZE),
        prerender_limit: read_id(DRS_PRERENDER_LIMIT),
        power_mgmt_mode: read_id(DRS_POWER_MANAGEMENT_MODE),
        vsync_mode: read_id(DRS_VSYNC_MODE),
        frl_v3: read_id(DRS_FRL_V3),
        rbar_enable: read_id(DRS_RBAR_ENABLE),
        neg_lod_bias_clamp: read_id(DRS_TEXFILTER_NO_NEG_LODBIAS),
        aniso_level: read_id(DRS_ANISO_MODE_LEVEL),
        err_msg: err,
    }
}

/// Audits an isolated per-application NVIDIA DRS profile without falling back to the Base Profile.
pub fn audit_nvapi_app_drs_profile(exe_name: &str) -> NvApiRtAuditReport {
    let ngx = probe_ngx_dlss4_payloads();
    let ngx_full = probe_ngx_full_stack_versions();
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtAuditReport {
                nvapi_loaded: false,
                ngx,
                ngx_full,
                err_msg: e,
                ..Default::default()
            };
        }
    };
    let Some(prof) = sess.find_app_profile(exe_name) else {
        return NvApiRtAuditReport {
            nvapi_loaded: true,
            ngx,
            ngx_full,
            err_msg: format!("app_profile_not_found:{exe_name}"),
            ..Default::default()
        };
    };
    let mut err = String::new();
    let mut read_id = |id: u32| -> Option<u32> {
        match sess.get_dword(prof, id) {
            Ok(v) => v,
            Err(rc) => {
                if err.is_empty() {
                    err = format!("DRS_GetSetting(0x{id:08X})_rc={rc}");
                }
                None
            }
        }
    };
    NvApiRtAuditReport {
        nvapi_loaded: true,
        ngx,
        ngx_full,
        sr_override: read_id(DRS_NGX_DLSS_SR_OVERRIDE),
        rr_override: read_id(DRS_NGX_DLSS_RR_OVERRIDE),
        fg_override: read_id(DRS_NGX_DLSS_FG_OVERRIDE),
        fg_preset: read_id(DRS_NGX_DLSS_FG_PRESET),
        sr_preset: read_id(DRS_NGX_DLSS_SR_PRESET),
        rr_preset: read_id(DRS_NGX_DLSS_RR_PRESET),
        sr_mode: read_id(DRS_NGX_DLSS_SR_MODE),
        sr_scaling_ratio: read_id(DRS_NGX_DLSS_SR_SCALING_RATIO),
        shader_cache_enable: read_id(DRS_SHADER_CACHE_ENABLE),
        shader_cache_size: read_id(DRS_SHADER_CACHE_SIZE),
        prerender_limit: read_id(DRS_PRERENDER_LIMIT),
        power_mgmt_mode: read_id(DRS_POWER_MANAGEMENT_MODE),
        vsync_mode: read_id(DRS_VSYNC_MODE),
        frl_v3: read_id(DRS_FRL_V3),
        rbar_enable: read_id(DRS_RBAR_ENABLE),
        neg_lod_bias_clamp: read_id(DRS_TEXFILTER_NO_NEG_LODBIAS),
        aniso_level: read_id(DRS_ANISO_MODE_LEVEL),
        err_msg: err,
    }
}

/// Builds the conflict-free RTX 4050 6 GB Full RT + DLSS profile spec for *Black Myth: Wukong*.
/// - `scale_pct: None` keeps UE5's native render target / viewport math untouched (never forces
///   `DRS_NGX_DLSS_SR_MODE=5` / `SR_SCALING_RATIO`).
/// - `force_vsync_vrr: false` avoids forcing D3D12 driver VSync over Streamline DLSS-G.
/// - `dlss_fg_override_enable` is forced to `fg_ovr=0` by `is_reflex_native_streamline_exe`.
pub fn build_wukong_rt_optimal_spec(_scale_pct: u32) -> NvApiDlssFgProfileSpec {
    NvApiDlssFgProfileSpec {
        target_exe: Some("b1-Win64-Shipping.exe".to_string()),
        profile_name: "Black Myth: Wukong".to_string(),
        scale_pct: None,
        dlss_rr_enable: true,
        dlss_fg_override_enable: true,
        vrr_cap_fps: 0,
        force_vsync_vrr: false,
        per_game_max_perf_pstate: true,
    }
}

/// Unified conflict-free specification for DLSS 4.5 Super Resolution + Ray Reconstruction +
/// Frame Generation + Reflex + Per-Game P-State & Shader Cache DRS profiles.
#[derive(Clone, Debug, Default)]
pub struct NvApiDlssFgProfileSpec {
    pub target_exe: Option<String>,
    pub profile_name: String,
    pub scale_pct: Option<u32>,
    pub dlss_rr_enable: bool,
    pub dlss_fg_override_enable: bool,
    pub vrr_cap_fps: u32,
    pub force_vsync_vrr: bool,
    pub per_game_max_perf_pstate: bool,
}

fn is_reflex_native_streamline_exe(exe: Option<&str>) -> bool {
    exe.map(|e| e.eq_ignore_ascii_case("b1-Win64-Shipping.exe") || e.eq_ignore_ascii_case("b1.exe"))
        .unwrap_or(false)
}

/// Applies a unified, conflict-free DLSS 4.5 + FG + Reflex profile safely.
/// When `spec.target_exe` is `Some(exe)`, creates/targets an isolated per-game profile and
/// **never leaks** settings into the global Base Profile.
pub fn apply_nvapi_dlss_fg_unified_profile(
    dry_run: bool,
    spec: &NvApiDlssFgProfileSpec,
) -> NvApiRtApplyReport {
    let inv = probe_ngx_dlss4_payloads();
    let is_wukong = is_reflex_native_streamline_exe(spec.target_exe.as_deref());
    let eff_scale = spec.scale_pct.unwrap_or(67).clamp(33, 100);
    let lock_preset_k = spec.dlss_rr_enable || is_wukong;
    let (preset_hex, preset_lbl) = if lock_preset_k {
        (DRS_DLSS_PRESET_K, "K_AdaFastTransformer")
    } else {
        select_ada_optimal_dlss_preset(eff_scale, inv.dlss45_gen2_ok)
    };
    let (lod_steps, _lod_f) = exact_dlss_lod_bias_steps(eff_scale);
    let reflex_native = spec.vrr_cap_fps == 0 || is_wukong;
    let fg_ovr = u32::from(spec.dlss_fg_override_enable && !reflex_native);
    let native_viewport = is_wukong || spec.scale_pct.is_none();

    let mut sets: Vec<(u32, u32)> = vec![
        (DRS_NGX_DLSS_SR_OVERRIDE, 1),
        (DRS_NGX_DLSS_SR_PRESET, preset_hex),
        (DRS_NGX_DLSS_RR_OVERRIDE, u32::from(spec.dlss_rr_enable)),
        (DRS_NGX_DLSS_RR_PRESET, DRS_DLSS_PRESET_K),
        (DRS_NGX_DLSS_FG_OVERRIDE, fg_ovr),
        (DRS_SHADER_CACHE_ENABLE, 1),
        (DRS_SHADER_CACHE_SIZE, DRS_SHADER_CACHE_UNLIMITED),
        (DRS_TEXFILTER_NO_NEG_LODBIAS, 0),
        (DRS_ANISO_MODE_SELECTOR, 1),
        (DRS_ANISO_MODE_LEVEL, 16),
        (DRS_LOW_LATENCY_MODE, DRS_LLM_ON),
    ];
    let mut deletes: Vec<u32> = Vec::new();
    if native_viewport {
        deletes.push(DRS_NGX_DLSS_FORCE_DLAA);
        deletes.push(DRS_NGX_DLSS_SR_MODE);
        deletes.push(DRS_NGX_DLSS_SR_SCALING_RATIO);
        deletes.push(DRS_NGX_DLSS_RR_MODE);
        deletes.push(DRS_LOD_BIAS_ADJUST);
    } else {
        sets.push((DRS_LOD_BIAS_ADJUST, lod_steps as u32));
        match spec.scale_pct {
            Some(100) => {
                sets.push((DRS_NGX_DLSS_FORCE_DLAA, 1));
                deletes.push(DRS_NGX_DLSS_SR_MODE);
                deletes.push(DRS_NGX_DLSS_SR_SCALING_RATIO);
            }
            Some(pct) => {
                deletes.push(DRS_NGX_DLSS_FORCE_DLAA);
                sets.push((DRS_NGX_DLSS_SR_MODE, DRS_DLSS_SR_MODE_CUSTOM));
                sets.push((DRS_NGX_DLSS_SR_SCALING_RATIO, pct.clamp(33, 99)));
            }
            None => {}
        }
    }
    if fg_ovr == 0 {
        deletes.push(DRS_NGX_DLSS_FG_PRESET);
    }
    if spec.vrr_cap_fps >= 30 && !reflex_native {
        sets.push((DRS_FRL_V3, spec.vrr_cap_fps.clamp(30, 360)));
    } else {
        deletes.push(DRS_FRL_V3);
    }
    let scope = if let Some(ref exe) = spec.target_exe {
        sets.push((DRS_RBAR_ENABLE, 1));
        sets.push((DRS_PRERENDER_LIMIT, 1));
        if spec.per_game_max_perf_pstate {
            sets.push((DRS_POWER_MANAGEMENT_MODE, DRS_PSTATE_PREFER_MAX_PERF));
        }
        if spec.force_vsync_vrr {
            sets.push((DRS_VSYNC_MODE, DRS_VSYNC_FORCE_ON));
        } else {
            deletes.push(DRS_VSYNC_MODE);
        }
        format!("app:{exe}|preset={preset_lbl}|native_vp={native_viewport}|fg_ovr={fg_ovr}")
    } else {
        format!("base_profile|preset={preset_lbl}|native_vp={native_viewport}|fg_ovr={fg_ovr}")
    };
    let best_effort: Vec<(u32, u32)> = if fg_ovr != 0 {
        vec![(DRS_NGX_DLSS_FG_PRESET, 0u32)]
    } else {
        Vec::new()
    };
    let total_ops = sets.len() + deletes.len() + best_effort.len();

    if dry_run {
        return NvApiRtApplyReport {
            dry_run: true,
            target_scope: scope,
            settings_attempted: total_ops,
            settings_ok: total_ops,
            saved: false,
            needs_admin: false,
            last_rc: 0,
            note: format!("dry_run_ok|sets={}|dels={}", sets.len(), deletes.len()),
        };
    }

    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let profile = match spec.target_exe.as_deref() {
        Some(exe) => match sess.find_or_create_app_profile(exe, &spec.profile_name) {
            Ok(p) => p,
            Err(rc) => {
                return NvApiRtApplyReport {
                    dry_run: false,
                    target_scope: scope,
                    last_rc: rc,
                    note: format!("find_or_create_app_profile_rc={rc}"),
                    ..Default::default()
                };
            }
        },
        None => sess.base_profile(),
    };
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for &(id, val) in &sets {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    for &id in &deletes {
        let rc = sess.delete_setting(profile, id);
        if rc == NVAPI_OK || rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    for &(id, val) in &best_effort {
        if sess.set_dword(profile, id, val) == NVAPI_OK {
            ok_cnt += 1;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: total_ops,
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "drs_unified_master_saved_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_set_rc={last_rc})")
        },
    }
}

/// Applies a conflict-free, TSR-native NVAPI DRS profile strictly isolated to
/// `b1-Win64-Shipping.exe` ("Black Myth: Wukong"): strips stale DLSS SR/RR/FG overrides
/// and enables NVIDIA Driver Frame Rate Limiter v3 (`DRS_FRL_V3`) for flat Ada OFA v5 pacing.
pub fn apply_nvapi_wukong_tsr_profile(dry_run: bool, base_fps_cap: u32) -> NvApiRtApplyReport {
    let mut sets: Vec<(u32, u32)> = vec![
        (DRS_SHADER_CACHE_ENABLE, 1),
        (DRS_SHADER_CACHE_SIZE, DRS_SHADER_CACHE_UNLIMITED),
        (DRS_TEXFILTER_NO_NEG_LODBIAS, 0),
        (DRS_ANISO_MODE_SELECTOR, 1),
        (DRS_ANISO_MODE_LEVEL, 16),
        (DRS_LOW_LATENCY_MODE, DRS_LLM_ON),
        (DRS_RBAR_ENABLE, 1),
        (DRS_PRERENDER_LIMIT, 1),
        (DRS_POWER_MANAGEMENT_MODE, DRS_PSTATE_PREFER_MAX_PERF),
    ];
    let mut deletes: Vec<u32> = vec![
        DRS_NGX_DLSS_SR_OVERRIDE,
        DRS_NGX_DLSS_SR_PRESET,
        DRS_NGX_DLSS_SR_MODE,
        DRS_NGX_DLSS_SR_SCALING_RATIO,
        DRS_NGX_DLSS_FORCE_DLAA,
        DRS_NGX_DLSS_RR_OVERRIDE,
        DRS_NGX_DLSS_RR_PRESET,
        DRS_NGX_DLSS_RR_MODE,
        DRS_NGX_DLSS_FG_OVERRIDE,
        DRS_NGX_DLSS_FG_PRESET,
        DRS_LOD_BIAS_ADJUST,
        DRS_VSYNC_MODE,
    ];
    if base_fps_cap >= 30 {
        sets.push((DRS_FRL_V3, base_fps_cap.clamp(30, 360)));
    } else {
        deletes.push(DRS_FRL_V3);
    }
    let scope = format!(
        "app:b1-Win64-Shipping.exe|mode=TSR_NATIVE|frl_v3={}",
        if base_fps_cap >= 30 { base_fps_cap.clamp(30, 360) } else { 0 }
    );
    let total_ops = sets.len() + deletes.len();
    if dry_run {
        return NvApiRtApplyReport {
            dry_run: true,
            target_scope: scope,
            settings_attempted: total_ops,
            settings_ok: total_ops,
            saved: false,
            needs_admin: false,
            last_rc: 0,
            note: format!("dry_run_ok|sets={}|dels={}", sets.len(), deletes.len()),
        };
    }
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let profile = match sess.find_or_create_app_profile("b1-Win64-Shipping.exe", "Black Myth: Wukong") {
        Ok(p) => p,
        Err(rc) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: rc,
                note: format!("find_or_create_app_profile_rc={rc}"),
                ..Default::default()
            };
        }
    };
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for &(id, val) in &sets {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    for &id in &deletes {
        let rc = sess.delete_setting(profile, id);
        if rc == NVAPI_OK || rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: total_ops,
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "drs_tsr_native_saved_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_set_rc={last_rc})")
        },
    }
}

const DLSS_OVERRIDE_SETTING_IDS: [u32; 11] = [
    DRS_NGX_DLSS_SR_OVERRIDE,
    DRS_NGX_DLSS_RR_OVERRIDE,
    DRS_NGX_DLSS_FG_OVERRIDE,
    DRS_NGX_DLSS_SR_PRESET,
    DRS_NGX_DLSS_RR_PRESET,
    DRS_NGX_DLSS_FG_PRESET,
    DRS_NGX_DLSS_SR_MODE,
    DRS_NGX_DLSS_SR_SCALING_RATIO,
    DRS_NGX_DLSS_RR_MODE,
    DRS_NGX_DLSS_FORCE_DLAA,
    DRS_LOD_BIAS_ADJUST,
];

/// Removes all global DLSS override/scaling settings from the NVIDIA Base Profile so
/// games never inherit stale Preset M, RR, or custom scaling ratios globally.
pub fn sanitize_base_profile_dlss_overrides() -> NvApiRtApplyReport {
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: "base_profile_sanitize".to_string(),
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let bp = sess.base_profile();
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for id in DLSS_OVERRIDE_SETTING_IDS {
        let rc = sess.delete_setting(bp, id);
        if rc == NVAPI_OK || rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: "base_profile_sanitize".to_string(),
        settings_attempted: DLSS_OVERRIDE_SETTING_IDS.len(),
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "base_profile_dlss_sanitized_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_del_rc={last_rc})")
        },
    }
}

/// Deletes every DLSS override, VSync force, and FRL_V3 cap from a per-game profile
/// to restore 100% stock native driver behavior for that executable.
pub fn reset_app_dlss_overrides_pure_native(exe_name: &str) -> NvApiRtApplyReport {
    let scope = format!("app:{exe_name}:pure_native");
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let Some(prof) = sess.find_app_profile(exe_name) else {
        return NvApiRtApplyReport {
            dry_run: false,
            target_scope: scope,
            settings_attempted: 0,
            settings_ok: 0,
            saved: true,
            needs_admin: false,
            last_rc: 0,
            note: "app_profile_not_found_already_native".to_string(),
        };
    };
    let mut ids: Vec<u32> = DLSS_OVERRIDE_SETTING_IDS.to_vec();
    ids.push(DRS_VSYNC_MODE);
    ids.push(DRS_FRL_V3);
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for id in &ids {
        let rc = sess.delete_setting(prof, *id);
        if rc == NVAPI_OK || rc == NVAPI_SETTING_NOT_FOUND_IN_PROFILE {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: ids.len(),
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "app_dlss_reset_pure_native_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_del_rc={last_rc})")
        },
    }
}

/// Generates a unified conflict-free NVIDIA Profile Inspector `.nip` XML for DLSS 4.5 + FG + Reflex.
pub fn build_dlss_fg_master_nip_xml(spec: &NvApiDlssFgProfileSpec) -> String {
    let inv = probe_ngx_dlss4_payloads();
    let is_wukong = is_reflex_native_streamline_exe(spec.target_exe.as_deref());
    let eff_scale = spec.scale_pct.unwrap_or(67).clamp(33, 100);
    let lock_preset_k = spec.dlss_rr_enable || is_wukong;
    let (preset_hex, _lbl) = if lock_preset_k {
        (DRS_DLSS_PRESET_K, "K_AdaFastTransformer")
    } else {
        select_ada_optimal_dlss_preset(eff_scale, inv.dlss45_gen2_ok)
    };
    let (lod_steps, _lf) = exact_dlss_lod_bias_steps(eff_scale);
    let reflex_native = spec.vrr_cap_fps == 0 || is_wukong;
    let native_viewport = is_wukong || spec.scale_pct.is_none();
    let fg_ovr = u32::from(spec.dlss_fg_override_enable && !reflex_native);
    let frl_val = if spec.vrr_cap_fps >= 30 && !reflex_native { spec.vrr_cap_fps.clamp(30, 360) } else { 0 };
    let exe_xml = if let Some(ref exe) = spec.target_exe {
        format!("    <Executeables>\r\n      <string>{exe}</string>\r\n    </Executeables>\r\n")
    } else {
        "    <Executeables />\r\n".to_string()
    };
    let mut extra = String::new();
    if !native_viewport {
        extra.push_str(&format!(
            "      <ProfileSetting>\r\n        <SettingNameInfo>Texture filtering - LOD Bias (DX)</SettingNameInfo>\r\n        <SettingID>{DRS_LOD_BIAS_ADJUST}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n",
            lod_steps as u32
        ));
        match spec.scale_pct {
            Some(100) => {
                extra.push_str(&format!(
                    "      <ProfileSetting>\r\n        <SettingNameInfo>DLSS Force DLAA</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FORCE_DLAA}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n"
                ));
            }
            Some(pct) => {
                extra.push_str(&format!(
                    "      <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Mode (Custom=5)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_MODE}</SettingID>\r\n        <SettingValue>{DRS_DLSS_SR_MODE_CUSTOM}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Custom Scaling Ratio (%)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_SCALING_RATIO}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n",
                    pct.clamp(33, 99)
                ));
            }
            None => {}
        }
    }
    if spec.target_exe.is_some() {
        extra.push_str(&format!(
            "      <ProfileSetting>\r\n        <SettingNameInfo>rBAR - Enable</SettingNameInfo>\r\n        <SettingID>{DRS_RBAR_ENABLE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>Maximum pre-rendered frames (1)</SettingNameInfo>\r\n        <SettingID>{DRS_PRERENDER_LIMIT}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n"
        ));
        if spec.per_game_max_perf_pstate {
            extra.push_str(&format!(
                "      <ProfileSetting>\r\n        <SettingNameInfo>Power management mode (Prefer Maximum Performance)</SettingNameInfo>\r\n        <SettingID>{DRS_POWER_MANAGEMENT_MODE}</SettingID>\r\n        <SettingValue>{DRS_PSTATE_PREFER_MAX_PERF}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n"
            ));
        }
        if spec.force_vsync_vrr {
            extra.push_str(&format!(
                "      <ProfileSetting>\r\n        <SettingNameInfo>Vertical Sync (Force On for VRR+FG)</SettingNameInfo>\r\n        <SettingID>{DRS_VSYNC_MODE}</SettingID>\r\n        <SettingValue>{DRS_VSYNC_FORCE_ON}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n"
            ));
        }
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n\
         <ArrayOfProfile xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\r\n\
           <Profile>\r\n\
             <ProfileName>{}</ProfileName>\r\n\
         {exe_xml}\
             <Settings>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Ada Optimal Preset</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_PRESET}</SettingID>\r\n        <SettingValue>{preset_hex}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_OVERRIDE}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Preset K (Transformer)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_PRESET}</SettingID>\r\n        <SettingValue>{DRS_DLSS_PRESET_K}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_OVERRIDE}</SettingID>\r\n        <SettingValue>{fg_ovr}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Preset (Auto/Default=0)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_PRESET}</SettingID>\r\n        <SettingValue>0</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Shader Cache - Enabled</SettingNameInfo>\r\n        <SettingID>{DRS_SHADER_CACHE_ENABLE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Shader Cache Size (Unlimited)</SettingNameInfo>\r\n        <SettingID>{DRS_SHADER_CACHE_SIZE}</SettingID>\r\n        <SettingValue>{DRS_SHADER_CACHE_UNLIMITED}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Texture filtering - Negative LOD bias (Allow=0)</SettingNameInfo>\r\n        <SettingID>{DRS_TEXFILTER_NO_NEG_LODBIAS}</SettingID>\r\n        <SettingValue>0</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Anisotropic filtering mode (User=1)</SettingNameInfo>\r\n        <SettingID>{DRS_ANISO_MODE_SELECTOR}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Anisotropic filtering setting (16x)</SettingNameInfo>\r\n        <SettingID>{DRS_ANISO_MODE_LEVEL}</SettingID>\r\n        <SettingValue>16</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Ultra Low Latency Mode (On)</SettingNameInfo>\r\n        <SettingID>{DRS_LOW_LATENCY_MODE}</SettingID>\r\n        <SettingValue>{DRS_LLM_ON}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Frame Rate Limiter V3</SettingNameInfo>\r\n        <SettingID>{DRS_FRL_V3}</SettingID>\r\n        <SettingValue>{frl_val}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
         {extra}\
             </Settings>\r\n\
           </Profile>\r\n\
         </ArrayOfProfile>\r\n",
        spec.profile_name,
        u32::from(spec.dlss_rr_enable),
    )
}

/// Applies Ada-optimal DLSS 4 / 4.5 DRS settings including Negative LOD Bias Allow & 16x AF.
pub fn apply_nvapi_dlss_optimal_profile(
    dry_run: bool,
    scale_pct: Option<u32>,
    target_exe: Option<&str>,
) -> NvApiRtApplyReport {
    let inv = probe_ngx_dlss4_payloads();
    let eff_scale = scale_pct.unwrap_or(67).clamp(33, 100);
    let (preset_hex, preset_lbl) = select_ada_optimal_dlss_preset(eff_scale, inv.dlss45_gen2_ok);
    let (lod_steps, _lod_f) = exact_dlss_lod_bias_steps(eff_scale);

    let mut entries: Vec<(u32, u32)> = vec![
        (DRS_NGX_DLSS_SR_OVERRIDE, 1),
        (DRS_NGX_DLSS_SR_PRESET, preset_hex),
        (DRS_NGX_DLSS_RR_OVERRIDE, 1),
        (DRS_NGX_DLSS_RR_PRESET, DRS_DLSS_PRESET_K),
        (DRS_NGX_DLSS_FG_OVERRIDE, 1),
        (DRS_SHADER_CACHE_ENABLE, 1),
        (DRS_SHADER_CACHE_SIZE, DRS_SHADER_CACHE_UNLIMITED),
        (DRS_TEXFILTER_NO_NEG_LODBIAS, 0),
        (DRS_ANISO_MODE_SELECTOR, 1),
        (DRS_ANISO_MODE_LEVEL, 16),
    ];
    if scale_pct.is_some() || target_exe.is_some() {
        entries.push((DRS_LOD_BIAS_ADJUST, lod_steps as u32));
        if let Some(pct) = scale_pct {
            entries.push((DRS_NGX_DLSS_SR_MODE, DRS_DLSS_SR_MODE_CUSTOM));
            entries.push((DRS_NGX_DLSS_SR_SCALING_RATIO, pct.clamp(33, 99)));
        }
    }
    let scope = match target_exe {
        Some(exe) => {
            entries.push((DRS_RBAR_ENABLE, 1));
            entries.push((DRS_PRERENDER_LIMIT, 1));
            format!("app:{exe}|preset={preset_lbl}|s={eff_scale}%")
        }
        None => format!("base_profile|preset={preset_lbl}|s={eff_scale}%"),
    };
    if dry_run {
        return NvApiRtApplyReport {
            dry_run: true,
            target_scope: scope,
            settings_attempted: entries.len(),
            settings_ok: entries.len(),
            saved: false,
            needs_admin: false,
            last_rc: 0,
            note: "dry_run_ok".to_string(),
        };
    }
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let profile = match target_exe {
        Some(exe) => match sess.find_or_create_app_profile(exe, exe) {
            Ok(p) => p,
            Err(rc) => {
                return NvApiRtApplyReport {
                    dry_run: false,
                    target_scope: scope,
                    last_rc: rc,
                    note: format!("find_or_create_app_profile_rc={rc}"),
                    ..Default::default()
                };
            }
        },
        None => sess.base_profile(),
    };
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for &(id, val) in &entries {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: entries.len(),
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "drs_dlss_optimal_saved_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_set_rc={last_rc})")
        },
    }
}

/// Generates a portable NVIDIA Profile Inspector `.nip` XML with custom scale, preset & exact LOD.
pub fn build_dlss_optimal_nip_xml(
    profile_name: &str,
    scale_pct: u32,
    preset_hex: u32,
    lod_steps: i32,
    force_custom_scale: bool,
) -> String {
    let custom_block = if force_custom_scale {
        format!(
            "      <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Custom Scaling Ratio (%)</SettingNameInfo>\r\n        <SettingID>{}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n",
            DRS_NGX_DLSS_SR_SCALING_RATIO,
            scale_pct.clamp(33, 100)
        )
    } else {
        String::new()
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n\
         <ArrayOfProfile xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\r\n\
           <Profile>\r\n\
             <ProfileName>{profile_name}</ProfileName>\r\n\
             <Executeables />\r\n\
             <Settings>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Ada Optimal Preset</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_PRESET}</SettingID>\r\n        <SettingValue>{preset_hex}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Preset K (Transformer)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_PRESET}</SettingID>\r\n        <SettingValue>{DRS_DLSS_PRESET_K}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Texture filtering - Negative LOD bias (Allow=0)</SettingNameInfo>\r\n        <SettingID>{DRS_TEXFILTER_NO_NEG_LODBIAS}</SettingID>\r\n        <SettingValue>0</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Texture filtering - LOD Bias (DX)</SettingNameInfo>\r\n        <SettingID>{DRS_LOD_BIAS_ADJUST}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Anisotropic filtering mode (User=1)</SettingNameInfo>\r\n        <SettingID>{DRS_ANISO_MODE_SELECTOR}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Anisotropic filtering setting (16x)</SettingNameInfo>\r\n        <SettingID>{DRS_ANISO_MODE_LEVEL}</SettingID>\r\n        <SettingValue>16</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
         {custom_block}\
             </Settings>\r\n\
           </Profile>\r\n\
         </ArrayOfProfile>\r\n",
        lod_steps as u32
    )
}

#[derive(Clone, Debug, Default)]
pub struct NvApiRtApplyReport {
    pub dry_run: bool,
    pub target_scope: String,
    pub settings_attempted: usize,
    pub settings_ok: usize,
    pub saved: bool,
    pub needs_admin: bool,
    pub last_rc: i32,
    pub note: String,
}

/// Applies DLSS 4 Transformer SR/RR/FG overrides safely.
/// - `target_exe == None`: Base Profile (does NOT force ReBAR globally).
/// - `target_exe == Some(exe)`: Per-game profile (also adds ReBAR, Pre-Render=1, LOD Bias -0.5).
pub fn apply_nvapi_dlss4_rt_overrides(dry_run: bool, target_exe: Option<&str>) -> NvApiRtApplyReport {
    let mut entries: Vec<(u32, u32)> = vec![
        (DRS_NGX_DLSS_SR_OVERRIDE, 1),
        (DRS_NGX_DLSS_SR_PRESET, DRS_DLSS_PRESET_K),
        (DRS_NGX_DLSS_RR_OVERRIDE, 1),
        (DRS_NGX_DLSS_RR_PRESET, DRS_DLSS_PRESET_K),
        (DRS_NGX_DLSS_FG_OVERRIDE, 1),
        (DRS_SHADER_CACHE_ENABLE, 1),
    ];
    let scope = match target_exe {
        Some(exe) => {
            entries.push((DRS_RBAR_ENABLE, 1));
            entries.push((DRS_PRERENDER_LIMIT, 1));
            entries.push((DRS_LOD_BIAS_ADJUST, DRS_LOD_BIAS_NEG_HALF));
            format!("app:{exe}")
        }
        None => "base_profile".to_string(),
    };
    if dry_run {
        return NvApiRtApplyReport {
            dry_run: true,
            target_scope: scope,
            settings_attempted: entries.len(),
            settings_ok: entries.len(),
            saved: false,
            needs_admin: false,
            last_rc: 0,
            note: "dry_run_ok".to_string(),
        };
    }
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let profile = match target_exe {
        Some(exe) => match sess.find_or_create_app_profile(exe, exe) {
            Ok(p) => p,
            Err(rc) => {
                return NvApiRtApplyReport {
                    dry_run: false,
                    target_scope: scope,
                    last_rc: rc,
                    note: format!("find_or_create_app_profile_rc={rc}"),
                    ..Default::default()
                };
            }
        },
        None => sess.base_profile(),
    };
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    for &(id, val) in &entries {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    let needs_admin = save_rc == NVAPI_ACCESS_DENIED || (!saved && save_rc != NVAPI_OK);
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: entries.len(),
        settings_ok: ok_cnt,
        saved,
        needs_admin,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            "drs_saved_ok".to_string()
        } else {
            format!("save_rc={save_rc} (last_set_rc={last_rc})")
        },
    }
}

/// Generates a portable NVIDIA Profile Inspector `.nip` XML profile for DLSS 4 + RT.
pub fn build_dlss4_rt_nip_xml(profile_name: &str, include_rbar: bool) -> String {
    let rbar_block = if include_rbar {
        format!(
            "      <ProfileSetting>\r\n        <SettingNameInfo>rBAR - Enable</SettingNameInfo>\r\n        <SettingID>{}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>Maximum pre-rendered frames</SettingNameInfo>\r\n        <SettingID>{}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>Texture filtering - LOD Bias (DX)</SettingNameInfo>\r\n        <SettingID>{}</SettingID>\r\n        <SettingValue>{}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n",
            DRS_RBAR_ENABLE, DRS_PRERENDER_LIMIT, DRS_LOD_BIAS_ADJUST, DRS_LOD_BIAS_NEG_HALF
        )
    } else {
        String::new()
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n\
         <ArrayOfProfile xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\r\n\
           <Profile>\r\n\
             <ProfileName>{profile_name}</ProfileName>\r\n\
             <Executeables />\r\n\
             <Settings>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Preset K (Transformer)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_PRESET}</SettingID>\r\n        <SettingValue>{DRS_DLSS_PRESET_K}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Preset K (Transformer)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_PRESET}</SettingID>\r\n        <SettingValue>{DRS_DLSS_PRESET_K}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Shader Cache - Enabled</SettingNameInfo>\r\n        <SettingID>{DRS_SHADER_CACHE_ENABLE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
         {rbar_block}\
             </Settings>\r\n\
           </Profile>\r\n\
         </ArrayOfProfile>\r\n"
    )
}

#[derive(Clone, Debug, Default)]
pub struct NgxDlssGVersionInfo {
    pub latest_dlssg_version: u64,
    pub latest_dlssg_mb: f32,
    pub dlssg_versions_count: usize,
    pub latest_sl_dlssg_version: u64,
    pub latest_sl_dlssg_mb: f32,
    pub latest_sl_reflex_version: u64,
    pub latest_sl_reflex_mb: f32,
}

fn scan_latest_ngx_component(root: &Path, sub: &str) -> (u64, f32, usize) {
    let ver_root = root.join(sub).join("versions");
    let Ok(entries) = std::fs::read_dir(&ver_root) else {
        return (0, 0.0, 0);
    };
    let mut best_ver = 0u64;
    let mut best_bytes = 0u64;
    let mut count = 0usize;
    for entry in entries.flatten() {
        let ver_str = entry.file_name().to_string_lossy().to_string();
        let Ok(ver_num) = ver_str.parse::<u64>() else {
            continue;
        };
        let files_dir = entry.path().join("files");
        let Ok(files) = std::fs::read_dir(&files_dir) else {
            continue;
        };
        let mut max_b = 0u64;
        for f in files.flatten() {
            if let Ok(meta) = f.metadata() {
                if meta.is_file() && meta.len() > max_b {
                    max_b = meta.len();
                }
            }
        }
        if max_b > 0 {
            count += 1;
            if ver_num > best_ver {
                best_ver = ver_num;
                best_bytes = max_b;
            }
        }
    }
    (best_ver, (best_bytes as f32) / (1024.0 * 1024.0), count)
}

/// Decodes a packed NGX version integer (e.g. `20318480 -> "310.9.16"`, `134672 -> "2.14.16"`).
pub fn decode_ngx_packed_version(raw: u64) -> String {
    if raw == 0 {
        return "none".to_string();
    }
    let major = raw >> 16;
    let minor = (raw >> 8) & 0xFF;
    let patch = raw & 0xFF;
    format!("{major}.{minor}.{patch}")
}

#[derive(Clone, Debug, Default)]
pub struct NgxComponentVer {
    pub raw: u64,
    pub version: String,
    pub size_mb: f32,
}

#[derive(Clone, Debug, Default)]
pub struct NgxFullStackVersions {
    pub dlss_sr: NgxComponentVer,
    pub dlss_rr: NgxComponentVer,
    pub dlss_fg: NgxComponentVer,
    pub sl_dlss: NgxComponentVer,
    pub sl_dlss_d: NgxComponentVer,
    pub sl_dlss_g: NgxComponentVer,
    pub sl_reflex: NgxComponentVer,
    pub sl_pcl: NgxComponentVer,
    pub vsr: NgxComponentVer,
}

/// Scans all NGX / Streamline override payloads and decodes human-readable semantic versions.
pub fn probe_ngx_full_stack_versions() -> NgxFullStackVersions {
    let root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models");
    if !root.exists() {
        return NgxFullStackVersions::default();
    }
    let scan = |sub: &str| -> NgxComponentVer {
        let (raw, mb, _) = scan_latest_ngx_component(root, sub);
        NgxComponentVer { raw, version: decode_ngx_packed_version(raw), size_mb: mb }
    };
    NgxFullStackVersions {
        dlss_sr: scan("dlss"),
        dlss_rr: scan("dlssd"),
        dlss_fg: scan("dlssg"),
        sl_dlss: scan("sl_dlss_override_0"),
        sl_dlss_d: scan("sl_dlss_d_override_0"),
        sl_dlss_g: scan("sl_dlss_g_override_0"),
        sl_reflex: scan("sl_reflex_override_0"),
        sl_pcl: scan("sl_pcl_override_0"),
        vsr: scan("vsr"),
    }
}

/// Parses a `VS_FIXEDFILEINFO` signature (`0xFEEF04BD`) directly from raw bytes.
pub fn parse_vs_fixed_file_info_bytes(data: &[u8]) -> Option<(u16, u16, u16, u16)> {
    const SIG: [u8; 4] = [0xBD, 0x04, 0xEF, 0xFE];
    if data.len() < 16 {
        return None;
    }
    let pos = data.windows(4).position(|w| w == SIG)?;
    if pos + 16 > data.len() {
        return None;
    }
    let ms = u32::from_le_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);
    let ls = u32::from_le_bytes([data[pos + 12], data[pos + 13], data[pos + 14], data[pos + 15]]);
    Some(((ms >> 16) as u16, (ms & 0xFFFF) as u16, (ls >> 16) as u16, (ls & 0xFFFF) as u16))
}

pub fn format_pe_version(v: Option<(u16, u16, u16, u16)>) -> String {
    match v {
        Some((a, b, c, d)) => format!("{a}.{b}.{c}.{d}"),
        None => "unknown".to_string(),
    }
}

/// Reads the PE `VS_FIXEDFILEINFO` version resource via dynamic `version.dll` (read-only,
/// anti-cheat safe, zero external crates).
pub fn read_pe_file_version(path: &Path) -> Option<(u16, u16, u16, u16)> {
    #[cfg(windows)]
    {
        type GetSizeW = unsafe extern "system" fn(*const u16, *mut u32) -> u32;
        type GetInfoW = unsafe extern "system" fn(*const u16, u32, u32, *mut u8) -> i32;
        type VerQueryW = unsafe extern "system" fn(*const u8, *const u16, *mut *const u8, *mut u32) -> i32;

        let mut wide: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
        wide.push(0);
        static VERSION_DLL: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        // SAFETY: Dynamically loads standard Win32 `version.dll` once for process lifetime.
        unsafe {
            let h = *VERSION_DLL.get_or_init(|| stackc::deep_hw::load_system_dll_a(b"version.dll\0"));
            if h == 0 {
                return None;
            }
            let p_sz = nvapi_ffi::GetProcAddress(h, c"GetFileVersionInfoSizeW".as_ptr().cast());
            let p_in = nvapi_ffi::GetProcAddress(h, c"GetFileVersionInfoW".as_ptr().cast());
            let p_vq = nvapi_ffi::GetProcAddress(h, c"VerQueryValueW".as_ptr().cast());
            if p_sz.is_null() || p_in.is_null() || p_vq.is_null() {
                return None;
            }
            // SAFETY: p_sz is a non-null GetProcAddress pointer for GetFileVersionInfoSizeW.
            let f_sz: GetSizeW = std::mem::transmute_copy(&p_sz);
            // SAFETY: p_in is a non-null GetProcAddress pointer for GetFileVersionInfoW.
            let f_in: GetInfoW = std::mem::transmute_copy(&p_in);
            // SAFETY: p_vq is a non-null GetProcAddress pointer for VerQueryValueW.
            let f_vq: VerQueryW = std::mem::transmute_copy(&p_vq);
            let mut handle = 0u32;
            let sz = f_sz(wide.as_ptr(), &mut handle) as usize;
            if sz == 0 || sz > 4 * 1024 * 1024 {
                return None;
            }
            let mut buf = vec![0u8; sz];
            if f_in(wide.as_ptr(), handle, sz as u32, buf.as_mut_ptr()) == 0 {
                return None;
            }
            let root: [u16; 2] = [b'\\' as u16, 0];
            let mut val_ptr: *const u8 = std::ptr::null();
            let mut val_len = 0u32;
            if f_vq(buf.as_ptr(), root.as_ptr(), &mut val_ptr, &mut val_len) == 0
                || val_ptr.is_null()
                || val_len < 16
            {
                return parse_vs_fixed_file_info_bytes(&buf);
            }
            // SAFETY: val_ptr is non-null and VerQueryValueW reported val_len >= 16 bytes inside buf.
            let sl = std::slice::from_raw_parts(val_ptr, val_len as usize);
            parse_vs_fixed_file_info_bytes(sl)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        None
    }
}

/// Scans `C:\ProgramData\NVIDIA\NGX\models\` for the newest DLSS-G, Streamline FG, and Reflex payloads.
pub fn probe_ngx_dlssg_latest_version() -> NgxDlssGVersionInfo {
    let root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models");
    if !root.exists() {
        return NgxDlssGVersionInfo::default();
    }
    let (v_fg, mb_fg, cnt_fg) = scan_latest_ngx_component(root, "dlssg");
    let (v_sl_fg, mb_sl_fg, _) = scan_latest_ngx_component(root, "sl_dlss_g_override_0");
    let (v_rfx, mb_rfx, _) = scan_latest_ngx_component(root, "sl_reflex_override_0");
    NgxDlssGVersionInfo {
        latest_dlssg_version: v_fg,
        latest_dlssg_mb: mb_fg,
        dlssg_versions_count: cnt_fg,
        latest_sl_dlssg_version: v_sl_fg,
        latest_sl_dlssg_mb: mb_sl_fg,
        latest_sl_reflex_version: v_rfx,
        latest_sl_reflex_mb: mb_rfx,
    }
}

#[derive(Clone, Debug, Default)]
pub struct NvApiFgAuditReport {
    pub nvapi_loaded: bool,
    pub ngx_fg: NgxDlssGVersionInfo,
    pub fg_override: Option<u32>,
    pub fg_preset: Option<u32>,
    pub sr_override: Option<u32>,
    pub rr_override: Option<u32>,
    pub vsync_mode: Option<u32>,
    pub low_latency_mode: Option<u32>,
    pub frl_v3: Option<u32>,
    pub prerender_limit: Option<u32>,
    pub err_msg: String,
}

/// Queries live NVIDIA DRS Frame-Generation, Reflex Low Latency, V-Sync, and FRL V3 state.
pub fn audit_nvapi_fg_drs_state() -> NvApiFgAuditReport {
    let ngx_fg = probe_ngx_dlssg_latest_version();
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiFgAuditReport {
                nvapi_loaded: false,
                ngx_fg,
                err_msg: e,
                ..Default::default()
            };
        }
    };
    let bp = sess.base_profile();
    let mut err = String::new();
    let mut read_id = |id: u32| -> Option<u32> {
        match sess.get_dword(bp, id) {
            Ok(v) => v,
            Err(rc) => {
                if err.is_empty() {
                    err = format!("DRS_GetSetting(0x{id:08X})_rc={rc}");
                }
                None
            }
        }
    };
    NvApiFgAuditReport {
        nvapi_loaded: true,
        ngx_fg,
        fg_override: read_id(DRS_NGX_DLSS_FG_OVERRIDE),
        fg_preset: read_id(DRS_NGX_DLSS_FG_PRESET),
        sr_override: read_id(DRS_NGX_DLSS_SR_OVERRIDE),
        rr_override: read_id(DRS_NGX_DLSS_RR_OVERRIDE),
        vsync_mode: read_id(DRS_VSYNC_MODE),
        low_latency_mode: read_id(DRS_LOW_LATENCY_MODE),
        frl_v3: read_id(DRS_FRL_V3),
        prerender_limit: read_id(DRS_PRERENDER_LIMIT),
        err_msg: err,
    }
}

/// Applies NVIDIA Frame-Generation + Reflex + FRL V3 DRS settings safely (zero DLL injection).
/// Pass `vrr_cap_fps = 0` for Reflex-native pacing (clears FRL V3 double-limiter & FG preset/override
/// mismatches that stutter UE5 Streamline titles like *Black Myth: Wukong*).
pub fn apply_nvapi_fg_ultra_profile(
    dry_run: bool,
    vrr_cap_fps: u32,
    target_exe: Option<&str>,
) -> NvApiRtApplyReport {
    let is_wukong = target_exe
        .map(|e| e.eq_ignore_ascii_case("b1-Win64-Shipping.exe") || e.eq_ignore_ascii_case("b1.exe"))
        .unwrap_or(false);
    let reflex_native = vrr_cap_fps == 0 || is_wukong;
    let fg_ovr = if reflex_native { 0u32 } else { 1u32 };
    let frl_val = if vrr_cap_fps >= 30 {
        vrr_cap_fps.clamp(30, 360)
    } else {
        0u32
    };
    let mut entries: Vec<(u32, u32)> = vec![
        (DRS_NGX_DLSS_FG_OVERRIDE, fg_ovr),
        (DRS_NGX_DLSS_SR_OVERRIDE, 1),
        (DRS_NGX_DLSS_RR_OVERRIDE, 1),
        (DRS_LOW_LATENCY_MODE, DRS_LLM_ON),
        (DRS_FRL_V3, frl_val),
    ];
    let scope = match target_exe {
        Some(exe) => {
            entries.push((DRS_VSYNC_MODE, DRS_VSYNC_FORCE_ON));
            entries.push((DRS_PRERENDER_LIMIT, 1));
            entries.push((DRS_RBAR_ENABLE, 1));
            format!("app:{exe}|cap={frl_val}|fg_ovr={fg_ovr}")
        }
        None => format!("base_profile|cap={frl_val}|fg_ovr={fg_ovr}"),
    };
    // Always keep DLSS-FG preset at 0 (Default/Auto) to prevent Streamline ngx.cpp:417 mismatch.
    let best_effort = [(DRS_NGX_DLSS_FG_PRESET, 0u32)];
    if dry_run {
        return NvApiRtApplyReport {
            dry_run: true,
            target_scope: scope,
            settings_attempted: entries.len() + best_effort.len(),
            settings_ok: entries.len() + best_effort.len(),
            saved: false,
            needs_admin: false,
            last_rc: 0,
            note: "dry_run_ok".to_string(),
        };
    }
    let sess = match NvApiDrsSession::connect_drs() {
        Ok(s) => s,
        Err(e) => {
            return NvApiRtApplyReport {
                dry_run: false,
                target_scope: scope,
                last_rc: -1,
                note: e,
                ..Default::default()
            };
        }
    };
    let profile = match target_exe {
        Some(exe) => match sess.find_or_create_app_profile(exe, exe) {
            Ok(p) => p,
            Err(rc) => {
                return NvApiRtApplyReport {
                    dry_run: false,
                    target_scope: scope,
                    last_rc: rc,
                    note: format!("find_or_create_app_profile_rc={rc}"),
                    ..Default::default()
                };
            }
        },
        None => sess.base_profile(),
    };
    let mut ok_cnt = 0usize;
    let mut last_rc = 0i32;
    let mut preset_note = String::new();
    for &(id, val) in &entries {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            last_rc = rc;
        }
    }
    for &(id, val) in &best_effort {
        let rc = sess.set_dword(profile, id, val);
        if rc == NVAPI_OK {
            ok_cnt += 1;
        } else {
            preset_note = format!("|fg_preset_skip_rc={rc}");
        }
    }
    let save_rc = sess.save_settings();
    let saved = save_rc == NVAPI_OK;
    NvApiRtApplyReport {
        dry_run: false,
        target_scope: scope,
        settings_attempted: entries.len() + best_effort.len(),
        settings_ok: ok_cnt,
        saved,
        needs_admin: !saved,
        last_rc: if saved { 0 } else { save_rc },
        note: if saved {
            format!("drs_fg_ultra_saved_ok{preset_note}")
        } else {
            format!("save_rc={save_rc} (last_set_rc={last_rc}){preset_note}")
        },
    }
}

/// Generates a portable NVIDIA Profile Inspector `.nip` XML tuned for DLSS-FG + VRR + Reflex.
pub fn build_fg_ultra_nip_xml(
    profile_name: &str,
    vrr_cap_fps: u32,
    force_vsync_vrr: bool,
) -> String {
    let vsync_block = if force_vsync_vrr {
        format!(
            "      <ProfileSetting>\r\n        <SettingNameInfo>Vertical Sync (Force On for VRR+FG)</SettingNameInfo>\r\n        <SettingID>{DRS_VSYNC_MODE}</SettingID>\r\n        <SettingValue>{DRS_VSYNC_FORCE_ON}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>Maximum pre-rendered frames (1)</SettingNameInfo>\r\n        <SettingID>{DRS_PRERENDER_LIMIT}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n      <ProfileSetting>\r\n        <SettingNameInfo>rBAR - Enable</SettingNameInfo>\r\n        <SettingID>{DRS_RBAR_ENABLE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n"
        )
    } else {
        String::new()
    };
    let cap_val = if vrr_cap_fps >= 30 {
        vrr_cap_fps.clamp(30, 360)
    } else {
        0
    };
    let fg_ovr_val = if cap_val == 0 { 0 } else { 1 };
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n\
         <ArrayOfProfile xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\r\n\
           <Profile>\r\n\
             <ProfileName>{profile_name}</ProfileName>\r\n\
             <Executeables />\r\n\
             <Settings>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_OVERRIDE}</SettingID>\r\n        <SettingValue>{fg_ovr_val}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-FG Preset (Auto/Default=0)</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_FG_PRESET}</SettingID>\r\n        <SettingValue>0</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-SR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_SR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>DLSS-RR Override Enable</SettingNameInfo>\r\n        <SettingID>{DRS_NGX_DLSS_RR_OVERRIDE}</SettingID>\r\n        <SettingValue>1</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Ultra Low Latency Mode (On)</SettingNameInfo>\r\n        <SettingID>{DRS_LOW_LATENCY_MODE}</SettingID>\r\n        <SettingValue>{DRS_LLM_ON}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
               <ProfileSetting>\r\n        <SettingNameInfo>Frame Rate Limiter V3 (VRR Reflex Cap)</SettingNameInfo>\r\n        <SettingID>{DRS_FRL_V3}</SettingID>\r\n        <SettingValue>{cap_val}</SettingValue>\r\n        <ValueType>Dword</ValueType>\r\n      </ProfileSetting>\r\n\
         {vsync_block}\
             </Settings>\r\n\
           </Profile>\r\n\
         </ArrayOfProfile>\r\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvdrs_setting_v1_abi_layout_and_nip_verify() {
        assert_eq!(std::mem::size_of::<NvDrsSettingV1>(), 12320);
        assert_eq!(NvDrsSettingV1::version_val(), 0x0001_3020);
        let st = NvDrsSettingV1::new_dword(DRS_NGX_DLSS_SR_PRESET, DRS_DLSS_PRESET_K);
        assert_eq!(st.setting_id, DRS_NGX_DLSS_SR_PRESET);
        assert_eq!(st.current_u32(), DRS_DLSS_PRESET_K);

        let nip = build_dlss4_rt_nip_xml("HyperWin DLSS4 RT", true);
        assert!(nip.contains(&DRS_NGX_DLSS_SR_OVERRIDE.to_string()));
        assert!(nip.contains(&DRS_NGX_DLSS_RR_OVERRIDE.to_string()));
        assert!(nip.contains(&DRS_NGX_DLSS_FG_OVERRIDE.to_string()));
        assert!(nip.contains(&DRS_NGX_DLSS_SR_PRESET.to_string()));
        assert!(nip.contains(&DRS_NGX_DLSS_RR_PRESET.to_string()));
        assert!(nip.contains(&DRS_RBAR_ENABLE.to_string()));
        assert!(nip.contains(&DRS_PRERENDER_LIMIT.to_string()));
        assert!(nip.contains(&DRS_LOD_BIAS_ADJUST.to_string()));
    }

    #[test]
    fn nvdrs_profile_v1_abi_ngx_decoder_pe_version_and_unified_master_nip() {
        assert_eq!(std::mem::size_of::<NvDrsProfileV1>(), 4116);
        assert_eq!(NvDrsProfileV1::version_val(), 0x0001_1014);
        assert_eq!(decode_ngx_packed_version(0), "none");
        assert_eq!(decode_ngx_packed_version(20318480), "310.9.16");
        assert_eq!(decode_ngx_packed_version(134672), "2.14.16");

        // Synthetic VS_FIXEDFILEINFO bytes (version 3.10.2.1)
        let mut fake = vec![0u8; 20];
        fake[4..8].copy_from_slice(&[0xBD, 0x04, 0xEF, 0xFE]);
        fake[12..16].copy_from_slice(&((3u32 << 16) | 10).to_le_bytes());
        fake[16..20].copy_from_slice(&((2u32 << 16) | 1).to_le_bytes());
        assert_eq!(parse_vs_fixed_file_info_bytes(&fake), Some((3, 10, 2, 1)));
        assert_eq!(format_pe_version(Some((3, 10, 2, 1))), "3.10.2.1");

        let spec = NvApiDlssFgProfileSpec {
            target_exe: Some("b1-Win64-Shipping.exe".to_string()),
            profile_name: "Black Myth Wukong".to_string(),
            scale_pct: Some(58),
            dlss_rr_enable: true,
            dlss_fg_override_enable: true,
            vrr_cap_fps: 0,
            force_vsync_vrr: true,
            per_game_max_perf_pstate: true,
        };
        let dry = apply_nvapi_dlss_fg_unified_profile(true, &spec);
        assert!(dry.dry_run);
        assert!(dry.target_scope.contains("fg_ovr=0"), "scope={}", dry.target_scope);
        assert!(dry.target_scope.contains("K_AdaFastTransformer"), "Wukong must lock Preset K with RR: {}", dry.target_scope);
        assert!(dry.target_scope.contains("native_vp=true"), "Wukong must keep native UE5 viewport: {}", dry.target_scope);
        assert!(dry.note.contains("dels=7"), "must delete FORCE_DLAA/SR_MODE/SR_RATIO/RR_MODE/LOD/FG_PRESET/FRL_V3: {}", dry.note);
        let nip = build_dlss_fg_master_nip_xml(&spec);
        assert!(!nip.contains(&DRS_NGX_DLSS_SR_MODE.to_string()));
        assert!(!nip.contains(&DRS_NGX_DLSS_SR_SCALING_RATIO.to_string()));
        assert!(!nip.contains(&DRS_LOD_BIAS_ADJUST.to_string()));
        assert!(nip.contains(&DRS_SHADER_CACHE_SIZE.to_string()));
        assert!(nip.contains(&DRS_POWER_MANAGEMENT_MODE.to_string()));
        assert!(nip.contains("<string>b1-Win64-Shipping.exe</string>"));

        #[cfg(windows)]
        {
            let k32_ver = read_pe_file_version(Path::new(r"C:\Windows\System32\kernel32.dll"));
            assert!(k32_ver.is_some(), "expected readable kernel32.dll PE version");
            let full = probe_ngx_full_stack_versions();
            println!(
                "NGX_FULL|sr={}({:.1}MB)|rr={}|fg={}|sl_fg={}|sl_rfx={}|sl_pcl={}|k32={}",
                full.dlss_sr.version, full.dlss_sr.size_mb, full.dlss_rr.version,
                full.dlss_fg.version, full.sl_dlss_g.version, full.sl_reflex.version,
                full.sl_pcl.version, format_pe_version(k32_ver)
            );
            assert!(full.dlss_sr.raw > 0);
        }
    }

    #[test]
    fn nvapi_live_audit_and_dry_run() {
        let audit = audit_nvapi_rt_drs_state();
        #[cfg(windows)]
        {
            assert!(audit.nvapi_loaded, "nvapi audit err: {}", audit.err_msg);
        }
        let dry = apply_nvapi_dlss4_rt_overrides(true, None);
        assert!(dry.dry_run);
        assert_eq!(dry.settings_ok, 6);

        assert_eq!(exact_dlss_lod_bias_steps(100).0, 0);
        assert_eq!(exact_dlss_lod_bias_steps(77).0, -3);
        assert_eq!(exact_dlss_lod_bias_steps(67).0, -5);
        assert_eq!(exact_dlss_lod_bias_steps(58).0, -6);
        assert_eq!(exact_dlss_lod_bias_steps(50).0, -8);

        assert_eq!(select_ada_optimal_dlss_preset(77, true).0, DRS_DLSS_PRESET_K);
        assert_eq!(select_ada_optimal_dlss_preset(58, true).0, DRS_DLSS_PRESET_M);
        assert_eq!(select_ada_optimal_dlss_preset(42, true).0, DRS_DLSS_PRESET_L);

        let nip_opt = build_dlss_optimal_nip_xml("Test", 58, DRS_DLSS_PRESET_M, -6, true);
        assert!(nip_opt.contains(&DRS_NGX_DLSS_SR_SCALING_RATIO.to_string()));
        assert!(nip_opt.contains(&DRS_TEXFILTER_NO_NEG_LODBIAS.to_string()));
        assert!(nip_opt.contains(&DRS_ANISO_MODE_LEVEL.to_string()));

        let fg_dry = apply_nvapi_fg_ultra_profile(true, 141, Some("b1-Win64-Shipping.exe"));
        assert!(fg_dry.dry_run);
        assert_eq!(fg_dry.settings_ok, 9);
        let fg_nip = build_fg_ultra_nip_xml("FG Ultra", 141, true);
        assert!(fg_nip.contains(&DRS_NGX_DLSS_FG_OVERRIDE.to_string()));
        assert!(fg_nip.contains(&DRS_NGX_DLSS_FG_PRESET.to_string()));
        assert!(fg_nip.contains(&DRS_LOW_LATENCY_MODE.to_string()));
        assert!(fg_nip.contains(&DRS_FRL_V3.to_string()));
        assert!(fg_nip.contains(&DRS_VSYNC_MODE.to_string()));

        let fg_audit = audit_nvapi_fg_drs_state();
        #[cfg(windows)]
        {
            assert!(audit.ngx.dlss45_gen2_ok, "max_mb={}", audit.ngx.max_dlss_model_mb);
            assert!(fg_audit.nvapi_loaded, "fg audit err: {}", fg_audit.err_msg);
            assert!(fg_audit.ngx_fg.latest_dlssg_version > 0);
        }
    }

    #[test]
    fn wukong_rt_optimal_spec_and_app_audit_verify() {
        let spec = build_wukong_rt_optimal_spec(67);
        assert_eq!(spec.target_exe.as_deref(), Some("b1-Win64-Shipping.exe"));
        assert_eq!(spec.scale_pct, None);
        assert!(spec.dlss_rr_enable);
        assert_eq!(spec.vrr_cap_fps, 0);
        assert!(!spec.force_vsync_vrr);
        assert!(spec.per_game_max_perf_pstate);

        let (lod_steps, lod_f) = exact_dlss_lod_bias_steps(60);
        assert_eq!(lod_steps, -6);
        assert!((lod_f - (-0.750)).abs() < 1e-6);
        assert_eq!(select_ada_optimal_dlss_preset(60, true).0, DRS_DLSS_PRESET_M);

        let dry = apply_nvapi_dlss_fg_unified_profile(true, &spec);
        assert!(dry.dry_run);
        assert!(dry.target_scope.contains("fg_ovr=0"), "scope={}", dry.target_scope);
        assert!(dry.target_scope.contains("K_AdaFastTransformer"), "scope={}", dry.target_scope);
        assert!(dry.target_scope.contains("native_vp=true"), "scope={}", dry.target_scope);
        assert!(dry.note.contains("dels=8"), "must delete 8 conflicting overrides incl. VSYNC_MODE: {}", dry.note);

        let _app_audit = audit_nvapi_app_drs_profile("b1-Win64-Shipping.exe");
    }
}
