//! TuxKartBoost-RTX v1.0.0 — 2-Ray `HyperPath` Multi-Bounce Path Tracing + Adaptive Glossy SSR,
//! `HyperTSR` Perceptual Structure-Tensor EWA, AgX Filmic Tonemapping, Metric Contact Shadows,
//! 8-Sample Golden-Spiral GTAO, Symmetric Depth-Weighted Optical-Flow Boost & Bullet-Calibrated Physics.
//!
//! Designed for SuperTuxKart 1.5 on RTX 4050 Laptop (1080p 144Hz / 4K30 HDR TV) and any Windows x64 PC.
//! 100% non-destructive `SUPERTUXKART_DATADIR` NTFS-junction overlay — never modifies Program Files.
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::deep_hw::{detect_cpu_topology, prefetch_file_standby_win32, probe_gpu_hardware, query_total_ram_mb};
use crate::hypersat::solve_clauses;
use crate::sae::sc_sae_rt::{sha256_bytes, sha256_hex};
use crate::wukong_boost_hw::{
    enumerate_dxgi_adapters_and_displays, has_windows_high_perf_gpu_pref,
    known_local_app_data_dir, probe_wb_system_env, read_steam_registry_path,
    set_windows_high_perf_gpu_pref,
};

pub const TUXKART_RTX_VERSION: &str = "1.0.0";
pub const SEAL_MARKER: &str = "--- TUXKARTBOOST-RTX SHA-256 VERIFICATION SEAL ---";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TkGfxProfile {
    RtxHyperPath144,
    RtxCinema4kHdr,
    Competitive144,
    PortableBalanced,
}

impl TkGfxProfile {
    pub const ALL: [TkGfxProfile; 4] = [
        Self::RtxHyperPath144,
        Self::RtxCinema4kHdr,
        Self::Competitive144,
        Self::PortableBalanced,
    ];

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rtx144" | "hyperpath" | "rtx" | "ultra" => Some(Self::RtxHyperPath144),
            "cinema4k" | "4k" | "hdr" | "cinema" => Some(Self::RtxCinema4kHdr),
            "esports" | "competitive" | "144" => Some(Self::Competitive144),
            "balanced" | "portable" | "low" => Some(Self::PortableBalanced),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::RtxHyperPath144 => "rtx144",
            Self::RtxCinema4kHdr => "cinema4k",
            Self::Competitive144 => "esports",
            Self::PortableBalanced => "balanced",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RtxHyperPath144 => "RTX HyperPath 144Hz",
            Self::RtxCinema4kHdr => "RTX Cinema 4K HDR",
            Self::Competitive144 => "Esports 144Hz",
            Self::PortableBalanced => "Portable Balanced",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TkPhysicsPreset {
    OnlineSafe,
    ProGripDrift,
    HyperVelocity144,
    RealisticHeavy,
}

impl TkPhysicsPreset {
    pub const ALL: [TkPhysicsPreset; 4] = [
        Self::OnlineSafe,
        Self::ProGripDrift,
        Self::HyperVelocity144,
        Self::RealisticHeavy,
    ];

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "online" | "stock" | "safe" => Some(Self::OnlineSafe),
            "progrip" | "pro" | "grip" | "drift" => Some(Self::ProGripDrift),
            "turbo" | "hyper" | "144" => Some(Self::HyperVelocity144),
            "simheavy" | "heavy" | "sim" => Some(Self::RealisticHeavy),
            _ => None,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::OnlineSafe => "online",
            Self::ProGripDrift => "progrip",
            Self::HyperVelocity144 => "turbo",
            Self::RealisticHeavy => "simheavy",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OnlineSafe => "Online-Safe (Stock Physics)",
            Self::ProGripDrift => "Pro Grip && Precision Drift",
            Self::HyperVelocity144 => "Hyper-Velocity 144Hz Turbo",
            Self::RealisticHeavy => "Realistic Heavy Sim-Kart",
        }
    }

    pub fn plain_label(self) -> &'static str {
        match self {
            Self::OnlineSafe => "Online-Safe (Stock Physics)",
            Self::ProGripDrift => "Pro Grip & Precision Drift",
            Self::HyperVelocity144 => "Hyper-Velocity 144Hz Turbo",
            Self::RealisticHeavy => "Realistic Heavy Sim-Kart",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TkPhysicsSpec {
    pub preset: TkPhysicsPreset,
    pub patch_xml: bool,
    pub stiffness: f64,
    pub rest: f64,
    pub travel: f64,
    pub max_force: f64,
    pub exp_spring: bool,
    pub roll_influence: f64,
    pub lin_damp: f64,
    pub ang_damp: f64,
    pub downforce: f64,
    pub track_conn: f64,
    pub ang_factor: &'static str,
    pub turn_radius: &'static str,
    pub time_full_steer: &'static str,
    pub time_reset_steer: f64,
    pub power: f64,
    pub max_speed: f64,
    pub mass: f64,
    pub wheel_damp_relax: f64,
    pub wheel_damp_comp: f64,
    pub skid_increase: f64,
    pub skid_max: f64,
    pub skid_time_till_max: f64,
    pub skid_visual_time: f64,
    pub skid_revert_visual_time: f64,
    pub skid_post_rotate: f64,
    pub skid_bonus_speed: &'static str,
    pub skid_bonus_force: &'static str,
    pub lean_max: f64,
    pub lean_speed: f64,
    pub zipper_gain: f64,
    pub zipper_max_inc: f64,
    pub col_impulse: u32,
    pub col_terrain_impulse: u32,
    pub solver_iterations: u32,
    pub skid_marks_max: u32,
    pub zeta_comp: f64,
    pub zeta_relax: f64,
    pub zeta: f64,
}

pub fn physics_spec(preset: TkPhysicsPreset) -> TkPhysicsSpec {
    // Bullet `btRaycastVehicle` wheel damping uses critical damping `c_crit = 2 * sqrt(k)`.
    // Stock STK 1.5 uses k=280, damping-compression=15, damping-relaxation=35.
    let mk = |p, patch, k: f64, rest, trav, mf, exp_sp, roll, ld, ad, df, tc, af, tr, tfs, trs, pwr, ms, m: f64, wdr: f64, wdc: f64, ski, skm, skttm, skvt, skrvt, skpr, skbs, skbf, lmx, lsp, zg, zmi, ci, cti, siter, sm| {
        let c_crit = (2.0 * k.sqrt()).max(1e-6);
        let zeta_comp = wdc / c_crit;
        let zeta_relax = wdr / c_crit;
        let zeta = 0.5 * (zeta_comp + zeta_relax);
        TkPhysicsSpec {
            preset: p, patch_xml: patch, stiffness: k, rest, travel: trav, max_force: mf, exp_spring: exp_sp,
            roll_influence: roll, lin_damp: ld, ang_damp: ad, downforce: df, track_conn: tc, ang_factor: af,
            turn_radius: tr, time_full_steer: tfs, time_reset_steer: trs, power: pwr, max_speed: ms, mass: m,
            wheel_damp_relax: wdr, wheel_damp_comp: wdc, skid_increase: ski, skid_max: skm,
            skid_time_till_max: skttm, skid_visual_time: skvt, skid_revert_visual_time: skrvt, skid_post_rotate: skpr,
            skid_bonus_speed: skbs, skid_bonus_force: skbf, lean_max: lmx, lean_speed: lsp,
            zipper_gain: zg, zipper_max_inc: zmi, col_impulse: ci, col_terrain_impulse: cti,
            solver_iterations: siter, skid_marks_max: sm, zeta_comp, zeta_relax, zeta,
        }
    };
    match preset {
        TkPhysicsPreset::OnlineSafe => mk(
            preset, false, 280.0, 0.30, 0.29, 32000.0, false, 0.30, 0.20, 0.0, 5.0, 2.0,
            "0.25 1.0 0.5", "0:2.0 10:7.5 25:15 45:30", "0:0.17 0.5:0.17 0.5:0.28 1.0:0.28", 0.10,
            950.0, 25.0, 350.0, 35.0, 15.0, 1.05, 2.5, 0.50, 0.70, 0.70, 1.00,
            "4.5 6.5", "250 350", 12.0, 12.0, 4.5, 15.0, 3000, 160, 4, 500,
        ),
        TkPhysicsPreset::ProGripDrift => mk(
            preset, true, 360.0, 0.27, 0.24, 42000.0, true, 0.18, 0.16, 0.18, 12.0, 4.5,
            "0.16 1.0 0.32", "0:1.8 12:6.6 28:13.5 48:26", "0:0.10 0.5:0.10 0.5:0.17 1.0:0.17", 0.06,
            1080.0, 27.5, 360.0, 34.0, 20.0, 1.09, 2.85, 0.34, 0.48, 0.45, 0.92,
            "5.5 8.5", "340 460", 15.5, 18.0, 5.8, 17.5, 2400, 120, 8, 1200,
        ),
        TkPhysicsPreset::HyperVelocity144 => mk(
            preset, true, 420.0, 0.25, 0.25, 54000.0, true, 0.12, 0.12, 0.22, 18.5, 6.0,
            "0.12 1.0 0.24", "0:1.7 15:6.4 35:13.0 60:24", "0:0.08 0.5:0.08 0.5:0.14 1.0:0.14", 0.05,
            1320.0, 34.0, 365.0, 36.0, 22.0, 1.12, 3.05, 0.28, 0.40, 0.38, 0.88,
            "7.5 11.5", "480 620", 18.0, 22.0, 7.8, 22.0, 2850, 150, 8, 1500,
        ),
        TkPhysicsPreset::RealisticHeavy => mk(
            preset, true, 310.0, 0.31, 0.32, 39000.0, true, 0.24, 0.22, 0.24, 9.5, 3.2,
            "0.22 1.0 0.42", "0:2.2 12:8.0 26:16.0 45:31", "0:0.15 0.5:0.15 0.5:0.24 1.0:0.24", 0.09,
            1160.0, 26.5, 440.0, 31.0, 18.0, 1.07, 2.65, 0.44, 0.60, 0.58, 0.95,
            "4.8 7.2", "300 420", 14.0, 15.0, 4.8, 16.0, 3600, 190, 8, 1400,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtxShaderTier {
    Entry,
    Balanced,
    Ultra,
}

impl RtxShaderTier {
    pub const ALL: [RtxShaderTier; 3] = [Self::Entry, Self::Balanced, Self::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Entry => "Entry-Fast",
            Self::Balanced => "Balanced-144Hz",
            Self::Ultra => "Ultra-Flagship",
        }
    }
}

pub fn classify_rtx_gpu_tier(
    gpu_name: &str,
    vram_mb: u64,
    sm_count: u32,
    is_integrated: bool,
    optimus_sleeping: bool,
) -> RtxShaderTier {
    if vram_mb == 0 || (is_integrated && !optimus_sleeping) || vram_mb <= 4_600 {
        return RtxShaderTier::Entry;
    }
    if sm_count > 0 {
        if sm_count <= 16 {
            RtxShaderTier::Entry
        } else if vram_mb >= 10_000 && sm_count >= 44 {
            RtxShaderTier::Ultra
        } else {
            RtxShaderTier::Balanced
        }
    } else {
        let low = gpu_name.to_ascii_lowercase();
        let is_flagship = vram_mb >= 10_000
            && !low.contains("3060")
            && [
                "5090", "5080", "5070", "4090", "4080", "4070",
                "3090", "3080", "2080 ti", "7900", "9070",
            ]
            .iter()
            .any(|tok| low.contains(tok));
        if is_flagship { RtxShaderTier::Ultra } else { RtxShaderTier::Balanced }
    }
}

pub fn rtx_shader_tier_defines(tier: RtxShaderTier) -> &'static str {
    match tier {
        RtxShaderTier::Entry => concat!(
            "// TuxKartBoost-RTX Tier: Entry-Fast\n",
            "#define RTX_GI_RAYS 1\n",
            "#define RTX_GI_STEPS 8\n",
            "#define RTX_GI_REFINE 2\n",
            "#define RTX_GLOSSY_MAX_RAYS 1\n",
            "#define RTX_GLOSSY_STEPS 10\n",
            "#define RTX_GLOSSY_REFINE 2\n",
            "#define RTX_SSAO_SAMPLES 6\n",
            "#define RTX_CONTACT_STEPS 6\n",
        ),
        RtxShaderTier::Balanced => concat!(
            "// TuxKartBoost-RTX Tier: Balanced-144Hz\n",
            "#define RTX_GI_RAYS 2\n",
            "#define RTX_GI_STEPS 10\n",
            "#define RTX_GI_REFINE 2\n",
            "#define RTX_GLOSSY_MAX_RAYS 2\n",
            "#define RTX_GLOSSY_STEPS 14\n",
            "#define RTX_GLOSSY_REFINE 3\n",
            "#define RTX_SSAO_SAMPLES 8\n",
            "#define RTX_CONTACT_STEPS 8\n",
        ),
        RtxShaderTier::Ultra => concat!(
            "// TuxKartBoost-RTX Tier: Ultra-Flagship\n",
            "#define RTX_GI_RAYS 4\n",
            "#define RTX_GI_STEPS 14\n",
            "#define RTX_GI_REFINE 3\n",
            "#define RTX_GLOSSY_MAX_RAYS 2\n",
            "#define RTX_GLOSSY_STEPS 20\n",
            "#define RTX_GLOSSY_REFINE 4\n",
            "#define RTX_SSAO_SAMPLES 12\n",
            "#define RTX_CONTACT_STEPS 12\n",
        ),
    }
}

#[derive(Clone, Debug)]
pub struct TkHostAudit {
    pub stk_root: Option<PathBuf>,
    pub stk_exe: Option<PathBuf>,
    pub stk_data_dir: Option<PathBuf>,
    pub config_xml: Option<PathBuf>,
    pub stk_config_exists: bool,
    pub stk_has_pcss: bool,
    pub stk_has_sunlightshadow: bool,
    pub stk_crashed_flag: bool,
    pub cur_driver: String,
    pub cur_ssr: String,
    pub cur_geom: String,
    pub cur_scale: String,
    pub cur_shadows: String,
    pub cfg_width: u32,
    pub cfg_height: u32,
    pub gpu_name: String,
    pub nvidia_detected: bool,
    pub gpu_is_integrated: bool,
    pub optimus_dgpu_sleeping: bool,
    pub nvidia_driver: String,
    pub nvidia_sm: String,
    pub nvidia_sm_count: u32,
    pub vram_mb: u64,
    pub gpu_vram_budget_mb: u64,
    pub gpu_vram_used_mb: u64,
    pub high_vram_pressure: bool,
    pub cpu_brand: String,
    pub cpu_is_hybrid: bool,
    pub p_core_mask: u64,
    pub vcache_ccd_mask: u64,
    pub has_asymmetric_l3: bool,
    pub processor_groups: u16,
    pub on_battery: bool,
    pub battery_pct: u8,
    pub ram_mb: u64,
    pub display_count: usize,
    pub max_display_w: u32,
    pub max_display_h: u32,
    pub primary_w: u32,
    pub primary_h: u32,
    pub primary_hz: f64,
    pub has_hdr_display: bool,
    pub dgpu_pref_set: bool,
}

fn xml_attr_peek_in_tag(raw: &str, tag_prefix: &str, attr: &str) -> String {
    let Some(t_start) = find_xml_tag_outside_comments(raw, tag_prefix) else {
        return "unset".to_string();
    };
    let after = &raw[t_start..];
    let Some(t_end_rel) = after.find('>') else {
        return "unset".to_string();
    };
    let tag_slice = &after[..t_end_rel];
    if let Some(a_rel) = find_xml_attr_in_tag(tag_slice, attr) {
        let val_start = a_rel + attr.len() + 2;
        if let Some(v_end_rel) = tag_slice[val_start..].find('"') {
            return tag_slice[val_start..val_start + v_end_rel].to_string();
        }
    }
    "unset".to_string()
}

pub fn parse_uninstall_string_install_dir(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() { return None; }
    let exe_str = if let Some(rest) = trimmed.strip_prefix('"') {
        rest.split_once('"').map(|(a, _)| a)?
    } else {
        let lower = trimmed.to_ascii_lowercase();
        if let Some(pos) = lower.find(".exe") {
            &trimmed[..pos + 4]
        } else {
            trimmed
        }
    };
    let p = PathBuf::from(exe_str.replace('/', "\\"));
    if p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("exe")).unwrap_or(false) {
        p.parent().map(|d| d.to_path_buf())
    } else {
        Some(p)
    }
}

#[cfg(windows)]
fn discover_stk_from_uninstall_registry() -> Vec<PathBuf> {
    use std::ffi::c_void;
    const HKEY_CURRENT_USER: usize = 0x8000_0001;
    const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
    const KEY_READ: u32 = 0x20019;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;
    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(hkey: *mut c_void, sub: *const u16, opt: u32, sam: u32, out: *mut *mut c_void) -> i32;
        fn RegEnumKeyExW(hkey: *mut c_void, idx: u32, name: *mut u16, len: *mut u32, res: *mut u32, cls: *mut u16, clen: *mut u32, ft: *mut c_void) -> i32;
        fn RegQueryValueExW(hkey: *mut c_void, name: *const u16, res: *mut u32, ty: *mut u32, data: *mut u8, len: *mut u32) -> i32;
        fn RegCloseKey(hkey: *mut c_void) -> i32;
    }
    fn wide_z(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }
    fn read_str(hkey: *mut c_void, val: &str) -> Option<String> {
        let nw = wide_z(val);
        let mut ty = 0u32;
        let mut buf = vec![0u16; 512];
        let mut sz = (buf.len() * 2) as u32;
        let rc = unsafe { RegQueryValueExW(hkey, nw.as_ptr(), std::ptr::null_mut(), &mut ty, buf.as_mut_ptr().cast(), &mut sz) };
        if rc == 0 && (ty == REG_SZ || ty == REG_EXPAND_SZ) {
            let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let s = String::from_utf16_lossy(&buf[..n]).trim().to_string();
            if !s.is_empty() { return Some(s); }
        }
        None
    }
    let mut found = Vec::new();
    for (root, base) in [
        (HKEY_LOCAL_MACHINE as *mut c_void, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (HKEY_LOCAL_MACHINE as *mut c_void, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (HKEY_CURRENT_USER as *mut c_void, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    ] {
        let mut hbase: *mut c_void = std::ptr::null_mut();
        let bw = wide_z(base);
        if unsafe { RegOpenKeyExW(root, bw.as_ptr(), 0, KEY_READ, &mut hbase) } != 0 {
            continue;
        }
        let mut idx = 0u32;
        loop {
            let mut sub_buf = [0u16; 256];
            let mut sub_len = sub_buf.len() as u32;
            let rc = unsafe { RegEnumKeyExW(hbase, idx, sub_buf.as_mut_ptr(), &mut sub_len, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) };
            if rc == 259 { break; }
            idx += 1;
            if rc != 0 { continue; }
            let mut hsub: *mut c_void = std::ptr::null_mut();
            if unsafe { RegOpenKeyExW(hbase, sub_buf.as_ptr(), 0, KEY_READ, &mut hsub) } != 0 {
                continue;
            }
            if let Some(dn) = read_str(hsub, "DisplayName") {
                if dn.to_ascii_lowercase().contains("supertuxkart") {
                    if let Some(loc) = read_str(hsub, "InstallLocation") {
                        found.push(PathBuf::from(loc.replace('/', "\\")));
                    }
                    if let Some(uninst) = read_str(hsub, "UninstallString") {
                        if let Some(dir) = parse_uninstall_string_install_dir(&uninst) {
                            found.push(dir);
                        }
                    }
                }
            }
            unsafe { RegCloseKey(hsub); }
        }
        unsafe { RegCloseKey(hbase); }
    }
    found
}

#[cfg(not(windows))]
fn discover_stk_from_uninstall_registry() -> Vec<PathBuf> { Vec::new() }

pub fn discover_stk_install_with_override(custom_dir: Option<&Path>) -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(c) = custom_dir {
        candidates.push(c.to_path_buf());
    }
    candidates.extend(discover_stk_from_uninstall_registry());
    candidates.extend([
        PathBuf::from(r"C:\Program Files\SuperTuxKart 1.5"),
        PathBuf::from(r"C:\Program Files\SuperTuxKart"),
        PathBuf::from(r"C:\Program Files (x86)\SuperTuxKart 1.5"),
        PathBuf::from(r"C:\Program Files (x86)\SuperTuxKart"),
        PathBuf::from(r"D:\Program Files\SuperTuxKart 1.5"),
        PathBuf::from(r"D:\Games\SuperTuxKart 1.5"),
        PathBuf::from(r"D:\Games\SuperTuxKart"),
        PathBuf::from(r"E:\Games\SuperTuxKart 1.5"),
        PathBuf::from(r"E:\Games\SuperTuxKart"),
    ]);
    if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        let lp = PathBuf::from(la).join("Programs");
        candidates.push(lp.join("SuperTuxKart 1.5"));
        candidates.push(lp.join("SuperTuxKart"));
    }
    if let Some(steam) = read_steam_registry_path() {
        candidates.push(steam.join("steamapps").join("common").join("SuperTuxKart"));
        candidates.push(steam.join("steamapps").join("common").join("SuperTuxKart 1.5"));
    }
    for root in candidates {
        let exe = root.join("supertuxkart.exe");
        let data = root.join("data");
        if exe.is_file() && data.is_dir() {
            return (Some(root), Some(exe), Some(data));
        }
    }
    (None, None, None)
}

pub fn discover_stk_install() -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    discover_stk_install_with_override(None)
}

pub fn default_stk_config_xml() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("supertuxkart").join("config-0.10").join("config.xml"))
}

pub fn default_overlay_root() -> PathBuf {
    if let Some(la) = known_local_app_data_dir() {
        la.join("TuxKartBoostRTX").join("overlay_data")
    } else if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(la).join("TuxKartBoostRTX").join("overlay_data")
    } else {
        PathBuf::from("TuxKartBoostRTX").join("overlay_data")
    }
}

pub fn audit_host_and_stk_with_override(custom_dir: Option<&Path>) -> TkHostAudit {
    let (stk_root, stk_exe, stk_data_dir) = discover_stk_install_with_override(custom_dir);
    let stk_has_pcss = stk_data_dir.as_ref().map(|d| d.join("shaders").join("sunlightshadowpcss.frag").is_file()).unwrap_or(false);
    let stk_has_sunlightshadow = stk_data_dir.as_ref().map(|d| d.join("shaders").join("sunlightshadow.frag").is_file()).unwrap_or(false);
    let cfg_opt = default_stk_config_xml();
    let stk_config_exists = cfg_opt.as_ref().map(|p| p.is_file()).unwrap_or(false);
    let raw_cfg = cfg_opt.as_ref().filter(|p| p.is_file()).and_then(|p| fs::read_to_string(p).ok()).unwrap_or_default();
    let gpu = probe_gpu_hardware();
    let (adapters, displays) = enumerate_dxgi_adapters_and_displays();
    let best_dxgi = adapters
        .iter()
        .filter(|ad| !ad.is_integrated)
        .max_by_key(|ad| ad.dedicated_vram_mb)
        .or_else(|| adapters.iter().max_by_key(|ad| ad.dedicated_vram_mb));

    let mut gpu_is_integrated = false;
    let mut optimus_dgpu_sleeping = false;
    let mut gpu_vram_budget_mb = 0u64;
    let mut gpu_vram_used_mb = 0u64;

    let (gpu_name, vram_mb, nvidia_detected) = if let Some(ad) = best_dxgi {
        gpu_is_integrated = ad.is_integrated;
        gpu_vram_budget_mb = ad.live_budget_mb;
        gpu_vram_used_mb = ad.live_usage_mb;
        let is_nv = gpu.nvidia_detected || ad.vendor_id == 0x10DE;
        if ad.is_integrated && gpu.nvidia_detected {
            optimus_dgpu_sleeping = true;
            let nv_name = if !gpu.nvidia_name.is_empty() { gpu.nvidia_name.as_str() } else { "NVIDIA dGPU" };
            (
                format!("{nv_name} [Optimus Eco/Sleep - active: {}]", ad.name),
                gpu.nvidia_vram_total_mb,
                true,
            )
        } else {
            let name = if !ad.name.is_empty() {
                ad.name.clone()
            } else if gpu.nvidia_detected && !gpu.nvidia_name.is_empty() {
                gpu.nvidia_name.clone()
            } else {
                gpu.igpu_name.clone()
            };
            let vram = if ad.dedicated_vram_mb > 0 { ad.dedicated_vram_mb } else { gpu.nvidia_vram_total_mb };
            (name, vram, is_nv)
        }
    } else {
        let name = if gpu.nvidia_detected && !gpu.nvidia_name.is_empty() { gpu.nvidia_name.clone() } else { gpu.igpu_name.clone() };
        if gpu.nvidia_detected && !gpu.cuda_ready {
            optimus_dgpu_sleeping = true;
        }
        (name, gpu.nvidia_vram_total_mb, gpu.nvidia_detected)
    };

    let cpu = detect_cpu_topology();
    let sys_env = probe_wb_system_env();
    let ram_mb = query_total_ram_mb();
    let display_count = displays.len().max(1);
    let max_display_w = displays.iter().map(|d| d.width).max().unwrap_or(1920);
    let max_display_h = displays.iter().map(|d| d.height).max().unwrap_or(1080);
    let prim = displays.iter().find(|d| d.is_primary).or_else(|| displays.first());
    let has_hdr = displays.iter().any(|d| d.hdr10_active);
    let dgpu_pref_set = stk_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);

    let high_vram_pressure = gpu_vram_budget_mb > 0 && gpu_vram_budget_mb.saturating_sub(gpu_vram_used_mb) < 2_400;
    let stk_crashed_flag = stk_config_exists
        && xml_attr_peek_in_tag(&raw_cfg, "<crashed", "value").eq_ignore_ascii_case("true");
    let cfg_width = if stk_config_exists {
        xml_attr_peek_in_tag(&raw_cfg, "<Video", "real_width").parse::<u32>().unwrap_or(0)
    } else { 0 };
    let cfg_height = if stk_config_exists {
        xml_attr_peek_in_tag(&raw_cfg, "<Video", "real_height").parse::<u32>().unwrap_or(0)
    } else { 0 };

    TkHostAudit {
        stk_root, stk_exe, stk_data_dir, config_xml: cfg_opt,
        stk_config_exists, stk_has_pcss, stk_has_sunlightshadow, stk_crashed_flag,
        cur_driver: if stk_config_exists { xml_attr_peek_in_tag(&raw_cfg, "<Video", "render_driver") } else { "new".to_string() },
        cur_ssr: if stk_config_exists { xml_attr_peek_in_tag(&raw_cfg, "<Video", "ssr") } else { "new".to_string() },
        cur_geom: if stk_config_exists { xml_attr_peek_in_tag(&raw_cfg, "<GFX", "geometry-level") } else { "new".to_string() },
        cur_scale: if stk_config_exists { xml_attr_peek_in_tag(&raw_cfg, "<Video", "scale_rtts_factor") } else { "new".to_string() },
        cur_shadows: if stk_config_exists { xml_attr_peek_in_tag(&raw_cfg, "<GFX", "shadows_resolution") } else { "new".to_string() },
        cfg_width,
        cfg_height,
        gpu_name,
        nvidia_detected,
        gpu_is_integrated,
        optimus_dgpu_sleeping,
        nvidia_driver: gpu.nvidia_driver,
        nvidia_sm: gpu.nvidia_sm,
        nvidia_sm_count: gpu.nvidia_sm_count,
        vram_mb,
        gpu_vram_budget_mb,
        gpu_vram_used_mb,
        high_vram_pressure,
        cpu_brand: cpu.cpu_brand,
        cpu_is_hybrid: cpu.is_hybrid,
        p_core_mask: cpu.p_core_mask,
        vcache_ccd_mask: sys_env.vcache_ccd_mask,
        has_asymmetric_l3: sys_env.has_asymmetric_l3,
        processor_groups: sys_env.processor_groups,
        on_battery: sys_env.on_battery,
        battery_pct: sys_env.battery_pct,
        ram_mb,
        display_count,
        max_display_w,
        max_display_h,
        primary_w: prim.map(|d| d.width).unwrap_or(1920),
        primary_h: prim.map(|d| d.height).unwrap_or(1080),
        primary_hz: prim.map(|d| d.exact_hz).unwrap_or(60.0),
        has_hdr_display: has_hdr,
        dgpu_pref_set,
    }
}

pub fn audit_host_and_stk() -> TkHostAudit {
    audit_host_and_stk_with_override(None)
}

#[derive(Clone, Debug)]
pub struct TkRtxPlan {
    pub gfx: TkGfxProfile,
    pub phys: TkPhysicsSpec,
    pub sat_ok: bool,
    pub ready_lanes: u32,
    pub fallback_lanes: u32,
    pub blocked_lanes: u32,
    pub word: BalTrit64,
    pub video_attrs: Vec<(&'static str, String)>,
    pub gfx_attrs: Vec<(&'static str, String)>,
    pub est_perf_label: String,
    pub vram_tier_label: &'static str,
    pub shader_tier: RtxShaderTier,
    pub pcss_enabled: bool,
    pub lossless_textures: bool,
    pub max_fps: u32,
    pub vsync: &'static str,
}

fn compute_vrr_fps_cap(primary_hz: f64, vsync: &str, floor_hz: u32, ceil_hz: u32) -> u32 {
    let raw_hz = (primary_hz.round() as u32).clamp(floor_hz, ceil_hz);
    if vsync == "1" && raw_hz >= 100 {
        // Stay 3 FPS below high-Hz G-Sync/VRR ceiling to avoid V-Sync backpressure lag
        raw_hz.saturating_sub(3).clamp(60, 357)
    } else {
        raw_hz
    }
}

/// Formal `HyperSAT` + `BalTrit64` solver adapting dynamically across RTX 20/30/40/50
/// (SM count + SKU + VRAM + 1080p/1440p/UW/4K + 60–360 Hz VRR/G-Sync + STK 1.4/1.5).
pub fn solve_tuxkart_rtx_plan(audit: &TkHostAudit, gfx: TkGfxProfile, phys_preset: TkPhysicsPreset) -> TkRtxPlan {
    let phys = physics_spec(phys_preset);
    let use_hp = !matches!(gfx, TkGfxProfile::PortableBalanced);
    let mut clauses: Vec<Vec<i32>> = vec![
        vec![1, 2], vec![-1, -2],       // OpenGL PBR XOR Vulkan GE
        vec![-3, 1], vec![-3, 4],       // HyperPath requires OpenGL 4.6 PBR + SSR
        vec![-5, -6],                   // Structure-tensor EWA oversampling replaces MLAA
        vec![7, 8], vec![-7, -8],       // Patched physics XOR Online-Safe stock
        vec![9], vec![10],              // Contact shadows + AgX active
    ];
    clauses.push(if use_hp { vec![3] } else { vec![-3] });
    if !use_hp { clauses.push(vec![1]); clauses.push(vec![-4]); }

    let eff_w = if audit.cfg_width >= 640 { audit.cfg_width } else { audit.primary_w };
    let eff_h = if audit.cfg_height >= 480 { audit.cfg_height } else { audit.primary_h };
    let pixels = (eff_w as u64).saturating_mul(eff_h as u64);
    let is_4k = pixels >= 7_000_000;
    let is_1440p_or_uw = pixels > 2_300_000 && !is_4k;
    let vram = audit.vram_mb;
    let has_active_dgpu = vram > 0 && (!audit.gpu_is_integrated || audit.optimus_dgpu_sleeping);
    let base_gpu_tier = classify_rtx_gpu_tier(
        &audit.gpu_name, vram, audit.nvidia_sm_count, audit.gpu_is_integrated, audit.optimus_dgpu_sleeping,
    );

    let (vram_tier_label, shader_tier, scale, shadows, pcss_on, max_tex, geom, aniso, mblur, ssr, vsync, max_fps, perf_label) = match gfx {
        TkGfxProfile::RtxHyperPath144 => {
            let hz_cap = compute_vrr_fps_cap(audit.primary_hz, "1", 144, 360);
            if !has_active_dgpu {
                ("iGPU/Unknown", RtxShaderTier::Entry, "1.000000", "1024", false, "1024", "4", "16", "true", "true", "1", hz_cap, format!("60-120 FPS (iGPU safe) | cap={hz_cap}"))
            } else {
                match base_gpu_tier {
                    RtxShaderTier::Entry => {
                        let sc = if is_4k { "0.750000" } else { "1.000000" };
                        ("Entry RTX", RtxShaderTier::Entry, sc, "1024", false, "1024", "5", "16", "true", "true", "1", hz_cap, format!("80-144 FPS ({eff_h}p, Entry-Fast) | cap={hz_cap}"))
                    }
                    RtxShaderTier::Balanced => {
                        let sc = if is_4k { "0.850000" } else if is_1440p_or_uw { "1.000000" } else { "1.150000" };
                        let pcss = audit.stk_has_pcss && !is_4k;
                        let st = if is_4k { RtxShaderTier::Entry } else { RtxShaderTier::Balanced };
                        ("Balanced RTX", st, sc, "2048", pcss, "2048", "5", "16", "true", "true", "1", hz_cap, format!("95-144 FPS ({}x EWA, PCSS={pcss}) | cap={hz_cap}", sc.trim_end_matches('0').trim_end_matches('.')))
                    }
                    RtxShaderTier::Ultra => {
                        let sc = if is_4k { "1.000000" } else if is_1440p_or_uw { "1.100000" } else { "1.250000" };
                        let pcss = audit.stk_has_pcss;
                        ("Flagship RTX", RtxShaderTier::Ultra, sc, "2048", pcss, "2048", "5", "16", "true", "true", "1", hz_cap, format!("120-{hz_cap} FPS ({}x EWA, PCSS={pcss})", sc.trim_end_matches('0').trim_end_matches('.')))
                    }
                }
            }
        }
        TkGfxProfile::RtxCinema4kHdr => {
            let hz_cap = compute_vrr_fps_cap(audit.primary_hz, "1", 60, 144);
            if !has_active_dgpu {
                ("iGPU/Unknown", RtxShaderTier::Entry, "1.000000", "1024", false, "1024", "4", "16", "true", "true", "1", hz_cap, format!("30-60 FPS (iGPU safe) | cap={hz_cap}"))
            } else {
                match base_gpu_tier {
                    RtxShaderTier::Entry => {
                        ("Entry RTX", RtxShaderTier::Entry, "1.000000", "2048", false, "1024", "5", "16", "true", "true", "1", hz_cap, format!("30-60 FPS Cinema (Entry tier) | cap={hz_cap}"))
                    }
                    RtxShaderTier::Balanced => {
                        let pcss = audit.stk_has_pcss;
                        ("Balanced RTX", RtxShaderTier::Balanced, "1.000000", "2048", pcss, "2048", "5", "16", "true", "true", "1", hz_cap, format!("45-60 FPS @ 4K / 90-144 @ 1080p | cap={hz_cap}"))
                    }
                    RtxShaderTier::Ultra => {
                        let pcss = audit.stk_has_pcss;
                        ("Flagship RTX", RtxShaderTier::Ultra, "1.000000", "4096", pcss, "2048", "5", "16", "true", "true", "1", hz_cap, format!("60-144 FPS Cinema 4K HDR (4096 sh) | cap={hz_cap}"))
                    }
                }
            }
        }
        TkGfxProfile::Competitive144 => {
            let hz_cap = compute_vrr_fps_cap(audit.primary_hz, "0", 144, 360);
            let sc = if is_4k { "0.850000" } else { "1.000000" };
            let tier = if !has_active_dgpu { "iGPU/Unknown" } else { match base_gpu_tier { RtxShaderTier::Entry => "Entry RTX", RtxShaderTier::Balanced => "Balanced RTX", RtxShaderTier::Ultra => "Flagship RTX" } };
            (tier, RtxShaderTier::Entry, sc, "1024", false, "1024", "4", "16", "false", "true", "0", hz_cap, format!("{hz_cap} FPS locked Esports (vsync=off)"))
        }
        TkGfxProfile::PortableBalanced => {
            let hz_cap = compute_vrr_fps_cap(audit.primary_hz, "1", 60, 120);
            let tier = if !has_active_dgpu { "iGPU/Battery" } else { "Eco RTX" };
            (tier, RtxShaderTier::Entry, "0.750000", "1024", false, "1024", "3", "8", "false", "false", "1", hz_cap, format!("60-{hz_cap} FPS (low-power/iGPU safe)"))
        }
    };

    let lossless_textures = base_gpu_tier == RtxShaderTier::Ultra
        && vram >= 10_000
        && matches!(gfx, TkGfxProfile::RtxHyperPath144 | TkGfxProfile::RtxCinema4kHdr);

    let use_over = matches!(gfx, TkGfxProfile::RtxHyperPath144) && scale.parse::<f64>().unwrap_or(1.0) > 1.01;
    clauses.push(if use_over { vec![5] } else { vec![-5] });
    clauses.push(if phys.patch_xml { vec![7] } else { vec![8] });
    let sat = solve_clauses(10, &clauses, "cdcl", false, 5_000);
    let sat_ok = sat.verdict == "SAT" && sat.ok;

    let video_attrs: Vec<(&'static str, String)> = vec![
        ("render_driver", "opengl".to_string()),
        ("scale_rtts_factor", scale.to_string()),
        ("max_fps", max_fps.to_string()),
        ("force_legacy_device", "false".to_string()),
        ("non_ge_fullscreen_desktop", "true".to_string()),
        ("enable_texture_compression", if lossless_textures { "false" } else { "true" }.to_string()),
        ("enable_high_definition_textures", "3".to_string()),
        ("max_texture_size", max_tex.to_string()),
        ("enable_dynamic_lights", "true".to_string()),
        ("enable_glow", "true".to_string()),
        ("enable_bloom", "true".to_string()),
        ("enable_light_shaft", "true".to_string()),
        ("enable_dof", "false".to_string()),
        ("ssr", ssr.to_string()),
    ];
    let gfx_attrs: Vec<(&'static str, String)> = vec![
        ("shadows_resolution", shadows.to_string()),
        ("pcss", if pcss_on { "true" } else { "false" }.to_string()),
        ("Degraded_IBL", "false".to_string()),
        ("light_scatter", "true".to_string()),
        ("swap-interval-vsync", vsync.to_string()),
        ("ssao", "true".to_string()),
        ("mlaa", "false".to_string()),
        ("motionblur_enabled", mblur.to_string()),
        ("geometry-level", geom.to_string()),
        ("anisotropic", aniso.to_string()),
        ("animated-characters", "true".to_string()),
        ("particles-effecs", "2".to_string()),
    ];

    let signs: [i8; 16] = [
        if audit.stk_exe.is_some() { 1 } else { -1 },
        if audit.nvidia_detected && !audit.optimus_dgpu_sleeping { 1 } else { 0 },
        1,
        if use_hp { 1 } else { 0 },
        if use_hp { 1 } else { 0 },
        1, 1, 1, 1,
        if mblur == "true" { 1 } else { 0 },
        if phys.patch_xml { 1 } else { 0 },
        if (0.65..=1.05).contains(&phys.zeta) { 1 } else { 0 },
        if !phys.patch_xml { 1 } else { 0 },
        if audit.stk_has_pcss || !pcss_on { 1 } else { 0 },
        if !audit.on_battery { 1 } else { 0 },
        if sat_ok { 1 } else { -1 },
    ];
    let word = BalTrit64::from_signs_i8(&signs);
    let mut ready = 0u32;
    let mut fallback = 0u32;
    let mut blocked = 0u32;
    for i in 0..16 {
        let b = 1u64 << i;
        if (word.pos & b) != 0 { ready += 1; } else if (word.neg & b) != 0 { blocked += 1; } else { fallback += 1; }
    }

    TkRtxPlan {
        gfx, phys, sat_ok, ready_lanes: ready, fallback_lanes: fallback, blocked_lanes: blocked,
        word, video_attrs, gfx_attrs, est_perf_label: perf_label, vram_tier_label, shader_tier,
        pcss_enabled: pcss_on, lossless_textures, max_fps, vsync,
    }
}

// ============================================================================
// 2. Upgraded Drop-In STK 1.5 GLSL Shaders (OpenGL 4.6 Antarctica PBR)
// ============================================================================

pub const RTX_SSR_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Perspective-Exact 4D Homogeneous Clip-Space RayCastHyperPathRtx
vec3 CalcCoordFromPosition(vec3 pos, mat4 projection_matrix,
                           vec2 viewport_scale, vec2 viewport_offset)
{
    vec4 projectedCoord = projection_matrix * vec4(pos, 1.0);
    projectedCoord.xyz /= max(abs(projectedCoord.w), 1e-5);
#if defined(VULKAN)
    projectedCoord.xy   = projectedCoord.xy * 0.5 + 0.5;
#else
    projectedCoord.xyz  = projectedCoord.xyz * 0.5 + 0.5;
#endif
    projectedCoord.xy   = projectedCoord.xy * viewport_scale + viewport_offset;
    return projectedCoord.xyz;
}

float GetEdgeFade(vec2 coords, vec2 viewport_scale, vec2 viewport_offset)
{
    vec2 vc = (coords - viewport_offset) / max(viewport_scale, vec2(1e-5));
    float gradL = smoothstep(0.0, 0.22, vc.x);
    float gradR = 1.0 - smoothstep(0.78, 1.0, vc.x);
    float gradT = smoothstep(0.0, 0.22, vc.y);
    float gradB = 1.0 - smoothstep(0.78, 1.0, vc.y);
    return min(min(gradL, gradR), min(gradT, gradB));
}

float tk_rtx_ign(vec2 frag_xy)
{
    return fract(52.9829189 * fract(dot(frag_xy, vec2(0.06711056, 0.00583715))));
}

vec2 RayCastHyperPathRtx(vec3 dir, vec3 startPos, mat4 projection_matrix,
                         vec2 viewport_scale, vec2 viewport_offset,
                         sampler2DShadow depth, float jitter,
                         float stepLen, int marchSteps, int refineSteps,
                         out float hitValid, out vec3 hitViewPos)
{
    hitValid = 0.0;
    hitViewPos = startPos;
    float dLen = max(length(dir), 1e-5);
    vec3 rd = (dir / dLen) * stepLen;
    float t0 = 0.20 + 0.80 * jitter;
    // Project homogeneous 4D endpoints ONCE outside the loop (perspective-exact, zero inner mat4*vec4)
    vec4 H0 = projection_matrix * vec4(startPos + rd * t0, 1.0);
    vec4 dH = projection_matrix * vec4(rd, 0.0);
    vec2 vpMin = viewport_offset;
    vec2 vpMax = viewport_offset + viewport_scale;

    vec4 H = H0;
    float tCur = t0;
    float tPrev = t0;
    float stepScale = 1.0;
    bool hit = false;

    for (int i = 0; i < 24; i++)
    {
        if (i >= marchSteps) break;
        if (H.w <= 0.05) return vec2(-1.0);
        vec3 cur = H.xyz / H.w;
#if defined(VULKAN)
        cur.xy = cur.xy * 0.5 + 0.5;
#else
        cur = cur * 0.5 + 0.5;
#endif
        cur.xy = cur.xy * viewport_scale + viewport_offset;
        if (cur.x < vpMin.x || cur.x > vpMax.x || cur.y < vpMin.y || cur.y > vpMax.y || cur.z < 0.0 || cur.z > 1.0)
            return vec2(-1.0);
        if (texture(depth, cur) < 0.5)
        {
            hit = true;
            break;
        }
        tPrev = tCur;
        tCur += stepScale;
        H += dH * stepScale;
        stepScale = min(stepScale * 1.15, 3.5);
    }
    if (!hit) return vec2(-1.0);

    float loT = tPrev;
    float hiT = tCur;
    vec2 hiUV = vec2(-1.0);
    for (int j = 0; j < 6; j++)
    {
        if (j >= refineSteps) break;
        float midT = 0.5 * (loT + hiT);
        vec4 Hm = H0 + dH * (midT - t0);
        if (Hm.w <= 0.05) return vec2(-1.0);
        vec3 mid = Hm.xyz / Hm.w;
#if defined(VULKAN)
        mid.xy = mid.xy * 0.5 + 0.5;
#else
        mid = mid * 0.5 + 0.5;
#endif
        mid.xy = mid.xy * viewport_scale + viewport_offset;
        if (texture(depth, mid) < 0.5)
        {
            hiT = midT;
            hiUV = mid.xy;
        }
        else
        {
            loT = midT;
        }
    }
    if (hiUV.x < vpMin.x || hiUV.x > vpMax.x || hiUV.y < vpMin.y || hiUV.y > vpMax.y)
    {
        vec4 Hhi = H0 + dH * (hiT - t0);
        if (Hhi.w <= 0.05) return vec2(-1.0);
        vec3 fnd = Hhi.xyz / Hhi.w;
#if defined(VULKAN)
        fnd.xy = fnd.xy * 0.5 + 0.5;
#else
        fnd = fnd * 0.5 + 0.5;
#endif
        hiUV = fnd.xy * viewport_scale + viewport_offset;
    }
    hitViewPos = startPos + rd * hiT;
    hitValid = 1.0;
    return hiUV;
}

vec2 RayCast(vec3 dir, vec3 hitCoord, mat4 projection_matrix,
             vec2 viewport_scale, vec2 viewport_offset, sampler2DShadow depth)
{
    float ok = 0.0;
    vec3 hitP = hitCoord;
    return RayCastHyperPathRtx(dir, hitCoord, projection_matrix, viewport_scale, viewport_offset,
                               depth, tk_rtx_ign(gl_FragCoord.xy), 0.45, 20, 4, ok, hitP);
}
"#;

pub const RTX_IBL_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Tier-Adaptive HyperPath Multi-Bounce GI + Adaptive Glossy SSR
#ifndef RTX_GI_RAYS
#define RTX_GI_RAYS 2
#endif
#ifndef RTX_GI_STEPS
#define RTX_GI_STEPS 10
#endif
#ifndef RTX_GI_REFINE
#define RTX_GI_REFINE 2
#endif
#ifndef RTX_GLOSSY_MAX_RAYS
#define RTX_GLOSSY_MAX_RAYS 2
#endif
#ifndef RTX_GLOSSY_STEPS
#define RTX_GLOSSY_STEPS 14
#endif
#ifndef RTX_GLOSSY_REFINE
#define RTX_GLOSSY_REFINE 3
#endif
uniform sampler2D ntex;
uniform sampler2D dtex;
uniform sampler2DShadow stex;
uniform sampler2D albedo;
uniform sampler2D ssao;
uniform sampler2D ctex;

uniform int ssr;

#ifdef GL_ES
layout (location = 0) out vec4 Diff;
layout (location = 1) out vec4 Spec;
#else
out vec4 Diff;
out vec4 Spec;
#endif

#stk_include "utils/decodeNormal.frag"
#stk_include "utils/encode_normal.frag"
#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/DiffuseIBL.frag"
#stk_include "utils/SpecularIBL.frag"
#stk_include "utils/screen_space_reflection.frag"

vec3 gtaoMultiBounce(float visibility, vec3 aCol)
{
    vec3 a =  2.0404 * aCol - 0.3324;
    vec3 b = -4.7951 * aCol + 0.6417;
    vec3 c =  2.7552 * aCol + 0.6903;
    return max(vec3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

vec3 tk_safe_norm(vec3 v)
{
    return v / max(length(v), 1e-5);
}

void tk_onb(vec3 n, out vec3 t, out vec3 b)
{
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

void main(void)
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float z = texture(dtex, uv).x;
    vec3 normal = tk_safe_norm((u_view_matrix * vec4(DecodeNormal(texture(ntex, uv).xy), 0.0)).xyz);
    vec4 xpos = getPosFromUVDepth(vec3(uv, z), u_inverse_projection_matrix);
    vec3 eyedir = -tk_safe_norm(xpos.xyz);
    float specval = texture(ntex, uv).z;
    float ao = texture(ssao, uv).x;

    vec3 baseDiff = 0.25 * DiffuseIBL(normal);
    vec3 baseSpec = 0.25 * SpecularIBL(normal, eyedir, specval);
    if (z >= 0.9998)
    {
        Diff = vec4(baseDiff, 1.0);
        Spec = vec4(baseSpec, 1.0);
        return;
    }

    float ao_spec = clamp(pow(max(dot(normal, eyedir), 0.0) + ao, exp2(-16.0 * (1.0 - specval) - 1.0)) - 1.0 + ao, 0.0, 1.0);
    if (ssr == 0)
    {
        Diff = vec4(baseDiff * ao, 1.0);
        Spec = vec4(baseSpec * ao_spec, 1.0);
        return;
    }

    vec3 surfCol = texture(ctex, uv).xyz;
    vec3 ao_multi = gtaoMultiBounce(ao, surfCol);
    vec3 ao_spec_multi = gtaoMultiBounce(ao_spec, surfCol);
    float viewDist = length(xpos.xyz);
    float distFade = 1.0 - smoothstep(65.0, 85.0, viewDist);
    if (distFade <= 0.001)
    {
        Diff = vec4(baseDiff * ao_multi, 1.0);
        Spec = vec4(baseSpec * ao_spec_multi, 1.0);
        return;
    }

    vec2 vp_s = vec2(1.0);
    vec2 vp_o = vec2(0.0);
    float originBias = clamp(0.018 + viewDist * 0.0022, 0.018, 0.14);
    vec3 rayOrigin = xpos.xyz + normal * originBias;
    vec3 tAx, bAx;
    tk_onb(normal, tAx, bAx);
    float jBase = tk_rtx_ign(gl_FragCoord.xy);

    // 1. Tier-Adaptive Golden-Angle Cosine-Weighted HyperPath Multi-Bounce Diffuse GI
    vec3 giAccum = vec3(0.0);
    float rawRough = 1.0 - clamp(specval, 0.0, 1.0);
    float diffLod = clamp(rawRough * 2.0, 0.0, 3.0);
    for (int r = 0; r < RTX_GI_RAYS; r++)
    {
        float j0 = fract(jBase + float(r) / float(RTX_GI_RAYS));
        float j1 = fract(j0 + 0.61803399 * float(r + 1));
        float phi = 6.2831853 * j0;
        float rad = sqrt(clamp(j1, 0.05, 0.98));
        vec3 giDir = tk_safe_norm(tAx * (cos(phi) * rad) + bAx * (sin(phi) * rad) + normal * sqrt(max(1.0 - rad * rad, 0.0)));
        float hitOk = 0.0;
        vec3 hitPos = rayOrigin;
        vec2 hc = RayCastHyperPathRtx(giDir, rayOrigin, u_projection_matrix, vp_s, vp_o, stex, j1, 0.55, RTX_GI_STEPS, RTX_GI_REFINE, hitOk, hitPos);
        if (hitOk > 0.5 && hc.x >= 0.0 && hc.x <= 1.0 && hc.y >= 0.0 && hc.y <= 1.0)
        {
            float hz = texture(dtex, hc).x;
            if (hz < 0.9998)
            {
                vec3 surfP = getPosFromUVDepth(vec3(hc, hz), u_inverse_projection_matrix).xyz;
                float dd = length(hitPos) - length(surfP);
                float thickLim = clamp(0.08 * length(surfP), 0.35, 2.8);
                if (dd > -0.10 && dd < thickLim)
                {
                    vec3 rawHit = textureLod(albedo, hc, diffLod).rgb;
                    if (any(isnan(rawHit)) || any(isinf(rawHit))) rawHit = baseDiff;
                    vec3 hitLit = clamp(rawHit, vec3(0.0), vec3(4.0));
                    float ef = GetEdgeFade(hc, vp_s, vp_o) * distFade;
                    giAccum += mix(baseDiff, hitLit * 0.48 + baseDiff * 0.30, ef * 0.78);
                    continue;
                }
            }
        }
        giAccum += baseDiff;
    }
    vec3 giFinal = giAccum / float(RTX_GI_RAYS);
    // 2x2 quad cross-bilateral GI denoise (smooths 1-2 ray noise without crossing depth/normal edges)
    vec3 giX = giFinal - dFdxFine(giFinal) * (2.0 * float(int(gl_FragCoord.x) & 1) - 1.0);
    vec3 giY = giFinal - dFdyFine(giFinal) * (2.0 * float(int(gl_FragCoord.y) & 1) - 1.0);
    float zX = z - dFdxFine(z) * (2.0 * float(int(gl_FragCoord.x) & 1) - 1.0);
    float zY = z - dFdyFine(z) * (2.0 * float(int(gl_FragCoord.y) & 1) - 1.0);
    vec3 nX = normal - dFdxFine(normal) * (2.0 * float(int(gl_FragCoord.x) & 1) - 1.0);
    vec3 nY = normal - dFdyFine(normal) * (2.0 * float(int(gl_FragCoord.y) & 1) - 1.0);
    float wX = exp(-abs(z - zX) * 600.0) * smoothstep(0.85, 0.99, dot(normal, tk_safe_norm(nX)));
    float wY = exp(-abs(z - zY) * 600.0) * smoothstep(0.85, 0.99, dot(normal, tk_safe_norm(nY)));
    giFinal = (giFinal + giX * wX + giY * wY) / (1.0 + wX + wY);

    // 2. Adaptive Glossy Reflection (1 ray for sharp mirror >= 0.68, up to RTX_GLOSSY_MAX_RAYS for rough glossy)
    vec3 reflected = reflect(-eyedir, normal);
    float cosine = dot(reflected, eyedir);
    vec3 specFinal = baseSpec;
    if (specval >= 0.25 && cosine <= 0.30)
    {
        int sRays = (specval >= 0.68) ? 1 : RTX_GLOSSY_MAX_RAYS;
        vec3 rtAx, rbAx;
        tk_onb(tk_safe_norm(reflected), rtAx, rbAx);
        float cone = (1.0 - clamp(specval, 0.0, 1.0)) * 0.16;
        vec3 sAccum = vec3(0.0);
        for (int k = 0; k < RTX_GLOSSY_MAX_RAYS; k++)
        {
            if (k >= sRays) break;
            float jk = fract(jBase + 0.5 * float(k));
            float jk2 = fract(jk + 0.381966);
            vec3 rDir = tk_safe_norm(reflected + (rtAx * (jk - 0.5) + rbAx * (jk2 - 0.5)) * cone);
            float sOk = 0.0;
            vec3 sHitPos = rayOrigin;
            vec2 sc = RayCastHyperPathRtx(rDir, rayOrigin, u_projection_matrix, vp_s, vp_o, stex, jk, 0.48, RTX_GLOSSY_STEPS, RTX_GLOSSY_REFINE, sOk, sHitPos);
            if (sOk > 0.5 && sc.x >= 0.0 && sc.x <= 1.0 && sc.y >= 0.0 && sc.y <= 1.0)
            {
                float sz = texture(dtex, sc).x;
                if (sz < 0.9998)
                {
                    vec3 sSurfP = getPosFromUVDepth(vec3(sc, sz), u_inverse_projection_matrix).xyz;
                    float sdd = length(sHitPos) - length(sSurfP);
                    if (sdd > -0.10 && sdd < 1.5)
                    {
                        float mirror = texture(ntex, sc).z;
                        float specLod = clamp(rawRough * rawRough * 4.5, 0.0, 4.0);
                        vec3 rawSpec = textureLod(albedo, sc, specLod).rgb;
                        if (any(isnan(rawSpec)) || any(isinf(rawSpec))) rawSpec = baseSpec;
                        vec3 hCol = clamp(rawSpec, vec3(0.0), vec3(8.0));
                        float w = GetEdgeFade(sc, vp_s, vp_o) * distFade;
                        w *= (1.0 - max(cosine * 3.3, 0.0));
                        w *= clamp((specval - 0.25) * 1.333, 0.0, 1.0);
                        w *= clamp(4.0 - max(mirror * 4.0, 3.0), 0.20, 1.0);
                        sAccum += mix(baseSpec, hCol, clamp(w, 0.0, 1.0));
                        continue;
                    }
                }
            }
            sAccum += baseSpec;
        }
        specFinal = sAccum / float(sRays);
    }

    Diff = vec4(giFinal * ao_multi, 1.0);
    Spec = vec4(specFinal * ao_spec_multi, 1.0);
}
"#;

pub const RTX_SUNLIGHT_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Direct Sunlight + Tier-Adaptive Metric Contact Shadows
#ifndef RTX_CONTACT_STEPS
#define RTX_CONTACT_STEPS 8
#endif
uniform sampler2D ntex;
uniform sampler2D dtex;

uniform vec3 sundirection;
uniform vec3 sun_color;

#ifdef GL_ES
layout (location = 0) out vec4 Diff;
layout (location = 1) out vec4 Spec;
#else
out vec4 Diff;
out vec4 Spec;
#endif

#stk_include "utils/decodeNormal.frag"
#stk_include "utils/SpecularBRDF.frag"
#stk_include "utils/DiffuseBRDF.frag"
#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/SunMRP.frag"

vec3 tk_sun_safe_norm(vec3 v)
{
    return v / max(length(v), 1e-5);
}

float tk_contact_shadow(vec3 viewPos, vec3 normView, vec3 sunDirView, vec2 fragXY)
{
    float distFade = 1.0 - smoothstep(18.0, 32.0, length(viewPos));
    if (distFade <= 0.001) return 1.0;

    float jitter = fract(52.9829189 * fract(dot(fragXY, vec2(0.06711056, 0.00583715))));
    float stepSize = 0.085;
    vec3 rd = sunDirView * stepSize;
    float nBias = mix(0.055, 0.020, clamp(dot(normView, sunDirView), 0.0, 1.0));
    vec3 origin = viewPos + normView * nBias;
    float t0 = 0.30 + 0.70 * jitter;
    vec4 H = u_projection_matrix * vec4(origin + rd * t0, 1.0);
    vec4 dH = u_projection_matrix * vec4(rd, 0.0);
    vec3 p = origin + rd * t0;

    float occ = 0.0;
    float invSteps = 1.0 / float(RTX_CONTACT_STEPS);
    float ip22 = u_inverse_projection_matrix[2][2];
    float ip32 = u_inverse_projection_matrix[3][2];
    float ip23 = u_inverse_projection_matrix[2][3];
    float ip33 = u_inverse_projection_matrix[3][3];
    for (int i = 0; i < RTX_CONTACT_STEPS; i++)
    {
        if (H.w <= 0.05) break;
        vec3 ndc = H.xyz / H.w;
        vec2 suv = ndc.xy * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
        float sd = texture(dtex, suv).x;
        if (sd < 0.9998)
        {
            float zc = sd * 2.0 - 1.0;
            float surfZ = (ip22 * zc + ip32) / max(abs(ip23 * zc + ip33), 1e-6);
            float deltaDist = abs(p.z) - abs(surfZ);
            if (deltaDist > 0.028 && deltaDist < 0.34)
            {
                float edgeFade = smoothstep(0.0, 0.04, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
                occ = (1.0 - float(i) * invSteps * 0.88) * edgeFade;
                break;
            }
        }
        p += rd;
        H += dH;
    }
    return 1.0 - max(occ, 0.0) * 0.42 * distFade;
}

void main()
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float z = texture(dtex, uv).x;
    if (z >= 0.9998)
    {
        Diff = vec4(0.0, 0.0, 0.0, 1.0);
        Spec = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec4 xpos = getPosFromUVDepth(vec3(uv, z), u_inverse_projection_matrix);

    vec3 norm = tk_sun_safe_norm((u_view_matrix * vec4(DecodeNormal(texture(ntex, uv).xy), 0.0)).xyz);
    float roughness = texture(ntex, uv).z;
    vec3 eyedir = -tk_sun_safe_norm(xpos.xyz);

    vec3 Lightdir = SunMRP(norm, eyedir);
    float NdotL = clamp(dot(norm, Lightdir), 0.0, 1.0);
    vec3 trueSunDir = tk_sun_safe_norm((transpose(u_inverse_view_matrix) * vec4(sundirection, 0.0)).xyz);
    float trueNdotL = dot(norm, trueSunDir);
    float contact = (trueNdotL > 0.04 && dot(sun_color, sun_color) > 0.0004) ? tk_contact_shadow(xpos.xyz, norm, trueSunDir, gl_FragCoord.xy) : 1.0;

    vec3 Specular = SpecularBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);
    vec3 Diffuse = DiffuseBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);

    Diff = vec4(NdotL * Diffuse * sun_color * contact, 1.0);
    Spec = vec4(NdotL * Specular * sun_color * contact, 1.0);
}
"#;

pub const RTX_SUNLIGHTSHADOW_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Cascaded 9-Tap Witness PCF + Tier-Adaptive Contact Shadows
#ifndef RTX_CONTACT_STEPS
#define RTX_CONTACT_STEPS 8
#endif
uniform sampler2D ntex;
#if defined(GL_ES) && defined(GL_FRAGMENT_PRECISION_HIGH)
uniform highp sampler2D dtex;
#else
uniform sampler2D dtex;
#endif
uniform sampler2DArrayShadow shadowtex;

uniform float split0;
uniform float split1;
uniform float split2;
uniform float splitmax;

uniform vec3  sundirection;
uniform float shadow_res;
uniform vec3  sun_color;
uniform float overlap_proportion;

uniform float texel0;
uniform float texel1;
uniform float texel2;
uniform float texel3;

in vec2 uv;
#ifdef GL_ES
layout (location = 0) out vec4 Diff;
layout (location = 1) out vec4 Spec;
#else
out vec4 Diff;
out vec4 Spec;
#endif

#stk_include "utils/decodeNormal.frag"
#stk_include "utils/SpecularBRDF.frag"
#stk_include "utils/DiffuseBRDF.frag"
#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/SunMRP.frag"

vec3 tk_sh_safe_norm(vec3 v)
{
    return v / max(length(v), 1e-5);
}

float tk_contact_shadow(vec3 viewPos, vec3 normView, vec3 sunDirView, vec2 fragXY)
{
    float distFade = 1.0 - smoothstep(18.0, 32.0, length(viewPos));
    if (distFade <= 0.001) return 1.0;

    float jitter = fract(52.9829189 * fract(dot(fragXY, vec2(0.06711056, 0.00583715))));
    float stepSize = 0.085;
    vec3 rd = sunDirView * stepSize;
    float nBias = mix(0.055, 0.020, clamp(dot(normView, sunDirView), 0.0, 1.0));
    vec3 origin = viewPos + normView * nBias;
    float t0 = 0.30 + 0.70 * jitter;
    vec4 H = u_projection_matrix * vec4(origin + rd * t0, 1.0);
    vec4 dH = u_projection_matrix * vec4(rd, 0.0);
    vec3 p = origin + rd * t0;

    float occ = 0.0;
    float invSteps = 1.0 / float(RTX_CONTACT_STEPS);
    float ip22 = u_inverse_projection_matrix[2][2];
    float ip32 = u_inverse_projection_matrix[3][2];
    float ip23 = u_inverse_projection_matrix[2][3];
    float ip33 = u_inverse_projection_matrix[3][3];
    for (int i = 0; i < RTX_CONTACT_STEPS; i++)
    {
        if (H.w <= 0.05) break;
        vec3 ndc = H.xyz / H.w;
        vec2 suv = ndc.xy * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
        float sd = texture(dtex, suv).x;
        if (sd < 0.9998)
        {
            float zc = sd * 2.0 - 1.0;
            float surfZ = (ip22 * zc + ip32) / max(abs(ip23 * zc + ip33), 1e-6);
            float deltaDist = abs(p.z) - abs(surfZ);
            if (deltaDist > 0.028 && deltaDist < 0.34)
            {
                float edgeFade = smoothstep(0.0, 0.04, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
                occ = (1.0 - float(i) * invSteps * 0.88) * edgeFade;
                break;
            }
        }
        p += rd;
        H += dH;
    }
    return 1.0 - max(occ, 0.0) * 0.42 * distFade;
}

float getShadowFactor(vec3 pos, int index)
{
    vec4 shadowcoord = (u_shadow_projection_view_matrices[index] * (u_inverse_view_matrix * vec4(pos, 1.0)));
    shadowcoord.xy /= max(abs(shadowcoord.w), 1e-5);
    vec2 shadowtexcoord = shadowcoord.xy * 0.5 + 0.5;
    float d = 0.5 * shadowcoord.z + 0.5;

    vec2 suv = shadowtexcoord * shadow_res;
    vec2 base_uv = floor(suv + 0.5);
    float s = (suv.x + 0.5 - base_uv.x);
    float t = (suv.y + 0.5 - base_uv.y);
    base_uv -= 0.5;
    base_uv /= max(shadow_res, 1.0);

    float uw0 = (4.0 - 3.0 * s);
    float uw1 = 7.0;
    float uw2 = (1.0 + 3.0 * s);

    float u0 = (3.0 - 2.0 * s) / uw0 - 2.0;
    float u1 = (3.0 + s) / uw1;
    float u2 = s / uw2 + 2.0;

    float vw0 = (4.0 - 3.0 * t);
    float vw1 = 7.0;
    float vw2 = (1.0 + 3.0 * t);

    float v0 = (3.0 - 2.0 * t) / vw0 - 2.0;
    float v1 = (3.0 + t) / vw1;
    float v2 = t / vw2 + 2.0;

    float invRes = 1.0 / max(shadow_res, 1.0);
    float sum = 0.0;
    sum += uw0 * vw0 * texture(shadowtex, vec4(base_uv + (vec2(u0, v0) * invRes), float(index), d));
    sum += uw1 * vw0 * texture(shadowtex, vec4(base_uv + (vec2(u1, v0) * invRes), float(index), d));
    sum += uw2 * vw0 * texture(shadowtex, vec4(base_uv + (vec2(u2, v0) * invRes), float(index), d));

    sum += uw0 * vw1 * texture(shadowtex, vec4(base_uv + (vec2(u0, v1) * invRes), float(index), d));
    sum += uw1 * vw1 * texture(shadowtex, vec4(base_uv + (vec2(u1, v1) * invRes), float(index), d));
    sum += uw2 * vw1 * texture(shadowtex, vec4(base_uv + (vec2(u2, v1) * invRes), float(index), d));

    sum += uw0 * vw2 * texture(shadowtex, vec4(base_uv + (vec2(u0, v2) * invRes), float(index), d));
    sum += uw1 * vw2 * texture(shadowtex, vec4(base_uv + (vec2(u1, v2) * invRes), float(index), d));
    sum += uw2 * vw2 * texture(shadowtex, vec4(base_uv + (vec2(u2, v2) * invRes), float(index), d));

    return sum / 144.0;
}

float blend_start(float x) {
    return x * (1.0 - overlap_proportion);
}

void main() {
    vec2 screen_uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float z = texture(dtex, screen_uv).x;
    vec4 xpos = getPosFromUVDepth(vec3(screen_uv, z), u_inverse_projection_matrix);

    // Uniform 2x2 quad derivatives BEFORE any skybox early-out
    vec3 ddx = dFdx(xpos.xyz);
    vec3 ddy = dFdy(xpos.xyz);
    vec3 geo_cross = cross(ddy, ddx);
    float geo_len = length(geo_cross);
    vec3 geo_norm = (geo_len < 1e-6) ? vec3(0.0, 1.0, 0.0) : (geo_cross / geo_len);

    if (z >= 0.9998)
    {
        Diff = vec4(0.0, 0.0, 0.0, 1.0);
        Spec = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 norm = tk_sh_safe_norm((u_view_matrix * vec4(DecodeNormal(texture(ntex, screen_uv).xy), 0.0)).xyz);
    float roughness = texture(ntex, screen_uv).z;
    vec3 eyedir = -tk_sh_safe_norm(xpos.xyz);

    vec3 Lightdir = SunMRP(norm, eyedir);
    float NdotL = clamp(dot(norm, Lightdir), 0.0, 1.0);

    vec3 Specular = SpecularBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);
    vec3 Diffuse = DiffuseBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);

    float factor = 1.0;
    float invRes = 1.0 / max(shadow_res, 1.0);
    vec3 lbias = 40.0 * Lightdir * invRes;
    vec3 nbias = geo_norm * (1.0 - max(dot(-geo_norm, Lightdir), 0.0)) * invRes;
    nbias -= Lightdir * dot(nbias, Lightdir);
    float safe_ov = max(overlap_proportion, 1e-4);

    if (xpos.z < split0) {
        factor = getShadowFactor(xpos.xyz + lbias + nbias * texel0, 0);
        if (xpos.z > blend_start(split0)) {
            factor = mix(factor, getShadowFactor(xpos.xyz + lbias + nbias * texel1, 1),
                         (xpos.z - blend_start(split0)) / max(split0, 1e-4) / safe_ov);
        }
    } else if (xpos.z < split1) {
        factor = getShadowFactor(xpos.xyz + lbias + nbias * texel1, 1);
        if (xpos.z > blend_start(split1)) {
            factor = mix(factor, getShadowFactor(xpos.xyz + lbias + nbias * texel2, 2),
                         (xpos.z - blend_start(split1)) / max(split1, 1e-4) / safe_ov);
        }
    } else if (xpos.z < split2) {
        factor = getShadowFactor(xpos.xyz + lbias + nbias * texel2, 2);
        if (xpos.z > blend_start(split2)) {
            factor = mix(factor, getShadowFactor(xpos.xyz + lbias + nbias * texel3, 3),
                         (xpos.z - blend_start(split2)) / max(split2, 1e-4) / safe_ov);
        }
    } else if (xpos.z < splitmax) {
        factor = getShadowFactor(xpos.xyz + lbias + nbias * texel3, 3);
        if (xpos.z > blend_start(splitmax)) {
            factor = mix(factor, 1.0, (xpos.z - blend_start(splitmax)) / max(splitmax, 1e-4) / safe_ov);
        }
    } else {
        factor = 1.0;
    }

    vec3 trueSunDir = tk_sh_safe_norm((transpose(u_inverse_view_matrix) * vec4(sundirection, 0.0)).xyz);
    float trueNdotL = dot(norm, trueSunDir);
    float contact = (trueNdotL > 0.04 && dot(sun_color, sun_color) > 0.0004) ? tk_contact_shadow(xpos.xyz, norm, trueSunDir, gl_FragCoord.xy) : 1.0;
    float finalShadow = min(factor, contact);

    Diff = vec4(finalShadow * NdotL * Diffuse * sun_color, 1.0);
    Spec = vec4(finalShadow * NdotL * Specular * sun_color, 1.0);
}
"#;

pub const RTX_SUNLIGHTSHADOWPCSS_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — NaN-Safe PCSS Soft Shadows + Tier-Adaptive Contact Shadows
#ifndef RTX_CONTACT_STEPS
#define RTX_CONTACT_STEPS 8
#endif
uniform sampler2D ntex;
#if defined(GL_ES) && defined(GL_FRAGMENT_PRECISION_HIGH)
uniform highp sampler2D dtex;
#else
uniform sampler2D dtex;
#endif

#if defined(GL_ES) && defined(GL_FRAGMENT_PRECISION_HIGH)
uniform highp sampler2DArray shadowtexdepth;
#else
uniform sampler2DArray shadowtexdepth;
#endif

uniform sampler2DArrayShadow shadowtex;

uniform float split0;
uniform float split1;
uniform float split2;
uniform float splitmax;

uniform vec3  sundirection;
uniform float shadow_res;
uniform vec3  sun_color;
uniform float overlap_proportion;

uniform vec2 penumbra0;
uniform vec2 penumbra1;
uniform vec2 penumbra2;
uniform vec2 penumbra3;

in vec2 uv;
#ifdef GL_ES
layout (location = 0) out vec4 Diff;
layout (location = 1) out vec4 Spec;
#else
out vec4 Diff;
out vec4 Spec;
#endif

#stk_include "utils/decodeNormal.frag"
#stk_include "utils/SpecularBRDF.frag"
#stk_include "utils/DiffuseBRDF.frag"
#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/SunMRP.frag"

vec2 vogel_disk_16[16] = vec2[](
    vec2(0.18993645671348536, 0.027087114076591513),
    vec2(-0.21261242652069953, 0.23391293246949066),
    vec2(0.04771781344140756, -0.3666840644525993),
    vec2(0.297730981239584, 0.398259878229082),
    vec2(-0.509063425827436, -0.06528681462854097),
    vec2(0.507855152944665, -0.2875976005206389),
    vec2(-0.15230616564632418, 0.6426121151781916),
    vec2(-0.30240170651828074, -0.5805072900736001),
    vec2(0.6978019230005561, 0.2771173334141519),
    vec2(-0.6990963248129052, 0.3210960724922725),
    vec2(0.3565142601623699, -0.7066415061851589),
    vec2(0.266890002328106, 0.8360191043249159),
    vec2(-0.7515861305520581, -0.41609876195815027),
    vec2(0.9102937449894895, -0.17014527555321657),
    vec2(-0.5343471434373126, 0.8058593459499529),
    vec2(-0.1133270115046468, -0.9490025827627441)
);

vec2 vogel_disk_4[4] = vec2[](
    vec2(0.21848650099008202, -0.09211370200809937),
    vec2(-0.5866112654782878, 0.32153793477769893),
    vec2(-0.06595078555407359, -0.879656059066481),
    vec2(0.43407555004227927, 0.6502318262968816)
);

vec2 sample_point_pos[8] = vec2[](
    vec2( 0.125, -0.375),
    vec2(-0.125,  0.375),
    vec2( 0.625,  0.125),
    vec2(-0.375, -0.625),
    vec2(-0.625,  0.625),
    vec2(-0.875, -0.125),
    vec2( 0.375,  0.875),
    vec2( 0.875, -0.875)
);

float sample_point_coeff[8] = float[](
    0.157112,
    0.157112,
    0.138651,
    0.130251,
    0.114946,
    0.114946,
    0.107982,
    0.079001
);

vec3 tk_pcss_safe_norm(vec3 v)
{
    return v / max(length(v), 1e-5);
}

float tk_contact_shadow(vec3 viewPos, vec3 normView, vec3 sunDirView, vec2 fragXY)
{
    float distFade = 1.0 - smoothstep(18.0, 32.0, length(viewPos));
    if (distFade <= 0.001) return 1.0;

    float jitter = fract(52.9829189 * fract(dot(fragXY, vec2(0.06711056, 0.00583715))));
    float stepSize = 0.085;
    vec3 rd = sunDirView * stepSize;
    float nBias = mix(0.055, 0.020, clamp(dot(normView, sunDirView), 0.0, 1.0));
    vec3 origin = viewPos + normView * nBias;
    float t0 = 0.30 + 0.70 * jitter;
    vec4 H = u_projection_matrix * vec4(origin + rd * t0, 1.0);
    vec4 dH = u_projection_matrix * vec4(rd, 0.0);
    vec3 p = origin + rd * t0;

    float occ = 0.0;
    float invSteps = 1.0 / float(RTX_CONTACT_STEPS);
    float ip22 = u_inverse_projection_matrix[2][2];
    float ip32 = u_inverse_projection_matrix[3][2];
    float ip23 = u_inverse_projection_matrix[2][3];
    float ip33 = u_inverse_projection_matrix[3][3];
    for (int i = 0; i < RTX_CONTACT_STEPS; i++)
    {
        if (H.w <= 0.05) break;
        vec3 ndc = H.xyz / H.w;
        vec2 suv = ndc.xy * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
        float sd = texture(dtex, suv).x;
        if (sd < 0.9998)
        {
            float zc = sd * 2.0 - 1.0;
            float surfZ = (ip22 * zc + ip32) / max(abs(ip23 * zc + ip33), 1e-6);
            float deltaDist = abs(p.z) - abs(surfZ);
            if (deltaDist > 0.028 && deltaDist < 0.34)
            {
                float edgeFade = smoothstep(0.0, 0.04, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
                occ = (1.0 - float(i) * invSteps * 0.88) * edgeFade;
                break;
            }
        }
        p += rd;
        H += dH;
    }
    return 1.0 - max(occ, 0.0) * 0.42 * distFade;
}

float interleavedGradientNoise(vec2 w)
{
    vec3 m = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(m.z * fract(dot(w, m.xy)));
}

// Singular-safe analytic inverse-transpose 2x2 Jacobian (fixes stock STK inverse(mat2(0)) NaN flicker)
vec2 computeReceiverPlaneDepthBias(vec3 position)
{
    vec3 duvz_dx = dFdx(position);
    vec3 duvz_dy = dFdy(position);
    float m00 = duvz_dx.x;
    float m01 = duvz_dy.x;
    float m10 = duvz_dx.y;
    float m11 = duvz_dy.y;
    float det = m00 * m11 - m01 * m10;
    if (abs(det) < 1e-10)
        return vec2(0.0);
    float invDet = 1.0 / det;
    vec2 r = vec2(duvz_dx.z, duvz_dy.z);
    vec2 bias = vec2(
         m11 * r.x - m10 * r.y,
        -m01 * r.x + m00 * r.y
    ) * invDet;
    return clamp(bias, vec2(-0.05), vec2(0.05));
}

mat2 getRandomRotationMatrix(vec2 fragCoord)
{
    float randomAngle = interleavedGradientNoise(fragCoord) * 2.0 * 3.14159265;
    vec2 randomBase = vec2(cos(randomAngle), sin(randomAngle));
    return mat2(randomBase.x, randomBase.y, -randomBase.y, randomBase.x);
}

void blockerSearchAndFilter(out float occludedFactor, out float z_occSum,
        vec2 suv, float z_rec, float layer, vec2 filterRadii, vec2 dz_duv, float bias)
{
    occludedFactor = 0.0;
    z_occSum = 0.0;
    const float MAX_BLOCKER_SEARCH_RANGE = 0.5;

    for (uint i = 0u; i < 8u; i++)
    {
        vec2 duv = sample_point_pos[i] * filterRadii;
        vec2 tc = clamp(suv + duv, vec2(0.0), vec2(1.0));
        float z_bias = -dot(dz_duv, duv) + bias;
        float z_occ = texture(shadowtexdepth, vec3(tc, layer)).r;
        float dz = z_rec - z_occ;
        bool isValidBlocker = dz > z_bias && dz < MAX_BLOCKER_SEARCH_RANGE;
        float occluded = isValidBlocker ? sample_point_coeff[i] : 0.0;
        occludedFactor += occluded;
        if (isValidBlocker)
            z_occSum += z_occ * occluded;
    }
}

float filterPCF(vec2 suv, float z_rec, float layer,
        vec2 filterRadii, mat2 R, vec2 dz_duv)
{
    float occludedCount = 0.0;
    for (uint i = 0u; i < 4u; i++)
    {
        vec2 duv = R * (vogel_disk_4[i] * filterRadii);
        vec2 tc = clamp(suv + duv, vec2(0.0), vec2(1.0));
        float z_bias = dot(dz_duv, duv);
        occludedCount += texture(shadowtex, vec4(tc, layer, z_rec + z_bias));
    }
    return occludedCount * 0.25;
}

float filterPCSS(vec2 suv, float z_rec, float layer,
        vec2 filterRadii, mat2 R, vec2 dz_duv)
{
    float occludedCount = 0.0;
    for (uint i = 0u; i < 16u; i++)
    {
        vec2 duv = R * (vogel_disk_16[i] * filterRadii);
        vec2 tc = clamp(suv + duv, vec2(0.0), vec2(1.0));
        float z_bias = dot(dz_duv, duv);
        occludedCount += texture(shadowtex, vec4(tc, layer, z_rec + z_bias));
    }
    return occludedCount * (1.0 / 16.0);
}

float getShadowFactor(vec3 position, vec2 penumbra, vec2 dz_duv, float layer)
{
    mat2 R = getRandomRotationMatrix(gl_FragCoord.xy);
    float min_radius = 0.5 / max(shadow_res, 1.0);
    float occludedFactor = 0.0;
    float z_occSum = 0.0;
    float adaptive_bias = max(min_radius / max(max(penumbra.x, penumbra.y), 1e-5), 0.001);

    blockerSearchAndFilter(occludedFactor, z_occSum,
        position.xy, position.z, layer, penumbra, dz_duv, adaptive_bias);

    if (occludedFactor == 0.0)
        return filterPCF(position.xy, position.z, layer, vec2(min_radius), R, dz_duv);

    float avgBlockerDepth = z_occSum / occludedFactor;
    float penumbraRatio = clamp(position.z - avgBlockerDepth, 0.0, 0.05);
    vec2 radius = clamp(penumbra * penumbraRatio, vec2(min_radius), penumbra * 2.0);
    return filterPCSS(position.xy, position.z, layer, radius, R, dz_duv);
}

float blend_start(float x) {
    return x * (1.0 - overlap_proportion);
}

void main() {
    vec2 screen_uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float z = texture(dtex, screen_uv).x;
    vec4 xpos = getPosFromUVDepth(vec3(screen_uv, z), u_inverse_projection_matrix);

    // Hoist world-space position & screen derivatives ONCE before skybox early-out,
    // then project only the active cascade(s) using chain-rule Jacobians.
    vec4 worldPos = u_inverse_view_matrix * vec4(xpos.xyz, 1.0);
    vec4 dWdx = dFdx(worldPos);
    vec4 dWdy = dFdy(worldPos);

    if (z >= 0.9998)
    {
        Diff = vec4(0.0, 0.0, 0.0, 1.0);
        Spec = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 norm = tk_pcss_safe_norm((u_view_matrix * vec4(DecodeNormal(texture(ntex, screen_uv).xy), 0.0)).xyz);
    float roughness = texture(ntex, screen_uv).z;
    vec3 eyedir = -tk_pcss_safe_norm(xpos.xyz);

    vec3 Lightdir = SunMRP(norm, eyedir);
    float NdotL = clamp(dot(norm, Lightdir), 0.0, 1.0);

    vec3 Specular = SpecularBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);
    vec3 Diffuse = DiffuseBRDF(norm, eyedir, Lightdir, vec3(1.0), roughness);

    float safe_ov = max(overlap_proportion, 1e-4);
    float factor = 1.0;
    vec3 p1, p2, p3, p4;
    vec2 j1, j2, j3, j4;
    if (xpos.z < split0) {
        vec4 t0 = u_shadow_projection_view_matrices[0] * worldPos;
        float iw0 = 1.0 / max(abs(t0.w), 1e-5);
        p1 = t0.xyz * iw0 * 0.5 + 0.5;
        vec3 dx0 = (u_shadow_projection_view_matrices[0] * dWdx).xyz * (0.5 * iw0);
        vec3 dy0 = (u_shadow_projection_view_matrices[0] * dWdy).xyz * (0.5 * iw0);
        float det0 = dx0.x * dy0.y - dy0.x * dx0.y;
        j1 = (abs(det0) < 1e-10) ? vec2(0.0) : clamp(vec2(dy0.y * dx0.z - dx0.y * dy0.z, -dy0.x * dx0.z + dx0.x * dy0.z) / det0, vec2(-0.05), vec2(0.05));
        factor = getShadowFactor(p1, penumbra0, j1, 0.0);
        if (xpos.z >= blend_start(split0)) {
            vec4 t1 = u_shadow_projection_view_matrices[1] * worldPos;
            float iw1 = 1.0 / max(abs(t1.w), 1e-5);
            p2 = t1.xyz * iw1 * 0.5 + 0.5;
            vec3 dx1 = (u_shadow_projection_view_matrices[1] * dWdx).xyz * (0.5 * iw1);
            vec3 dy1 = (u_shadow_projection_view_matrices[1] * dWdy).xyz * (0.5 * iw1);
            float det1 = dx1.x * dy1.y - dy1.x * dx1.y;
            j2 = (abs(det1) < 1e-10) ? vec2(0.0) : clamp(vec2(dy1.y * dx1.z - dx1.y * dy1.z, -dy1.x * dx1.z + dx1.x * dy1.z) / det1, vec2(-0.05), vec2(0.05));
            factor = mix(factor, getShadowFactor(p2, penumbra1, j2, 1.0), (xpos.z - blend_start(split0)) / (max(split0, 1e-4) * safe_ov));
        }
    } else if (xpos.z < split1) {
        vec4 t1 = u_shadow_projection_view_matrices[1] * worldPos;
        float iw1 = 1.0 / max(abs(t1.w), 1e-5);
        p2 = t1.xyz * iw1 * 0.5 + 0.5;
        vec3 dx1 = (u_shadow_projection_view_matrices[1] * dWdx).xyz * (0.5 * iw1);
        vec3 dy1 = (u_shadow_projection_view_matrices[1] * dWdy).xyz * (0.5 * iw1);
        float det1 = dx1.x * dy1.y - dy1.x * dx1.y;
        j2 = (abs(det1) < 1e-10) ? vec2(0.0) : clamp(vec2(dy1.y * dx1.z - dx1.y * dy1.z, -dy1.x * dx1.z + dx1.x * dy1.z) / det1, vec2(-0.05), vec2(0.05));
        factor = getShadowFactor(p2, penumbra1, j2, 1.0);
        if (xpos.z >= blend_start(split1)) {
            vec4 t2 = u_shadow_projection_view_matrices[2] * worldPos;
            float iw2 = 1.0 / max(abs(t2.w), 1e-5);
            p3 = t2.xyz * iw2 * 0.5 + 0.5;
            vec3 dx2 = (u_shadow_projection_view_matrices[2] * dWdx).xyz * (0.5 * iw2);
            vec3 dy2 = (u_shadow_projection_view_matrices[2] * dWdy).xyz * (0.5 * iw2);
            float det2 = dx2.x * dy2.y - dy2.x * dx2.y;
            j3 = (abs(det2) < 1e-10) ? vec2(0.0) : clamp(vec2(dy2.y * dx2.z - dx2.y * dy2.z, -dy2.x * dx2.z + dx2.x * dy2.z) / det2, vec2(-0.05), vec2(0.05));
            factor = mix(factor, getShadowFactor(p3, penumbra2, j3, 2.0), (xpos.z - blend_start(split1)) / (max(split1, 1e-4) * safe_ov));
        }
    } else if (xpos.z < split2) {
        vec4 t2 = u_shadow_projection_view_matrices[2] * worldPos;
        float iw2 = 1.0 / max(abs(t2.w), 1e-5);
        p3 = t2.xyz * iw2 * 0.5 + 0.5;
        vec3 dx2 = (u_shadow_projection_view_matrices[2] * dWdx).xyz * (0.5 * iw2);
        vec3 dy2 = (u_shadow_projection_view_matrices[2] * dWdy).xyz * (0.5 * iw2);
        float det2 = dx2.x * dy2.y - dy2.x * dx2.y;
        j3 = (abs(det2) < 1e-10) ? vec2(0.0) : clamp(vec2(dy2.y * dx2.z - dx2.y * dy2.z, -dy2.x * dx2.z + dx2.x * dy2.z) / det2, vec2(-0.05), vec2(0.05));
        factor = getShadowFactor(p3, penumbra2, j3, 2.0);
        if (xpos.z >= blend_start(split2)) {
            vec4 t3 = u_shadow_projection_view_matrices[3] * worldPos;
            float iw3 = 1.0 / max(abs(t3.w), 1e-5);
            p4 = t3.xyz * iw3 * 0.5 + 0.5;
            vec3 dx3 = (u_shadow_projection_view_matrices[3] * dWdx).xyz * (0.5 * iw3);
            vec3 dy3 = (u_shadow_projection_view_matrices[3] * dWdy).xyz * (0.5 * iw3);
            float det3 = dx3.x * dy3.y - dy3.x * dx3.y;
            j4 = (abs(det3) < 1e-10) ? vec2(0.0) : clamp(vec2(dy3.y * dx3.z - dx3.y * dy3.z, -dy3.x * dx3.z + dx3.x * dy3.z) / det3, vec2(-0.05), vec2(0.05));
            factor = mix(factor, getShadowFactor(p4, penumbra3, j4, 3.0), (xpos.z - blend_start(split2)) / (max(split2, 1e-4) * safe_ov));
        }
    } else if (xpos.z < splitmax) {
        vec4 t3 = u_shadow_projection_view_matrices[3] * worldPos;
        float iw3 = 1.0 / max(abs(t3.w), 1e-5);
        p4 = t3.xyz * iw3 * 0.5 + 0.5;
        vec3 dx3 = (u_shadow_projection_view_matrices[3] * dWdx).xyz * (0.5 * iw3);
        vec3 dy3 = (u_shadow_projection_view_matrices[3] * dWdy).xyz * (0.5 * iw3);
        float det3 = dx3.x * dy3.y - dy3.x * dx3.y;
        j4 = (abs(det3) < 1e-10) ? vec2(0.0) : clamp(vec2(dy3.y * dx3.z - dx3.y * dy3.z, -dy3.x * dx3.z + dx3.x * dy3.z) / det3, vec2(-0.05), vec2(0.05));
        factor = getShadowFactor(p4, penumbra3, j4, 3.0);
        if (xpos.z >= blend_start(splitmax)) {
            factor = mix(factor, 1.0, (xpos.z - blend_start(splitmax)) / (max(splitmax, 1e-4) * safe_ov));
        }
    }

    vec3 trueSunDir = tk_pcss_safe_norm((transpose(u_inverse_view_matrix) * vec4(sundirection, 0.0)).xyz);
    float trueNdotL = dot(norm, trueSunDir);
    float contact = (trueNdotL > 0.04 && dot(sun_color, sun_color) > 0.0004) ? tk_contact_shadow(xpos.xyz, norm, trueSunDir, gl_FragCoord.xy) : 1.0;
    float finalShadow = min(factor, contact);

    Diff = vec4(finalShadow * NdotL * Diffuse * sun_color, 1.0);
    Spec = vec4(finalShadow * NdotL * Specular * sun_color, 1.0);
}
"#;

pub const RTX_SSAO_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Tier-Adaptive Golden-Spiral Multi-Bounce GTAO
#ifndef RTX_SSAO_SAMPLES
#define RTX_SSAO_SAMPLES 8
#endif
uniform sampler2D dtex;
uniform float radius;
uniform float k;
uniform float sigma;
out float AO;

const float thickness = 10.0;
#define SAMPLES RTX_SSAO_SAMPLES
const float invSamples = 1.0 / float(SAMPLES);

vec3 getXcYcZc(int x, int y, float zC)
{
    float xC = (2.0 * (float(x)) / max(u_screen.x, 1.0) - 1.0) * zC / u_projection_matrix[0][0];
    float yC = (2.0 * (float(y)) / max(u_screen.y, 1.0) - 1.0) * zC / u_projection_matrix[1][1];
    return vec3(xC, yC, zC);
}

float interleavedGradientNoise(highp vec2 w)
{
    const vec3 m = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(m.z * fract(dot(w, m.xy)));
}

void main(void)
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float lineardepth = textureLod(dtex, uv, 0.0).x;
    highp int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    vec3 FragPos = getXcYcZc(x, y, lineardepth);

    // 4-tap min-diff silhouette-safe normal reconstruction (avoids dark halos on depth edges)
    vec2 invScr = 1.0 / max(u_screen, vec2(1.0));
    float dL = textureLod(dtex, uv - vec2(invScr.x, 0.0), 0.0).x;
    float dR = textureLod(dtex, uv + vec2(invScr.x, 0.0), 0.0).x;
    float dD = textureLod(dtex, uv - vec2(0.0, invScr.y), 0.0).x;
    float dU = textureLod(dtex, uv + vec2(0.0, invScr.y), 0.0).x;
    vec3 pL = getXcYcZc(x - 1, y, dL);
    vec3 pR = getXcYcZc(x + 1, y, dR);
    vec3 pD = getXcYcZc(x, y - 1, dD);
    vec3 pU = getXcYcZc(x, y + 1, dU);
    vec3 ddx = (abs(dR - lineardepth) < abs(dL - lineardepth)) ? (pR - FragPos) : (FragPos - pL);
    vec3 ddy = (abs(dU - lineardepth) < abs(dD - lineardepth)) ? (pU - FragPos) : (FragPos - pD);
    vec3 cr = cross(ddy, ddx);
    float cl = length(cr);
    if (lineardepth <= 0.001 || lineardepth > 450.0 || cl < 1e-6)
    {
        AO = 1.0;
        return;
    }
    vec3 norm = cr / cl;

    float r = radius / max(abs(FragPos.z), 0.01);
    float phi = interleavedGradientNoise(gl_FragCoord.xy);
    float bl = 0.0;
    float peak = 0.1 * radius;
    float intensity = 2.0 * 3.14159265 * sigma * peak * invSamples;
    float horizon = min(100.0 / min(u_screen.x, u_screen.y), 0.30);
    float bias = min(1.0 / min(u_screen.x, u_screen.y), 0.0025);

    // Paired +-dir dual-horizon GTAO with radius-scaled mip level
    float theta0 = phi * 6.2831853;
    float dAng = 2.39996323;
    ivec2 maxCoord = max(ivec2(u_screen) - ivec2(1), ivec2(0));
    int halfS = max(SAMPLES / 2, 1);
    for (int i = 0; i < halfS; ++i)
    {
        float alpha = (float(i) + 0.5) / float(halfS);
        float ang = theta0 + float(i) * dAng;
        vec2 localoffset = (r * alpha) * (vec2(cos(ang), sin(ang)) * u_screen);
        float lodStep = clamp(log2(max(length(localoffset), 1.0)) - 2.0, 0.0, 4.0);
        ivec2 iocP = clamp(ivec2(x, y) + ivec2(localoffset), ivec2(0), maxCoord);
        ivec2 iocN = clamp(ivec2(x, y) - ivec2(localoffset), ivec2(0), maxCoord);
        float odP = textureLod(dtex, vec2(iocP) * invScr, lodStep).x;
        float odN = textureLod(dtex, vec2(iocN) * invScr, lodStep).x;
        vec3 viP = getXcYcZc(iocP.x, iocP.y, odP) - FragPos;
        vec3 viN = getXcYcZc(iocN.x, iocN.y, odN) - FragPos;
        float vvP = dot(viP, viP);
        float vnP = dot(viP, norm);
        float wP = max(0.0, 1.0 - vvP / (thickness * thickness));
        wP *= wP * step(vvP * horizon * horizon, vnP * vnP);
        float vvN = dot(viN, viN);
        float vnN = dot(viN, norm);
        float wN = max(0.0, 1.0 - vvN / (thickness * thickness));
        wN *= wN * step(vvN * horizon * horizon, vnN * vnN);
        bl += wP * max(0.0, vnP - FragPos.z * bias) / (vvP + peak);
        bl += wN * max(0.0, vnN - FragPos.z * bias) / (vvN + peak);
    }

    AO = pow(clamp(1.0 - sqrt(max(bl * intensity, 0.0)), 0.0, 1.0), k);
}
"#;

pub const RTX_TONEMAP_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Perceptual Structure-Tensor EWA + AgX Filmic Tonemap
uniform sampler2D tex;
uniform float vignette_weight;

out vec4 FragColor;

#stk_include "utils/getCIEXYZ.frag"
#stk_include "utils/getRGBfromCIEXxy.frag"

vec3 tk_safe_rgb(vec3 c)
{
    if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
    return max(c, vec3(0.0));
}

vec3 toPercep(vec3 c)
{
    c = tk_safe_rgb(c);
    return c / (vec3(1.0) + c);
}

vec3 fromPercep(vec3 p)
{
    p = clamp(p, vec3(0.0), vec3(0.9999));
    return p / max(vec3(1.0) - p, vec3(1e-4));
}

vec3 tk_agx_tonemap(vec3 c)
{
    c = max(c, vec3(0.0));
    // GLSL column-major (row sums = 1.000, outset * inset = I)
    const mat3 inset = mat3(
        0.84247906, 0.04232824, 0.04237565,
        0.07843360, 0.87846864, 0.07843360,
        0.07922375, 0.07916613, 0.87914297
    );
    const mat3 outset = mat3(
         1.19687900, -0.05289685, -0.05297163,
        -0.09802088,  1.15190313, -0.09804345,
        -0.09902975, -0.09896118,  1.15107368
    );
    // Exposure-matched to STK Auria curve so cartoon tracks stay bright while highlights roll off smoothly
    c = inset * (c * 1.48);
    c = clamp(log2(max(c, vec3(1e-6))), -12.47393, 4.026069);
    c = (c + 12.47393) / (4.026069 + 12.47393);
    vec3 x2 = c * c;
    vec3 x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
    c = clamp(outset * c, 0.0, 1.0);
    // Gentle AgX Punch look
    c = pow(max(c, vec3(0.0)), vec3(1.06));
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = clamp(mix(vec3(luma), c, 1.14), 0.0, 1.0);
    return c;
}

void main()
{
    vec2 invRes = 1.0 / max(u_screen, vec2(1.0));
    vec2 uv = gl_FragCoord.xy * invRes;
    vec4 center = texture(tex, uv);

    // Diagonal-aware 9-tap Structure-Tensor Anisotropic EWA in reversible perceptual Reinhard space
    vec3 pC  = toPercep(center.rgb);
    vec3 pN  = toPercep(texture(tex, uv + vec2(0.0, -invRes.y)).rgb);
    vec3 pS  = toPercep(texture(tex, uv + vec2(0.0,  invRes.y)).rgb);
    vec3 pE  = toPercep(texture(tex, uv + vec2( invRes.x, 0.0)).rgb);
    vec3 pW  = toPercep(texture(tex, uv + vec2(-invRes.x, 0.0)).rgb);
    vec3 pNE = toPercep(texture(tex, uv + vec2( invRes.x, -invRes.y)).rgb);
    vec3 pNW = toPercep(texture(tex, uv + vec2(-invRes.x, -invRes.y)).rgb);
    vec3 pSE = toPercep(texture(tex, uv + vec2( invRes.x,  invRes.y)).rgb);
    vec3 pSW = toPercep(texture(tex, uv + vec2(-invRes.x,  invRes.y)).rgb);
    vec3 gx = (pE - pW) * 2.0 + (pNE + pSE) - (pNW + pSW);
    vec3 gy = (pS - pN) * 2.0 + (pSE + pSW) - (pNE + pNW);
    float jxx = dot(gx, gx);
    float jyy = dot(gy, gy);
    float jxy = dot(gx, gy);
    float trace = jxx + jyy;
    float disc = sqrt(max((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy, 0.0));
    float coh = disc / (trace + 1e-4);
    vec3 mn = min(min(pC, min(min(pN, pS), min(pE, pW))), min(min(pNE, pNW), min(pSE, pSW)));
    vec3 mx = max(max(pC, max(max(pN, pS), max(pE, pW))), max(max(pNE, pNW), max(pSE, pSW)));
    // Choose dominant tangent pair using structure-tensor eigenvector angle (45 deg diagonals)
    vec3 dirAvg;
    if (abs(2.0 * jxy) > abs(jxx - jyy)) {
        dirAvg = (jxy > 0.0) ? 0.5 * (pNW + pSE) : 0.5 * (pNE + pSW);
    } else if (jxx >= jyy) {
        dirAvg = 0.5 * (pN + pS);
    } else {
        dirAvg = 0.5 * (pE + pW);
    }
    vec3 ewa = mix(pC, dirAvg, 0.24 * coh);
    vec3 avg8 = 0.125 * (pN + pS + pE + pW + pNE + pNW + pSE + pSW);
    vec3 lap = pC - avg8;
    vec3 crispHdr = fromPercep(clamp(ewa + lap * (0.42 + 0.18 * coh), mn, mx));

    vec3 mapped = tk_agx_tonemap(crispHdr);
    vec2 inside = uv - 0.5;
    float vignette = clamp(pow(max(1.0 - dot(inside, inside) * vignette_weight, 0.0), 0.8), 0.0, 1.0);
    float ign0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ign1 = fract(52.9829189 * fract(dot(gl_FragCoord.xy + vec2(5.0, 3.0), vec2(0.06711056, 0.00583715))));
    float dither = (ign0 + ign1 - 1.0) / 255.0;
    FragColor = vec4(clamp(mapped * vignette + vec3(dither), 0.0, 1.0), center.a);
}
"#;

pub const RTX_MOTION_BLUR_FRAG: &str = r#"// TuxKartBoost-RTX v1.0.0 — Symmetric Depth-Weighted Optical-Flow Nitro Boost
uniform float boost_amount;
uniform sampler2D color_buffer;
uniform sampler2D dtex;
uniform vec2 center;
uniform float mask_radius;
uniform mat4 previous_viewproj;
uniform float dt_scale;

out vec4 FragColor;

#stk_include "utils/getPosFromUVDepth.frag"

void main()
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    vec3 baseCol = texture(color_buffer, uv).rgb;
    if (boost_amount <= 0.001)
    {
        FragColor = vec4(baseCol, 1.0);
        return;
    }

    float z = texture(dtex, uv).x;
    vec4 ViewPos = getPosFromUVDepth(vec3(uv, z), u_inverse_projection_matrix);
    vec4 OldScreenPos = (previous_viewproj * u_inverse_view_matrix) * ViewPos;
    if (OldScreenPos.w <= 0.05) { FragColor = vec4(baseCol, 1.0); return; }
    OldScreenPos.xy /= OldScreenPos.w;
    OldScreenPos.xy = 0.5 * OldScreenPos.xy + 0.5;

    float velScale = (dt_scale > 0.001) ? clamp(dt_scale, 0.25, 4.0) : 1.0;
    vec2 vel = (uv - OldScreenPos.xy) * velScale;
    float velLen = length(vel);
    // Smooth magnitude clamp eliminates hard pop/disocclusion artifacts
    vel *= min(1.0, 0.075 / max(velLen, 1e-5));

    float distMask = max(0.0, length(uv - center) - mask_radius);
    float amt = clamp(boost_amount * 0.90, 0.0, 0.90) * distMask;
    vec2 dir = vel * amt;
    if (length(dir) < 0.0004) { FragColor = vec4(baseCol, 1.0); return; }

    vec2 stepV = dir * (1.0 / 6.0);
    float centerDist = abs(ViewPos.z);
    float ignJ = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    vec3 acc = baseCol;
    float wSum = 1.0;
    for (int i = -3; i <= 3; i++)
    {
        if (i == 0) continue;
        vec2 suv = clamp(uv + stepV * (float(i) + ignJ * 0.45), vec2(0.0), vec2(1.0));
        float sz = texture(dtex, suv).x;
        float sDist = (sz >= 0.9998) ? 500.0 : abs(getPosFromUVDepth(vec3(suv, sz), u_inverse_projection_matrix).z);
        // Depth-edge gate prevents background blur from bleeding over foreground kart silhouette
        float dzGate = (sDist + 0.65 < centerDist) ? 0.15 : 1.0;
        float w = (1.0 - abs(float(i)) * 0.25) * dzGate;
        acc += texture(color_buffer, suv).rgb * w;
        wSum += w;
    }
    FragColor = vec4(acc / wSum, 1.0);
}
"#;

pub fn rtx_shader_pack() -> Vec<(&'static str, &'static str)> {
    vec![
        ("utils/screen_space_reflection.frag", RTX_SSR_FRAG),
        ("IBL.frag", RTX_IBL_FRAG),
        ("sunlight.frag", RTX_SUNLIGHT_FRAG),
        ("sunlightshadow.frag", RTX_SUNLIGHTSHADOW_FRAG),
        ("sunlightshadowpcss.frag", RTX_SUNLIGHTSHADOWPCSS_FRAG),
        ("ssao.frag", RTX_SSAO_FRAG),
        ("tonemap.frag", RTX_TONEMAP_FRAG),
        ("motion_blur.frag", RTX_MOTION_BLUR_FRAG),
    ]
}

pub fn rtx_shader_pack_for_tier(tier: RtxShaderTier) -> Vec<(&'static str, String)> {
    let defs = rtx_shader_tier_defines(tier);
    rtx_shader_pack()
        .into_iter()
        .map(|(rel, src)| {
            if matches!(
                rel,
                "IBL.frag"
                    | "sunlight.frag"
                    | "sunlightshadow.frag"
                    | "sunlightshadowpcss.frag"
                    | "ssao.frag"
            ) {
                (rel, format!("{defs}{src}"))
            } else {
                (rel, src.to_string())
            }
        })
        .collect()
}

pub fn validate_rtx_shader_pack() -> (bool, Vec<String>) {
    let mut errs = Vec::new();
    let contracts: &[(&str, &[&str])] = &[
        ("utils/screen_space_reflection.frag", &["CalcCoordFromPosition", "GetEdgeFade", "RayCast(", "RayCastHyperPathRtx", "H.w <= 0.05", "out vec3 hitViewPos"]),
        ("IBL.frag", &["uniform sampler2D ntex;", "uniform sampler2D dtex;", "uniform sampler2DShadow stex;", "uniform sampler2D albedo;", "uniform sampler2D ssao;", "uniform sampler2D ctex;", "uniform int ssr;", "out vec4 Diff;", "out vec4 Spec;", "#stk_include \"utils/screen_space_reflection.frag\"", "z >= 0.9998", "RTX_GI_RAYS", "isnan"]),
        ("sunlight.frag", &["uniform sampler2D ntex;", "uniform sampler2D dtex;", "uniform vec3 sundirection;", "uniform vec3 sun_color;", "out vec4 Diff;", "out vec4 Spec;", "#stk_include \"utils/SunMRP.frag\"", "z >= 0.9998", "getPosFromUVDepth", "H.w <= 0.05", "trueNdotL > 0.04", "edgeFade", "RTX_CONTACT_STEPS"]),
        ("sunlightshadow.frag", &["uniform sampler2DArrayShadow shadowtex;", "uniform float split0;", "uniform float texel0;", "in vec2 uv;", "out vec4 Diff;", "out vec4 Spec;", "min(factor, contact)", "H.w <= 0.05", "z >= 0.9998", "trueNdotL > 0.04", "edgeFade", "RTX_CONTACT_STEPS"]),
        ("sunlightshadowpcss.frag", &["uniform highp sampler2DArray shadowtexdepth;", "uniform sampler2DArrayShadow shadowtex;", "uniform vec2 penumbra0;", "in vec2 uv;", "out vec4 Diff;", "out vec4 Spec;", "abs(det) < 1e-10", "min(factor, contact)", "H.w <= 0.05", "z >= 0.9998", "trueNdotL > 0.04", "edgeFade", "RTX_CONTACT_STEPS"]),
        ("ssao.frag", &["uniform sampler2D dtex;", "uniform float radius;", "uniform float k;", "uniform float sigma;", "out float AO;", "RTX_SSAO_SAMPLES", "1.0 / float(SAMPLES)", "lineardepth > 450.0"]),
        ("tonemap.frag", &["uniform sampler2D tex;", "uniform float vignette_weight;", "out vec4 FragColor;", "#stk_include \"utils/getCIEXYZ.frag\"", "#stk_include \"utils/getRGBfromCIEXxy.frag\"", "toPercep", "tk_safe_rgb"]),
        ("motion_blur.frag", &["uniform float boost_amount;", "uniform sampler2D color_buffer;", "uniform sampler2D dtex;", "uniform vec2 center;", "uniform float mask_radius;", "uniform mat4 previous_viewproj;", "out vec4 FragColor;", "boost_amount <= 0.001"]),
    ];
    for tier in RtxShaderTier::ALL {
        let pack = rtx_shader_pack_for_tier(tier);
        for (rel, src) in &pack {
            if src.matches('{').count() != src.matches('}').count() { errs.push(format!("{} {:?}: unbalanced braces", rel, tier)); }
            if src.matches('(').count() != src.matches(')').count() { errs.push(format!("{} {:?}: unbalanced parens", rel, tier)); }
            let mut depth: i32 = 0;
            for ln in src.lines() {
                let s = ln.trim();
                if s.starts_with("#if ") || s.starts_with("#ifdef ") || s.starts_with("#ifndef ") { depth += 1; }
                else if s.starts_with("#endif") { depth -= 1; if depth < 0 { errs.push(format!("{} {:?}: extra #endif", rel, tier)); } }
            }
            if depth != 0 { errs.push(format!("{} {:?}: unmatched preprocessor block", rel, tier)); }
            if src.contains("let ") { errs.push(format!("{} {:?}: stray 'let ' keyword in GLSL source", rel, tier)); }
            if matches!(*rel, "ssao.frag" | "sunlightshadow.frag" | "sunlightshadowpcss.frag") {
                if let (Some(dp), Some(sp)) = (src.find("dFdx("), src.find("lineardepth > 450.0").or_else(|| src.find("z >= 0.9998"))) {
                    if dp > sp { errs.push(format!("{} {:?}: dFdx() appears after skybox early-out", rel, tier)); }
                }
            }
            if let Some((_, toks)) = contracts.iter().find(|(k, _)| k == rel) {
                for t in *toks { if !src.contains(t) { errs.push(format!("{} {:?}: missing token {t}", rel, tier)); } }
            }
        }
    }
    (errs.is_empty(), errs)
}

// ============================================================================
// 3. XML Patchers (config.xml, kart_characteristics.xml, stk_config.xml)
// ============================================================================

fn find_xml_tag_outside_comments(xml: &str, tag_prefix: &str) -> Option<usize> {
    let bytes = xml.as_bytes();
    let pat = tag_prefix.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<!--") {
            i += 4;
            if let Some(end_rel) = xml[i..].find("-->") {
                i += end_rel + 3;
                continue;
            } else {
                return None;
            }
        }
        if bytes[i..].starts_with(pat) {
            let next = bytes.get(i + pat.len()).copied();
            if matches!(next, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn find_xml_attr_in_tag(tag_slice: &str, attr: &str) -> Option<usize> {
    let needle = format!("{attr}=\"");
    let mut start = 0usize;
    while let Some(rel) = tag_slice[start..].find(&needle) {
        let abs = start + rel;
        let prev = abs.checked_sub(1).and_then(|p| tag_slice.as_bytes().get(p)).copied();
        if matches!(prev, Some(b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(abs);
        }
        start = abs + 1;
    }
    None
}

fn set_xml_attr_in_tag(xml: &str, tag_prefix: &str, attr: &str, val: &str) -> String {
    let Some(t_start) = find_xml_tag_outside_comments(xml, tag_prefix) else { return xml.to_string() };
    let after = &xml[t_start..];
    let Some(t_end_rel) = after.find('>') else { return xml.to_string() };
    let tag_slice = &after[..t_end_rel];
    let needle_len = attr.len() + 2;
    let new_tag = if let Some(a_rel) = find_xml_attr_in_tag(tag_slice, attr) {
        let val_start = a_rel + needle_len;
        if let Some(v_end_rel) = tag_slice[val_start..].find('"') {
            format!("{}{}{}", &tag_slice[..val_start], val, &tag_slice[val_start + v_end_rel..])
        } else {
            tag_slice.to_string()
        }
    } else if tag_slice.ends_with('/') {
        format!("{} {attr}=\"{val}\"/", &tag_slice[..tag_slice.len() - 1])
    } else {
        format!("{tag_slice} {attr}=\"{val}\"")
    };
    format!("{}{}{}", &xml[..t_start], new_tag, &after[t_end_rel..])
}

pub fn patch_config_xml_text(raw: &str, plan: &TkRtxPlan) -> String {
    let mut out = raw.to_string();
    for (k, v) in &plan.video_attrs {
        out = set_xml_attr_in_tag(&out, "<Video", k, v);
    }
    for (k, v) in &plan.gfx_attrs {
        out = set_xml_attr_in_tag(&out, "<GFX", k, v);
    }
    out
}

pub fn patch_kart_characteristics_xml(raw: &str, spec: &TkPhysicsSpec) -> String {
    if !spec.patch_xml { return raw.to_string(); }
    let (prefix, section, suffix) = if let Some(b_start) = raw.find("<characteristic name=\"base\"") {
        if let Some(rel_end) = raw[b_start..].find("</characteristic>") {
            let b_end = b_start + rel_end + "</characteristic>".len();
            (&raw[..b_start], &raw[b_start..b_end], &raw[b_end..])
        } else {
            ("", raw, "")
        }
    } else {
        ("", raw, "")
    };
    let mut out = section.to_string();
    out = set_xml_attr_in_tag(&out, "<suspension", "stiffness", &format!("{:.0}", spec.stiffness));
    out = set_xml_attr_in_tag(&out, "<suspension", "rest", &format!("{:.2}", spec.rest));
    out = set_xml_attr_in_tag(&out, "<suspension", "travel", &format!("{:.2}", spec.travel));
    out = set_xml_attr_in_tag(&out, "<suspension", "exp-spring-response", if spec.exp_spring { "true" } else { "false" });
    out = set_xml_attr_in_tag(&out, "<suspension", "max-force", &format!("{:.0}", spec.max_force));

    out = set_xml_attr_in_tag(&out, "<stability", "roll-influence", &format!("{:.2}", spec.roll_influence));
    out = set_xml_attr_in_tag(&out, "<stability", "chassis-linear-damping", &format!("{:.2}", spec.lin_damp));
    out = set_xml_attr_in_tag(&out, "<stability", "chassis-angular-damping", &format!("{:.2}", spec.ang_damp));
    out = set_xml_attr_in_tag(&out, "<stability", "downward-impulse-factor", &format!("{:.1}", spec.downforce));
    out = set_xml_attr_in_tag(&out, "<stability", "track-connection-accel", &format!("{:.1}", spec.track_conn));
    out = set_xml_attr_in_tag(&out, "<stability", "angular-factor", spec.ang_factor);

    out = set_xml_attr_in_tag(&out, "<turn", "radius", spec.turn_radius);
    out = set_xml_attr_in_tag(&out, "<turn", "time-full-steer", spec.time_full_steer);
    out = set_xml_attr_in_tag(&out, "<turn", "time-reset-steer", &format!("{:.2}", spec.time_reset_steer));

    out = set_xml_attr_in_tag(&out, "<engine", "power", &format!("{:.0}", spec.power));
    out = set_xml_attr_in_tag(&out, "<engine", "max-speed", &format!("{:.1}", spec.max_speed));
    out = set_xml_attr_in_tag(&out, "<engine", "generic-max-speed", &format!("{:.1}", spec.max_speed));
    out = set_xml_attr_in_tag(&out, "<mass", "value", &format!("{:.0}", spec.mass));
    out = set_xml_attr_in_tag(&out, "<wheels", "damping-relaxation", &format!("{:.0}", spec.wheel_damp_relax));
    out = set_xml_attr_in_tag(&out, "<wheels", "damping-compression", &format!("{:.0}", spec.wheel_damp_comp));

    out = set_xml_attr_in_tag(&out, "<skid", "increase", &format!("{:.2}", spec.skid_increase));
    out = set_xml_attr_in_tag(&out, "<skid", "max", &format!("{:.2}", spec.skid_max));
    out = set_xml_attr_in_tag(&out, "<skid", "time-till-max", &format!("{:.2}", spec.skid_time_till_max));
    out = set_xml_attr_in_tag(&out, "<skid", "visual-time", &format!("{:.2}", spec.skid_visual_time));
    out = set_xml_attr_in_tag(&out, "<skid", "revert-visual-time", &format!("{:.2}", spec.skid_revert_visual_time));
    out = set_xml_attr_in_tag(&out, "<skid", "post-skid-rotate-factor", &format!("{:.2}", spec.skid_post_rotate));
    out = set_xml_attr_in_tag(&out, "<skid", "bonus-speed", spec.skid_bonus_speed);
    out = set_xml_attr_in_tag(&out, "<skid", "bonus-force", spec.skid_bonus_force);

    out = set_xml_attr_in_tag(&out, "<lean", "max", &format!("{:.1}", spec.lean_max));
    out = set_xml_attr_in_tag(&out, "<lean", "speed", &format!("{:.1}", spec.lean_speed));
    out = set_xml_attr_in_tag(&out, "<zipper", "speed-gain", &format!("{:.1}", spec.zipper_gain));
    out = set_xml_attr_in_tag(&out, "<zipper", "max-speed-increase", &format!("{:.1}", spec.zipper_max_inc));
    if prefix.is_empty() && suffix.is_empty() {
        out
    } else {
        format!("{prefix}{out}{suffix}")
    }
}

pub fn patch_stk_config_xml(raw: &str, spec: &TkPhysicsSpec) -> String {
    if !spec.patch_xml { return raw.to_string(); }
    let mut out = raw.to_string();
    out = set_xml_attr_in_tag(&out, "<physics", "solver-iterations", &spec.solver_iterations.to_string());
    out = set_xml_attr_in_tag(&out, "<collision", "impulse", &spec.col_impulse.to_string());
    out = set_xml_attr_in_tag(&out, "<collision", "terrain-impulse", &spec.col_terrain_impulse.to_string());
    out = set_xml_attr_in_tag(&out, "<skid-marks", "max-number", &spec.skid_marks_max.to_string());
    out
}

pub fn apply_stk_user_config(config_path: &Path, plan: &TkRtxPlan) -> Result<PathBuf, String> {
    if is_stk_running() {
        return Err("SuperTuxKart is currently running — close it before updating config.xml (STK overwrites it on exit).".to_string());
    }
    let backup = config_path.with_file_name("config.xml.tuxkartboost_rtx.orig");
    let raw = if config_path.is_file() {
        if !backup.exists() {
            fs::copy(config_path, &backup).map_err(|e| format!("backup config.xml: {e}"))?;
        }
        fs::read_to_string(config_path).map_err(|e| format!("read config.xml: {e}"))?
    } else {
        if let Some(par) = config_path.parent() {
            fs::create_dir_all(par).map_err(|e| format!("mkdir config dir: {e}"))?;
        }
        "<?xml version=\"1.0\"?>\n<stkconfig version=\"8\">\n    <Video />\n    <GFX />\n</stkconfig>\n".to_string()
    };
    let patched = patch_config_xml_text(&raw, plan);
    fs::write(config_path, patched).map_err(|e| format!("write config.xml: {e}"))?;
    Ok(backup)
}

pub fn restore_stk_user_config(config_path: &Path) -> Result<bool, String> {
    if is_stk_running() {
        return Err("SuperTuxKart is currently running — close it before restoring config.xml.".to_string());
    }
    let backup = config_path.with_file_name("config.xml.tuxkartboost_rtx.orig");
    if !backup.exists() { return Ok(false); }
    fs::copy(&backup, config_path).map_err(|e| format!("restore config.xml: {e}"))?;
    Ok(true)
}

// ============================================================================
// 4. Non-Destructive NTFS-Junction Overlay + QD=6 Pre-Warmer + Boosted Launch
// ============================================================================

#[cfg(windows)]
fn is_reparse_point(p: &Path) -> bool {
    use std::os::windows::fs::MetadataExt;
    fs::symlink_metadata(p).map(|m| (m.file_attributes() & 0x0400) != 0).unwrap_or(false)
}
#[cfg(not(windows))]
fn is_reparse_point(p: &Path) -> bool {
    fs::symlink_metadata(p).map(|m| m.file_type().is_symlink()).unwrap_or(false)
}

fn clear_readonly_attr(p: &Path) {
    if let Ok(md) = fs::symlink_metadata(p) {
        let mut perms = md.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = fs::set_permissions(p, perms);
        }
    }
}

fn clear_readonly_in_non_reparse_tree(p: &Path) {
    // NEVER traverse junctions/reparse points into C:\Program Files!
    if is_reparse_point(p) {
        return;
    }
    if p.is_dir() {
        if let Ok(rd) = fs::read_dir(p) {
            for ent in rd.flatten() {
                clear_readonly_in_non_reparse_tree(&ent.path());
            }
        }
    }
    clear_readonly_attr(p);
}

fn clear_overlay_safely(root: &Path) {
    if !root.exists() { return; }
    if let Ok(rd) = fs::read_dir(root) {
        for ent in rd.flatten() {
            let p = ent.path();
            if is_reparse_point(&p) {
                let _ = fs::remove_dir(&p).or_else(|_| fs::remove_file(&p));
            } else if p.is_dir() {
                clear_readonly_in_non_reparse_tree(&p);
                let _ = fs::remove_dir_all(&p);
            } else {
                clear_readonly_attr(&p);
                let _ = fs::remove_file(&p);
            }
        }
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize, String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let mut n = 0usize;
    let rd = fs::read_dir(src).map_err(|e| format!("readdir {}: {e}", src.display()))?;
    for ent in rd.flatten() {
        let sp = ent.path();
        let dp = dst.join(ent.file_name());
        if sp.is_dir() {
            n += copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp).map_err(|e| format!("copy {}: {e}", sp.display()))?;
            clear_readonly_attr(&dp);
            n += 1;
        }
    }
    Ok(n)
}

#[cfg(windows)]
fn create_dir_junction(link: &Path, target: &Path) -> Result<(), String> {
    use std::ffi::c_void;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const INVALID_HANDLE: isize = -1;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateDirectoryW(path: *const u16, attrs: *mut c_void) -> i32;
        fn CreateFileW(name: *const u16, access: u32, share: u32, sec: *mut c_void, disp: u32, flags: u32, tmpl: *mut c_void) -> *mut c_void;
        fn DeviceIoControl(h: *mut c_void, code: u32, in_buf: *const c_void, in_sz: u32, out_buf: *mut c_void, out_sz: u32, ret: *mut u32, ov: *mut c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    let abs_target = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    let raw = abs_target.display().to_string().replace('/', "\\");
    let (print_str, sub_str) = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        let unc = unc.trim_end_matches('\\');
        (format!(r"\\{unc}"), format!(r"\??\UNC\{unc}"))
    } else {
        let cleaned = raw.strip_prefix(r"\\?\").unwrap_or(&raw).trim_end_matches('\\').to_string();
        let sub = format!(r"\??\{cleaned}");
        (cleaned, sub)
    };

    let sub_u16: Vec<u16> = sub_str.encode_utf16().collect();
    let print_u16: Vec<u16> = print_str.encode_utf16().collect();
    let sub_bytes = sub_u16.len() * 2;
    let print_bytes = print_u16.len() * 2;
    let reparse_data_len = 8 + sub_bytes + 2 + print_bytes + 2;
    let mut buf = vec![0u8; 8 + reparse_data_len];

    buf[0..4].copy_from_slice(&IO_REPARSE_TAG_MOUNT_POINT.to_le_bytes());
    buf[4..6].copy_from_slice(&(reparse_data_len as u16).to_le_bytes());
    buf[6..8].copy_from_slice(&0u16.to_le_bytes());
    // SubstituteNameOffset = 0, SubstituteNameLength = sub_bytes
    buf[8..10].copy_from_slice(&0u16.to_le_bytes());
    buf[10..12].copy_from_slice(&(sub_bytes as u16).to_le_bytes());
    // PrintNameOffset = sub_bytes + 2, PrintNameLength = print_bytes
    buf[12..14].copy_from_slice(&((sub_bytes + 2) as u16).to_le_bytes());
    buf[14..16].copy_from_slice(&(print_bytes as u16).to_le_bytes());

    let mut off = 16usize;
    for w in &sub_u16 {
        buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
        off += 2;
    }
    off += 2; // NUL terminator
    for w in &print_u16 {
        buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
        off += 2;
    }

    let mut link_w: Vec<u16> = link.display().to_string().replace('/', "\\").encode_utf16().collect();
    link_w.push(0);
    unsafe {
        if CreateDirectoryW(link_w.as_ptr(), std::ptr::null_mut()) == 0 {
            let err = GetLastError();
            if err != 183 {
                return Err(format!("CreateDirectoryW failed ({err}) for {}", link.display()));
            }
        }
        let h = CreateFileW(
            link_w.as_ptr(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        );
        if h.is_null() || (h as isize) == INVALID_HANDLE {
            let err = GetLastError();
            let _ = fs::remove_dir(link);
            return Err(format!("CreateFileW reparse failed ({err})"));
        }
        let mut bytes_ret = 0u32;
        let ok = DeviceIoControl(
            h,
            FSCTL_SET_REPARSE_POINT,
            buf.as_ptr().cast(),
            buf.len() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_ret,
            std::ptr::null_mut(),
        );
        let err = if ok == 0 { GetLastError() } else { 0 };
        CloseHandle(h);
        if ok == 0 {
            let _ = fs::remove_dir(link);
            return Err(format!("FSCTL_SET_REPARSE_POINT failed ({err})"));
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn create_dir_junction(_link: &Path, _target: &Path) -> Result<(), String> { Err("Windows NTFS junctions only".to_string()) }

#[derive(Clone, Debug)]
pub struct OverlayBuildReport {
    pub overlay_dir: PathBuf,
    pub junctions_created: usize,
    pub dirs_copied_fallback: usize,
    pub shaders_upgraded: usize,
    pub shader_tier: RtxShaderTier,
    pub physics_patched: bool,
    pub elapsed_ms: f64,
}

#[cfg(windows)]
pub fn is_stk_running() -> bool {
    use std::ffi::c_void;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE: isize = -1;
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
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Process32FirstW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap.is_null() || (snap as isize) == INVALID_HANDLE {
            return false;
        }
        let mut entry: ProcessEntry32W = std::mem::zeroed();
        entry.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
        let mut found = false;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                let len = entry.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(entry.sz_exe_file.len());
                let name = String::from_utf16_lossy(&entry.sz_exe_file[..len]);
                if name.eq_ignore_ascii_case("supertuxkart.exe") {
                    found = true;
                    break;
                }
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
        found
    }
}

#[cfg(not(windows))]
pub fn is_stk_running() -> bool { false }

#[cfg(windows)]
fn apply_child_priority_and_affinity(pid: u32, audit: &TkHostAudit) -> String {
    use std::ffi::c_void;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn SetPriorityClass(h_proc: *mut c_void, pri_class: u32) -> i32;
        fn SetProcessAffinityMask(h_proc: *mut c_void, mask: usize) -> i32;
        fn GetActiveProcessorGroupCount() -> u16;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return "priority=default|affinity=default".to_string();
        }
        let pri_ok = SetPriorityClass(h, HIGH_PRIORITY_CLASS) != 0;
        let groups = audit.processor_groups.max(GetActiveProcessorGroupCount().max(1));
        let (target_mask, tag) = if groups > 1 {
            (0u64, "multi-group-default")
        } else if audit.has_asymmetric_l3 && audit.vcache_ccd_mask != 0 {
            (audit.vcache_ccd_mask, "X3D")
        } else if audit.cpu_is_hybrid && audit.p_core_mask != 0 {
            (audit.p_core_mask, "Pcore")
        } else {
            (0u64, "all-cores")
        };
        let aff_str = if target_mask != 0 {
            if SetProcessAffinityMask(h, target_mask as usize) != 0 {
                format!("{tag}-0x{target_mask:X}")
            } else {
                "default".to_string()
            }
        } else {
            tag.to_string()
        };
        CloseHandle(h);
        format!("priority={}|affinity={}", if pri_ok { "HIGH" } else { "default" }, aff_str)
    }
}

#[cfg(not(windows))]
fn apply_child_priority_and_affinity(_pid: u32, _audit: &TkHostAudit) -> String {
    "priority=default|affinity=default".to_string()
}

pub fn build_stk_rtx_overlay_for_tier(
    stk_data_dir: &Path,
    overlay_dir: &Path,
    phys_preset: TkPhysicsPreset,
    tier: RtxShaderTier,
) -> Result<OverlayBuildReport, String> {
    let t0 = Instant::now();
    if !stk_data_dir.is_dir() {
        return Err(format!("STK data dir missing: {}", stk_data_dir.display()));
    }
    if overlay_dir.exists() && is_stk_running() {
        return Err("SuperTuxKart is currently running — close it before rebuilding the overlay.".to_string());
    }
    let (sh_ok, sh_errs) = validate_rtx_shader_pack();
    if !sh_ok { return Err(format!("Shader pack invalid: {}", sh_errs.join("; "))); }

    clear_overlay_safely(overlay_dir);
    fs::create_dir_all(overlay_dir).map_err(|e| format!("mkdir overlay: {e}"))?;

    let mut junctions = 0usize;
    let mut copied_fallback = 0usize;
    let rd = fs::read_dir(stk_data_dir).map_err(|e| format!("readdir stk_data: {e}"))?;
    for ent in rd.flatten() {
        let sp = ent.path();
        let name = ent.file_name();
        let dp = overlay_dir.join(&name);
        if name == OsStr::new("shaders") {
            let _ = copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_dir() {
            if create_dir_junction(&dp, &sp).is_ok() {
                junctions += 1;
            } else {
                let _ = copy_dir_recursive(&sp, &dp)?;
                copied_fallback += 1;
            }
        } else if sp.is_file() {
            fs::copy(&sp, &dp).map_err(|e| format!("copy {}: {e}", name.to_string_lossy()))?;
            clear_readonly_attr(&dp);
        }
    }

    // Write tier-compiled GLSL shaders only when the stock counterpart exists (safe for STK 1.4 & 1.5!)
    let sh_stock_root = stk_data_dir.join("shaders");
    let sh_root = overlay_dir.join("shaders");
    let mut shaders_written = 0usize;
    for (rel, content) in rtx_shader_pack_for_tier(tier) {
        let rel_win = rel.replace('/', "\\");
        if !sh_stock_root.join(&rel_win).is_file() {
            continue;
        }
        let dst = sh_root.join(&rel_win);
        if let Some(par) = dst.parent() { fs::create_dir_all(par).map_err(|e| format!("mkdir shader parent: {e}"))?; }
        clear_readonly_attr(&dst);
        fs::write(&dst, content).map_err(|e| format!("write shader {rel}: {e}"))?;
        shaders_written += 1;
    }

    // Patch overlay XML physics cleanly (never touches C:\Program Files!)
    let spec = physics_spec(phys_preset);
    if spec.patch_xml {
        let kc_path = overlay_dir.join("kart_characteristics.xml");
        if kc_path.is_file() {
            clear_readonly_attr(&kc_path);
            let raw = fs::read_to_string(&kc_path).map_err(|e| format!("read overlay kart_characteristics: {e}"))?;
            fs::write(&kc_path, patch_kart_characteristics_xml(&raw, &spec)).map_err(|e| format!("write overlay kart_characteristics: {e}"))?;
        }
        let sc_path = overlay_dir.join("stk_config.xml");
        if sc_path.is_file() {
            clear_readonly_attr(&sc_path);
            let raw = fs::read_to_string(&sc_path).map_err(|e| format!("read overlay stk_config: {e}"))?;
            fs::write(&sc_path, patch_stk_config_xml(&raw, &spec)).map_err(|e| format!("write overlay stk_config: {e}"))?;
        }
    }

    Ok(OverlayBuildReport {
        overlay_dir: overlay_dir.to_path_buf(),
        junctions_created: junctions,
        dirs_copied_fallback: copied_fallback,
        shaders_upgraded: shaders_written,
        shader_tier: tier,
        physics_patched: spec.patch_xml,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

pub fn build_stk_rtx_overlay(stk_data_dir: &Path, overlay_dir: &Path, phys_preset: TkPhysicsPreset) -> Result<OverlayBuildReport, String> {
    build_stk_rtx_overlay_for_tier(stk_data_dir, overlay_dir, phys_preset, RtxShaderTier::Balanced)
}

#[derive(Clone, Debug)]
pub struct PrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub warmed_mb: f64,
    pub elapsed_ms: f64,
    pub api_hits: usize,
}

fn collect_warm_files(root: &Path, out: &mut Vec<(PathBuf, u64)>, depth: usize, max_n: usize) {
    if depth == 0 || out.len() >= max_n || !root.is_dir() { return; }
    let Ok(rd) = fs::read_dir(root) else { return };
    for ent in rd.flatten() {
        if out.len() >= max_n { break; }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        if ft.is_dir() { collect_warm_files(&p, out, depth - 1, max_n); continue; }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "spm" | "b3d" | "png" | "jpg" | "frag" | "vert" | "bin" | "toc" | "cache" | "nvph" | "xml") {
            if let Ok(md) = ent.metadata() {
                if md.len() >= 4_096 { out.push((p, md.len())); }
            }
        }
    }
}

pub fn prewarm_stk_rtx_caches(audit: &TkHostAudit, budget_mb: u64) -> PrewarmReport {
    let t0 = Instant::now();
    let mut files = Vec::new();
    if let Some(la) = std::env::var_os("LOCALAPPDATA") {
        let lp = PathBuf::from(la);
        collect_warm_files(&lp.join("NVIDIA").join("GLCache"), &mut files, 3, 128);
        collect_warm_files(&lp.join("NVIDIA").join("DXCache"), &mut files, 2, 64);
        collect_warm_files(&lp.join("D3DSCache"), &mut files, 2, 64);
    }
    if let Some(ad) = std::env::var_os("APPDATA") {
        collect_warm_files(&PathBuf::from(ad).join("NVIDIA").join("GLCache"), &mut files, 3, 128);
    }
    let ov_sh = default_overlay_root().join("shaders");
    if ov_sh.is_dir() {
        collect_warm_files(&ov_sh, &mut files, 2, 64);
    }
    if let Some(dd) = &audit.stk_data_dir {
        collect_warm_files(&dd.join("shaders"), &mut files, 2, 64);
        collect_warm_files(&dd.join("karts"), &mut files, 2, 128);
        collect_warm_files(&dd.join("tracks"), &mut files, 2, 192);
    }
    let found = files.len();
    let budget_bytes = budget_mb.clamp(64, 2_048) * 1024 * 1024;
    let mut queue = Vec::new();
    let mut planned = 0u64;
    for (p, sz) in files {
        if planned >= budget_bytes { break; }
        let cap = sz.min(32 * 1024 * 1024).min(budget_bytes - planned);
        queue.push((p, cap));
        planned += cap;
    }

    let idx = AtomicUsize::new(0);
    let warmed_b = AtomicU64::new(0);
    let warmed_n = AtomicUsize::new(0);
    let hits = AtomicUsize::new(0);
    let workers = queue.len().clamp(1, 6);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = idx.fetch_add(1, Ordering::Relaxed);
                let Some((p, cap)) = queue.get(i) else { break };
                if let Some((n, api)) = prefetch_file_standby_win32(p, *cap) {
                    warmed_b.fetch_add(n, Ordering::Relaxed);
                    warmed_n.fetch_add(1, Ordering::Relaxed);
                    if api { hits.fetch_add(1, Ordering::Relaxed); }
                }
            });
        }
    });
    PrewarmReport {
        files_found: found,
        files_warmed: warmed_n.load(Ordering::Relaxed),
        warmed_mb: warmed_b.load(Ordering::Relaxed) as f64 / 1_048_576.0,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        api_hits: hits.load(Ordering::Relaxed),
    }
}

pub fn launch_stk_boosted(audit: &TkHostAudit, gfx: TkGfxProfile, phys: TkPhysicsPreset) -> Result<String, String> {
    if is_stk_running() {
        return Err("SuperTuxKart is already running — close it before launching a boosted session.".to_string());
    }
    let exe = audit.stk_exe.as_ref().ok_or_else(|| "SuperTuxKart 1.5 executable not found".to_string())?;
    let dd = audit.stk_data_dir.as_ref().ok_or_else(|| "SuperTuxKart data folder not found".to_string())?;
    let plan = solve_tuxkart_rtx_plan(audit, gfx, phys);
    if let Some(cfg) = &audit.config_xml {
        let _ = apply_stk_user_config(cfg, &plan)?;
    }
    let ov = build_stk_rtx_overlay_for_tier(dd, &default_overlay_root(), phys, plan.shader_tier)?;
    let _ = set_windows_high_perf_gpu_pref(exe);
    let _ = prewarm_stk_rtx_caches(audit, 512);
    let mut cmd = Command::new(exe);
    cmd.arg("--render-driver=gl")
        .env("SUPERTUXKART_DATADIR", &ov.overlay_dir)
        .env("__GL_THREADED_OPTIMIZATIONS", "1")
        .env("__GL_SHADER_DISK_CACHE", "1")
        .env("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP", "1")
        .current_dir(exe.parent().unwrap_or_else(|| Path::new(".")));
    let child = cmd.spawn().map_err(|e| format!("spawn supertuxkart: {e}"))?;
    let sched = apply_child_priority_and_affinity(child.id(), audit);
    Ok(format!("Launched STK 1.5 (PID={}) [{sched}] tier={} --render-driver=gl | {} | {}", child.id(), plan.shader_tier.label(), gfx.label(), phys.plain_label()))
}

// ============================================================================
// 5. Formatting, SHA-256 Seal & Self-Test
// ============================================================================

pub fn seal_tuxkart_rtx_report(body: &str) -> (String, String) {
    let clean = body.trim_end();
    let h = sha256_hex(clean.as_bytes());
    (format!("{clean}\n\n{SEAL_MARKER}\nSHA256={h}\n"), h)
}

pub fn verify_tuxkart_rtx_seal(doc: &str) -> (bool, String) {
    let Some((b, t)) = doc.split_once(&format!("\n\n{SEAL_MARKER}\n")) else { return (false, "missing marker".into()) };
    let exp = t.lines().find_map(|l| l.strip_prefix("SHA256=")).unwrap_or("");
    let act = sha256_hex(b.trim_end().as_bytes());
    (exp == act && !exp.is_empty(), format!("expected={exp} actual={act}"))
}

pub fn format_audit_report(audit: &TkHostAudit, plan: &TkRtxPlan) -> String {
    let (sh_ok, _) = validate_rtx_shader_pack();
    let n_sh = rtx_shader_pack().len();
    let stk_str = audit.stk_root.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "NOT FOUND".into());
    let drv_str = if audit.nvidia_driver.is_empty() { "n/a" } else { audit.nvidia_driver.as_str() };
    let topo_tag = if audit.processor_groups > 1 {
        "MultiGroup"
    } else if audit.has_asymmetric_l3 && audit.vcache_ccd_mask != 0 {
        "AMD-3DV"
    } else if audit.cpu_is_hybrid {
        "Intel-Hybrid"
    } else {
        "Uniform"
    };
    let pwr_str = if audit.on_battery { format!("BATT {}%", audit.battery_pct) } else { "AC".to_string() };
    let scale_v = plan.video_attrs.iter().find(|(k, _)| *k == "scale_rtts_factor").map(|(_, v)| v.as_str()).unwrap_or("?");
    let sh_v = plan.gfx_attrs.iter().find(|(k, _)| *k == "shadows_resolution").map(|(_, v)| v.as_str()).unwrap_or("?");
    let geom_v = plan.gfx_attrs.iter().find(|(k, _)| *k == "geometry-level").map(|(_, v)| v.as_str()).unwrap_or("?");
    let sm_str = if audit.nvidia_sm_count > 0 {
        format!("{} ({} SMs)", audit.nvidia_sm, audit.nvidia_sm_count)
    } else if !audit.nvidia_sm.is_empty() && audit.nvidia_sm != "unknown" {
        audit.nvidia_sm.clone()
    } else {
        "n/a".to_string()
    };
    let tex_str = if plan.lossless_textures { "lossless" } else { "BC/DXT" };
    let mut out = format!(
        "=== TUXKARTBOOST-RTX v{TUXKART_RTX_VERSION} — SUPER TUXKART 1.5 RTX COMPATIBILITY AUDIT ===\n\
         Installed STK : {stk_str} (PCSS={})\n\
         Current XML   : drv={} | scale={} | ssr={} | sh={} | geom={}\n\
         GPU / Tier    : {} [{}]\n\
         VRAM / Arch   : {} MB (bgt={} used={}) | {sm_str} | dGPU={}\n\
         Display ({}x)  : {}x{} @ {:.1} Hz (HDR={}) | max={}x{}\n\
         CPU / Power   : {} [{}] | {} MB RAM | {}\n\n\
         TARGET PROFILE: {}  +  {}\n\
         HyperSAT      : {} | BalTrit64: {} ready / {} opt / {} blocked\n\
         Graphics Pack : {n_sh}/{n_sh} GLSL [{}] valid={sh_ok} | scale={scale_v}\n\
         Shadows / Tex : sh={sh_v} | PCSS={} | tex={tex_str} | geom={geom_v}\n\
         Display Sync  : max_fps={} | vsync={} | AgX+EWA+NaN-Safe\n\
         Physics Spec  : patch={} | k={:.0} rest={:.2} exp={} | df={:.1} | solver_iter={}\n\
         Bullet Damp   : wdr={:.0} / wdc={:.0} | zeta={:.3} (comp={:.2}, relax={:.2})\n\
         Engine/Drift  : pwr={:.0} vmax={:.1} m/s | skid={:.2} ttm={:.2} | col={} | marks={}\n\
         Target Perf   : {}\n",
        audit.stk_has_pcss,
        audit.cur_driver, audit.cur_scale, audit.cur_ssr, audit.cur_shadows, audit.cur_geom,
        audit.gpu_name, plan.vram_tier_label,
        audit.vram_mb, audit.gpu_vram_budget_mb, audit.gpu_vram_used_mb, audit.dgpu_pref_set,
        audit.display_count, audit.primary_w, audit.primary_h, audit.primary_hz, audit.has_hdr_display, audit.max_display_w, audit.max_display_h,
        audit.cpu_brand, topo_tag, audit.ram_mb, pwr_str,
        plan.gfx.label(), plan.phys.preset.plain_label(),
        if plan.sat_ok { "SAT (conflict-free)" } else { "UNSAT" },
        plan.ready_lanes, plan.fallback_lanes, plan.blocked_lanes,
        plan.shader_tier.label(),
        plan.pcss_enabled,
        plan.max_fps, plan.vsync,
        plan.phys.patch_xml, plan.phys.stiffness, plan.phys.rest, plan.phys.exp_spring, plan.phys.downforce, plan.phys.solver_iterations,
        plan.phys.wheel_damp_relax, plan.phys.wheel_damp_comp, plan.phys.zeta, plan.phys.zeta_comp, plan.phys.zeta_relax,
        plan.phys.power, plan.phys.max_speed, plan.phys.skid_max, plan.phys.skid_time_till_max, plan.phys.col_impulse, plan.phys.skid_marks_max,
        plan.est_perf_label,
    );
    let _ = drv_str;
    if audit.cur_driver == "vulkan" {
        out.push_str("\n[!] NOTE: STK currently uses render_driver=\"vulkan\" (GE mode, ssr=false).\n    Switch to \"opengl\" to unlock Antarctica PBR, HyperPath GI, PCSS & Contact Shadows!\n");
    }
    if audit.stk_crashed_flag {
        out.push_str("[!] WARN: STK recorded crashed=\"true\" last session — reset via clean launch or Restore.\n");
    }
    if audit.optimus_dgpu_sleeping {
        out.push_str("[!] WARN: RTX GPU appears in Optimus Eco/Sleep mode; plug in AC or set Performance mode.\n");
    }
    if audit.on_battery {
        out.push_str("[!] WARN: Running on battery — RTX clocks may throttle (use Portable Balanced on battery).\n");
    }
    if audit.high_vram_pressure {
        let free_mb = audit.gpu_vram_budget_mb.saturating_sub(audit.gpu_vram_used_mb);
        out.push_str(&format!("[!] WARN: Low free VRAM budget (~{free_mb} MB) — close background GPU apps (browsers/OBS/LLMs).\n"));
    }
    let _ = sha256_bytes;
    out
}

pub fn run_self_test() -> (bool, String) {
    let audit = audit_host_and_stk();
    let mut synth_audit = audit.clone();
    if synth_audit.stk_exe.is_none() {
        synth_audit.stk_exe = Some(PathBuf::from(r"C:\Program Files\SuperTuxKart 1.5\supertuxkart.exe"));
    }
    synth_audit.stk_has_pcss = true;
    synth_audit.stk_has_sunlightshadow = true;
    let mut all_sat = true;
    for g in TkGfxProfile::ALL {
        for p in TkPhysicsPreset::ALL {
            let plan = solve_tuxkart_rtx_plan(&synth_audit, g, p);
            if !plan.sat_ok || plan.blocked_lanes > 0 { all_sat = false; }
        }
    }
    let (sh_ok, sh_errs) = validate_rtx_shader_pack();
    let tmp = std::env::temp_dir().join(format!("tk_rtx_st_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let _ = fs::create_dir_all(&tmp);
    let cfg = tmp.join("config.xml");
    let expected_plan = solve_tuxkart_rtx_plan(&synth_audit, TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::ProGripDrift);
    let exp_scale = expected_plan.video_attrs.iter().find(|(k, _)| *k == "scale_rtts_factor").map(|(_, v)| v.as_str()).unwrap_or("1.000000");
    let xml_ok = fs::write(&cfg, "<stkconfig><Video render_driver=\"vulkan\" ssr=\"false\" scale_rtts_factor=\"1.0\"/><GFX mlaa=\"true\" shadows_resolution=\"512\" geometry-level=\"2\"/></stkconfig>").is_ok()
        && apply_stk_user_config(&cfg, &expected_plan).is_ok()
        && fs::read_to_string(&cfg).map(|s| s.contains("render_driver=\"opengl\"") && s.contains("ssr=\"true\"") && s.contains(&format!("scale_rtts_factor=\"{exp_scale}\"")) && s.contains("mlaa=\"false\"") && s.contains("Degraded_IBL=\"false\"") && s.contains("non_ge_fullscreen_desktop=\"true\"")).unwrap_or(false)
        && restore_stk_user_config(&cfg).unwrap_or(false)
        && fs::read_to_string(&cfg).map(|s| s.contains("render_driver=\"vulkan\"") && s.contains("ssr=\"false\"")).unwrap_or(false);
    let _ = fs::remove_dir_all(&tmp);
    let kc_sample = "<characteristic name=\"base\"><!-- <suspension stiffness=\"999\" /> --><suspension stiffness=\"280\" rest=\"0.3\" travel=\"0.29\" exp-spring-response=\"false\" max-force=\"32000\" /><stability roll-influence=\"0.3\" chassis-linear-damping=\"0.2\" chassis-angular-damping=\"0\" downward-impulse-factor=\"5\" track-connection-accel=\"2\" angular-factor=\"0.25 1.0 0.5\" /><wheels damping-relaxation=\"35\" damping-compression=\"15\" /><skid increase=\"1.05\" time-till-max=\"0.5\" max=\"2.5\" visual-time=\"0.7\" revert-visual-time=\"0.7\" post-skid-rotate-factor=\"1\" /></characteristic>";
    let kc_patched = patch_kart_characteristics_xml(kc_sample, &physics_spec(TkPhysicsPreset::ProGripDrift));
    let phys_ok = kc_patched.contains("<!-- <suspension stiffness=\"999\" /> -->")
        && kc_patched.contains("exp-spring-response=\"true\"")
        && kc_patched.contains("stiffness=\"360\"")
        && kc_patched.contains("damping-relaxation=\"34\"")
        && kc_patched.contains("damping-compression=\"20\"")
        && kc_patched.contains("time-till-max=\"0.34\"")
        && kc_patched.contains(" max=\"2.85\"")
        && kc_patched.contains("downward-impulse-factor=\"12.0\"");
    let (sealed, _) = seal_tuxkart_rtx_report("TK_RTX_OK");
    let seal_ok = verify_tuxkart_rtx_seal(&sealed).0 && !verify_tuxkart_rtx_seal(&sealed.replace("OK", "BAD")).0;
    let ok = all_sat && sh_ok && xml_ok && phys_ok && seal_ok;
    let n_sh = rtx_shader_pack().len();
    let msg = format!(
        "TUXKART_RTX_SELF_TEST|status={}|sat=16/16|shaders={n_sh}/{n_sh}_valid={}|errs={}|xml_roundtrip={}|phys_patch={}|seal={}|stk_found={}",
        if ok { "PASS" } else { "FAIL" }, sh_ok, sh_errs.len(), xml_ok, phys_ok, seal_ok, audit.stk_exe.is_some()
    );
    (ok, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synth_audit(vram_mb: u64, w: u32, h: u32, hz: f64, has_pcss: bool, is_igpu: bool) -> TkHostAudit {
        TkHostAudit {
            stk_root: Some(PathBuf::from(r"C:\Program Files\SuperTuxKart 1.5")),
            stk_exe: Some(PathBuf::from(r"C:\Program Files\SuperTuxKart 1.5\supertuxkart.exe")),
            stk_data_dir: Some(PathBuf::from(r"C:\Program Files\SuperTuxKart 1.5\data")),
            config_xml: None,
            stk_config_exists: true,
            stk_has_pcss: has_pcss,
            stk_has_sunlightshadow: true,
            stk_crashed_flag: false,
            cur_driver: "vulkan".to_string(),
            cur_ssr: "false".to_string(),
            cur_geom: "2".to_string(),
            cur_scale: "1.0".to_string(),
            cur_shadows: "1024".to_string(),
            cfg_width: 0,
            cfg_height: 0,
            gpu_name: "Synth RTX".to_string(),
            nvidia_detected: !is_igpu,
            gpu_is_integrated: is_igpu,
            optimus_dgpu_sleeping: false,
            nvidia_driver: "566.03".to_string(),
            nvidia_sm: "sm_89".to_string(),
            nvidia_sm_count: if is_igpu { 0 } else if vram_mb >= 10_000 { 60 } else { 20 },
            vram_mb,
            gpu_vram_budget_mb: vram_mb,
            gpu_vram_used_mb: 0,
            high_vram_pressure: false,
            cpu_brand: "Synth CPU".to_string(),
            cpu_is_hybrid: false,
            p_core_mask: 0xFF,
            vcache_ccd_mask: 0,
            has_asymmetric_l3: false,
            processor_groups: 1,
            on_battery: false,
            battery_pct: 100,
            ram_mb: 16384,
            display_count: 1,
            max_display_w: w,
            max_display_h: h,
            primary_w: w,
            primary_h: h,
            primary_hz: hz,
            has_hdr_display: false,
            dgpu_pref_set: true,
        }
    }

    fn plan_attr<'a>(list: &'a [(&'static str, String)], key: &str) -> &'a str {
        list.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str()).unwrap_or("")
    }

    #[test]
    fn all_16_profile_physics_combos_solve_sat() {
        let a = make_synth_audit(6144, 1920, 1080, 144.0, true, false);
        for g in TkGfxProfile::ALL {
            for p in TkPhysicsPreset::ALL {
                let plan = solve_tuxkart_rtx_plan(&a, g, p);
                assert!(plan.sat_ok, "UNSAT for {:?}/{:?}", g, p);
                assert_eq!(plan.blocked_lanes, 0);
            }
        }
    }

    #[test]
    fn shader_pack_passes_strict_contract_validation() {
        let (ok, errs) = validate_rtx_shader_pack();
        assert!(ok, "shader errors: {:?}", errs);
        assert_eq!(rtx_shader_pack().len(), 8);
    }

    #[test]
    fn adaptive_rtx_tiering_4gb_6gb_12gb_4k_ultrawide() {
        let p4 = solve_tuxkart_rtx_plan(&make_synth_audit(4096, 1920, 1080, 120.0, true, false), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::OnlineSafe);
        assert_eq!(plan_attr(&p4.video_attrs, "scale_rtts_factor"), "1.000000");
        assert_eq!(plan_attr(&p4.gfx_attrs, "shadows_resolution"), "1024");
        assert_eq!(plan_attr(&p4.gfx_attrs, "pcss"), "false");
        assert_eq!(plan_attr(&p4.video_attrs, "max_fps"), "141");
        assert_eq!(plan_attr(&p4.video_attrs, "enable_texture_compression"), "true");
        assert_eq!(plan_attr(&p4.video_attrs, "non_ge_fullscreen_desktop"), "true");
        assert_eq!(plan_attr(&p4.gfx_attrs, "Degraded_IBL"), "false");

        let p6 = solve_tuxkart_rtx_plan(&make_synth_audit(6144, 1920, 1080, 144.0, true, false), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::ProGripDrift);
        assert_eq!(plan_attr(&p6.video_attrs, "scale_rtts_factor"), "1.150000");
        assert_eq!(plan_attr(&p6.gfx_attrs, "pcss"), "true");
        assert_eq!(p6.shader_tier, RtxShaderTier::Balanced);

        let p8uw = solve_tuxkart_rtx_plan(&make_synth_audit(8192, 3440, 1440, 165.0, true, false), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::ProGripDrift);
        assert_eq!(plan_attr(&p8uw.video_attrs, "scale_rtts_factor"), "1.000000");
        assert_eq!(plan_attr(&p8uw.video_attrs, "max_fps"), "162");

        let p24_4k = solve_tuxkart_rtx_plan(&make_synth_audit(24576, 3840, 2160, 144.0, true, false), TkGfxProfile::RtxCinema4kHdr, TkPhysicsPreset::OnlineSafe);
        assert_eq!(plan_attr(&p24_4k.gfx_attrs, "shadows_resolution"), "4096");
        assert_eq!(plan_attr(&p24_4k.gfx_attrs, "pcss"), "true");
        assert_eq!(plan_attr(&p24_4k.video_attrs, "enable_texture_compression"), "false");
        assert_eq!(p24_4k.shader_tier, RtxShaderTier::Ultra);

        let stk14 = solve_tuxkart_rtx_plan(&make_synth_audit(12288, 2560, 1440, 240.0, false, false), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::OnlineSafe);
        assert_eq!(plan_attr(&stk14.gfx_attrs, "pcss"), "false");
        assert_eq!(plan_attr(&stk14.video_attrs, "max_fps"), "237");
    }

    #[test]
    fn rtx_sku_sm_classifier_distinguishes_3050_3060_4050_4090() {
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 3050 Laptop GPU", 4096, 20, false, false), RtxShaderTier::Entry);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 3060", 12288, 28, false, false), RtxShaderTier::Balanced);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 3060", 12288, 0, false, true), RtxShaderTier::Balanced);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 4050 Laptop GPU", 6144, 20, false, false), RtxShaderTier::Balanced);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 4070", 12288, 46, false, false), RtxShaderTier::Ultra);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 4090", 24576, 128, false, false), RtxShaderTier::Ultra);
        assert_eq!(classify_rtx_gpu_tier("NVIDIA GeForce RTX 5090", 32768, 170, false, false), RtxShaderTier::Ultra);

        // Esports on RTX 4090 always uses Entry fast-ray shaders and keeps texture compression ON
        let mut a4090 = make_synth_audit(24576, 2560, 1440, 240.0, true, false);
        a4090.nvidia_sm_count = 128;
        let esp = solve_tuxkart_rtx_plan(&a4090, TkGfxProfile::Competitive144, TkPhysicsPreset::OnlineSafe);
        assert_eq!(esp.shader_tier, RtxShaderTier::Entry);
        assert_eq!(plan_attr(&esp.video_attrs, "enable_texture_compression"), "true");
        assert_eq!(plan_attr(&esp.video_attrs, "max_fps"), "240");
    }

    #[test]
    fn vrr_gsync_fps_cap_subtracts_3_on_high_hz_vsync_only() {
        assert_eq!(compute_vrr_fps_cap(144.0, "1", 60, 360), 141);
        assert_eq!(compute_vrr_fps_cap(240.0, "1", 60, 360), 237);
        assert_eq!(compute_vrr_fps_cap(60.0, "1", 60, 144), 60);
        assert_eq!(compute_vrr_fps_cap(144.0, "0", 144, 360), 144);
    }

    #[test]
    fn all_three_shader_tiers_pass_validation_and_overlay_defines() {
        for (tier, gi, ssao, cs) in [
            (RtxShaderTier::Entry, "RTX_GI_RAYS 1", "RTX_SSAO_SAMPLES 6", "RTX_CONTACT_STEPS 6"),
            (RtxShaderTier::Balanced, "RTX_GI_RAYS 2", "RTX_SSAO_SAMPLES 8", "RTX_CONTACT_STEPS 8"),
            (RtxShaderTier::Ultra, "RTX_GI_RAYS 4", "RTX_SSAO_SAMPLES 12", "RTX_CONTACT_STEPS 12"),
        ] {
            let p = rtx_shader_pack_for_tier(tier);
            let ibl = &p.iter().find(|(k, _)| *k == "IBL.frag").expect("ibl").1;
            let ao = &p.iter().find(|(k, _)| *k == "ssao.frag").expect("ssao").1;
            let sh = &p.iter().find(|(k, _)| *k == "sunlightshadowpcss.frag").expect("pcss").1;
            assert!(ibl.contains(gi), "missing {gi} for {:?}", tier);
            assert!(ao.contains(ssao), "missing {ssao} for {:?}", tier);
            assert!(sh.contains(cs), "missing {cs} for {:?}", tier);
        }
    }

    #[test]
    fn configured_4k_resolution_overrides_1080p_primary_tier() {
        let mut a = make_synth_audit(6144, 1920, 1080, 144.0, true, false);
        a.cfg_width = 3840;
        a.cfg_height = 2160;
        let plan = solve_tuxkart_rtx_plan(&a, TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::ProGripDrift);
        assert_eq!(plan_attr(&plan.video_attrs, "scale_rtts_factor"), "0.850000");
        assert_eq!(plan_attr(&plan.gfx_attrs, "pcss"), "false");
    }

    #[test]
    fn xml_attr_peek_ignores_comments_and_respects_boundaries() {
        let raw = "<!-- <Video ssr=\"true\" /> -->\n<stkconfig><Video enable_ssr=\"true\" ssr=\"false\" real_width=\"3840\" /></stkconfig>";
        assert_eq!(xml_attr_peek_in_tag(raw, "<Video", "ssr"), "false");
        assert_eq!(xml_attr_peek_in_tag(raw, "<Video", "real_width"), "3840");
        assert_eq!(xml_attr_peek_in_tag(raw, "<Video", "missing"), "unset");
    }

    #[test]
    fn readonly_source_files_overlay_build_and_rebuild_succeed() {
        let base = std::env::temp_dir().join(format!("tk_rtx_ro_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let data = base.join("data");
        let sh = data.join("shaders");
        let ov = base.join("overlay");
        fs::create_dir_all(&sh).expect("mkdir sh");
        let kc = data.join("kart_characteristics.xml");
        let sc = data.join("stk_config.xml");
        let ibl = sh.join("IBL.frag");
        fs::write(&kc, "<characteristic><suspension stiffness=\"280\" rest=\"0.3\" travel=\"0.29\" exp-spring-response=\"false\" max-force=\"32000\" /></characteristic>").expect("write kc");
        fs::write(&sc, "<config><physics solver-iterations=\"4\" /><collision impulse=\"3000\" terrain-impulse=\"160\" /><skid-marks max-number=\"500\" /></config>").expect("write sc");
        fs::write(&ibl, "// old stock IBL").expect("write ibl");
        for f in [&kc, &sc, &ibl] {
            let mut perms = fs::metadata(f).expect("meta").permissions();
            perms.set_readonly(true);
            fs::set_permissions(f, perms).expect("set ro");
        }
        let r1 = build_stk_rtx_overlay(&data, &ov, TkPhysicsPreset::ProGripDrift).expect("build 1");
        assert_eq!(r1.shaders_upgraded, 1);
        assert!(r1.physics_patched);
        let r2 = build_stk_rtx_overlay(&data, &ov, TkPhysicsPreset::HyperVelocity144).expect("build 2");
        assert_eq!(r2.shaders_upgraded, 1);
        // Cleanup readonly bits on synthetic source fixture
        for f in [&kc, &sc, &ibl] { clear_readonly_attr(f); }
        clear_overlay_safely(&ov);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn fresh_install_missing_config_xml_creates_and_patches() {
        let tmp = std::env::temp_dir().join("tk_rtx_fresh_cfg_test");
        let _ = fs::remove_dir_all(&tmp);
        let cfg = tmp.join("supertuxkart").join("config-0.10").join("config.xml");
        let plan = solve_tuxkart_rtx_plan(&make_synth_audit(6144, 1920, 1080, 144.0, true, false), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::OnlineSafe);
        let _ = apply_stk_user_config(&cfg, &plan).expect("create missing config");
        let txt = fs::read_to_string(&cfg).expect("read");
        assert!(txt.contains("render_driver=\"opengl\"") && txt.contains("non_ge_fullscreen_desktop=\"true\"") && txt.contains("Degraded_IBL=\"false\""));
        assert!(!cfg.with_file_name("config.xml.tuxkartboost_rtx.orig").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn native_win32_junction_unicode_and_safe_clear() {
        let base = std::env::temp_dir().join(format!("tk_rtx_junc_café & test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let target = base.join("target dir & é");
        let overlay = base.join("overlay dir");
        fs::create_dir_all(&target).expect("mkdir target");
        fs::create_dir_all(&overlay).expect("mkdir overlay");
        let sentinel = target.join("keep_me.txt");
        fs::write(&sentinel, "INTACT").expect("write sentinel");

        let link = overlay.join("assets_link");
        create_dir_junction(&link, &target).expect("create native junction");
        assert!(is_reparse_point(&link), "expected NTFS reparse point");
        assert_eq!(fs::read_to_string(link.join("keep_me.txt")).expect("read via junction"), "INTACT");

        clear_overlay_safely(&overlay);
        assert!(!link.exists(), "junction should be removed");
        assert_eq!(fs::read_to_string(&sentinel).expect("sentinel intact"), "INTACT");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn uninstall_string_parser_handles_quoted_exe() {
        let p = parse_uninstall_string_install_dir(r#""F:\Games\SuperTuxKart 1.5\Uninstall.exe" /S"#).expect("parse");
        assert_eq!(p, PathBuf::from(r"F:\Games\SuperTuxKart 1.5"));
        let p2 = parse_uninstall_string_install_dir(r"D:\STK\Uninstall.exe").expect("parse unquoted");
        assert_eq!(p2, PathBuf::from(r"D:\STK"));
    }

    #[test]
    fn physics_presets_bullet_damping_and_online_safe_unmodified() {
        let online = physics_spec(TkPhysicsPreset::OnlineSafe);
        assert!(!online.patch_xml);
        let raw = "<suspension stiffness=\"280\" exp-spring-response=\"false\" />";
        assert_eq!(patch_kart_characteristics_xml(raw, &online), raw);

        for p in [TkPhysicsPreset::ProGripDrift, TkPhysicsPreset::HyperVelocity144, TkPhysicsPreset::RealisticHeavy] {
            let s = physics_spec(p);
            assert!(s.patch_xml && s.exp_spring);
            assert!((15.0..=30.0).contains(&s.wheel_damp_comp), "unsafe wdc={} for {:?}", s.wheel_damp_comp, p);
            assert!((25.0..=45.0).contains(&s.wheel_damp_relax), "unsafe wdr={} for {:?}", s.wheel_damp_relax, p);
            assert!((0.35..=0.70).contains(&s.zeta_comp), "bad zeta_comp={} for {:?}", s.zeta_comp, p);
            assert!((0.55..=0.92).contains(&s.zeta_relax), "bad zeta_relax={} for {:?}", s.zeta_relax, p);
            assert!((0.65..=1.05).contains(&s.zeta), "bad zeta={} for {:?}", s.zeta, p);
            assert_eq!(s.solver_iterations, 8);
        }
    }

    #[test]
    fn xml_patcher_skips_comments_and_respects_tag_and_attr_boundaries() {
        let kc = "<characteristics>\n<characteristic name=\"base\">\n<!-- <suspension stiffness=\"999\" /> <skid max=\"99\" /> -->\n<skid-marks max-number=\"500\" />\n<suspension stiffness=\"280\" rest=\"0.3\" travel=\"0.29\" exp-spring-response=\"false\" max-force=\"32000\" />\n<skid increase=\"1.05\" time-till-max=\"0.5\" max=\"2.5\" visual-time=\"0.7\" revert-visual-time=\"0.7\" post-skid-rotate-factor=\"1\" />\n<wheels damping-relaxation=\"35\" damping-compression=\"15\" />\n</characteristic>\n<characteristic name=\"ai\"><suspension stiffness=\"250\" /></characteristic>\n</characteristics>";
        let patched = patch_kart_characteristics_xml(kc, &physics_spec(TkPhysicsPreset::ProGripDrift));
        assert!(patched.contains("<!-- <suspension stiffness=\"999\" /> <skid max=\"99\" /> -->"));
        assert!(patched.contains("<skid-marks max-number=\"500\" />"));
        assert!(patched.contains("<suspension stiffness=\"360\" rest=\"0.27\" travel=\"0.24\" exp-spring-response=\"true\" max-force=\"42000\" />"));
        assert!(patched.contains("time-till-max=\"0.34\" max=\"2.85\" visual-time=\"0.48\" revert-visual-time=\"0.45\" post-skid-rotate-factor=\"0.92\""));
        assert!(patched.contains("damping-relaxation=\"34\" damping-compression=\"20\""));
        assert!(patched.contains("<characteristic name=\"ai\"><suspension stiffness=\"250\" /></characteristic>"));

        let sc = "<config><!-- <physics solver-iterations=\"99\" /> --><physics solver-iterations=\"4\" /><collision impulse=\"3000\" terrain-impulse=\"160\" /><skid-marks max-number=\"500\" /></config>";
        let sc_patched = patch_stk_config_xml(sc, &physics_spec(TkPhysicsPreset::HyperVelocity144));
        assert!(sc_patched.contains("<!-- <physics solver-iterations=\"99\" /> -->"));
        assert!(sc_patched.contains("<physics solver-iterations=\"8\" />"));
        assert!(sc_patched.contains("<collision impulse=\"2850\" terrain-impulse=\"150\" />"));
        assert!(sc_patched.contains("<skid-marks max-number=\"1500\" />"));
    }

    #[test]
    fn config_xml_patch_and_restore_roundtrip() {
        let tmp = std::env::temp_dir().join("tk_rtx_unit_cfg_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let cfg = tmp.join("config.xml");
        let orig = "<stkconfig><Video render_driver=\"vulkan\" ssr=\"false\" scale_rtts_factor=\"1.0\"/><GFX mlaa=\"true\" geometry-level=\"2\" shadows_resolution=\"512\"/></stkconfig>";
        fs::write(&cfg, orig).expect("write");
        let plan = solve_tuxkart_rtx_plan(&audit_host_and_stk(), TkGfxProfile::RtxHyperPath144, TkPhysicsPreset::ProGripDrift);
        let _ = apply_stk_user_config(&cfg, &plan).expect("apply");
        let after = fs::read_to_string(&cfg).expect("read");
        assert!(after.contains("render_driver=\"opengl\"") && after.contains("ssr=\"true\"") && after.contains("geometry-level=\"5\""));
        assert!(restore_stk_user_config(&cfg).expect("restore"));
        assert_eq!(fs::read_to_string(&cfg).expect("read orig"), orig);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tuxkart_rtx_self_test_and_seal() {
        let (ok, msg) = run_self_test();
        assert!(ok, "self-test failed: {msg}");
    }
}
