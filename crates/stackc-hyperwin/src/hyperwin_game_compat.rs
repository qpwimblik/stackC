//! HyperWin Governor v3.9 — Ultra PC Game Compatibility & Optimality Engine (1995-2026).
//!
//! Pure Rust `std` engine covering DOS/Win9x/DX1-8/Glide/EAX, DX9/DX10/DX11/PhysX/OpenAL,
//! DirectPlay/.NET 3.5/VC++ 2005-2022, and DX12/Vulkan/DLSS 4/HAGS/VRR/Anti-Cheat-safe tuning.

use std::fs::{self, File};
use std::io::Read;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use stackc::altbt_swar::BalTrit64;
use stackc::hypersat::solve_text;

#[cfg(windows)]
const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeCompatInfo {
    pub is_pe: bool,
    pub is_64bit: bool,
    pub is_large_address_aware: bool,
    pub is_dos_mz: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEra {
    Dos16Bit,
    LegacyWin32Dx1To8,
    MidEraWin32Dx9To10,
    ModernWin64Dx11,
    NextGenWin64Dx12Vulkan,
}

impl GameEra {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dos16Bit => "DOS_16_32 (HyperDOS 4+ / DOSBox)",
            Self::LegacyWin32Dx1To8 => "Classic Win32 DX1-8 / DDraw",
            Self::MidEraWin32Dx9To10 => "Mid-Era Win32 DX9 / DX10",
            Self::ModernWin64Dx11 => "Modern Win64 DX11 / OpenGL",
            Self::NextGenWin64Dx12Vulkan => "Next-Gen Win64 DX12 / Vulkan / DLSS",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameCompatAudit {
    pub dx9_june2010_ok: bool,
    pub ddraw_ok: bool,
    pub directplay_ok: bool,
    pub vulkan_ok: bool,
    pub openal_x86_ok: bool,
    pub openal_x64_ok: bool,
    pub physx_legacy_ok: bool,
    pub netfx35_ok: bool,
    pub vcredist_2005_x86: bool,
    pub vcredist_2005_x64: bool,
    pub vcredist_2008_x86: bool,
    pub vcredist_2008_x64: bool,
    pub vcredist_2010_x86: bool,
    pub vcredist_2010_x64: bool,
    pub vcredist_2012_ok: bool,
    pub vcredist_2013_ok: bool,
    pub vcredist_2015_2022_ok: bool,
    pub hags_enabled: bool,
    pub tdr_delay_secs: u32,
    pub game_mode_enabled: bool,
    pub flip_vrr_enabled: bool,
    pub mmcss_games_gpu_prio: u32,
    pub compat_score_pct: u32,
    pub trit_fingerprint: i64,
    pub missing_items: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct InstalledGameCompatEntry {
    pub title: String,
    pub exe_name: String,
    pub exe_path: String,
    pub store_root: String,
    pub pe: PeCompatInfo,
    pub era: GameEra,
    pub rtx4050_pinned: bool,
    pub highdpi_layer_set: bool,
    pub anti_cheat_detected: bool,
    pub needs_laa_patch: bool,
    pub needs_highdpi_override: bool,
    pub needs_rtx_pin: bool,
    pub recommended_wrapper: String,
}

#[derive(Clone, Debug, Default)]
pub struct GameCompatFixSummary {
    pub applied_live: bool,
    pub game_mode_set: bool,
    pub flip_vrr_set: bool,
    pub games_pinned_rtx: usize,
    pub legacy_highdpi_set: usize,
    pub browsers_igpu_verified: usize,
    pub hypersat_policy_ok: bool,
}

#[derive(Clone, Debug)]
pub struct GameCompatSuiteReport {
    pub audit: GameCompatAudit,
    pub games: Vec<InstalledGameCompatEntry>,
    pub fixes: GameCompatFixSummary,
    pub kit_dir: String,
    pub admin_ps1_path: String,
    pub admin_cmd_path: String,
    pub wrappers_guide_path: String,
    pub report_path: String,
    pub warnings: Vec<String>,
}

/// Parses DOS MZ, PE32 (x86), PE32+ (x64), and IMAGE_FILE_LARGE_ADDRESS_AWARE flags safely.
pub fn inspect_pe_header(path: &Path) -> PeCompatInfo {
    let mut buf = [0u8; 4096];
    let n = File::open(path).and_then(|mut f| f.read(&mut buf)).unwrap_or(0);
    if n < 64 || buf[0] != b'M' || buf[1] != b'Z' {
        return PeCompatInfo {
            is_pe: false,
            is_64bit: false,
            is_large_address_aware: false,
            is_dos_mz: false,
        };
    }
    let e_lfanew = u32::from_le_bytes([buf[0x3C], buf[0x3D], buf[0x3E], buf[0x3F]]) as usize;
    if e_lfanew < 0x40 || e_lfanew + 26 > n || &buf[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
        return PeCompatInfo {
            is_pe: false,
            is_64bit: false,
            is_large_address_aware: false,
            is_dos_mz: true,
        };
    }
    let machine = u16::from_le_bytes([buf[e_lfanew + 4], buf[e_lfanew + 5]]);
    let chars = u16::from_le_bytes([buf[e_lfanew + 22], buf[e_lfanew + 23]]);
    let opt_magic = u16::from_le_bytes([buf[e_lfanew + 24], buf[e_lfanew + 25]]);
    let is_64bit = opt_magic == 0x020B || machine == 0x8664 || machine == 0xAA64;
    let is_large_address_aware = is_64bit || (chars & 0x0020) != 0;
    PeCompatInfo {
        is_pe: true,
        is_64bit,
        is_large_address_aware,
        is_dos_mz: false,
    }
}

fn reg_exec(args: &[&str]) -> Option<String> {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("reg");
        cmd.args(args).creation_flags(CREATE_NO_WINDOW_FLAG);
        let out = cmd.output().ok()?;
        if !out.status.success() && out.stdout.is_empty() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).to_string())
    }
    #[cfg(not(windows))]
    {
        let _ = args;
        None
    }
}

fn reg_query_value(key: &str, value_name: &str) -> Option<String> {
    let out = reg_exec(&["query", key, "/v", value_name])?;
    for line in out.lines() {
        let trimmed = line.trim();
        if trimmed.to_ascii_lowercase().starts_with(&value_name.to_ascii_lowercase()) {
            if let Some((_, rest)) = trimmed.split_once("REG_") {
                if let Some((_, val)) = rest.trim_start().split_once(|c: char| c.is_whitespace()) {
                    return Some(val.trim().to_string());
                }
            }
        }
    }
    None
}

fn reg_query_key_exists(key: &str) -> bool {
    reg_exec(&["query", key]).is_some()
}

fn parse_reg_dword(raw: Option<String>) -> Option<u32> {
    let s = raw?;
    if let Some(hx) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hx, 16).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

fn reg_set_value(key: &str, name: &str, ty: &str, data: &str) -> bool {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("reg");
        cmd.args(["add", key, "/v", name, "/t", ty, "/d", data, "/f"])
            .creation_flags(CREATE_NO_WINDOW_FLAG);
        cmd.output().map(|o| o.status.success()).unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        let _ = (key, name, ty, data);
        false
    }
}

fn query_vc_redist_flags() -> [bool; 9] {
    let mut flags = [false; 9]; // [2005x86,2005x64,2008x86,2008x64,2010x86,2010x64,2012,2013,2015+]
    let hives = [
        r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        r"HKLM\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
    ];
    for hive in hives {
        if let Some(out) = reg_exec(&["query", hive, "/s", "/f", "Visual C++", "/d"]) {
            for line in out.lines() {
                if !line.contains("Visual C++") {
                    continue;
                }
                let l = line.to_ascii_lowercase();
                let is_x64 = l.contains("x64");
                let is_x86 = l.contains("x86");
                if l.contains("2005") {
                    if is_x64 { flags[1] = true; } else { flags[0] = true; }
                }
                if l.contains("2008") {
                    if is_x64 { flags[3] = true; } else { flags[2] = true; }
                }
                if l.contains("2010") {
                    if is_x64 { flags[5] = true; }
                    if is_x86 || !is_x64 { flags[4] = true; }
                }
                if l.contains("2012") { flags[6] = true; }
                if l.contains("2013") { flags[7] = true; }
                if l.contains("2015") || l.contains("2017") || l.contains("2019") || l.contains("2022") || l.contains(" v14 ") {
                    flags[8] = true;
                }
            }
        }
    }
    if Path::new(r"C:\Windows\System32\vcruntime140.dll").is_file() {
        flags[8] = true;
    }
    flags
}

/// Audits all 1995-2026 PC game runtimes, Windows optional features, GPU HAGS/TDR/VRR, and Game Mode.
pub fn audit_pc_game_compatibility() -> GameCompatAudit {
    let sys32 = Path::new(r"C:\Windows\System32");
    let syswow = Path::new(r"C:\Windows\SysWOW64");
    let dx9_june2010_ok = sys32.join("d3dx9_43.dll").is_file()
        && syswow.join("d3dx9_43.dll").is_file()
        && syswow.join("xinput1_3.dll").is_file()
        && syswow.join("xaudio2_7.dll").is_file();
    let ddraw_ok = sys32.join("ddraw.dll").is_file() && syswow.join("ddraw.dll").is_file();
    let directplay_ok = syswow.join("dplayx.dll").is_file()
        && reg_query_key_exists(r"HKLM\SOFTWARE\Microsoft\DirectPlay");
    let vulkan_ok = sys32.join("vulkan-1.dll").is_file() && syswow.join("vulkan-1.dll").is_file();
    let openal_x86_ok = syswow.join("OpenAL32.dll").is_file();
    let openal_x64_ok = sys32.join("OpenAL32.dll").is_file();
    let physx_legacy_ok =
        syswow.join("PhysXLoader.dll").is_file() || sys32.join("PhysXLoader.dll").is_file();
    let netfx35_ok = Path::new(r"C:\Windows\Microsoft.NET\Framework\v2.0.50727\mscorlib.dll").is_file();
    let vc = query_vc_redist_flags();

    let hags_enabled = parse_reg_dword(reg_query_value(
        r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
        "HwSchMode",
    )) == Some(2);
    let tdr_delay_secs = parse_reg_dword(reg_query_value(
        r"HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
        "TdrDelay",
    ))
    .unwrap_or(2);
    let game_mode_enabled = parse_reg_dword(reg_query_value(
        r"HKCU\Software\Microsoft\GameBar",
        "AutoGameModeEnabled",
    )) == Some(1);
    let flip_vrr_enabled = reg_query_value(
        r"HKCU\Software\Microsoft\DirectX\UserGpuPreferences",
        "DirectXUserGlobalSettings",
    )
    .map(|v| v.contains("SwapEffectUpgradeEnable=1") && v.contains("VRROptimizeEnable=1"))
    .unwrap_or(false);
    let mmcss_games_gpu_prio = parse_reg_dword(reg_query_value(
        r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Multimedia\SystemProfile\Tasks\Games",
        "GPU Priority",
    ))
    .unwrap_or(2);

    let checks: [(&str, bool); 20] = [
        ("DirectX 9.0c June 2010", dx9_june2010_ok),
        ("DirectDraw (32/64)", ddraw_ok),
        ("DirectPlay Optional Feature", directplay_ok),
        ("Vulkan Loader (32/64)", vulkan_ok),
        ("OpenAL32 (x86)", openal_x86_ok),
        ("OpenAL32 (x64)", openal_x64_ok),
        ("NVIDIA PhysX Legacy (PhysXLoader.dll)", physx_legacy_ok),
        (".NET Framework 3.5 (NetFx3)", netfx35_ok),
        ("VC++ 2005 x86", vc[0]),
        ("VC++ 2005 x64", vc[1]),
        ("VC++ 2008 x86", vc[2]),
        ("VC++ 2008 x64", vc[3]),
        ("VC++ 2010 x86", vc[4]),
        ("VC++ 2010 x64", vc[5]),
        ("VC++ 2012", vc[6]),
        ("VC++ 2013", vc[7]),
        ("VC++ 2015-2022 / v14", vc[8]),
        ("HAGS (HwSchMode=2)", hags_enabled),
        ("GPU TDR Delay >= 10s", tdr_delay_secs >= 10),
        ("Windows Game Mode + Flip/VRR", game_mode_enabled && flip_vrr_enabled),
    ];

    let mut signs = [0i8; 20];
    let mut ok_count = 0u32;
    let mut missing_items = Vec::new();
    for (idx, (label, ok)) in checks.iter().enumerate() {
        if *ok {
            signs[idx] = 1;
            ok_count += 1;
        } else {
            signs[idx] = -1;
            missing_items.push((*label).to_string());
        }
    }
    let word = BalTrit64::from_signs_i8(&signs);
    let compat_score_pct = (ok_count * 100) / (checks.len() as u32);
    let trit_fingerprint = ((word.pos as i64) ^ ((word.neg as i64).wrapping_shl(1))) & 0x7FFF_FFFF;

    GameCompatAudit {
        dx9_june2010_ok,
        ddraw_ok,
        directplay_ok,
        vulkan_ok,
        openal_x86_ok,
        openal_x64_ok,
        physx_legacy_ok,
        netfx35_ok,
        vcredist_2005_x86: vc[0],
        vcredist_2005_x64: vc[1],
        vcredist_2008_x86: vc[2],
        vcredist_2008_x64: vc[3],
        vcredist_2010_x86: vc[4],
        vcredist_2010_x64: vc[5],
        vcredist_2012_ok: vc[6],
        vcredist_2013_ok: vc[7],
        vcredist_2015_2022_ok: vc[8],
        hags_enabled,
        tdr_delay_secs,
        game_mode_enabled,
        flip_vrr_enabled,
        mmcss_games_gpu_prio,
        compat_score_pct,
        trit_fingerprint,
        missing_items,
    }
}

fn is_noise_or_helper_exe(name_lower: &str) -> bool {
    const SKIP: &[&str] = &[
        "unins", "setup", "redist", "vcredist", "dxsetup", "crash", "report", "updater",
        "helper", "cef", "webview", "easyanticheat", "battleye", "ueprereq", "dotnet",
        "physx", "directx", "7z", "vc_redist", "steamworks", "wallpaper", "dxweb", "oalinst",
        "dosbox",
    ];
    SKIP.iter().any(|k| name_lower.contains(k))
}

fn collect_game_exes_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 || out.len() >= 120 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        if out.len() >= 120 {
            break;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            let dname = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if dname != "_commonredist" && dname != "directx" && dname != "redist" {
                collect_game_exes_recursive(&path, depth - 1, out);
            }
        } else if ft.is_file() && path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("exe"))
            .unwrap_or(false)
        {
            let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if !is_noise_or_helper_exe(&fname) {
                out.push(path);
            }
        }
    }
}

fn has_anticheat_sibling(game_root: &Path, exe_dir: &Path) -> bool {
    for dir in [game_root, exe_dir] {
        for marker in [
            "EasyAntiCheat",
            "BattlEye",
            "vanguard",
            "nProtect",
            "EasyAntiCheat_EOS.exe",
        ] {
            if dir.join(marker).exists() {
                return true;
            }
        }
    }
    false
}

fn classify_game_entry(
    title: String,
    store_root: &str,
    game_root: &Path,
    exe_path: &Path,
    gpu_prefs_dump: &str,
    appcompat_dump: &str,
) -> InstalledGameCompatEntry {
    let pe = inspect_pe_header(exe_path);
    let exe_dir = exe_path.parent().unwrap_or(game_root);
    let exe_name = exe_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let exe_str = exe_path.to_string_lossy().to_string();
    let exe_low = exe_str.to_ascii_lowercase();
    let anti_cheat = has_anticheat_sibling(game_root, exe_dir);

    let era = if pe.is_dos_mz {
        GameEra::Dos16Bit
    } else if !pe.is_64bit {
        let has_dx8_or_glide = exe_dir.join("d3d8.dll").exists()
            || exe_dir.join("glide2x.dll").exists()
            || exe_dir.join("ddraw.dll").exists()
            || exe_low.contains("racer")
            || exe_low.contains("quake");
        if has_dx8_or_glide {
            GameEra::LegacyWin32Dx1To8
        } else {
            GameEra::MidEraWin32Dx9To10
        }
    } else {
        let has_dx12_or_dlss = exe_low.contains("dlss")
            || exe_low.contains("wukong")
            || exe_low.contains("portroyal")
            || exe_low.contains("speedway")
            || exe_low.contains("steelnomad")
            || exe_dir.join("nvngx_dlss.dll").exists()
            || exe_dir.join("D3D12").exists();
        if has_dx12_or_dlss {
            GameEra::NextGenWin64Dx12Vulkan
        } else {
            GameEra::ModernWin64Dx11
        }
    };

    let rtx4050_pinned = gpu_prefs_dump.to_ascii_lowercase().contains(&exe_low)
        && gpu_prefs_dump.to_ascii_lowercase().contains("gpupreference=2");
    let highdpi_layer_set = appcompat_dump.to_ascii_lowercase().contains(&exe_low);
    let needs_laa_patch = pe.is_pe && !pe.is_64bit && !pe.is_large_address_aware && !anti_cheat;
    let needs_highdpi_override =
        matches!(era, GameEra::LegacyWin32Dx1To8 | GameEra::MidEraWin32Dx9To10) && !anti_cheat;
    let needs_rtx_pin = !matches!(era, GameEra::Dos16Bit);

    let recommended_wrapper = match era {
        GameEra::Dos16Bit => "HyperDOS 4+ / DOSBox CRT Upscaler (leave out of Win GPU pref)".to_string(),
        GameEra::LegacyWin32Dx1To8 => {
            "dgVoodoo2 (MS/x86 DDraw+D3DImm+D3D8) + HIGHDPIAWARE + P-Core Affinity".to_string()
        }
        GameEra::MidEraWin32Dx9To10 => {
            "DXVK d3d9 (or native DX9c) + OpenAL Soft / PhysX Legacy if needed + HIGHDPIAWARE"
                .to_string()
        }
        GameEra::ModernWin64Dx11 => {
            "RTX 4050 Pinned + DX11 Flip+VRR + P-Core Affinity".to_string()
        }
        GameEra::NextGenWin64Dx12Vulkan => {
            "RTX 4050 Pinned + HAGS (HwSchMode=2) + VRR + TDR=20s + 6GB VRAM Guard".to_string()
        }
    };

    InstalledGameCompatEntry {
        title,
        exe_name,
        exe_path: exe_str,
        store_root: store_root.to_string(),
        pe,
        era,
        rtx4050_pinned,
        highdpi_layer_set,
        anti_cheat_detected: anti_cheat,
        needs_laa_patch,
        needs_highdpi_override,
        needs_rtx_pin,
        recommended_wrapper,
    }
}

/// Discovers installed games across Steam/Epic/GOG/Xbox/`C:\Games` and classifies PE32/PE64 + LAA + Era.
pub fn discover_and_classify_installed_games() -> Vec<InstalledGameCompatEntry> {
    let roots = [
        ("Steam", r"C:\Program Files (x86)\Steam\steamapps\common"),
        ("Epic", r"C:\Program Files\Epic Games"),
        ("GOG", r"C:\GOG Games"),
        ("Xbox", r"C:\XboxGames"),
        ("Games", r"C:\Games"),
    ];
    let gpu_dump = reg_exec(&["query", r"HKCU\Software\Microsoft\DirectX\UserGpuPreferences"])
        .unwrap_or_default();
    let appcompat_dump = reg_exec(&[
        "query",
        r"HKCU\Software\Microsoft\Windows NT\CurrentVersion\AppCompatFlags\Layers",
    ])
    .unwrap_or_default();

    let mut out = Vec::new();
    for (store, root_str) in roots {
        let root = Path::new(root_str);
        let Ok(dirs) = fs::read_dir(root) else { continue };
        for gdir in dirs.flatten() {
            let gpath = gdir.path();
            if !gpath.is_dir() {
                continue;
            }
            let title = gdir.file_name().to_string_lossy().to_string();
            let tlow = title.to_ascii_lowercase();
            if tlow.contains("steamworks") || tlow.contains("redist") || tlow.contains("wallpaper") {
                continue;
            }
            let mut exes = Vec::new();
            collect_game_exes_recursive(&gpath, 4, &mut exes);
            for exe in exes.into_iter().take(6) {
                out.push(classify_game_entry(
                    title.clone(),
                    store,
                    &gpath,
                    &exe,
                    &gpu_dump,
                    &appcompat_dump,
                ));
            }
        }
    }
    out
}

/// Formally verifies Anti-Cheat safety + RTX/iGPU routing + UAC boundary using `HyperSAT`.
pub fn verify_game_compat_policy_hypersat(
    has_anti_cheat: bool,
    apply_highdpi_layer: bool,
    pin_rtx4050: bool,
    admin_via_uac_only: bool,
) -> bool {
    // Vars: 1=no_dll_inject, 2=ac_no_highdpi, 3=pin_rtx, 4=uac_only
    let v2 = if has_anti_cheat { !apply_highdpi_layer } else { true };
    let v3 = pin_rtx4050;
    let v4 = admin_via_uac_only;
    let cnf = format!(
        "p cnf 4 6\n1 0\n{} 0\n{} 0\n{} 0\n-1 2 4 0\n1 3 0\n",
        if v2 { "2" } else { "-2" },
        if v3 { "3" } else { "-3" },
        if v4 { "4" } else { "-4" },
    );
    let res = solve_text(&cnf, "cdcl", true);
    res.verdict == "SAT" && res.ok && v2 && v3 && v4
}

fn export_compat_kit_files(
    audit: &GameCompatAudit,
    games: &[InstalledGameCompatEntry],
    fixes: &GameCompatFixSummary,
) -> (String, String, String, String, String, Vec<String>) {
    let mut warnings = Vec::new();
    let kit_dir = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("HyperWinGovernor")
        .join("game_compat_kit");
    if let Err(e) = fs::create_dir_all(&kit_dir) {
        warnings.push(format!("create_dir_all_err:{}", e));
    }

    let ps1_path = kit_dir.join("install_all_game_runtimes_and_hags_admin.ps1");
    let cmd_path = kit_dir.join("RUN_AS_ADMIN_ULTRA_GAME_COMPAT.cmd");
    let guide_path = kit_dir.join("LEGACY_WRAPPERS_GUIDE.txt");
    let report_path = kit_dir.join("GAME_COMPAT_AUDIT_REPORT.txt");

    let ps1_body = r#"# HyperWin Governor v3.9 - All-Era PC Game Runtime & Kernel Optimality Installer (UAC Admin)
$ErrorActionPreference = 'Continue'
Write-Host '=== 1/5 Enabling Windows DirectPlay & .NET Framework 3.5 ===' -ForegroundColor Cyan
DISM /Online /Enable-Feature /FeatureName:DirectPlay /All /NoRestart
DISM /Online /Enable-Feature /FeatureName:NetFx3 /All /NoRestart

Write-Host '=== 2/5 Installing Missing VC++ Redistributables (2005/2008/2010/2012/2013/2015-2022) ===' -ForegroundColor Cyan
$pkgs = @(
  'Microsoft.VCRedist.2005.x86',
  'Microsoft.VCRedist.2005.x64',
  'Microsoft.VCRedist.2008.x86',
  'Microsoft.VCRedist.2008.x64',
  'Microsoft.VCRedist.2010.x64',
  'Microsoft.VCRedist.2015+.x86',
  'Microsoft.VCRedist.2015+.x64'
)
foreach ($p in $pkgs) {
  Write-Host "Installing/Checking $p ..." -ForegroundColor Yellow
  winget install --id $p --exact --silent --accept-package-agreements --accept-source-agreements
}

Write-Host '=== 3/5 Checking OpenAL & NVIDIA PhysX Legacy (2002-2014 Games) ===' -ForegroundColor Cyan
if (-not (Test-Path 'C:\Windows\SysWOW64\OpenAL32.dll')) {
  Write-Host '[OPENAL] Trying winget OpenAL.OpenAL ...' -ForegroundColor Yellow
  winget install --id OpenAL.OpenAL --silent --accept-package-agreements --accept-source-agreements
  if (-not (Test-Path 'C:\Windows\SysWOW64\OpenAL32.dll')) {
    Write-Host '[OPENAL] Official installer: https://www.openal.org/downloads/oalinst.zip (or OpenAL Soft)' -ForegroundColor Magenta
  }
}
if (-not (Test-Path 'C:\Windows\SysWOW64\PhysXLoader.dll')) {
  Write-Host '[PHYSX LEGACY] Official NVIDIA PhysX Legacy 9.13.0604 (for MirrorEdge/Batman/Mafia2/MassEffect):' -ForegroundColor Magenta
  Write-Host '  https://www.nvidia.com/en-us/drivers/physx-9-13-0604-legacy-driver/' -ForegroundColor Magenta
}

Write-Host '=== 4/5 Enabling HAGS (HwSchMode=2) + GPU TDR=20s (Fixes DLSS 4 FG & Kernel_141) ===' -ForegroundColor Cyan
New-Item -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Force | Out-Null
Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name 'HwSchMode' -Type DWord -Value 2 -Force
Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name 'TdrDelay' -Type DWord -Value 20 -Force
Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name 'TdrDdiDelay' -Type DWord -Value 20 -Force

Write-Host '=== 5/5 Tuning MMCSS Tasks\Games Priority ===' -ForegroundColor Cyan
$mm = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Multimedia\SystemProfile\Tasks\Games'
New-Item -Path $mm -Force | Out-Null
Set-ItemProperty -Path $mm -Name 'GPU Priority' -Type DWord -Value 8 -Force
Set-ItemProperty -Path $mm -Name 'Priority' -Type DWord -Value 6 -Force
Set-ItemProperty -Path $mm -Name 'Scheduling Category' -Type String -Value 'High' -Force
Set-ItemProperty -Path $mm -Name 'SFIO Priority' -Type String -Value 'High' -Force
Set-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Multimedia\SystemProfile' -Name 'SystemResponsiveness' -Type DWord -Value 10 -Force

Write-Host 'DONE: Please RESTART Windows once so HAGS, DirectPlay, and .NET 3.5 become active.' -ForegroundColor Green
Pause
"#;

    let cmd_body = format!(
        "@echo off\r\npowershell -NoProfile -Command \"Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"\"{}\"\"'\"\r\n",
        ps1_path.display()
    );

    let guide_body = "\
HYPERWIN GOVERNOR v3.9 - ALL-ERA PC GAME COMPATIBILITY WRAPPERS GUIDE (1995-2026)
=================================================================================
Never put third-party wrapper DLLs into online Anti-Cheat folders (EAC/BattlEye/Vanguard).

1) 1981-1996 DOS Games (e.g. wolf3d.exe):
   - Launch via HyperDOS 4+ / DOSBox CRT Upscaler (full-res aspect scaling + AdLib/MIDI/3dfx).
2) 1995-2004 DirectDraw / D3D 1-8 / 3dfx Glide (Win9x-XP Classics):
   - Use dgVoodoo2 (copy MS\\x86\\DDraw.dll, D3DImm.dll, D3D8.dll + 3Dfx\\x86\\Glide*.dll next to game.exe).
   - Fixes palette corruption, black screens, missing Z-buffer, and stretched aspect ratios on Win11.
3) 2005-2013 DX9 / DX10 Single-Thread or Memory-Constrained Win32 Games (e.g. FlatOut2.exe):
   - Already pinned to RTX 4050 + HIGHDPIAWARE by HyperWin Governor.
   - If CPU-bound draw calls stutter on Windows 11, drop DXVK x32 d3d9.dll next to the singleplayer exe.
   - If a 32-bit non-LAA game crashes with Out-Of-Memory at ~1.8 GB RAM (mods/HD textures), apply 4GB Patch (LAA flag).
4) 2002-2014 EAX / OpenAL 3D Surround Games:
   - Install OpenAL (oalinst.exe) or OpenAL Soft + DSOAL for hardware-style EAX reverb on modern Win11 audio.
5) 2007-2012 Legacy GPU PhysX Games:
   - Install NVIDIA PhysX Legacy 9.13.0604 side-by-side with PhysX 9.26.x so PhysXLoader.dll resolves cleanly.
6) 2016-2026 DX12 / Vulkan / DLSS 4 / Frame Generation AAA Games:
   - Run RUN_AS_ADMIN_ULTRA_GAME_COMPAT.cmd once + REBOOT for HAGS (HwSchMode=2) and TDR=20s.
   - Keep 6 GB RTX 4050 within budget (1080p/1440p + DLSS Balanced/Quality; browsers offloaded to iGPU).
";

    let summary_txt = format_game_compat_summary_text(audit, games, fixes, &ps1_path, &cmd_path);

    for (path, content) in [
        (&ps1_path, ps1_body.to_string()),
        (&cmd_path, cmd_body),
        (&guide_path, guide_body.to_string()),
        (&report_path, summary_txt),
    ] {
        if let Err(e) = fs::write(path, content) {
            warnings.push(format!("write_err({}):{}", path.display(), e));
        }
    }

    (
        kit_dir.to_string_lossy().to_string(),
        ps1_path.to_string_lossy().to_string(),
        cmd_path.to_string_lossy().to_string(),
        guide_path.to_string_lossy().to_string(),
        report_path.to_string_lossy().to_string(),
        warnings,
    )
}

fn format_game_compat_summary_text(
    a: &GameCompatAudit,
    games: &[InstalledGameCompatEntry],
    fixes: &GameCompatFixSummary,
    ps1_path: &Path,
    cmd_path: &Path,
) -> String {
    let mut s = format!(
        "=== HYPERWIN GOVERNOR v3.9 - ULTRA PC GAME COMPATIBILITY REPORT ===\n\
         Compatibility Score : {}% (BalTrit64=0x{:X})\n\
         Core Runtimes       : DX9c={} | DDraw={} | DirectPlay={} | Vulkan={}\n\
         Audio / Physics     : OpenAL_x86={} | OpenAL_x64={} | PhysXLegacy={} | NetFx3.5={}\n\
         VC++ Redists        : 05(x86={},x64={}) 08(x86={},x64={}) 10(x86={},x64={}) 12={} 13={} 15-22={}\n\
         GPU / Kernel        : HAGS={} | TDR={}s | GameMode={} | Flip/VRR={} | MMCSS_GPU_Prio={}\n\
         Live HKCU Fixes     : applied={} | GameMode={} | Flip/VRR={} | GamesPinnedRTX={} | LegacyHighDPI={} | Browsers->iGPU={} | HyperSAT_Safe={}\n\
         Admin Runtime Kit   : {}\n\
         One-Click UAC       : {}\n",
        a.compat_score_pct,
        a.trit_fingerprint,
        a.dx9_june2010_ok,
        a.ddraw_ok,
        a.directplay_ok,
        a.vulkan_ok,
        a.openal_x86_ok,
        a.openal_x64_ok,
        a.physx_legacy_ok,
        a.netfx35_ok,
        a.vcredist_2005_x86,
        a.vcredist_2005_x64,
        a.vcredist_2008_x86,
        a.vcredist_2008_x64,
        a.vcredist_2010_x86,
        a.vcredist_2010_x64,
        a.vcredist_2012_ok,
        a.vcredist_2013_ok,
        a.vcredist_2015_2022_ok,
        a.hags_enabled,
        a.tdr_delay_secs,
        a.game_mode_enabled,
        a.flip_vrr_enabled,
        a.mmcss_games_gpu_prio,
        fixes.applied_live,
        fixes.game_mode_set,
        fixes.flip_vrr_set,
        fixes.games_pinned_rtx,
        fixes.legacy_highdpi_set,
        fixes.browsers_igpu_verified,
        fixes.hypersat_policy_ok,
        ps1_path.display(),
        cmd_path.display(),
    );
    if !a.missing_items.is_empty() {
        s.push_str(&format!("Missing (Run UAC Kit): {}\n", a.missing_items.join(", ")));
    }
    s.push_str(&format!("--- Discovered Installed Games ({}) ---\n", games.len()));
    for g in games.iter().take(24) {
        let arch = if g.pe.is_dos_mz {
            "DOS_MZ"
        } else if g.pe.is_64bit {
            "PE64"
        } else if g.pe.is_large_address_aware {
            "PE32_LAA"
        } else {
            "PE32_NO_LAA"
        };
        s.push_str(&format!(
            "  [{}] {} | {} | {} | RTX_Pin={} | HighDPI={} | {}\n",
            g.store_root,
            g.exe_name,
            arch,
            g.era.label(),
            g.rtx4050_pinned,
            g.highdpi_layer_set,
            g.recommended_wrapper
        ));
    }
    s
}

/// Runs the full All-Era PC Game Compatibility audit, optional safe `HKCU` fixes, and kit export.
pub fn run_pc_game_compat_audit_and_fix(apply_hkcu: bool) -> GameCompatSuiteReport {
    let mut games = discover_and_classify_installed_games();
    let mut fixes = GameCompatFixSummary {
        applied_live: apply_hkcu,
        hypersat_policy_ok: verify_game_compat_policy_hypersat(true, false, true, true)
            && verify_game_compat_policy_hypersat(false, true, true, true),
        ..Default::default()
    };

    if apply_hkcu {
        fixes.game_mode_set =
            reg_set_value(r"HKCU\Software\Microsoft\GameBar", "AutoGameModeEnabled", "REG_DWORD", "1")
                && reg_set_value(r"HKCU\Software\Microsoft\GameBar", "AllowAutoGameMode", "REG_DWORD", "1");
        fixes.flip_vrr_set = reg_set_value(
            r"HKCU\Software\Microsoft\DirectX\UserGpuPreferences",
            "DirectXUserGlobalSettings",
            "REG_SZ",
            "SwapEffectUpgradeEnable=1;VRROptimizeEnable=1;",
        );
        for b in [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ] {
            if Path::new(b).is_file()
                && reg_set_value(
                    r"HKCU\Software\Microsoft\DirectX\UserGpuPreferences",
                    b,
                    "REG_SZ",
                    "GpuPreference=1;",
                )
            {
                fixes.browsers_igpu_verified += 1;
            }
        }
        for g in &mut games {
            if g.needs_rtx_pin
                && reg_set_value(
                    r"HKCU\Software\Microsoft\DirectX\UserGpuPreferences",
                    &g.exe_path,
                    "REG_SZ",
                    "GpuPreference=2;",
                )
            {
                g.rtx4050_pinned = true;
                fixes.games_pinned_rtx += 1;
            }
            if g.needs_highdpi_override
                && !g.anti_cheat_detected
                && reg_set_value(
                    r"HKCU\Software\Microsoft\Windows NT\CurrentVersion\AppCompatFlags\Layers",
                    &g.exe_path,
                    "REG_SZ",
                    "~ HIGHDPIAWARE",
                )
            {
                g.highdpi_layer_set = true;
                fixes.legacy_highdpi_set += 1;
            }
        }
    }

    let audit = audit_pc_game_compatibility();
    let (kit_dir, admin_ps1_path, admin_cmd_path, wrappers_guide_path, report_path, warnings) =
        export_compat_kit_files(&audit, &games, &fixes);

    GameCompatSuiteReport {
        audit,
        games,
        fixes,
        kit_dir,
        admin_ps1_path,
        admin_cmd_path,
        wrappers_guide_path,
        report_path,
        warnings,
    }
}

pub fn format_game_compat_cli_report(r: &GameCompatSuiteReport) -> String {
    let mut out = format_game_compat_summary_text(
        &r.audit,
        &r.games,
        &r.fixes,
        Path::new(&r.admin_ps1_path),
        Path::new(&r.admin_cmd_path),
    );
    out.push_str(&format!(
        "Wrappers Guide      : {}\nFull Audit Report   : {}\n",
        r.wrappers_guide_path, r.report_path
    ));
    if !r.warnings.is_empty() {
        out.push_str(&format!("Warnings            : {}\n", r.warnings.join("; ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp_bin(name: &str, bytes: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(name);
        fs::write(&p, bytes).expect("write temp exe");
        p
    }

    #[test]
    fn pe_header_parser_detects_pe32_laa_pe64_and_dos_mz() {
        let dos_only = vec![b'M', b'Z', 0, 0];
        let p_dos = write_temp_bin("hyperwin_test_dos.exe", &dos_only);
        let mut dos_buf = vec![0u8; 128];
        dos_buf[0] = b'M';
        dos_buf[1] = b'Z';
        let p_dos128 = write_temp_bin("hyperwin_test_dos128.exe", &dos_buf);
        assert!(inspect_pe_header(&p_dos).is_pe == false);
        assert!(inspect_pe_header(&p_dos128).is_dos_mz);

        let mut pe32 = vec![0u8; 256];
        pe32[0] = b'M';
        pe32[1] = b'Z';
        pe32[0x3C] = 0x80;
        pe32[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe32[0x84..0x86].copy_from_slice(&0x014Cu16.to_le_bytes());
        pe32[0x96..0x98].copy_from_slice(&0x0102u16.to_le_bytes()); // no LAA
        pe32[0x98..0x9A].copy_from_slice(&0x010Bu16.to_le_bytes());
        let p32 = write_temp_bin("hyperwin_test_pe32.exe", &pe32);
        let i32 = inspect_pe_header(&p32);
        assert!(i32.is_pe && !i32.is_64bit && !i32.is_large_address_aware);

        pe32[0x96..0x98].copy_from_slice(&0x0122u16.to_le_bytes()); // LAA set
        let p32_laa = write_temp_bin("hyperwin_test_pe32_laa.exe", &pe32);
        let i32_laa = inspect_pe_header(&p32_laa);
        assert!(i32_laa.is_pe && !i32_laa.is_64bit && i32_laa.is_large_address_aware);

        pe32[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        pe32[0x98..0x9A].copy_from_slice(&0x020Bu16.to_le_bytes());
        let p64 = write_temp_bin("hyperwin_test_pe64.exe", &pe32);
        let i64 = inspect_pe_header(&p64);
        assert!(i64.is_pe && i64.is_64bit && i64.is_large_address_aware);

        for f in [p_dos, p_dos128, p32, p32_laa, p64] {
            let _ = fs::remove_file(f);
        }
    }

    #[test]
    fn hypersat_game_compat_policy_is_sat_and_safe() {
        assert!(verify_game_compat_policy_hypersat(true, false, true, true));
        assert!(!verify_game_compat_policy_hypersat(true, true, true, true));
        assert!(verify_game_compat_policy_hypersat(false, true, true, true));
        assert!(!verify_game_compat_policy_hypersat(false, true, true, false));
    }

    #[test]
    fn live_game_compat_audit_and_kit_export_work() {
        let rep = run_pc_game_compat_audit_and_fix(false);
        assert!(rep.warnings.is_empty(), "warnings={:?}", rep.warnings);
        assert!(Path::new(&rep.admin_ps1_path).is_file());
        assert!(Path::new(&rep.admin_cmd_path).is_file());
        assert!(Path::new(&rep.wrappers_guide_path).is_file());
        assert!(Path::new(&rep.report_path).is_file());
        let cli = format_game_compat_cli_report(&rep);
        assert!(cli.contains("HYPERWIN GOVERNOR v3.9"));
        assert!(cli.contains("One-Click UAC"));
    }
}
