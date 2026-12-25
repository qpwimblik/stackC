//! Raspberry Pi 400 Wine Compatibility Solver (`Win 3.1` -> `Win 11`) powered by
//! `HyperSAT` (`hypersat::solve_clauses`) & `BalTrit64` Kleene 3-valued gate scoring.
//!
//! Solves conflict-free Box64 Dynarec, Wine WoW64, `otvdm` Win16 bridge, VideoCore VI
//! (`DXVK/V3DV`, `WineD3D GLES`, `cnc-ddraw`), and 4 GB RAM ZRAM/swap configurations
//! across the full Windows software backlog (`Win11`, `Win10`, `Win7`, `WinXP`, `Win98`,
//! `Win95`, and `Win3.1`), plus binary PE/NE era detection and curated open-source &
//! Chrome-for-Windows benchmark recipes.

use crate::altbt_swar::BalTrit64;
use crate::hypersat::solve_clauses;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pi400WinEra {
    Win11,
    Win10,
    Win7,
    WinXP,
    Win98,
    Win95,
    Win31,
}

impl Pi400WinEra {
    pub const ALL: [Pi400WinEra; 7] = [
        Self::Win11,
        Self::Win10,
        Self::Win7,
        Self::WinXP,
        Self::Win98,
        Self::Win95,
        Self::Win31,
    ];

    pub fn pi400_era_from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "win11" | "windows11" | "11" => Some(Self::Win11),
            "win10" | "windows10" | "10" => Some(Self::Win10),
            "win7" | "windows7" | "7" => Some(Self::Win7),
            "winxp" | "xp" | "windowsxp" => Some(Self::WinXP),
            "win98" | "98" | "windows98" => Some(Self::Win98),
            "win95" | "95" | "windows95" => Some(Self::Win95),
            "win31" | "win3.1" | "3.1" | "win16" | "16" => Some(Self::Win31),
            _ => None,
        }
    }

    pub fn pi400_era_label(self) -> &'static str {
        match self {
            Self::Win11 => "Windows 11 (x64 WoW64)",
            Self::Win10 => "Windows 10 (x64 WoW64)",
            Self::Win7 => "Windows 7 (SP1 DX11)",
            Self::WinXP => "Windows XP (SP3 DirectX 9)",
            Self::Win98 => "Windows 98 SE (Retro DDraw)",
            Self::Win95 => "Windows 95 (OSR2 Classic)",
            Self::Win31 => "Windows 3.1 (Win16 NE Bridge)",
        }
    }

    pub fn pi400_wine_ver(self) -> &'static str {
        match self {
            Self::Win11 => "win11",
            Self::Win10 => "win10",
            Self::Win7 => "win7",
            Self::WinXP => "winxp",
            Self::Win98 => "win98",
            Self::Win95 => "win95",
            Self::Win31 => "win31",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pi400GfxBackend {
    DxvkV3dv,
    WineD3dGles,
    CncDdraw,
    GdiWin16,
}

impl Pi400GfxBackend {
    pub fn pi400_gfx_label(self) -> &'static str {
        match self {
            Self::DxvkV3dv => "DXVK -> Mesa V3DV Vulkan 1.2",
            Self::WineD3dGles => "WineD3D -> VideoCore VI OpenGL ES / Zink",
            Self::CncDdraw => "cnc-ddraw 2D Shader Upscaler",
            Self::GdiWin16 => "Win16 GDI / otvdm Surface Bridge",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pi400RuntimePlan {
    pub era: Pi400WinEra,
    pub sat_ok: bool,
    pub use_box64: bool,
    pub use_wine_wow64: bool,
    pub use_otvdm_win16: bool,
    pub use_zram_swap: bool,
    pub use_ptz2_bottles: bool,
    pub gfx_backend: Pi400GfxBackend,
    pub min_swap_mb: u32,
    pub box64_env: Vec<(&'static str, &'static str)>,
    pub wine_env: Vec<(&'static str, &'static str)>,
    pub extra_cli_flags: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct Pi400CompatScorecard {
    pub word: BalTrit64,
    pub ready_lanes: u32,
    pub fallback_lanes: u32,
    pub blocked_lanes: u32,
    pub kleene_all_ok: bool,
}

#[derive(Clone, Debug)]
pub struct Pi400AppRecipe {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub era: Pi400WinEra,
    pub url: &'static str,
    pub filename: &'static str,
    pub is_benchmark: bool,
    pub needs_chrome_flags: bool,
    pub summary: &'static str,
}

/// Solves a conflict-free Pi 400 runtime plan for any Windows era using `HyperSAT`.
///
/// Boolean SAT variables (1..=11):
/// 1: BOX64_ENABLED, 2: WOW64_ENABLED, 3: OTVDM_WIN16, 4: DXVK_V3DV,
/// 5: WINED3D_GLES, 6: CNC_DDRAW, 7: GDI_WIN16, 8: ZRAM_SWAP_2G,
/// 9: STRONGMEM_STRICT, 10: WEAKBARRIER_RELAXED, 11: PTZ2_BOTTLE_CACHE.
pub fn pi400_solve_runtime_plan(
    era: Pi400WinEra,
    has_vulkan_v3dv: bool,
    is_chromium_like: bool,
) -> Pi400RuntimePlan {
    let mut clauses: Vec<Vec<i32>> = vec![
        // Box64 + Wine WoW64 + PTZ2 bottle storage always active on Pi 400 ARM64
        vec![1],
        vec![2],
        vec![11],
        // Exactly one graphics backend active (at-least-one + pairwise mutex)
        vec![4, 5, 6, 7],
        vec![-4, -5],
        vec![-4, -6],
        vec![-4, -7],
        vec![-5, -6],
        vec![-5, -7],
        vec![-6, -7],
        // Box64 memory ordering cannot be simultaneously strict and relaxed
        vec![-9, -10],
        vec![9, 10],
        // otvdm implies GDI_WIN16 and forbids DXVK/cnc-ddraw
        vec![-3, 7],
        vec![-7, 3],
        // Chromium / modern Win11 always requires ZRAM >= 2 GB and StrongMem=1
        vec![-8, 9],
    ];

    match era {
        Pi400WinEra::Win11 | Pi400WinEra::Win10 => {
            clauses.push(vec![8]);
            clauses.push(vec![9]);
            if has_vulkan_v3dv && !is_chromium_like {
                clauses.push(vec![4]);
            } else {
                clauses.push(vec![5]);
            }
        }
        Pi400WinEra::Win7 => {
            clauses.push(vec![8]);
            clauses.push(vec![9]);
            if has_vulkan_v3dv && !is_chromium_like {
                clauses.push(vec![4]);
            } else {
                clauses.push(vec![5]);
            }
        }
        Pi400WinEra::WinXP => {
            clauses.push(vec![10]);
            clauses.push(vec![5]);
        }
        Pi400WinEra::Win98 | Pi400WinEra::Win95 => {
            clauses.push(vec![6]);
            clauses.push(vec![10]);
        }
        Pi400WinEra::Win31 => {
            clauses.push(vec![3]);
            clauses.push(vec![10]);
        }
    }

    if is_chromium_like {
        clauses.push(vec![8]);
        clauses.push(vec![9]);
        clauses.push(vec![5]);
    }

    let sat = solve_clauses(11, &clauses, "cdcl", true, 2000);
    let has = |v: usize| v.checked_sub(1).and_then(|i| sat.model.get(i).copied()) == Some(1);

    let gfx_backend = if has(4) {
        Pi400GfxBackend::DxvkV3dv
    } else if has(6) {
        Pi400GfxBackend::CncDdraw
    } else if has(7) {
        Pi400GfxBackend::GdiWin16
    } else {
        Pi400GfxBackend::WineD3dGles
    };

    let use_zram_swap = has(8) || is_chromium_like;
    let strong_mem = has(9);

    let mut box64_env = vec![
        ("BOX64_DYNAREC_BIGBLOCK", if strong_mem { "2" } else { "3" }),
        ("BOX64_DYNAREC_FASTNAN", "1"),
        ("BOX64_DYNAREC_FASTROUND", "1"),
        ("BOX64_DYNAREC_SAFEFLAGS", if strong_mem { "2" } else { "1" }),
        ("BOX64_DYNAREC_STRONGMEM", if strong_mem { "1" } else { "0" }),
        ("BOX64_MMAP32", "1"),
        ("BOX64_NOBANNER", "1"),
    ];
    if is_chromium_like {
        box64_env.push(("BOX64_MAXCPU", "4"));
        box64_env.push(("BOX64_DYNAREC_WAIT", "1"));
    }

    let mut wine_env = vec![
        ("WINEESYNC", "1"),
        ("WINEFSYNC", "0"),
        ("WINE_LARGE_ADDRESS_AWARE", "1"),
        ("STAGING_SHARED_MEMORY", "1"),
    ];
    match gfx_backend {
        Pi400GfxBackend::DxvkV3dv => {
            wine_env.push(("DXVK_ASYNC", "1"));
            wine_env.push(("DXVK_FRAME_RATE", "60"));
        }
        Pi400GfxBackend::WineD3dGles => {
            wine_env.push(("MESA_GL_VERSION_OVERRIDE", "3.3"));
            wine_env.push(("WINEDLLOVERRIDES", "winemenubuilder.exe=d"));
        }
        Pi400GfxBackend::CncDdraw => {
            wine_env.push(("WINEDLLOVERRIDES", "ddraw=n,b;winemenubuilder.exe=d"));
        }
        Pi400GfxBackend::GdiWin16 => {
            wine_env.push(("WINEDLLOVERRIDES", "winemenubuilder.exe=d"));
        }
    }

    let extra_cli_flags = if is_chromium_like {
        vec![
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu-compositing",
            "--in-process-gpu",
        ]
    } else {
        Vec::new()
    };

    Pi400RuntimePlan {
        era,
        sat_ok: sat.ok,
        use_box64: has(1),
        use_wine_wow64: has(2),
        use_otvdm_win16: has(3),
        use_zram_swap,
        use_ptz2_bottles: has(11),
        gfx_backend,
        min_swap_mb: if use_zram_swap { 2048 } else { 512 },
        box64_env,
        wine_env,
        extra_cli_flags,
    }
}

/// Evaluates 16 Pi 400 runtime capability lanes in parallel using `BalTrit64`
/// (`+1` ready/optimal, `0` auto-fallback, `-1` blocked).
pub fn pi400_eval_compat_baltrit(lanes: &[i8; 16]) -> Pi400CompatScorecard {
    let word = BalTrit64::from_signs_i8(lanes);
    let ready_lanes = word.pos.count_ones();
    let blocked_lanes = word.neg.count_ones();
    let fallback_lanes = 16u32.saturating_sub(ready_lanes + blocked_lanes);
    // Require all 16 lanes folded against ALL_POS mask to have zero -1 conflicts.
    let gated = word.kleene_and(BalTrit64::ALL_POS);
    let kleene_all_ok = gated.neg.count_ones() == 0;
    Pi400CompatScorecard {
        word,
        ready_lanes,
        fallback_lanes,
        blocked_lanes,
        kleene_all_ok,
    }
}

/// Detects the target Windows era directly from `.exe` MZ/NE/PE32/PE32+ header bytes.
pub fn pi400_detect_exe_era(header: &[u8]) -> Pi400WinEra {
    if header.len() < 64 || &header[..2] != b"MZ" {
        return Pi400WinEra::Win11;
    }
    let e_lfanew = u32::from_le_bytes([header[60], header[61], header[62], header[63]]) as usize;
    if e_lfanew + 4 > header.len() {
        return Pi400WinEra::Win10;
    }
    let sig = &header[e_lfanew..e_lfanew + 4];
    if &sig[..2] == b"NE" || &sig[..2] == b"LE" {
        return Pi400WinEra::Win31;
    }
    if sig != b"PE\0\0" || e_lfanew + 72 > header.len() {
        return Pi400WinEra::Win10;
    }
    let opt = e_lfanew + 24;
    let magic = u16::from_le_bytes([header[opt], header[opt + 1]]);
    let os_major = u16::from_le_bytes([header[opt + 40], header[opt + 41]]);
    let os_minor = u16::from_le_bytes([header[opt + 42], header[opt + 43]]);
    if magic == 0x020B {
        if os_major >= 10 {
            Pi400WinEra::Win11
        } else if os_major >= 6 && os_minor >= 1 {
            Pi400WinEra::Win7
        } else {
            Pi400WinEra::Win11
        }
    } else if os_major < 4 {
        Pi400WinEra::Win31
    } else if os_major == 4 {
        if os_minor >= 10 {
            Pi400WinEra::Win98
        } else {
            Pi400WinEra::Win95
        }
    } else if os_major == 5 {
        Pi400WinEra::WinXP
    } else if os_major == 6 && os_minor <= 1 {
        Pi400WinEra::Win7
    } else {
        Pi400WinEra::Win10
    }
}

/// Curated Windows 11 / 7 / XP / 98 / Win16 benchmark & open-source software catalog.
pub fn pi400_benchmark_catalog() -> Vec<Pi400AppRecipe> {
    vec![
        Pi400AppRecipe {
            id: "chrome-win-x64",
            name: "Google Chrome for Windows (x64)",
            category: "Benchmark Browser",
            era: Pi400WinEra::Win11,
            url: "https://dl.google.com/chrome/install/ChromeStandaloneSetup64.exe",
            filename: "ChromeStandaloneSetup64.exe",
            is_benchmark: true,
            needs_chrome_flags: true,
            summary: "Multi-process Chromium x64 stress benchmark (launched with Pi 400 --no-sandbox/--in-process-gpu flags & StrongMem=1).",
        },
        Pi400AppRecipe {
            id: "7zip-x64",
            name: "7-Zip 24.09 (x64)",
            category: "Benchmark / Utility",
            era: Pi400WinEra::Win11,
            url: "https://www.7-zip.org/a/7z2409-x64.exe",
            filename: "7z2409-x64.exe",
            is_benchmark: true,
            needs_chrome_flags: false,
            summary: "Fast Win11 x64 CPU/LZMA2 compute & GUI benchmark under Box64 Dynarec.",
        },
        Pi400AppRecipe {
            id: "notepadpp-x64",
            name: "Notepad++ (x64)",
            category: "Open Source Editor",
            era: Pi400WinEra::Win11,
            url: "https://github.com/notepad-plus-plus/notepad-plus-plus/releases/download/v8.7.5/npp.8.7.5.Installer.x64.exe",
            filename: "npp.8.7.5.Installer.x64.exe",
            is_benchmark: false,
            needs_chrome_flags: false,
            summary: "Native Win32/Win11 Scintilla editor exercising common controls, GDI text, and Explorer tabs.",
        },
        Pi400AppRecipe {
            id: "vlc-win64",
            name: "VLC Media Player (Win64)",
            category: "Open Source Media",
            era: Pi400WinEra::Win10,
            url: "https://get.videolan.org/vlc/3.0.21/win64/vlc-3.0.21-win64.exe",
            filename: "vlc-3.0.21-win64.exe",
            is_benchmark: false,
            needs_chrome_flags: false,
            summary: "Open-source multimedia suite testing DirectShow/WineD3D video & PulseAudio output.",
        },
        Pi400AppRecipe {
            id: "sumatrapdf-x64",
            name: "SumatraPDF (x64)",
            category: "Open Source Reader",
            era: Pi400WinEra::Win7,
            url: "https://www.sumatrapdfreader.org/dl/rel/3.5.2/SumatraPDF-3.5.2-64-install.exe",
            filename: "SumatraPDF-3.5.2-64-install.exe",
            is_benchmark: false,
            needs_chrome_flags: false,
            summary: "Ultra-lightweight Win7/Win11 PDF/EPUB/CHM reader ideal for Pi 400 4 GB RAM.",
        },
        Pi400AppRecipe {
            id: "gimp-win64",
            name: "GIMP 2.10 (Win64)",
            category: "Open Source Graphics",
            era: Pi400WinEra::Win10,
            url: "https://download.gimp.org/gimp/v2.10/windows/gimp-2.10.38-setup-1.exe",
            filename: "gimp-2.10.38-setup-1.exe",
            is_benchmark: false,
            needs_chrome_flags: false,
            summary: "Full open-source image editor validating complex Win64 multi-DLL loading & GEGL compute.",
        },
        Pi400AppRecipe {
            id: "winfile-win16",
            name: "Windows File Manager (Classic)",
            category: "Win 3.1 / Retro",
            era: Pi400WinEra::Win31,
            url: "https://github.com/microsoft/winfile/releases/download/v10.2.0.0/Winfile.zip",
            filename: "Winfile.zip",
            is_benchmark: false,
            needs_chrome_flags: false,
            summary: "Authentic classic Windows File Manager demonstrating Win3.1/classic bottle workflow alongside otvdm.",
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi400_wine_hypersat_all_eras_baltrit_and_pe_ne_detect() {
        for era in Pi400WinEra::ALL {
            let plan = pi400_solve_runtime_plan(era, true, era == Pi400WinEra::Win11);
            assert!(plan.sat_ok, "HyperSAT failed on {:?}", era);
            assert!(plan.use_box64 && plan.use_wine_wow64 && plan.use_ptz2_bottles);
            if era == Pi400WinEra::Win31 {
                assert!(plan.use_otvdm_win16);
                assert_eq!(plan.gfx_backend, Pi400GfxBackend::GdiWin16);
            } else if matches!(era, Pi400WinEra::Win98 | Pi400WinEra::Win95) {
                assert_eq!(plan.gfx_backend, Pi400GfxBackend::CncDdraw);
            }
        }

        let chrome_plan = pi400_solve_runtime_plan(Pi400WinEra::Win11, true, true);
        assert!(chrome_plan.use_zram_swap);
        assert!(chrome_plan.min_swap_mb >= 2048);
        assert!(chrome_plan.extra_cli_flags.contains(&"--no-sandbox"));

        let mut lanes = [1i8; 16];
        lanes[3] = 0;
        let sc_ok = pi400_eval_compat_baltrit(&lanes);
        assert_eq!(sc_ok.ready_lanes, 15);
        assert_eq!(sc_ok.fallback_lanes, 1);
        assert_eq!(sc_ok.blocked_lanes, 0);
        assert!(sc_ok.kleene_all_ok);

        lanes[5] = -1;
        let sc_blk = pi400_eval_compat_baltrit(&lanes);
        assert_eq!(sc_blk.blocked_lanes, 1);
        assert!(!sc_blk.kleene_all_ok);

        // Synthetic NE (Win16), PE32 XP, PE32+ Win11 headers
        let mut ne = vec![0u8; 128];
        ne[0] = b'M';
        ne[1] = b'Z';
        ne[60] = 64;
        ne[64] = b'N';
        ne[65] = b'E';
        assert_eq!(pi400_detect_exe_era(&ne), Pi400WinEra::Win31);

        let mut pe64 = vec![0u8; 256];
        pe64[0] = b'M';
        pe64[1] = b'Z';
        pe64[60] = 64;
        pe64[64..68].copy_from_slice(b"PE\0\0");
        pe64[88..90].copy_from_slice(&0x020Bu16.to_le_bytes());
        pe64[128..130].copy_from_slice(&10u16.to_le_bytes());
        assert_eq!(pi400_detect_exe_era(&pe64), Pi400WinEra::Win11);

        let mut pe_xp = pe64.clone();
        pe_xp[88..90].copy_from_slice(&0x010Bu16.to_le_bytes());
        pe_xp[128..130].copy_from_slice(&5u16.to_le_bytes());
        pe_xp[130..132].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(pi400_detect_exe_era(&pe_xp), Pi400WinEra::WinXP);

        let cat = pi400_benchmark_catalog();
        assert!(cat.iter().any(|r| r.id == "chrome-win-x64" && r.needs_chrome_flags));
        assert!(cat.iter().any(|r| r.id == "7zip-x64"));
    }
}
