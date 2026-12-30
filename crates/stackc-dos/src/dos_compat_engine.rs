//! BalTrit64 + HyperSAT Multi-Era DOS Compatibility & Hardware Constraint Solver
//!
//! Maps 1980s (XT/8086, CGA/Hercules/Tandy, EXEPACK/LZEXE/PKLITE, LOADFIX),
//! early-1990s (286/386, EGA/ModeX, Turbo Pascal RT200, Ultima VII, GUS ULTRAMID),
//! and mid-to-late 1990s (DOS/4GW, CWSDPMI, PMODE/W, DOOM/Build/Quake, CD-ROM,
//! VESA VBE, 3dfx Voodoo2) titles to SAT-verified machine, memory, CPU, and audio profiles.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::BalTrit64;
use crate::dos_cfg::CpuEra;
use crate::dos_cpu::normalize_host_path;
use stackc::hypersat::solve_clauses;

// ─── BalTrit64 64-Feature Compatibility Trit Indices ─────────────────────────
pub const TRIT_XT_8086: usize = 0;
pub const TRIT_AT_286: usize = 1;
pub const TRIT_386_REAL: usize = 2;
pub const TRIT_386_PM32: usize = 3;
pub const TRIT_PENTIUM: usize = 4;
pub const TRIT_COM_TINY: usize = 5;
pub const TRIT_MZ_REAL: usize = 6;
pub const TRIT_DOS4GW: usize = 7;
pub const TRIT_CWSDPMI: usize = 8;
pub const TRIT_PMODEW: usize = 9;
pub const TRIT_DOS32A: usize = 10;
pub const TRIT_CAUSEWAY: usize = 11;
pub const TRIT_WIN_PE: usize = 12;
pub const TRIT_WIN_NE: usize = 13;
pub const TRIT_PACKER_EXEPACK: usize = 14;
pub const TRIT_PACKER_LZEXE: usize = 15;
pub const TRIT_PACKER_PKLITE: usize = 16;
pub const TRIT_TURBO_PASCAL_RT200: usize = 17;
pub const TRIT_LOADFIX_NEEDED: usize = 18;
pub const TRIT_HERCULES_MDA: usize = 19;
pub const TRIT_CGA: usize = 20;
pub const TRIT_TANDY: usize = 21;
pub const TRIT_EGA: usize = 22;
pub const TRIT_VGA_MODE13: usize = 23;
pub const TRIT_VGA_MODEX: usize = 24;
pub const TRIT_VESA_VBE: usize = 25;
pub const TRIT_3DFX_VOODOO: usize = 26;
pub const TRIT_SB_ADLIB: usize = 27;
pub const TRIT_SB16: usize = 28;
pub const TRIT_GUS_ULTRAMID: usize = 29;
pub const TRIT_MT32_GM: usize = 30;
pub const TRIT_PC_SPEAKER: usize = 31;
pub const TRIT_EMS_NEEDED: usize = 32;
pub const TRIT_NO_EMS: usize = 33;
pub const TRIT_XMS_NEEDED: usize = 34;
pub const TRIT_CDROM_IMAGE: usize = 35;
pub const TRIT_HIGH_CYCLES: usize = 36;
pub const TRIT_CYCLE_THROTTLE: usize = 37;
pub const TRIT_DOOM_ENGINE: usize = 38;
pub const TRIT_BUILD_ENGINE: usize = 39;
pub const TRIT_QUAKE_ENGINE: usize = 40;
pub const TRIT_CAP_MEM_31MB: usize = 41;

#[inline]
pub fn trit_require(t: &mut BalTrit64, idx: usize) {
    if idx < 64 {
        let bit = 1u64 << idx;
        t.pos |= bit;
        t.neg &= !bit;
    }
}

#[inline]
pub fn trit_forbid(t: &mut BalTrit64, idx: usize) {
    if idx < 64 {
        let bit = 1u64 << idx;
        t.neg |= bit;
        t.pos &= !bit;
    }
}

#[inline]
pub fn trit_has(t: &BalTrit64, idx: usize) -> bool {
    idx < 64 && ((t.pos >> idx) & 1) == 1
}

#[inline]
pub fn trit_forbidden(t: &BalTrit64, idx: usize) -> bool {
    idx < 64 && ((t.neg >> idx) & 1) == 1
}

pub fn bytes_contain(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.len() >= needle.len() && hay.windows(needle.len()).any(|w| w == needle)
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    hay.to_ascii_lowercase().contains(&needle.to_ascii_lowercase())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompatExecKind {
    Com,
    MzReal16,
    Protected32,
    Batch,
    WinPe,
    WinNe,
    Unknown,
}

impl CompatExecKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Com => "COM",
            Self::MzReal16 => "MZ-16",
            Self::Protected32 => "PM32",
            Self::Batch => "BAT",
            Self::WinPe => "WIN-PE",
            Self::WinNe => "WIN-NE",
            Self::Unknown => "UNK",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEra {
    Era80sXt,
    EraEarly90s286_386,
    EraMid90s486,
    EraLate90sPentium,
    WindowsBinary,
}

impl GameEra {
    pub fn label(self) -> &'static str {
        match self {
            Self::Era80sXt => "1980s XT/CGA",
            Self::EraEarly90s286_386 => "Early-90s 286/386",
            Self::EraMid90s486 => "Mid-90s 486/PM32",
            Self::EraLate90sPentium => "Late-90s Pentium/3dfx",
            Self::WindowsBinary => "Windows PE/NE",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DosBinaryFingerprint {
    pub exec_kind: CompatExecKind,
    pub era: GameEra,
    pub trits: BalTrit64,
    pub extender_tag: String,
    pub packer_tag: String,
    pub video_hint: String,
    pub audio_hint: String,
    pub cdrom_image: Option<PathBuf>,
    pub sibling_extenders: Vec<PathBuf>,
    pub has_ultramid: bool,
    pub gus_irq: u8,
    pub gus_dma: u8,
    pub needs_beast: bool,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SolvedCompatProfile {
    pub sat_verified: bool,
    pub machine: String,
    pub cputype: String,
    pub cpu_cycles: u32,
    pub protected_cycles: String,
    pub memsize_mb: u32,
    pub ems: bool,
    pub xms: bool,
    pub umb: bool,
    pub loadfix_kb: u32,
    pub gus: bool,
    pub gus_irq: u8,
    pub gus_dma: u8,
    pub sb_type: String,
    pub tandy_speaker: String,
    pub voodoo: bool,
    pub shader: String,
    pub cdrom_mount: Option<PathBuf>,
    pub sibling_extender_dirs: Vec<PathBuf>,
    pub summary: String,
}

fn read_probe_buf(path: &Path, max_bytes: usize) -> Vec<u8> {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let mut buf = vec![0u8; max_bytes];
    let n = f.read(&mut buf).unwrap_or(0);
    buf.truncate(n);
    buf
}

fn detect_windows_header(buf: &[u8]) -> Option<CompatExecKind> {
    if buf.len() < 0x40 || buf[0] != b'M' || buf[1] != b'Z' {
        return None;
    }
    let off = u32::from_le_bytes([buf[0x3c], buf[0x3d], buf[0x3e], buf[0x3f]]) as usize;
    if off + 4 > buf.len() {
        return None;
    }
    if &buf[off..off + 4] == b"PE\0\0" {
        Some(CompatExecKind::WinPe)
    } else if &buf[off..off + 2] == b"NE" {
        if off + 0x37 <= buf.len() {
            let exetyp = buf[off + 0x36];
            let has_win_ui = bytes_contain(buf, b"USER") || bytes_contain(buf, b"GDI");
            if exetyp == 0x02 || (exetyp == 0x00 && has_win_ui) {
                Some(CompatExecKind::WinNe)
            } else {
                None
            }
        } else {
            Some(CompatExecKind::WinNe)
        }
    } else {
        None
    }
}

fn detect_le_pm32_header(buf: &[u8]) -> Option<&'static str> {
    if buf.len() < 0x40 || buf[0] != b'M' || buf[1] != b'Z' {
        return None;
    }
    let off = u32::from_le_bytes([buf[0x3c], buf[0x3d], buf[0x3e], buf[0x3f]]) as usize;
    if off + 2 > buf.len() {
        return None;
    }
    match &buf[off..off + 2] {
        b"LE" | b"LX" => Some("DOS/4GW (LE32)"),
        b"BW" => Some("DOS/16M (BW)"),
        _ => None,
    }
}

fn scan_directory_hints(exe_path: &Path, fp: &mut DosBinaryFingerprint) {
    let Some(dir) = exe_path.parent() else {
        return;
    };
    let mut check_dirs = vec![dir.to_path_buf()];
    if let Some(parent) = dir.parent() {
        if parent.file_name().is_some() {
            check_dirs.push(parent.to_path_buf());
        }
    }

    let mut subdir_count = 0usize;
    let mut has_local_extender = false;
    let dir_stem = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .replace(' ', "");

    if let Ok(entries) = fs::read_dir(dir) {
        let mut dir_names: Vec<(String, PathBuf, bool)> = Vec::new();
        for e in entries.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let p = e.path();
            let is_dir = ft.is_dir();
            if is_dir {
                subdir_count += 1;
            }
            let name = e.file_name().to_string_lossy().to_string();
            let low = name.to_ascii_lowercase();
            if !is_dir
                && matches!(
                    low.as_str(),
                    "dos4gw.exe" | "cwsdpmi.exe" | "pmodew.exe" | "dos32a.exe"
                )
            {
                has_local_extender = true;
            }
            dir_names.push((low, p, is_dir));
        }
        dir_names.sort_by(|a, b| a.0.cmp(&b.0));

        for (low, p, is_dir) in &dir_names {
            if fp.cdrom_image.is_none() {
                let is_file_cd = !*is_dir
                    && subdir_count <= 8
                    && (low.ends_with(".cue") || low.ends_with(".iso") || low.ends_with(".cd"));
                let is_dir_cd = *is_dir
                    && low.ends_with(".cd")
                    && !dir_stem.is_empty()
                    && low.trim_end_matches(".cd").replace(' ', "") == dir_stem;
                if is_file_cd || is_dir_cd {
                    fp.cdrom_image = Some(normalize_host_path(p));
                    trit_require(&mut fp.trits, TRIT_CDROM_IMAGE);
                }
            }
            if matches!(
                low.as_str(),
                "default.cfg" | "hmiset.cfg" | "setup.cfg" | "sound.cfg" | "duke3d.cfg" | "blood.cfg" | "dig.ini"
            ) {
                scan_audio_cfg_trits(p, fp);
            }
            if low == "glide2x.ovl" || low.contains("3dfx") {
                trit_require(&mut fp.trits, TRIT_3DFX_VOODOO);
            }
        }
    }

    // Sibling disc images / shared extender directories in parent root (e.g. HIOCTANE.CD or Quake/cwsdpmi)
    let grand_stem = dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .replace(' ', "");
    if let Some(gp) = dir.parent().and_then(|p| p.parent()) {
        if matches!(dir_stem.as_str(), "exec" | "bin") && !grand_stem.is_empty() {
            check_dirs.push(gp.to_path_buf());
        }
    }
    let effective_stem = if matches!(dir_stem.as_str(), "exec" | "bin") && !grand_stem.is_empty() {
        &grand_stem
    } else {
        &dir_stem
    };
    for d in check_dirs.iter().skip(1) {
        if let Ok(entries) = fs::read_dir(d) {
            for e in entries.flatten() {
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let ep = e.path();
                let low = e.file_name().to_string_lossy().to_ascii_lowercase();
                let estem = ep
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .replace(' ', "");
                if fp.cdrom_image.is_none()
                    && !effective_stem.is_empty()
                    && estem == *effective_stem
                    && (low.ends_with(".cue") || low.ends_with(".iso") || low.ends_with(".cd"))
                {
                    fp.cdrom_image = Some(normalize_host_path(&ep));
                    trit_require(&mut fp.trits, TRIT_CDROM_IMAGE);
                }
                if fp.exec_kind == CompatExecKind::Protected32
                    && !has_local_extender
                    && fp.sibling_extenders.is_empty()
                    && ft.is_dir()
                {
                    let want_ext = if trit_has(&fp.trits, TRIT_CWSDPMI) {
                        Some("cwsdpmi.exe")
                    } else if trit_has(&fp.trits, TRIT_DOS4GW) {
                        Some("dos4gw.exe")
                    } else {
                        None
                    };
                    if let Some(ext_name) = want_ext {
                        if ep.join(ext_name).is_file() {
                            fp.sibling_extenders.push(normalize_host_path(&ep));
                        }
                    }
                }
            }
        }
    }
}

fn scan_audio_cfg_trits(cfg_path: &Path, fp: &mut DosBinaryFingerprint) {
    let Ok(text) = fs::read_to_string(cfg_path) else {
        return;
    };
    let low = text.to_ascii_lowercase();
    if low.contains("ultra.dig") || low.contains("ultrasnd") || low.contains("snd_musicdevice\t\t4") || low.contains("snd_sfxdevice\t\t4") {
        trit_require(&mut fp.trits, TRIT_GUS_ULTRAMID);
    }
    if low.contains("sound blaster 16") || low.contains("awe32") || low.contains("sb16.dig") || low.contains("blastertype = 6") {
        trit_require(&mut fp.trits, TRIT_SB16);
    } else if low.contains("sound blaster") || low.contains("adlib") || low.contains("opl") || low.contains("sbpro.dig") {
        trit_require(&mut fp.trits, TRIT_SB_ADLIB);
    }
    if low.contains("general midi") || low.contains("mpu-401") || low.contains("mt-32") {
        trit_require(&mut fp.trits, TRIT_MT32_GM);
    }
}

fn detect_packers_and_runtime(buf: &[u8], fp: &mut DosBinaryFingerprint) {
    if bytes_contain(buf, b"EXEPACK") || bytes_contain(buf, b"RB\x00\x00") && buf.len() > 512 && bytes_contain(&buf[..1024.min(buf.len())], b"Packed file is corrupt") {
        trit_require(&mut fp.trits, TRIT_PACKER_EXEPACK);
        trit_require(&mut fp.trits, TRIT_LOADFIX_NEEDED);
        fp.packer_tag = "EXEPACK (LOADFIX -64)".into();
        fp.notes.push("Detected Microsoft EXEPACK: requires LOADFIX 64KB low-memory stub".into());
    } else if bytes_contain(buf, b"LZ90") || bytes_contain(buf, b"LZ91") {
        trit_require(&mut fp.trits, TRIT_PACKER_LZEXE);
        fp.packer_tag = "LZEXE".into();
        fp.notes.push("Detected Fabrice Bellard LZEXE compressed DOS executable".into());
    } else if bytes_contain(buf, b"PKLITE") {
        trit_require(&mut fp.trits, TRIT_PACKER_PKLITE);
        fp.packer_tag = "PKLITE".into();
        fp.notes.push("Detected PKLITE compressed DOS executable".into());
    }

    if bytes_contain(buf, b"Runtime error 200")
        || bytes_contain(buf, b"Borland Pascal")
        || bytes_contain(buf, b"Turbo Pascal")
        || bytes_contain(buf, b"CRT.TPU")
    {
        trit_require(&mut fp.trits, TRIT_TURBO_PASCAL_RT200);
        trit_require(&mut fp.trits, TRIT_CYCLE_THROTTLE);
        fp.notes.push("Turbo Pascal CRT timing loop guard: cycles throttled <= 3000 to prevent RT200 divide-by-zero".into());
    }
}

fn find_ci_child(dir: &Path, rel: &str) -> Option<PathBuf> {
    let exact = dir.join(rel);
    if exact.is_file() || exact.is_dir() {
        return Some(exact);
    }
    let low = rel.to_ascii_lowercase();
    let rd = fs::read_dir(dir).ok()?;
    for e in rd.flatten() {
        if e.file_name().to_string_lossy().to_ascii_lowercase() == low {
            return Some(e.path());
        }
    }
    None
}

/// Follows `CD` / `LOADFIX` / `.BAT` calls up to depth 3 to resolve the real game `.EXE`/`.COM`.
pub fn resolve_bat_target_exe(bat_path: &Path) -> Option<PathBuf> {
    resolve_bat_target_exe_depth(bat_path, 0)
}

fn resolve_bat_target_exe_depth(bat_path: &Path, depth: usize) -> Option<PathBuf> {
    if depth > 3 {
        return None;
    }
    let text = fs::read_to_string(bat_path).ok()?;
    let base_dir = bat_path.parent()?;
    let mut cur_dir = base_dir.to_path_buf();
    let mut best_fallback: Option<PathBuf> = None;

    for raw in text.lines() {
        let trimmed = raw.trim().trim_start_matches('@').trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let low = trimmed.to_ascii_lowercase();
        if low.starts_with("rem ")
            || low == "rem"
            || low.starts_with("echo")
            || low.starts_with("set ")
            || low.starts_with("mode ")
            || low.starts_with("subst ")
            || low.starts_with("cls")
            || low.starts_with("type ")
            || low.starts_with("pause")
            || low.starts_with("goto ")
            || low.starts_with("if ")
            || low.starts_with("exit")
            || low.starts_with("c:")
            || low.starts_with("d:")
            || low.starts_with("a:")
        {
            continue;
        }
        if low.starts_with("cd..") || low.starts_with("cd ..") || low.starts_with("chdir ..") {
            if cur_dir != base_dir {
                if let Some(p) = cur_dir.parent() {
                    cur_dir = p.to_path_buf();
                }
            }
            continue;
        }
        if let Some(sub) = low.strip_prefix("cd ").or_else(|| low.strip_prefix("chdir ")) {
            let clean = sub.trim().trim_matches('"').trim_start_matches('\\');
            if let Some(d) = find_ci_child(&cur_dir, clean) {
                if d.is_dir() {
                    cur_dir = d;
                }
            }
            continue;
        }

        let mut toks = trimmed.split_whitespace();
        let mut cmd = toks.next().unwrap_or("");
        while matches!(
            cmd.to_ascii_lowercase().as_str(),
            "lh" | "loadhigh" | "call" | "loadfix"
        ) || cmd.to_ascii_lowercase().starts_with('-')
        {
            cmd = toks.next().unwrap_or("");
        }
        if cmd.is_empty() {
            continue;
        }
        let norm = cmd.trim_matches('"').replace('\\', "/");
        let cmd_low = norm.to_ascii_lowercase();
        let base_tok = Path::new(&cmd_low).file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(
            base_tok,
            "ultramid" | "gf166" | "sb16" | "sblaster" | "sbpro" | "sbclone" | "aria" | "nosound"
                | "pas16" | "paudio" | "soundrv" | "docshell" | "readme" | "list" | "inc"
                | "jtuner" | "dos4gw" | "cwsdpmi" | "mscdex" | "qlaunch" | "install" | "setup"
        ) {
            continue;
        }
        let mut cand_paths: Vec<PathBuf> = Vec::new();
        for search_dir in [&cur_dir, &base_dir.to_path_buf()] {
            if let Some(p) = find_ci_child(search_dir, &norm) {
                if p.is_file() {
                    cand_paths.push(p);
                }
            }
            if !norm.contains('.') {
                for ext in ["exe", "com", "bat"] {
                    if let Some(p) = find_ci_child(search_dir, &format!("{}.{}", norm, ext)) {
                        if p.is_file() {
                            cand_paths.push(p);
                        }
                    }
                }
            }
        }
        for cp in cand_paths {
            let ext = cp.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "bat" {
                if cp != bat_path {
                    if let Some(inner) = resolve_bat_target_exe_depth(&cp, depth + 1) {
                        return Some(inner);
                    }
                }
            } else if ext == "exe" || ext == "com" {
                if best_fallback.is_none() {
                    best_fallback = Some(cp.clone());
                }
                if !matches!(
                    cp.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase().as_str(),
                    "readme" | "install" | "setup"
                ) {
                    return Some(cp);
                }
            }
        }
    }
    best_fallback
}

fn find_companion_game_exe(stub_path: &Path) -> Option<PathBuf> {
    let dir = stub_path.parent()?;
    let rd = fs::read_dir(dir).ok()?;
    let mut best: Option<(u64, PathBuf)> = None;
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() || p == stub_path {
            continue;
        }
        let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if !low.ends_with(".exe")
            || matches!(
                stem.as_str(),
                "dos4gw" | "cwsdpmi" | "pmodew" | "dos32a" | "setup" | "install" | "setsound"
                    | "soundset" | "setmain" | "setd" | "commit" | "ultramid" | "docshell"
                    | "readme" | "helpme" | "picem" | "config" | "detect" | "mssetup"
                    | "autorun" | "fdbench" | "fdsetup" | "instdos" | "snap" | "tl"
                    | "chocolate-doom" | "chocolate-doom-setup" | "joequake-gl" | "joequake-gl-sdl"
                    | "qlaunch" | "dzip"
            )
        {
            continue;
        }
        let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
        if sz <= 65_536 {
            continue;
        }
        let probe = read_probe_buf(&p, 4096);
        if detect_windows_header(&probe).is_some() {
            continue;
        }
        if best.as_ref().map(|(b, _)| sz > *b).unwrap_or(true) {
            best = Some((sz, p));
        }
    }
    best.map(|(_, p)| p)
}

pub fn fingerprint_dos_binary(path: &Path) -> DosBinaryFingerprint {
    let mut fp = DosBinaryFingerprint {
        exec_kind: CompatExecKind::Unknown,
        era: GameEra::EraMid90s486,
        trits: BalTrit64::ZERO,
        extender_tag: "real16".into(),
        packer_tag: "none".into(),
        video_hint: "vga".into(),
        audio_hint: "sb16".into(),
        cdrom_image: None,
        sibling_extenders: Vec::new(),
        has_ultramid: false,
        gus_irq: 7,
        gus_dma: 3,
        needs_beast: false,
        notes: Vec::new(),
    };

    let low_path = path.to_string_lossy().to_ascii_lowercase();
    let ext_low = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext_low == "bat" {
        fp.exec_kind = CompatExecKind::Batch;
        fp.needs_beast = batch_needs_beast(path);
        let bat_low = fs::read_to_string(path).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
        if let Some(target_exe) = resolve_bat_target_exe(path) {
            let mut tfp = fingerprint_dos_binary(&target_exe);
            if bat_low.contains("ultramid") || low_path.contains("gus") {
                tfp.has_ultramid = true;
                trit_require(&mut tfp.trits, TRIT_GUS_ULTRAMID);
            }
            if tfp.cdrom_image.is_none() {
                scan_directory_hints(path, &mut tfp);
            }
            tfp.needs_beast = tfp.needs_beast || fp.needs_beast;
            return tfp;
        }
        fp.era = if fp.needs_beast {
            GameEra::EraMid90s486
        } else {
            GameEra::EraEarly90s286_386
        };
        if bat_low.contains("ultramid") || low_path.contains("gus") {
            fp.has_ultramid = true;
            trit_require(&mut fp.trits, TRIT_GUS_ULTRAMID);
        }
        scan_directory_hints(path, &mut fp);
        return fp;
    }

    let buf = read_probe_buf(path, 524_288);
    if let Some(win_kind) = detect_windows_header(&buf) {
        fp.exec_kind = win_kind;
        fp.era = GameEra::WindowsBinary;
        match win_kind {
            CompatExecKind::WinPe => {
                trit_require(&mut fp.trits, TRIT_WIN_PE);
                fp.extender_tag = "Windows PE32".into();
                fp.notes.push("Windows PE executable (runs natively on Windows, not inside DOS4)".into());
            }
            CompatExecKind::WinNe => {
                trit_require(&mut fp.trits, TRIT_WIN_NE);
                fp.extender_tag = "Windows 16-bit NE".into();
                fp.notes.push("Windows 3.x 16-bit NE executable (requires Win16 subsystem/WineVDM)".into());
            }
            _ => {}
        }
        fp.needs_beast = false;
        return fp;
    }

    if ext_low == "com" {
        fp.exec_kind = CompatExecKind::Com;
        trit_require(&mut fp.trits, TRIT_COM_TINY);
        if bytes_contain(&buf, b"ULTRAMID") {
            fp.has_ultramid = true;
            trit_require(&mut fp.trits, TRIT_GUS_ULTRAMID);
        }
        scan_directory_hints(path, &mut fp);
        if fp.has_ultramid || trit_has(&fp.trits, TRIT_GUS_ULTRAMID) {
            fp.era = GameEra::EraEarly90s286_386;
            trit_require(&mut fp.trits, TRIT_EMS_NEEDED);
            trit_require(&mut fp.trits, TRIT_XMS_NEEDED);
            fp.needs_beast = true;
            fp.notes.push("Mid-90s GUS/EMS .COM game".into());
        } else if buf.len() > 2048 || bytes_contain(&buf, b"\xcd\x10") || bytes_contain(&buf, b"\xcd\x16") {
            fp.era = GameEra::Era80sXt;
            trit_require(&mut fp.trits, TRIT_XT_8086);
            if bytes_contain(&buf, b"CGA") && !bytes_contain(&buf, b"VGA") && !contains_ci(&low_path, "outrun") {
                trit_require(&mut fp.trits, TRIT_CGA);
            }
            trit_require(&mut fp.trits, TRIT_CYCLE_THROTTLE);
            fp.video_hint = "vga/cga".into();
            fp.needs_beast = true;
            fp.notes.push("1980s .COM hardware/BIOS interactive binary".into());
        } else {
            fp.era = GameEra::EraEarly90s286_386;
        }
        return fp;
    }

    if buf.len() >= 2 && buf[0] == b'M' && buf[1] == b'Z' {
        fp.exec_kind = CompatExecKind::MzReal16;
        trit_require(&mut fp.trits, TRIT_MZ_REAL);
    }

    // 32-bit DOS extender checks (ASCII markers + Linear Executable LE/LX/BW header)
    if let Some(le_tag) = detect_le_pm32_header(&buf) {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = le_tag.into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_DOS4GW);
        trit_require(&mut fp.trits, TRIT_XMS_NEEDED);
        trit_require(&mut fp.trits, TRIT_CAP_MEM_31MB);
        trit_require(&mut fp.trits, TRIT_VESA_VBE);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.needs_beast = true;
    }
    if bytes_contain(&buf, b"DOS/4GW") || bytes_contain(&buf, b"DOS/4G") || bytes_contain(&buf, b"dos4gw") {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = "DOS/4GW".into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_DOS4GW);
        trit_require(&mut fp.trits, TRIT_XMS_NEEDED);
        trit_require(&mut fp.trits, TRIT_CAP_MEM_31MB);
        fp.needs_beast = true;
    } else if bytes_contain(&buf, b"CWSDPMI") || bytes_contain(&buf, b"DJGPP") || bytes_contain(&buf, b"go32v2") {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = "CWSDPMI/DJGPP".into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_CWSDPMI);
        trit_require(&mut fp.trits, TRIT_PENTIUM);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.needs_beast = true;
    } else if bytes_contain(&buf, b"PMODE/W") {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = "PMODE/W".into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_PMODEW);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.needs_beast = true;
    } else if bytes_contain(&buf, b"DOS/32A") {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = "DOS/32A".into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_DOS32A);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.needs_beast = true;
    } else if bytes_contain(&buf, b"CauseWay") {
        fp.exec_kind = CompatExecKind::Protected32;
        fp.extender_tag = "CauseWay".into();
        trit_require(&mut fp.trits, TRIT_386_PM32);
        trit_require(&mut fp.trits, TRIT_CAUSEWAY);
        fp.needs_beast = true;
    }

    // Small launcher stubs (<= 64KB, e.g. tv.exe / jazz.exe / megarace.exe) inherit companion engine PM32/video trits
    if buf.len() <= 65_536 && fp.exec_kind == CompatExecKind::MzReal16 {
        if let Some(comp) = find_companion_game_exe(path) {
            let cfp = fingerprint_dos_binary(&comp);
            fp.trits.pos |= cfp.trits.pos & !(1u64 << TRIT_MZ_REAL);
            fp.trits.neg |= cfp.trits.neg & !fp.trits.pos;
            if cfp.exec_kind == CompatExecKind::Protected32 {
                fp.exec_kind = CompatExecKind::Protected32;
                fp.extender_tag = cfp.extender_tag;
            }
            if fp.cdrom_image.is_none() {
                fp.cdrom_image = cfp.cdrom_image;
            }
            if fp.sibling_extenders.is_empty() {
                fp.sibling_extenders = cfp.sibling_extenders;
            }
            fp.needs_beast = fp.needs_beast || cfp.needs_beast;
        }
    }

    detect_packers_and_runtime(&buf, &mut fp);
    scan_directory_hints(path, &mut fp);

    // Engine & famous title / era markers
    if bytes_contain(&buf, b"DOOM2.WAD") || bytes_contain(&buf, b"DOOM.WAD") || contains_ci(&low_path, "doom") || contains_ci(&low_path, "hexen") || contains_ci(&low_path, "heretic") {
        trit_require(&mut fp.trits, TRIT_DOOM_ENGINE);
        trit_require(&mut fp.trits, TRIT_VGA_MODEX);
        trit_require(&mut fp.trits, TRIT_CAP_MEM_31MB);
        trit_require(&mut fp.trits, TRIT_SB16);
        fp.video_hint = "VGA Mode X (320x200x4)".into();
        fp.needs_beast = true;
    }
    if bytes_contain(&buf, b"BUILD") && (contains_ci(&low_path, "blood") || contains_ci(&low_path, "duke") || contains_ci(&low_path, "shadow")) {
        trit_require(&mut fp.trits, TRIT_BUILD_ENGINE);
        trit_require(&mut fp.trits, TRIT_VESA_VBE);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.video_hint = "VESA VBE 2.0 (SVGA)".into();
        fp.needs_beast = true;
    }
    if contains_ci(&low_path, "quake") || bytes_contain(&buf, b"id1/pak0") || contains_ci(&low_path, "screamer") || contains_ci(&low_path, "hioctane") {
        trit_require(&mut fp.trits, TRIT_QUAKE_ENGINE);
        trit_require(&mut fp.trits, TRIT_PENTIUM);
        trit_require(&mut fp.trits, TRIT_VESA_VBE);
        trit_require(&mut fp.trits, TRIT_HIGH_CYCLES);
        fp.needs_beast = true;
    }
    if contains_ci(&low_path, "ultima7") || contains_ci(&low_path, "u7.exe") || bytes_contain(&buf, b"Voodoo Memory") {
        trit_require(&mut fp.trits, TRIT_NO_EMS);
        trit_forbid(&mut fp.trits, TRIT_EMS_NEEDED);
        trit_require(&mut fp.trits, TRIT_XMS_NEEDED);
        fp.notes.push("Voodoo Memory Manager detected: EMS disabled to prevent EMX conflict".into());
        fp.needs_beast = true;
    }
    if contains_ci(&low_path, "galaxian") {
        fp.era = GameEra::Era80sXt;
        trit_require(&mut fp.trits, TRIT_XT_8086);
        trit_require(&mut fp.trits, TRIT_CGA);
        trit_require(&mut fp.trits, TRIT_CYCLE_THROTTLE);
        fp.needs_beast = true;
    } else if contains_ci(&low_path, "hitchhik") {
        fp.era = GameEra::Era80sXt;
        trit_require(&mut fp.trits, TRIT_XT_8086);
        trit_require(&mut fp.trits, TRIT_CYCLE_THROTTLE);
        fp.needs_beast = true;
    } else if contains_ci(&low_path, "outrun") || contains_ci(&low_path, "dd3") || contains_ci(&low_path, "chess") || contains_ci(&low_path, "dizzy") {
        fp.era = GameEra::Era80sXt;
        trit_require(&mut fp.trits, TRIT_AT_286);
        trit_require(&mut fp.trits, TRIT_CYCLE_THROTTLE);
        fp.needs_beast = true;
    } else if contains_ci(&low_path, "keen") || contains_ci(&low_path, "cat3d") || contains_ci(&low_path, "hover") {
        trit_require(&mut fp.trits, TRIT_EGA);
        trit_require(&mut fp.trits, TRIT_AT_286);
        fp.needs_beast = true;
    } else if contains_ci(&low_path, "jazz") || contains_ci(&low_path, "mario") || contains_ci(&low_path, "mk2") {
        trit_require(&mut fp.trits, TRIT_VGA_MODE13);
        trit_require(&mut fp.trits, TRIT_386_REAL);
        fp.needs_beast = true;
    }

    // Era classification from aggregated trits
    if fp.era != GameEra::WindowsBinary {
        if trit_has(&fp.trits, TRIT_QUAKE_ENGINE)
            || trit_has(&fp.trits, TRIT_3DFX_VOODOO)
            || trit_has(&fp.trits, TRIT_BUILD_ENGINE)
            || trit_has(&fp.trits, TRIT_PENTIUM)
        {
            fp.era = GameEra::EraLate90sPentium;
        } else if fp.exec_kind == CompatExecKind::Protected32
            || trit_has(&fp.trits, TRIT_DOOM_ENGINE)
            || trit_has(&fp.trits, TRIT_VESA_VBE)
        {
            fp.era = GameEra::EraMid90s486;
        } else if trit_has(&fp.trits, TRIT_XT_8086)
            || trit_has(&fp.trits, TRIT_CGA)
            || trit_has(&fp.trits, TRIT_TANDY)
            || trit_has(&fp.trits, TRIT_PACKER_EXEPACK)
        {
            fp.era = GameEra::Era80sXt;
        } else {
            fp.era = GameEra::EraEarly90s286_386;
        }
    }

    if fp.has_ultramid || trit_has(&fp.trits, TRIT_GUS_ULTRAMID) {
        fp.audio_hint = "GUS ULTRAMID + SB16".into();
    } else if fp.era == GameEra::Era80sXt {
        fp.audio_hint = "PC Speaker + AdLib".into();
    }

    // Interactive graphics / direct hardware ports / loader stubs escalate to Beast engine
    let has_sibling_game_files = path.parent().map(|dir| {
        let mut exe_cnt = 0usize;
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let low = e.file_name().to_string_lossy().to_ascii_lowercase();
                if low.ends_with(".exe") {
                    exe_cnt += 1;
                }
                if low.ends_with(".ega")
                    || low.ends_with(".ovl")
                    || low.ends_with(".dat")
                    || low.ends_with(".wad")
                    || low.ends_with(".thg")
                {
                    return true;
                }
            }
        }
        exe_cnt > 1
    }).unwrap_or(false);

    if !fp.needs_beast
        && (bytes_contain(&buf, b"VGA")
            || bytes_contain(&buf, b"EGA")
            || bytes_contain(&buf, b"CGA")
            || bytes_contain(&buf, b".EGA")
            || bytes_contain(&buf, b".VGA")
            || bytes_contain(&buf, b".OVL")
            || bytes_contain(&buf, b"Loading ")
            || bytes_contain(&buf, b"AdLib")
            || bytes_contain(&buf, b"Sound Blaster")
            || bytes_contain(&buf, b"\xb4\x4b")
            || bytes_contain(&buf, b"\xcd\x10")
            || has_sibling_game_files
            || buf.len() > 24_576)
    {
        fp.needs_beast = true;
    }

    fp
}

pub fn batch_needs_beast(bat_path: &Path) -> bool {
    let Ok(text) = fs::read_to_string(bat_path) else {
        return false;
    };
    let low = text.to_ascii_lowercase();
    if low.contains("ultramid")
        || low.contains("gf166")
        || low.contains("dos4gw")
        || low.contains("cwsdpmi")
        || low.contains("loadfix")
        || low.contains("mscdex")
    {
        return true;
    }
    let Some(dir) = bat_path.parent() else {
        return false;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('@') && trimmed.to_ascii_lowercase().starts_with("@echo") {
            continue;
        }
        let cleaned = trimmed.trim_start_matches('@').trim();
        if let Some(tok) = cleaned.split_whitespace().next() {
            let norm_tok = tok.replace('\\', "/");
            let mut candidate = dir.join(&norm_tok);
            if !candidate.exists() && !tok.contains('.') {
                let exe = dir.join(format!("{norm_tok}.exe"));
                let com = dir.join(format!("{norm_tok}.com"));
                if exe.exists() {
                    candidate = exe;
                } else if com.exists() {
                    candidate = com;
                }
            }
            if candidate.is_file() {
                let fp = fingerprint_dos_binary(&candidate);
                if fp.needs_beast && fp.exec_kind != CompatExecKind::Batch {
                    return true;
                }
            }
        }
    }
    false
}

/// Solves hardware, memory, video, and audio settings using `hypersat::solve_clauses`
/// encoded from `BalTrit64` feature constraints.
///
/// Boolean SAT variables (1-based):
/// 1: throttle_cycles (<= 3000 cycles, 80s XT / TP RT200)
/// 2: high_cycles (Pentium / PM32 max/high cycles)
/// 3: enable_ems
/// 4: enable_xms
/// 5: enable_loadfix
/// 6: enable_gus
/// 7: cap_mem_31mb (DOS/4GW & Origin safe cap <= 31MB)
/// 8: enable_voodoo
/// 9: svga_or_vbe
/// 10: cga_or_tandy_machine
pub fn solve_game_compat_sat(
    fp: &DosBinaryFingerprint,
    era_override: Option<CpuEra>,
    machine_override: Option<&str>,
) -> SolvedCompatProfile {
    // Mutual exclusions enforced by CDCL solver:
    // throttle (1) and high_cycles (2) cannot both hold;
    // cga_or_tandy (10) and svga_or_vbe (9) cannot both hold;
    // 3dfx voodoo (8) implies svga_or_vbe (9) and high_cycles (2);
    // loadfix (5) only pairs with non-high_cycles.
    let mut clauses: Vec<Vec<i32>> = vec![
        vec![-1, -2],
        vec![-10, -9],
        vec![-8, 9],
        vec![-8, 2],
        vec![-5, -2],
    ];

    let t = &fp.trits;
    let force_throttle = trit_has(t, TRIT_CYCLE_THROTTLE)
        || trit_has(t, TRIT_TURBO_PASCAL_RT200)
        || matches!(era_override, Some(CpuEra::Cpu8086));
    if force_throttle {
        clauses.push(vec![1]);
    } else if fp.era == GameEra::EraLate90sPentium
        || fp.exec_kind == CompatExecKind::Protected32
        || trit_has(t, TRIT_HIGH_CYCLES)
        || matches!(era_override, Some(CpuEra::Cpu486 | CpuEra::Pentium | CpuEra::Pentium3))
    {
        clauses.push(vec![2]);
    } else {
        clauses.push(vec![-1]);
        clauses.push(vec![-2]);
    }

    // EMS & XMS constraints (e.g. Ultima VII forbids EMS)
    if trit_has(t, TRIT_NO_EMS) || trit_forbidden(t, TRIT_EMS_NEEDED) {
        clauses.push(vec![-3]);
    } else {
        clauses.push(vec![3]);
    }
    if trit_has(t, TRIT_XMS_NEEDED) || !matches!(era_override, Some(CpuEra::Cpu8086)) {
        clauses.push(vec![4]);
    } else {
        clauses.push(vec![-4]);
    }

    if trit_has(t, TRIT_LOADFIX_NEEDED) || trit_has(t, TRIT_PACKER_EXEPACK) {
        clauses.push(vec![5]);
    } else {
        clauses.push(vec![-5]);
    }

    if trit_has(t, TRIT_GUS_ULTRAMID) || fp.has_ultramid {
        clauses.push(vec![6]);
    } else {
        clauses.push(vec![-6]);
    }

    if trit_has(t, TRIT_CAP_MEM_31MB) || trit_has(t, TRIT_DOS4GW) {
        clauses.push(vec![7]);
    } else {
        clauses.push(vec![-7]);
    }

    if trit_has(t, TRIT_3DFX_VOODOO) {
        clauses.push(vec![8]);
    } else {
        clauses.push(vec![-8]);
    }

    let ov_low = machine_override.unwrap_or("").to_ascii_lowercase();
    if matches!(ov_low.as_str(), "cga" | "tandy" | "hercules") {
        clauses.push(vec![10]);
    } else if matches!(ov_low.as_str(), "svga_s3" | "vesa_vbe" | "3dfx_voodoo") {
        clauses.push(vec![9]);
    } else if (trit_has(t, TRIT_CGA) || trit_has(t, TRIT_TANDY) || trit_has(t, TRIT_HERCULES_MDA))
        && fp.era == GameEra::Era80sXt
    {
        clauses.push(vec![10]);
    } else if fp.era == GameEra::EraMid90s486 || fp.era == GameEra::EraLate90sPentium {
        clauses.push(vec![9]);
    } else {
        clauses.push(vec![-10]);
        clauses.push(vec![-9]);
    }

    let sat = solve_clauses(10, &clauses, "cdcl", true, 512);
    let bit = |v: usize| -> bool { sat.ok && sat.model.get(v - 1).copied() == Some(1) };

    let throttle = bit(1);
    let high_cyc = bit(2);
    let ems = bit(3);
    let xms = bit(4);
    let loadfix_kb = if bit(5) { 64 } else { 0 };
    let gus = bit(6);
    let cap_31 = bit(7);
    let voodoo = bit(8);
    let svga_vbe = bit(9);
    let legacy_vid = bit(10);

    let machine = if !ov_low.is_empty() && ov_low != "auto" {
        match ov_low.as_str() {
            "hercules" => "hercules".into(),
            "cga" => "cga".into(),
            "tandy" => "tandy".into(),
            "ega" => "ega".into(),
            "vga" | "vgaonly" => "vgaonly".into(),
            _ => "svga_s3".into(),
        }
    } else if legacy_vid && !trit_has(t, TRIT_VGA_MODE13) && !trit_has(t, TRIT_EGA) {
        if trit_has(t, TRIT_HERCULES_MDA) {
            "hercules".into()
        } else if trit_has(t, TRIT_TANDY) {
            "tandy".into()
        } else if trit_has(t, TRIT_CGA) {
            "cga".into()
        } else {
            "vgaonly".into()
        }
    } else if trit_has(t, TRIT_EGA) && fp.era == GameEra::EraEarly90s286_386 && !trit_has(t, TRIT_VGA_MODE13) {
        "ega".into()
    } else if svga_vbe || voodoo || trit_has(t, TRIT_VESA_VBE) {
        "svga_s3".into()
    } else {
        "vgaonly".into()
    };

    let (cputype, cpu_cycles, protected_cycles, memsize_mb) = match (throttle, high_cyc, era_override) {
        (_, _, Some(CpuEra::Cpu8086)) => ("8086_prefetch".into(), 300, "3000".into(), 1),
        (true, _, _) => {
            let cyc = if trit_has(t, TRIT_TURBO_PASCAL_RT200) { 3000 } else { 6000 };
            ("8086_prefetch".into(), cyc, "6000".into(), 16)
        }
        (_, true, _) => (
            if fp.era == GameEra::EraLate90sPentium {
                "pentium_mmx".into()
            } else {
                "486_slow".into()
            },
            if fp.era == GameEra::EraLate90sPentium { 65_000 } else { 35_000 },
            "max".into(),
            if cap_31 { 16 } else { 31 },
        ),
        _ => ("386_prefetch".into(), 12_000, "20000".into(), 16),
    };

    let tandy_speaker = if machine == "tandy" { "on" } else { "auto" };
    let sb_type = if fp.era == GameEra::Era80sXt {
        "sbpro1"
    } else {
        "sb16"
    };

    let summary = format!(
        "SAT={} | era={} | machine={} | cpu={} ({}/{}) | mem={}MB EMS={} XMS={} | LOADFIX={}KB | GUS={} | 3dfx={}",
        sat.ok,
        fp.era.label(),
        machine,
        cputype,
        cpu_cycles,
        protected_cycles,
        memsize_mb,
        ems,
        xms,
        loadfix_kb,
        gus,
        voodoo
    );

    SolvedCompatProfile {
        sat_verified: sat.ok,
        machine,
        cputype,
        cpu_cycles,
        protected_cycles,
        memsize_mb,
        ems,
        xms,
        umb: true,
        loadfix_kb,
        gus,
        gus_irq: fp.gus_irq,
        gus_dma: fp.gus_dma,
        sb_type: sb_type.into(),
        tandy_speaker: tandy_speaker.into(),
        voodoo,
        shader: "crt-auto".into(),
        cdrom_mount: fp.cdrom_image.clone(),
        sibling_extender_dirs: fp.sibling_extenders.clone(),
        summary,
    }
}

#[derive(Clone, Debug)]
pub struct DosLibraryAuditEntry {
    pub rel_path: String,
    pub era: GameEra,
    pub exec_kind: CompatExecKind,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct DosLibraryAuditReport {
    pub total_files: usize,
    pub count_80s: usize,
    pub count_early90s: usize,
    pub count_mid90s: usize,
    pub count_late90s: usize,
    pub count_win_pe_ne: usize,
    pub count_ultramid: usize,
    pub count_cdrom: usize,
    pub count_rt200: usize,
    pub count_exepack: usize,
    pub entries: Vec<DosLibraryAuditEntry>,
}

fn collect_audit_executables(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    items.sort();
    for p in items {
        if p.is_dir() {
            collect_audit_executables(&p, depth + 1, out);
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let low = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "exe" | "com")
                && !matches!(
                    low.as_str(),
                    "dos4gw.exe" | "cwsdpmi.exe" | "ultramid.exe" | "setup.exe" | "install.exe"
                )
            {
                out.push(p);
            }
        }
    }
}

pub fn audit_dos_library(root: &Path, max_entries: usize) -> Result<DosLibraryAuditReport, String> {
    if !root.exists() {
        return Err(format!("Library path not found: {}", root.display()));
    }
    let mut bins = Vec::new();
    collect_audit_executables(root, 0, &mut bins);

    let mut report = DosLibraryAuditReport {
        total_files: bins.len(),
        count_80s: 0,
        count_early90s: 0,
        count_mid90s: 0,
        count_late90s: 0,
        count_win_pe_ne: 0,
        count_ultramid: 0,
        count_cdrom: 0,
        count_rt200: 0,
        count_exepack: 0,
        entries: Vec::new(),
    };

    for p in bins {
        let fp = fingerprint_dos_binary(&p);
        let solved = solve_game_compat_sat(&fp, None, None);
        match fp.era {
            GameEra::Era80sXt => report.count_80s += 1,
            GameEra::EraEarly90s286_386 => report.count_early90s += 1,
            GameEra::EraMid90s486 => report.count_mid90s += 1,
            GameEra::EraLate90sPentium => report.count_late90s += 1,
            GameEra::WindowsBinary => report.count_win_pe_ne += 1,
        }
        if fp.has_ultramid || trit_has(&fp.trits, TRIT_GUS_ULTRAMID) {
            report.count_ultramid += 1;
        }
        if fp.cdrom_image.is_some() {
            report.count_cdrom += 1;
        }
        if trit_has(&fp.trits, TRIT_TURBO_PASCAL_RT200) {
            report.count_rt200 += 1;
        }
        if trit_has(&fp.trits, TRIT_PACKER_EXEPACK) {
            report.count_exepack += 1;
        }
        if report.entries.len() < max_entries {
            let rel = p
                .strip_prefix(root)
                .map(|r| r.display().to_string())
                .unwrap_or_else(|_| p.display().to_string());
            report.entries.push(DosLibraryAuditEntry {
                rel_path: rel,
                era: fp.era,
                exec_kind: fp.exec_kind,
                summary: format!("{} ({})", solved.machine, fp.extender_tag),
            });
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_bin(name: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join("hyperdos_compat_test");
        let _ = fs::create_dir_all(&dir);
        let p = dir.join(name);
        let _ = fs::write(&p, bytes);
        p
    }

    #[test]
    fn detects_win_pe_and_ne_cleanly() {
        let mut pe = vec![0u8; 0x90];
        pe[0] = b'M';
        pe[1] = b'Z';
        pe[0x3c] = 0x80;
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        let p_pe = temp_bin("test_pe.exe", &pe);
        let fp_pe = fingerprint_dos_binary(&p_pe);
        assert_eq!(fp_pe.exec_kind, CompatExecKind::WinPe);
        assert!(!fp_pe.needs_beast);

        let mut ne = vec![0u8; 0x90];
        ne[0] = b'M';
        ne[1] = b'Z';
        ne[0x3c] = 0x80;
        ne[0x80..0x82].copy_from_slice(b"NE");
        let p_ne = temp_bin("test_ne.exe", &ne);
        let fp_ne = fingerprint_dos_binary(&p_ne);
        assert_eq!(fp_ne.exec_kind, CompatExecKind::WinNe);
        let _ = fs::remove_file(p_pe);
        let _ = fs::remove_file(p_ne);
    }

    #[test]
    fn solves_exepack_rt200_and_doom_sat_constraints() {
        let mut mz_exepack = vec![0u8; 1024];
        mz_exepack[0] = b'M';
        mz_exepack[1] = b'Z';
        mz_exepack[64..71].copy_from_slice(b"EXEPACK");
        mz_exepack[100..117].copy_from_slice(b"Runtime error 200");
        let p_old = temp_bin("old_tp.exe", &mz_exepack);
        let fp_old = fingerprint_dos_binary(&p_old);
        assert!(trit_has(&fp_old.trits, TRIT_PACKER_EXEPACK));
        assert!(trit_has(&fp_old.trits, TRIT_TURBO_PASCAL_RT200));
        let sol_old = solve_game_compat_sat(&fp_old, None, Some("cga"));
        assert!(sol_old.sat_verified);
        assert_eq!(sol_old.loadfix_kb, 64);
        assert!(sol_old.cpu_cycles <= 3000);
        assert_eq!(sol_old.machine, "cga");
        let _ = fs::remove_file(p_old);

        let mut mz_doom = vec![0u8; 1024];
        mz_doom[0] = b'M';
        mz_doom[1] = b'Z';
        mz_doom[64..71].copy_from_slice(b"DOS/4GW");
        mz_doom[100..108].copy_from_slice(b"DOOM.WAD");
        let p_doom = temp_bin("doom.exe", &mz_doom);
        let fp_doom = fingerprint_dos_binary(&p_doom);
        let sol_doom = solve_game_compat_sat(&fp_doom, None, None);
        assert!(sol_doom.sat_verified);
        assert!(sol_doom.memsize_mb <= 31);
        assert_eq!(sol_doom.loadfix_kb, 0);
        assert_eq!(sol_doom.protected_cycles, "max");
        let _ = fs::remove_file(p_doom);
    }

    #[test]
    fn detects_le32_watcom_and_distinguishes_dos_ne_from_win16_ne() {
        let mut le = vec![0u8; 0x100];
        le[0] = b'M';
        le[1] = b'Z';
        le[0x3c] = 0x80;
        le[0x80..0x82].copy_from_slice(b"LE");
        let p_le = temp_bin("blood_like.exe", &le);
        let fp_le = fingerprint_dos_binary(&p_le);
        assert_eq!(fp_le.exec_kind, CompatExecKind::Protected32);
        assert_eq!(fp_le.extender_tag, "DOS/4GW (LE32)");
        assert!(trit_has(&fp_le.trits, TRIT_DOS4GW));
        assert!(fp_le.needs_beast);
        let _ = fs::remove_file(p_le);

        // Borland DOS DPMI NE (exetyp = 0x01) must NOT be misclassified as Windows WinNe
        let mut dos_ne = vec![0u8; 0x100];
        dos_ne[0] = b'M';
        dos_ne[1] = b'Z';
        dos_ne[0x3c] = 0x80;
        dos_ne[0x80..0x82].copy_from_slice(b"NE");
        dos_ne[0x80 + 0x36] = 0x01;
        dos_ne[0xC0..0xC6].copy_from_slice(b"KERNEL");
        let p_dne = temp_bin("borland_dos_ne.exe", &dos_ne);
        let fp_dne = fingerprint_dos_binary(&p_dne);
        assert_ne!(fp_dne.exec_kind, CompatExecKind::WinNe);
        let _ = fs::remove_file(p_dne);

        // Windows 16-bit NE (exetyp = 0x02) must still be flagged as WinNe
        let mut win_ne = vec![0u8; 0x100];
        win_ne[0] = b'M';
        win_ne[1] = b'Z';
        win_ne[0x3c] = 0x80;
        win_ne[0x80..0x82].copy_from_slice(b"NE");
        win_ne[0x80 + 0x36] = 0x02;
        let p_wne = temp_bin("win16_setup.exe", &win_ne);
        let fp_wne = fingerprint_dos_binary(&p_wne);
        assert_eq!(fp_wne.exec_kind, CompatExecKind::WinNe);
        let _ = fs::remove_file(p_wne);
    }
}
