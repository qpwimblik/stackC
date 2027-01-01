//! HyperDOS 4+ Integrated "Beast" Protected-Mode Game Engine Bridge.
//!
//! Automatically detects 32-bit protected-mode DOS extenders (`DOS/4GW`, `LE`/`LX`,
//! `PMODE/W`, `CWSDPMI`, `CauseWay`, `GO32`), 3dfx Voodoo Glide executables, and large
//! commercial DOS game binaries (`DOOM.EXE`, `DUKE3D.EXE`, `QUAKE.EXE`, `HERETIC.EXE`, etc.).
//! Maps HyperDOS's `HyperSAT`-solved `hyperdos4.cfg`, `.zpt` CoW overlays, `F11` fullscreen,
//! and live Joypad-to-Keyboard profiles cleanly into a portable high-speed runtime
//! (`DOSBox-Staging` x64 or user-installed `DOSBox-X` / `DOSBox`).

use std::collections::BTreeMap;
use std::fs;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use stackc::deep_io::fnv1a_64;
use crate::dos_cfg::{user_appdata_root, CpuEra, DosConfig, DosResourcePlan};
pub use crate::dos_compat_engine::{audit_dos_library, batch_needs_beast, fingerprint_dos_binary};
use crate::dos_compat_engine::{solve_game_compat_sat, CompatExecKind, GameEra};
use crate::dos_cpu::{normalize_host_path, DosMount, DosVfs};
use crate::dos_crt_upscaler::generate_hyperdos_staging_glsl;
pub use crate::dos_exodos_vpc::{
    all_vpc_archetypes, audit_exodos_collection, diagnose_and_self_heal_launch,
    import_exodos_game_dir, lookup_vpc_archetype_by_name, solve_exodos_vpc_sat, SolvedVirtualPc,
    VpcCompatLedger,
};
use crate::dos_joypad::JoyInput;
use stackc::dos_zpt::zpt_unpack;
use stackc::hypermidi_engine::hypermidi_find_default_soundfont;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DosExecMode {
    RealModeCom,
    RealModeExe,
    ProtectedMode32,
    Glide3dfx,
    HeavyGameExe,
}

#[derive(Clone, Debug)]
pub struct DosExecProfile {
    pub mode: DosExecMode,
    pub extender: &'static str,
    pub needs_beast: bool,
    pub reason: String,
}

fn contains_ascii_ci(haystack: &[u8], needle_upper: &[u8]) -> bool {
    if needle_upper.is_empty() || haystack.len() < needle_upper.len() {
        return false;
    }
    haystack.windows(needle_upper.len()).any(|w| {
        w.iter()
            .zip(needle_upper.iter())
            .all(|(&a, &b)| a.to_ascii_uppercase() == b)
    })
}

/// Classifies a DOS binary to decide whether it runs natively in pure-Rust `DosCpu`
/// or requires full 32-bit protected-mode / SB16 / Mode-X / 3dfx Beast acceleration.
pub fn classify_dos_executable(bytes: &[u8], filename: &str) -> DosExecProfile {
    let up_name = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(filename)
        .to_ascii_uppercase();
    let is_mz = bytes.len() >= 28 && (&bytes[..2] == b"MZ" || &bytes[..2] == b"ZM");
    if !is_mz {
        let interactive_com = bytes.len() > 2048
            || contains_ascii_ci(bytes, b"GALAXIAN")
            || contains_ascii_ci(bytes, b"OUTRUN")
            || bytes.windows(2).any(|w| w == [0xCD, 0x10] || w == [0xCD, 0x16]);
        return DosExecProfile {
            mode: DosExecMode::RealModeCom,
            extender: if interactive_com { "COM-80sGame" } else { "COM-Real16" },
            needs_beast: interactive_com,
            reason: if interactive_com {
                format!("1980s interactive .COM hardware binary ({} bytes)", bytes.len())
            } else {
                "16-bit .COM image".to_string()
            },
        };
    }

    // Check NE/LE/LX/PE/BW/P3 extended header at offset 0x3C
    if bytes.len() >= 0x40 {
        let lfanew = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
        if lfanew + 2 <= bytes.len() {
            let sig = &bytes[lfanew..lfanew + 2];
            if sig == b"PE" || sig == b"NE" {
                return DosExecProfile {
                    mode: DosExecMode::RealModeExe,
                    extender: if sig == b"PE" { "WIN-PE" } else { "WIN-NE" },
                    needs_beast: false,
                    reason: format!("Windows {} executable (not a DOS real/DPMI binary)", String::from_utf8_lossy(sig)),
                };
            }
            if sig == b"LE" || sig == b"LX" || sig == b"BW" || sig == b"P3" {
                return DosExecProfile {
                    mode: DosExecMode::ProtectedMode32,
                    extender: "DOS/4GW-LE",
                    needs_beast: true,
                    reason: format!("{} 32-bit Linear Executable ({} bytes)", String::from_utf8_lossy(sig), bytes.len()),
                };
            }
        }
    }

    // Scan embedded DOS extender & 3dfx Glide signatures
    let glide_sigs: [&[u8]; 3] = [b"GLIDE2X", b"SST1INIT", b"3DFXVOODOO"];
    for s in glide_sigs {
        if contains_ascii_ci(bytes, s) {
            return DosExecProfile {
                mode: DosExecMode::Glide3dfx,
                extender: "3dfx-Glide",
                needs_beast: true,
                reason: "3dfx Voodoo Glide game executable".to_string(),
            };
        }
    }

    let pmode_sigs: [(&[u8], &'static str); 9] = [
        (b"DOS/4GW", "DOS/4GW"),
        (b"DOS/4G", "DOS/4G"),
        (b"DOS4GW", "DOS/4GW"),
        (b"PMODE/W", "PMODE/W"),
        (b"CWSDPMI", "CWSDPMI"),
        (b"GO32", "DJGPP-GO32"),
        (b"DOS32A", "DOS/32A"),
        (b"CAUSEWAY", "CauseWay"),
        (b"PHAR LAP", "PharLap-386"),
    ];
    for (sig, label) in pmode_sigs {
        if contains_ascii_ci(bytes, sig) {
            return DosExecProfile {
                mode: DosExecMode::ProtectedMode32,
                extender: label,
                needs_beast: true,
                reason: format!("32-bit Protected Mode ({} extender, {} bytes)", label, bytes.len()),
            };
        }
    }

    let known_games = [
        "DOOM", "DOOM2", "HERETIC", "HEXEN", "DUKE3D", "QUAKE", "BLOOD", "TOMB", "WOLF3D",
        "SPEAR", "DESCENT", "STRIFE", "ROTT", "DN3D", "SHADOW", "KEEN", "TYRIAN", "JAZZ",
        "RAPT", "DARK", "SYSTEM", "TIE", "XWING", "SIMCITY", "CIV", "MASTER", "SETUP",
        "MEGARACE", "OUTRUN", "GALAXIAN",
    ];
    let exact_stub_stem = matches!(
        up_name.as_str(),
        "MEGARACE" | "CAR" | "OUTRUN" | "CHESS" | "GP500" | "RW" | "HIOCTANE" | "GALAXIAN"
    );
    let game_sig = contains_ascii_ci(bytes, b"DOOM")
        || contains_ascii_ci(bytes, b"ID SOFTWARE")
        || contains_ascii_ci(bytes, b"APOGEE")
        || contains_ascii_ci(bytes, b"BLASTER")
        || contains_ascii_ci(bytes, b"CAR.EGA")
        || contains_ascii_ci(bytes, b"OUTRUN.THG")
        || contains_ascii_ci(bytes, b".EGA")
        || exact_stub_stem
        || known_games.iter().any(|&g| up_name.starts_with(g));
    if bytes.len() > 24_576
        || game_sig
        || contains_ascii_ci(bytes, b"EXEPACK")
        || contains_ascii_ci(bytes, b"RUNTIME ERROR 200")
        || contains_ascii_ci(bytes, b"BORLAND PASCAL")
        || bytes.windows(2).any(|w| w == [0xB4, 0x4B] || w == [0xCD, 0x10])
    {
        return DosExecProfile {
            mode: DosExecMode::HeavyGameExe,
            extender: "DOS-Game",
            needs_beast: true,
            reason: format!("Interactive DOS application/game ({} bytes)", bytes.len()),
        };
    }

    DosExecProfile {
        mode: DosExecMode::RealModeExe,
        extender: "MZ-Real16",
        needs_beast: false,
        reason: format!("Compact real-mode MZ executable ({} bytes)", bytes.len()),
    }
}

pub fn beast_engine_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("HyperDOS4").join("engine");
        }
    }
    user_appdata_root().join("engine")
}

fn find_exe_recursive(dir: &Path, depth: usize) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let names = ["dosbox-staging.exe", "dosbox-x.exe", "dosbox.exe", "DOSBox.exe"];
    for n in names {
        let p = dir.join(n);
        if p.is_file() {
            return Some(p);
        }
    }
    if depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(found) = find_exe_recursive(&p, depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

pub fn find_beast_runtime(cfg: &DosConfig) -> Option<PathBuf> {
    if !cfg.engine_custom_path.trim().is_empty() {
        let p = PathBuf::from(cfg.engine_custom_path.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(p) = find_exe_recursive(&beast_engine_dir(), 2) {
        return Some(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(par) = exe.parent() {
            if let Some(p) = find_exe_recursive(&par.join("engine"), 2) {
                return Some(p);
            }
            for n in ["dosbox-staging.exe", "dosbox-x.exe", "dosbox.exe"] {
                let p = par.join(n);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let std_dirs = [
        r"C:\Program Files\DOSBox Staging",
        r"C:\Program Files\DOSBox-Staging",
        r"C:\Program Files\DOSBox-X",
        r"C:\Program Files (x86)\DOSBox-0.74-3",
    ];
    for d in std_dirs {
        if let Some(p) = find_exe_recursive(Path::new(d), 1) {
            return Some(p);
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            for n in ["dosbox-staging.exe", "dosbox-x.exe", "dosbox.exe"] {
                let cand = dir.join(n);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Downloads and unpacks official portable DOSBox-Staging Windows x64 into `%LOCALAPPDATA%\HyperDOS4\engine`.
pub fn install_beast_engine_windows() -> Result<PathBuf, String> {
    let dest = beast_engine_dir();
    fs::create_dir_all(&dest).map_err(|e| format!("create {}: {}", dest.display(), e))?;
    let zip_path = dest.join("dosbox_staging_x64.zip");
    let dest_s = dest.to_string_lossy().replace('\'', "''");
    let zip_s = zip_path.to_string_lossy().replace('\'', "''");
    let ps_script = format!(
        "$ErrorActionPreference = 'Stop'; \
         [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
         $fallback = 'https://github.com/dosbox-staging/dosbox-staging/releases/download/v0.83.1/dosbox-staging-windows-x64-v0.83.1.zip'; \
         $url = $fallback; \
         try {{ \
             $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/dosbox-staging/dosbox-staging/releases/latest' -Headers @{{ 'User-Agent' = 'HyperDOS4' }} -TimeoutSec 15; \
             $asset = $rel.assets | Where-Object {{ $_.name -match '^dosbox-staging-windows-x64-.*\\.zip$' }} | Select-Object -First 1; \
             if ($asset -and $asset.browser_download_url) {{ $url = $asset.browser_download_url }} \
         }} catch {{ }}; \
         Write-Output ('BEAST_URL=' + $url); \
         $zip = '{zip_s}'; $dst = '{dest_s}'; \
         & curl.exe -fSL --connect-timeout 20 --max-time 180 -o $zip $url; \
         if ($LASTEXITCODE -ne 0 -or -not (Test-Path $zip)) {{ \
             Invoke-WebRequest -Uri $url -OutFile $zip -TimeoutSec 180; \
         }}; \
         Expand-Archive -Path $zip -DestinationPath $dst -Force; \
         Remove-Item -Force $zip -ErrorAction SilentlyContinue"
    );

    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("powershell.exe");
        c.creation_flags(0x0800_0000);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = Command::new("powershell.exe");
    let out = cmd
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps_script])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("powershell launch failed: {}", e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!("Beast runtime install failed: {} {}", stdout.trim(), stderr.trim()));
    }
    find_exe_recursive(&dest, 2)
        .ok_or_else(|| format!("Archive unpacked in {} but dosbox.exe was not found", dest.display()))
}

/// Unpacks a `.zpt` archive cleanly to a cached staging directory so the Beast backend can mount it + its CoW overlay.
pub fn stage_zpt_for_beast(
    zpt_path: &Path,
    cow_opt: Option<&Path>,
) -> Result<(PathBuf, Option<PathBuf>), String> {
    let meta = fs::metadata(zpt_path).map_err(|e| format!("stat {}: {}", zpt_path.display(), e))?;
    let sig = format!("{}:{:?}:{}", zpt_path.display(), meta.modified().ok(), meta.len());
    let tag = format!("{:016x}", fnv1a_64(sig.as_bytes()));
    let stage_root = user_appdata_root().join("zpt_stage").join(&tag);
    let marker = stage_root.join(".hyperdos_stage_ok");
    if !marker.is_file() {
        fs::create_dir_all(&stage_root).map_err(|e| format!("mkdir {}: {}", stage_root.display(), e))?;
        let _ = zpt_unpack(zpt_path, &stage_root)?;
        fs::write(&marker, sig.as_bytes()).map_err(|e| format!("write {}: {}", marker.display(), e))?;
    }
    if let Some(cow) = cow_opt {
        let _ = fs::create_dir_all(cow);
    }
    Ok((stage_root, cow_opt.map(|p| p.to_path_buf())))
}

fn dos_key_to_sdl_mapper_key(k: &str) -> &'static str {
    match k.trim().to_ascii_uppercase().as_str() {
        "UP" => "up",
        "DOWN" => "down",
        "LEFT" => "left",
        "RIGHT" => "right",
        "SPACE" => "space",
        "ENTER" => "enter",
        "ESC" => "esc",
        "LCTRL" | "CTRL" => "lctrl",
        "LALT" | "ALT" => "lalt",
        "LSHIFT" | "SHIFT" => "lshift",
        "TAB" => "tab",
        "W" => "w",
        "A" => "a",
        "S" => "s",
        "D" => "d",
        "Z" => "z",
        "X" => "x",
        "C" => "c",
        "Q" => "q",
        "E" => "e",
        "F" => "f",
        "J" => "j",
        "K" => "k",
        "1" => "1",
        "2" => "2",
        "3" => "3",
        "4" => "4",
        _ => "space",
    }
}

#[derive(Clone, Debug)]
pub struct GameCompatTuning {
    pub profile_name: &'static str,
    pub memsize_mb: u32,
    pub cputype: String,
    pub core_override: Option<String>,
    pub cpu_cycles_real: String,
    pub cpu_cycles_prot: String,
    pub machine: String,
    pub preserve_vgaonly: bool,
    pub dos_ver: String,
    pub voodoo: bool,
    pub sb_type: String,
    pub sb_base: u16,
    pub sb_irq: u8,
    pub sb_dma: u8,
    pub sb_hdma: u8,
    pub midi_device: String,
    pub joystick_type: String,
    pub joystick_timed: bool,
    pub ipx_enabled: bool,
    pub cga_composite_override: Option<bool>,
    pub ems: bool,
    pub xms: bool,
    pub umb: bool,
    pub gus: bool,
    pub gus_irq: u8,
    pub gus_dma: u8,
    pub tandy_speaker: String,
    pub loadfix: bool,
    pub cdrom_mount: Option<PathBuf>,
    pub multidisc_mounts: Vec<PathBuf>,
    pub boot_floppy_img: Option<PathBuf>,
    pub direct_game_dir: Option<PathBuf>,
    pub extra_subst_mounts: Vec<(char, PathBuf)>,
    pub sibling_extender_dirs: Vec<PathBuf>,
    pub vpc_archetype: String,
    pub sat_summary: String,
}

impl Default for GameCompatTuning {
    fn default() -> Self {
        Self {
            profile_name: "HyperDOS-Auto",
            memsize_mb: 31,
            cputype: "pentium_mmx".into(),
            core_override: None,
            cpu_cycles_real: "30000".into(),
            cpu_cycles_prot: "max".into(),
            machine: "svga_s3".into(),
            preserve_vgaonly: false,
            dos_ver: "6.22".into(),
            voodoo: false,
            sb_type: "sb16".into(),
            sb_base: 0x220,
            sb_irq: 5,
            sb_dma: 1,
            sb_hdma: 5,
            midi_device: "auto".into(),
            joystick_type: "auto".into(),
            joystick_timed: true,
            ipx_enabled: false,
            cga_composite_override: None,
            ems: true,
            xms: true,
            umb: true,
            gus: false,
            gus_irq: 7,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            multidisc_mounts: Vec::new(),
            boot_floppy_img: None,
            direct_game_dir: None,
            extra_subst_mounts: Vec::new(),
            sibling_extender_dirs: Vec::new(),
            vpc_archetype: String::new(),
            sat_summary: String::new(),
        }
    }
}

fn tuning_from_solved_vpc(
    v: &SolvedVirtualPc,
    sb_base: u16,
    sb_irq: u8,
    sb_dma: u8,
    sb_hdma: u8,
    game_dir: Option<&Path>,
    cd_fallback: Option<PathBuf>,
    sibs: Vec<PathBuf>,
) -> GameCompatTuning {
    GameCompatTuning {
        profile_name: "eXoDOS-HyperSAT-VPC",
        memsize_mb: v.memsize_mb,
        cputype: v.cputype.clone(),
        core_override: if v.core == "auto" { None } else { Some(v.core.clone()) },
        cpu_cycles_real: v.cpu_cycles_real.clone(),
        cpu_cycles_prot: v.cpu_cycles_prot.clone(),
        machine: v.machine.clone(),
        preserve_vgaonly: v.preserve_vgaonly_on_staging,
        dos_ver: if v.memsize_mb <= 4 { "4.10".into() } else { "6.22".into() },
        voodoo: v.voodoo,
        sb_type: v.sb_type.clone(),
        sb_base,
        sb_irq,
        sb_dma,
        sb_hdma,
        midi_device: v.midi_device.clone(),
        joystick_type: v.joystick_type.clone(),
        joystick_timed: v.joystick_timed,
        ipx_enabled: v.ipx_enabled,
        cga_composite_override: if v.cga_composite { Some(true) } else { None },
        ems: v.ems,
        xms: v.xms,
        umb: v.umb,
        gus: v.gus,
        gus_irq: if sb_irq == 5 { 7 } else { 5 },
        gus_dma: 3,
        tandy_speaker: v.tandy_speaker.clone(),
        loadfix: v.loadfix_kb > 0,
        cdrom_mount: v.multidisc_images.first().cloned().or(cd_fallback),
        multidisc_mounts: v.multidisc_images.clone(),
        boot_floppy_img: v.boot_floppy_img.clone(),
        direct_game_dir: game_dir.map(normalize_host_path),
        extra_subst_mounts: Vec::new(),
        sibling_extender_dirs: sibs,
        vpc_archetype: v.archetype_id.to_string(),
        sat_summary: v.summary.clone(),
    }
}

fn find_cfg_ci(dir: &Path, name: &str) -> Option<PathBuf> {
    let exact = dir.join(name);
    if exact.is_file() || exact.is_dir() {
        return Some(exact);
    }
    let rd = fs::read_dir(dir).ok()?;
    for ent in rd.flatten() {
        if ent.file_name().to_string_lossy().eq_ignore_ascii_case(name) {
            return Some(ent.path());
        }
    }
    None
}

fn resolve_launch_candidate(dir: &Path, tok: &str) -> Option<PathBuf> {
    if tok.is_empty() {
        return None;
    }
    let norm = tok.trim_matches('"').replace('\\', "/");
    if let Some(p) = find_cfg_ci(dir, &norm).filter(|p| p.is_file()) {
        return Some(p);
    }
    if !norm.contains('.') {
        for ext in ["exe", "com", "bat"] {
            if let Some(p) = find_cfg_ci(dir, &format!("{}.{}", norm, ext)).filter(|p| p.is_file()) {
                return Some(p);
            }
        }
    }
    None
}

fn extract_bat_subst_mounts(game_dir: &Path, prog_cmd: &str) -> Vec<(char, PathBuf)> {
    let tok = prog_cmd.split_whitespace().next().unwrap_or("");
    let Some(bat) = resolve_launch_candidate(game_dir, tok) else {
        return Vec::new();
    };
    if !bat.extension().and_then(|s| s.to_str()).unwrap_or("").eq_ignore_ascii_case("bat") {
        return Vec::new();
    }
    let Ok(txt) = fs::read_to_string(&bat) else {
        return Vec::new();
    };
    let mut mounts = Vec::new();
    for raw in txt.lines() {
        let low = raw.trim().trim_start_matches('@').trim();
        let toks: Vec<&str> = low.split_whitespace().collect();
        if toks.len() >= 3 && toks[0].eq_ignore_ascii_case("subst") {
            let drv_s = toks[1].trim_end_matches(':');
            let target_s = toks[2].trim_matches('"');
            if drv_s.len() == 1 && !target_s.eq_ignore_ascii_case("/d") {
                let drv = drv_s.chars().next().unwrap_or('E').to_ascii_uppercase();
                let resolved = if target_s == "." {
                    Some(game_dir.to_path_buf())
                } else {
                    find_cfg_ci(game_dir, target_s).filter(|p| p.is_dir())
                };
                if let Some(dir_path) = resolved {
                    if !mounts.iter().any(|(d, _)| *d == drv) {
                        mounts.push((drv, normalize_host_path(&dir_path)));
                    }
                }
            }
        }
    }
    mounts
}

#[derive(Default)]
struct ParsedAudioCfg {
    sb_type_override: Option<String>,
    gus_override: bool,
}

fn parse_dos_port_or_int(v: &str, is_port: bool) -> Option<u32> {
    let t = v.trim().trim_matches('"');
    if let Some(hx) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u32::from_str_radix(hx, 16).ok();
    }
    if let Some(hx) = t.strip_suffix('h').or_else(|| t.strip_suffix('H')) {
        return u32::from_str_radix(hx, 16).ok();
    }
    if is_port && matches!(t, "220" | "240" | "260" | "280" | "300" | "330") {
        return u32::from_str_radix(t, 16).ok();
    }
    t.parse::<u32>().ok()
}

fn parse_game_audio_cfg(
    game_dir: &Path,
    sb_base: &mut u16,
    sb_irq: &mut u8,
    sb_dma: &mut u8,
    sb_hdma: &mut u8,
) -> ParsedAudioCfg {
    let mut extra = ParsedAudioCfg::default();
    let mut dirs = vec![game_dir.to_path_buf()];
    if let Some(sub) = game_dir.file_name().and_then(|s| s.to_str()) {
        if let Some(sub_p) = find_cfg_ci(game_dir, sub).filter(|p| p.is_dir()) {
            dirs.push(sub_p);
        }
    }
    for subname in ["SOUND", "HEAVEN", "DRIVERS"] {
        if let Some(sp) = find_cfg_ci(game_dir, subname).filter(|p| p.is_dir()) {
            if !dirs.contains(&sp) {
                dirs.push(sp);
            }
        }
    }

    let cfg_names = [
        "BLOOD.CFG", "DUKE3D.CFG", "SW.CFG", "HEXEN.CFG", "HERETIC.CFG", "FDOOM.CFG",
        "DEFAULT.CFG", "SETUP.CFG", "SOUND.CFG", "RESOURCE.CFG", "CARD.CFG", "DIG.INI", "MDI.INI",
    ];
    for dir in dirs {
        for cname in cfg_names {
            let Some(p) = find_cfg_ci(&dir, cname).filter(|f| f.is_file()) else { continue; };
            let Ok(txt) = fs::read_to_string(&p) else { continue; };
            let mut saw_any = false;
            for line in txt.lines() {
                let clean = line.trim();
                if clean.is_empty() || clean.starts_with(';') || clean.starts_with('#') || clean.starts_with('[') {
                    continue;
                }
                let (k, v) = if let Some((a, b)) = clean.split_once('=') {
                    (a.trim().to_ascii_lowercase(), b.trim())
                } else {
                    let mut sp = clean.split_whitespace();
                    let a = sp.next().unwrap_or("").to_ascii_lowercase();
                    let b = sp.next().unwrap_or("").trim();
                    (a, b)
                };
                match k.as_str() {
                    "snd_sbport" | "port" | "sbport" | "blasteraddress" | "portaddress" | "io_addr" => {
                        if let Some(port) = parse_dos_port_or_int(v, true) {
                            if matches!(port, 0x220 | 0x240 | 0x260 | 0x280) {
                                *sb_base = port as u16;
                                saw_any = true;
                            }
                        }
                    }
                    "snd_sbirq" | "irq" | "sbirq" | "blasterinterrupt" => {
                        if let Some(q) = parse_dos_port_or_int(v, false) {
                            if matches!(q, 2 | 3 | 5 | 7 | 10 | 11) {
                                *sb_irq = q as u8;
                                saw_any = true;
                            }
                        }
                    }
                    "snd_sbdma" | "dma" | "sbdma" | "8bitdma" | "blasterdma8" | "dma_8_bit" | "dma1" => {
                        if let Some(d) = parse_dos_port_or_int(v, false) {
                            if d <= 3 {
                                *sb_dma = d as u8;
                                saw_any = true;
                            }
                        }
                    }
                    "snd_hdma" | "hdma" | "16bitdma" | "blasterdma16" | "dma_16_bit" | "dma2" => {
                        if let Some(h) = parse_dos_port_or_int(v, false) {
                            if (5..=7).contains(&h) {
                                *sb_hdma = h as u8;
                                saw_any = true;
                            }
                        }
                    }
                    "driver" => {
                        let drv_low = v.to_ascii_lowercase();
                        if drv_low.contains("sbpro.dig") {
                            extra.sb_type_override = Some("sbpro2".to_string());
                        } else if drv_low.contains("sb16.dig") {
                            extra.sb_type_override = Some("sb16".to_string());
                        } else if drv_low.contains("ultra.dig") {
                            extra.gus_override = true;
                        }
                    }
                    _ => {}
                }
            }
            if saw_any {
                return extra;
            }
        }
    }
    extra
}

/// Derives per-game CPU/RAM/Video/DOS/SoundBlaster settings automatically from the game binary and its `.cfg`!
pub fn detect_game_compat_and_audio(
    game_dir: Option<&Path>,
    prog_cmd: &str,
    cfg: &DosConfig,
    plan: &DosResourcePlan,
    compat_override: &str,
) -> GameCompatTuning {
    let tok = prog_cmd.split_whitespace().next().unwrap_or("");
    let stem = Path::new(tok)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(tok)
        .to_ascii_uppercase();
    let prof_key = if !compat_override.trim().is_empty() && !compat_override.eq_ignore_ascii_case("auto") {
        compat_override.trim().to_ascii_uppercase()
    } else {
        stem.clone()
    };

    let mut sb_base = cfg.sb_base;
    let mut sb_irq = plan.sb_irq;
    let mut sb_dma = plan.sb_dma;
    let mut sb_hdma = plan.sb_hdma;
    let parsed_audio = if let Some(dir) = game_dir {
        parse_game_audio_cfg(dir, &mut sb_base, &mut sb_irq, &mut sb_dma, &mut sb_hdma)
    } else {
        ParsedAudioCfg::default()
    };

    let exe_cand = game_dir.and_then(|dir| resolve_launch_candidate(dir, tok));
    let bin_fp = exe_cand.as_ref().map(|p| fingerprint_dos_binary(p));

    let mut t = if matches!(prof_key.as_str(), "XT80S" | "8086" | "CGA" | "TANDY" | "HERCULES") {
        let mach = match prof_key.as_str() {
            "CGA" | "XT80S" | "8086" => "cga",
            "TANDY" => "tandy",
            "HERCULES" => "hercules",
            _ => "cga",
        };
        GameCompatTuning {
            profile_name: "80s-XT-Legacy",
            memsize_mb: 1,
            cputype: "8086_prefetch".into(),
            cpu_cycles_real: "300".into(),
            cpu_cycles_prot: "3000".into(),
            machine: mach.into(),
            dos_ver: "4.10".into(),
            voodoo: false,
            sb_type: "sbpro1".into(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: false,
            xms: false,
            gus: false,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: if mach == "tandy" { "on".into() } else { "auto".into() },
            loadfix: prof_key == "XT80S",
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: 1980s XT 4.77MHz Legacy".into(),
            ..Default::default()
        }
    } else if matches!(prof_key.as_str(), "TP200" | "EXEPACK") {
        GameCompatTuning {
            profile_name: "TP200-EXEPACK-Guard",
            memsize_mb: 8,
            cputype: "386_prefetch".into(),
            cpu_cycles_real: "3000".into(),
            cpu_cycles_prot: "3000".into(),
            machine: "vgaonly".into(),
            dos_ver: "5.00".into(),
            voodoo: false,
            sb_type: "sbpro2".into(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: true,
            xms: true,
            gus: false,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: true,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: LOADFIX -64 + 3000-cycle RT200 Guard".into(),
            ..Default::default()
        }
    } else if matches!(prof_key.as_str(), "ULTIMA7" | "U7") {
        GameCompatTuning {
            profile_name: "Origin-NoEMS",
            memsize_mb: 16,
            cputype: "486_slow".into(),
            cpu_cycles_real: "14000".into(),
            cpu_cycles_prot: "14000".into(),
            machine: "vgaonly".into(),
            dos_ver: "5.00".into(),
            voodoo: false,
            sb_type: "sb16".into(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: false,
            xms: true,
            gus: false,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: Voodoo-Memory No-EMS + XMS".into(),
            ..Default::default()
        }
    } else if matches!(prof_key.as_str(), "DOOM" | "DOOM2" | "FDOOM" | "HERETIC" | "HEXEN" | "STRIFE") {
        GameCompatTuning {
            profile_name: "DOOM-Engine",
            memsize_mb: 31,
            cputype: "pentium_mmx".into(),
            cpu_cycles_real: "30000".into(),
            cpu_cycles_prot: "max".into(),
            machine: "svga_s3".into(),
            dos_ver: "6.22".into(),
            voodoo: false,
            sb_type: cfg.sb_type.clone(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: true,
            xms: true,
            gus: cfg.gus,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: DOOM Mode-X + 31MB DPMI Cap".into(),
            ..Default::default()
        }
    } else if prof_key.starts_with("TOMB") || prof_key.starts_with("GLIDE") || prof_key.contains("3DFX") || prof_key == "TOMB3DFX" {
        GameCompatTuning {
            profile_name: "3dfx-Glide",
            memsize_mb: 31,
            cputype: "pentium_mmx".into(),
            cpu_cycles_real: "30000".into(),
            cpu_cycles_prot: "max".into(),
            machine: "svga_s3".into(),
            dos_ver: "6.22".into(),
            voodoo: true,
            sb_type: cfg.sb_type.clone(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: true,
            xms: true,
            gus: cfg.gus,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: 3dfx Voodoo2 Glide".into(),
            ..Default::default()
        }
    } else if matches!(prof_key.as_str(), "QUAKE" | "BLOOD" | "DUKE3D" | "DN3D" | "SCREAMER" | "HIOCTANE" | "RADIX" | "WORMS" | "WRMS" | "MK2" | "MK3" | "DESCENT") {
        GameCompatTuning {
            profile_name: "DOS4GW-HighPerf",
            memsize_mb: 31,
            cputype: "pentium_mmx".into(),
            cpu_cycles_real: "30000".into(),
            cpu_cycles_prot: "max".into(),
            machine: "svga_s3".into(),
            dos_ver: "6.22".into(),
            voodoo: false,
            sb_type: cfg.sb_type.clone(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: true,
            xms: true,
            gus: cfg.gus,
            gus_irq: if sb_irq == 5 { 7 } else { 5 },
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: High-Performance PM32 / VBE".into(),
            ..Default::default()
        }
    } else if prof_key.starts_with("KEEN") || prof_key == "EGA" || prof_key == "WOLF3D" || prof_key == "SPEAR" || prof_key == "OUTRUN" || prof_key == "STUNTC" || prof_key == "DIZZY" || prof_key == "GALAXIAN" {
        let is_80s = matches!(prof_key.as_str(), "OUTRUN" | "STUNTC" | "DIZZY" | "GALAXIAN");
        GameCompatTuning {
            profile_name: "Classic-EGA-VGA",
            memsize_mb: if is_80s { 4 } else { 16 },
            cputype: if is_80s { "auto".into() } else { "386_prefetch".into() },
            cpu_cycles_real: if is_80s { "3000".into() } else { "12000".into() },
            cpu_cycles_prot: if is_80s { "3000".into() } else { "12000".into() },
            machine: if prof_key == "EGA" { "ega".into() } else if prof_key == "GALAXIAN" { "cga".into() } else { "vgaonly".into() },
            dos_ver: "5.00".into(),
            voodoo: false,
            sb_type: "sbpro2".into(),
            sb_base,
            sb_irq,
            sb_dma,
            sb_hdma,
            ems: true,
            xms: true,
            gus: false,
            gus_irq: 5,
            gus_dma: 3,
            tandy_speaker: "auto".into(),
            loadfix: false,
            cdrom_mount: None,
            direct_game_dir: None,
            sibling_extender_dirs: Vec::new(),
            sat_summary: "Preset: Early-90s Classic EGA/VGA".into(),
            ..Default::default()
        }
    } else if !compat_override.trim().is_empty() && !compat_override.eq_ignore_ascii_case("auto") {
        if let Some(arch) = lookup_vpc_archetype_by_name(&prof_key) {
            let solved = solve_exodos_vpc_sat(arch.dna, GameEra::EraMid90s486, CompatExecKind::MzReal16, Vec::new(), None, false);
            tuning_from_solved_vpc(&solved, sb_base, sb_irq, sb_dma, sb_hdma, game_dir, None, Vec::new())
        } else {
            fallback_compat_from_cfg(cfg, sb_base, sb_irq, sb_dma, sb_hdma)
        }
    } else if let Some(dir) = game_dir {
        let imp = import_exodos_game_dir(dir, exe_cand.as_deref(), false);
        if imp.legacy_overrides_found > 0 || !imp.solved.multidisc_images.is_empty() || imp.solved.boot_floppy_img.is_some() {
            tuning_from_solved_vpc(
                &imp.solved,
                sb_base,
                sb_irq,
                sb_dma,
                sb_hdma,
                game_dir,
                bin_fp.as_ref().and_then(|f| f.cdrom_image.clone()),
                bin_fp.as_ref().map(|f| f.sibling_extenders.clone()).unwrap_or_default(),
            )
        } else if let Some(ref fp) = bin_fp {
            if fp.exec_kind != CompatExecKind::WinPe && fp.exec_kind != CompatExecKind::WinNe {
                tuning_from_solved_vpc(
                    &imp.solved,
                    sb_base,
                    sb_irq,
                    sb_dma,
                    sb_hdma,
                    game_dir,
                    fp.cdrom_image.clone(),
                    fp.sibling_extenders.clone(),
                )
            } else {
                fallback_compat_from_cfg(cfg, sb_base, sb_irq, sb_dma, sb_hdma)
            }
        } else {
            fallback_compat_from_cfg(cfg, sb_base, sb_irq, sb_dma, sb_hdma)
        }
    } else if let Some(ref fp) = bin_fp {
        if fp.exec_kind != CompatExecKind::WinPe && fp.exec_kind != CompatExecKind::WinNe {
            let solved = solve_game_compat_sat(fp, None, None);
            GameCompatTuning {
                profile_name: "HyperSAT-Auto",
                memsize_mb: solved.memsize_mb,
                cputype: solved.cputype,
                cpu_cycles_real: solved.cpu_cycles.to_string(),
                cpu_cycles_prot: solved.protected_cycles,
                machine: solved.machine,
                dos_ver: if solved.cpu_cycles <= 3000 { "4.10".into() } else { "6.22".into() },
                voodoo: solved.voodoo || (fp.era == GameEra::EraLate90sPentium && cfg.tdfx_enabled),
                sb_type: solved.sb_type,
                sb_base,
                sb_irq,
                sb_dma,
                sb_hdma,
                ems: solved.ems,
                xms: solved.xms,
                gus: solved.gus || cfg.gus,
                gus_irq: solved.gus_irq,
                gus_dma: solved.gus_dma,
                tandy_speaker: solved.tandy_speaker,
                loadfix: solved.loadfix_kb > 0,
                cdrom_mount: solved.cdrom_mount,
                direct_game_dir: game_dir.map(normalize_host_path),
                sibling_extender_dirs: solved.sibling_extender_dirs,
                sat_summary: solved.summary,
                ..Default::default()
            }
        } else {
            fallback_compat_from_cfg(cfg, sb_base, sb_irq, sb_dma, sb_hdma)
        }
    } else {
        fallback_compat_from_cfg(cfg, sb_base, sb_irq, sb_dma, sb_hdma)
    };

    // Always attach SAT-discovered CD-ROM / GUS / SUBST / Sibling Extenders + enforce IRQ deconfliction
    if let Some(ref fp) = bin_fp {
        if t.cdrom_mount.is_none() {
            t.cdrom_mount = fp.cdrom_image.clone();
        }
        if t.sibling_extender_dirs.is_empty() {
            t.sibling_extender_dirs = fp.sibling_extenders.clone();
        }
        if fp.has_ultramid || parsed_audio.gus_override {
            t.gus = true;
            t.gus_dma = fp.gus_dma;
        }
    }
    if let Some(ref sb_ov) = parsed_audio.sb_type_override {
        t.sb_type = sb_ov.clone();
    }
    t.gus_irq = if t.sb_irq == 5 { 7 } else { 5 };
    if t.direct_game_dir.is_none() {
        t.direct_game_dir = game_dir.map(normalize_host_path);
    }
    if t.extra_subst_mounts.is_empty() {
        if let Some(dir) = game_dir {
            t.extra_subst_mounts = extract_bat_subst_mounts(dir, prog_cmd);
        }
    }
    if prof_key == "GUS" || stem.contains("GUS") {
        t.gus = true;
    }
    if prof_key == "WIN9X_DOS" {
        t.dos_ver = "7.10".into();
        t.profile_name = "Win9x-MSDOS7";
    }
    t
}

fn fallback_compat_from_cfg(
    cfg: &DosConfig,
    sb_base: u16,
    sb_irq: u8,
    sb_dma: u8,
    sb_hdma: u8,
) -> GameCompatTuning {
    let (ct, cr, cp) = match cfg.cpu_profile {
        CpuEra::Cpu8086 => ("8086_prefetch".into(), "315".into(), "315".into()),
        CpuEra::Cpu286 => ("286".into(), "2500".into(), "2500".into()),
        CpuEra::Cpu386 => ("386_prefetch".into(), "12000".into(), "12000".into()),
        CpuEra::Cpu486 => ("486_slow".into(), "30000".into(), "30000".into()),
        CpuEra::Pentium | CpuEra::Pentium3 => ("pentium_mmx".into(), "30000".into(), "max".into()),
    };
    let mach = match cfg.machine.as_str() {
        "hercules" => "hercules",
        "cga" => "cga",
        "tandy" => "tandy",
        "ega" => "ega",
        "vga" | "vgaonly" => "vgaonly",
        _ => "svga_s3",
    };
    let dv = if matches!(cfg.cpu_profile, CpuEra::Cpu8086 | CpuEra::Cpu286) {
        "4.10".to_string()
    } else {
        "6.22".to_string()
    };
    GameCompatTuning {
        profile_name: "HyperDOS-Auto",
        memsize_mb: cfg.xms_mb.clamp(1, 31),
        cputype: ct,
        cpu_cycles_real: cr,
        cpu_cycles_prot: cp,
        machine: mach.to_string(),
        dos_ver: dv,
        voodoo: cfg.tdfx_enabled,
        sb_type: cfg.sb_type.clone(),
        sb_base,
        sb_irq,
        sb_dma,
        sb_hdma,
        ems: cfg.ems_mb > 0,
        xms: cfg.xms_mb > 0,
        gus: cfg.gus,
        gus_irq: 5,
        gus_dma: 3,
        tandy_speaker: if mach == "tandy" { "on".into() } else { "auto".into() },
        loadfix: false,
        cdrom_mount: None,
        direct_game_dir: None,
        sibling_extender_dirs: Vec::new(),
        sat_summary: format!("CfgFallback ({}/{})", mach, cfg.cpu_profile.features().name),
        ..Default::default()
    }
}

fn dir_needs_direct_mount(cur_dir: &str) -> bool {
    cur_dir
        .split(['\\', '/'])
        .filter(|s| !s.is_empty())
        .any(|seg| seg.contains(' ') || seg.contains('(') || seg.contains(')') || seg.len() > 8)
}

fn pick_free_drive(candidates: &[char], used: &[char]) -> Option<char> {
    candidates.iter().copied().find(|d| !used.contains(d))
}

pub fn generate_beast_mapper(cfg: &DosConfig) -> String {
    let base_keys: [&str; 65] = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
        "esc", "tab", "enter", "space", "backspace", "lctrl", "rctrl", "lalt", "ralt",
        "lshift", "rshift", "up", "down", "left", "right", "minus", "equals",
    ];
    let stick_binds: [(&str, JoyInput); 14] = [
        ("stick_0 axis 1 0", JoyInput::Up),
        ("stick_0 axis 1 1", JoyInput::Down),
        ("stick_0 axis 0 0", JoyInput::Left),
        ("stick_0 axis 0 1", JoyInput::Right),
        ("stick_0 button 0", JoyInput::BtnA),
        ("stick_0 button 1", JoyInput::BtnB),
        ("stick_0 button 2", JoyInput::BtnX),
        ("stick_0 button 3", JoyInput::BtnY),
        ("stick_0 button 4", JoyInput::BtnLB),
        ("stick_0 button 5", JoyInput::BtnRB),
        ("stick_0 button 7", JoyInput::BtnStart),
        ("stick_0 button 6", JoyInput::BtnBack),
        ("stick_0 button 8", JoyInput::BtnLT),
        ("stick_0 button 9", JoyInput::BtnRT),
    ];
    let mut extras: BTreeMap<&'static str, Vec<&'static str>> = BTreeMap::new();
    for (stick_str, inp) in stick_binds {
        let key_tok = dos_key_to_sdl_mapper_key(&cfg.joypad_map[inp.index()]);
        extras.entry(key_tok).or_default().push(stick_str);
    }
    let mut out = String::with_capacity(2048);
    for k in base_keys {
        out.push_str(&format!("key_{} \"key {}\"", k, k));
        if let Some(st) = extras.get(k) {
            for b in st {
                out.push_str(&format!(" \"{}\"", b));
            }
        }
        out.push('\n');
    }
    out
}

/// Stages `hyperdos_crt_hyperfocal.glsl` for DOSBox-Staging when CRT shading is active.
pub fn stage_hyperdos_glsl_for_runtime(
    runtime: &Path,
    sess_dir: &Path,
    cfg: &DosConfig,
    eff_machine: &str,
) -> Result<Option<String>, String> {
    let want_custom = matches!(cfg.engine_shader.as_str(), "auto" | "crt" | "hyperdos_crt")
        && cfg.scaler == "crt_hyperfocal";
    if !want_custom {
        return Ok(None);
    }
    let glsl = generate_hyperdos_staging_glsl(cfg, eff_machine);
    let sess_sh_dir = sess_dir.join("shaders").join("crt");
    fs::create_dir_all(&sess_sh_dir)
        .map_err(|e| format!("mkdir {}: {}", sess_sh_dir.display(), e))?;
    let sess_glsl = sess_sh_dir.join("hyperdos_crt_hyperfocal.glsl");
    fs::write(&sess_glsl, &glsl)
        .map_err(|e| format!("write {}: {}", sess_glsl.display(), e))?;
    if let Some(rt_dir) = runtime.parent() {
        let rt_crt = rt_dir.join("resources").join("shaders").join("crt");
        if rt_crt.is_dir() {
            let rt_glsl = rt_crt.join("hyperdos_crt_hyperfocal.glsl");
            // Standard non-admin Windows installs in Program Files are read-only; fall back cleanly.
            if fs::write(&rt_glsl, &glsl).is_ok() {
                return Ok(Some("crt/hyperdos_crt_hyperfocal".to_string()));
            }
        }
    }
    Ok(None)
}

/// Builds a complete, zero-deprecation DOSBox-Staging / DOSBox `.conf` directly from `DosConfig` + `GameCompatTuning`.
#[allow(clippy::too_many_arguments)]
pub fn generate_beast_conf(
    cfg: &DosConfig,
    tuning: &GameCompatTuning,
    mounts: &[(char, PathBuf, Option<PathBuf>)],
    disk_images: &[(char, PathBuf, String)],
    env_vars: &BTreeMap<String, String>,
    cur_drive: char,
    cur_dir: &str,
    prog_cmd: &str,
    fullscreen_now: bool,
    mapper_path: Option<&Path>,
    is_staging: bool,
    stay_in_shell: bool,
) -> String {
    generate_beast_conf_with_shader(
        cfg,
        tuning,
        mounts,
        disk_images,
        env_vars,
        cur_drive,
        cur_dir,
        prog_cmd,
        fullscreen_now,
        mapper_path,
        is_staging,
        stay_in_shell,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn generate_beast_conf_with_shader(
    cfg: &DosConfig,
    tuning: &GameCompatTuning,
    mounts: &[(char, PathBuf, Option<PathBuf>)],
    disk_images: &[(char, PathBuf, String)],
    env_vars: &BTreeMap<String, String>,
    cur_drive: char,
    cur_dir: &str,
    prog_cmd: &str,
    fullscreen_now: bool,
    mapper_path: Option<&Path>,
    is_staging: bool,
    stay_in_shell: bool,
    custom_shader: Option<&str>,
) -> String {
    let fs_on = cfg.fullscreen || fullscreen_now;
    let shader = if let Some(cs) = custom_shader {
        cs
    } else {
        match cfg.engine_shader.as_str() {
            "crt" | "hyperdos_crt" => "crt-auto",
            "sharp" => "sharp",
            "none" => "none",
            _ => match cfg.scaler.as_str() {
                "crt_hyperfocal" => "crt-auto",
                "sharp2x" | "sharp_vivid" => "sharp",
                _ => "none",
            },
        }
    };
    let dz_pct = ((cfg.joypad_deadzone * 100.0).round() as u32).clamp(5, 80);

    let mut s = String::with_capacity(2048);
    s.push_str("# HyperDOS 4+ High-Compatibility Session Configuration\n");
    s.push_str("[sdl]\n");
    s.push_str(&format!("fullscreen = {}\n", fs_on));
    if is_staging {
        s.push_str("fullscreen_mode = standard\n");
        s.push_str("window_size = 1280x960\n");
    } else {
        s.push_str("fullresolution = desktop\n");
        s.push_str("windowresolution = 1280x960\n");
    }
    s.push_str("output = opengl\n");
    if let Some(mp) = mapper_path {
        s.push_str(&format!("mapperfile = {}\n", mp.display()));
    }
    let eff_machine = if is_staging && tuning.machine == "vgaonly" && !tuning.preserve_vgaonly {
        "svga_s3"
    } else {
        tuning.machine.as_str()
    };
    let eff_cputype = if is_staging {
        match tuning.cputype.as_str() {
            "8086_prefetch" | "286" => "auto",
            "486_slow" => "486",
            "386_prefetch" => "386",
            other => other,
        }
    } else {
        tuning.cputype.as_str()
    };

    s.push_str("\n[dosbox]\n");
    s.push_str(&format!("machine = {}\n", eff_machine));
    s.push_str(&format!("memsize = {}\n\n", tuning.memsize_mb.clamp(1, 31)));

    if is_staging && eff_machine == "cga" && (cfg.cga_composite || tuning.cga_composite_override == Some(true)) {
        s.push_str("[composite]\ncomposite = on\n\n");
    }

    s.push_str("[render]\n");
    let eff_aspect = cfg.aspect_correct && cfg.fullscreen_scale != "fill";
    s.push_str(&format!("aspect = {}\n", eff_aspect));
    if is_staging {
        s.push_str("viewport = fit\n");
        let int_scale = if cfg.fullscreen_scale == "integer" { "auto" } else { "off" };
        s.push_str(&format!("integer_scaling = {}\n", int_scale));
        s.push_str(&format!("shader = {}\n\n", shader));
    } else {
        s.push_str(&format!("glshader = {}\n\n", shader));
    }

    let real_cyc = tuning.cpu_cycles_real.parse::<u32>().unwrap_or(0);
    let eff_core = if let Some(ref ov) = tuning.core_override {
        ov.as_str()
    } else if is_staging && (tuning.cpu_cycles_prot == "max" || real_cyc > 20_000) {
        "dynamic"
    } else {
        "auto"
    };
    s.push_str("[cpu]\n");
    s.push_str(&format!("core = {}\n", eff_core));
    s.push_str(&format!("cputype = {}\n", eff_cputype));
    if is_staging {
        s.push_str(&format!("cpu_cycles = {}\n", tuning.cpu_cycles_real));
        s.push_str(&format!("cpu_cycles_protected = {}\n\n", tuning.cpu_cycles_prot));
    } else {
        s.push_str(&format!("cycles = {}\n\n", tuning.cpu_cycles_prot));
    }

    s.push_str("[voodoo]\n");
    s.push_str(&format!("voodoo = {}\n\n", tuning.voodoo));

    s.push_str("[sblaster]\n");
    s.push_str(&format!("sbtype = {}\n", tuning.sb_type));
    s.push_str(&format!("sbbase = {:x}\n", tuning.sb_base));
    s.push_str(&format!("irq = {}\n", tuning.sb_irq));
    s.push_str(&format!("dma = {}\n", tuning.sb_dma));
    s.push_str(&format!("hdma = {}\n", tuning.sb_hdma));
    s.push_str(&format!("oplmode = {}\n\n", cfg.opl_mode));

    s.push_str("[speaker]\n");
    s.push_str(if is_staging { "pcspeaker = impulse\n" } else { "pcspeaker = true\n" });
    s.push_str(&format!("tandy = {}\n\n", tuning.tandy_speaker));

    s.push_str("[gus]\n");
    s.push_str(&format!("gus = {}\n", tuning.gus));
    s.push_str(&format!("gusirq = {}\n", tuning.gus_irq));
    s.push_str(&format!("gusdma = {}\n\n", tuning.gus_dma));

    s.push_str("[midi]\n");
    s.push_str(&format!("mpu401 = {}\n", if cfg.mpu401 { "intelligent" } else { "none" }));
    let resolved_sf2 = if !cfg.midi_soundfont.trim().is_empty() && Path::new(cfg.midi_soundfont.trim()).is_file() {
        Some(PathBuf::from(cfg.midi_soundfont.trim()))
    } else if cfg.hypermidi_hifi {
        hypermidi_find_default_soundfont()
    } else {
        None
    };
    if is_staging {
        if let Some(ref sf2_p) = resolved_sf2 {
            s.push_str("mididevice = fluidsynth\n");
            s.push_str("\n[fluidsynth]\n");
            s.push_str(&format!("soundfont = {}\n", normalize_host_path(sf2_p).display()));
        } else if tuning.midi_device != "auto" {
            let eff_midi = if tuning.midi_device == "fluidsynth" { "win32" } else { tuning.midi_device.as_str() };
            s.push_str(&format!("mididevice = {}\n", eff_midi));
        }
    }
    s.push('\n');

    s.push_str("[dos]\n");
    s.push_str(&format!("xms = {}\n", tuning.xms));
    s.push_str(&format!("ems = {}\n", tuning.ems));
    s.push_str(&format!("umb = {}\n", cfg.umb && tuning.umb));
    s.push_str(&format!("ver = {}\n\n", tuning.dos_ver));

    s.push_str("[joystick]\n");
    s.push_str(&format!("joysticktype = {}\n", tuning.joystick_type));
    s.push_str(&format!("timed = {}\n", tuning.joystick_timed));
    s.push_str(&format!("deadzone = {}\n\n", dz_pct));

    if tuning.ipx_enabled {
        s.push_str("[ipx]\nipx = true\n\n");
    }

    s.push_str("[autoexec]\n@echo off\n");
    for (drv, host_dir, cow_opt) in mounts {
        let norm = normalize_host_path(host_dir);
        s.push_str(&format!("MOUNT {} \"{}\"\n", drv, norm.display()));
        if let Some(cow) = cow_opt {
            let norm_cow = normalize_host_path(cow);
            s.push_str(&format!("MOUNT {} \"{}\" -t overlay\n", drv, norm_cow.display()));
        }
    }
    for (drv, img_path, dtype) in disk_images {
        let norm_img = normalize_host_path(img_path);
        s.push_str(&format!("IMGMOUNT {} \"{}\" -t {}\n", drv, norm_img.display(), dtype));
    }
    let mut used_drives: Vec<char> = mounts
        .iter()
        .map(|(d, _, _)| *d)
        .chain(disk_images.iter().map(|(d, _, _)| *d))
        .collect();
    let has_cd_mount = disk_images.iter().any(|(_, _, dtype)| dtype.eq_ignore_ascii_case("cdrom"));
    if !has_cd_mount && (!tuning.multidisc_mounts.is_empty() || tuning.cdrom_mount.is_some()) {
        if let Some(cd_drv) = pick_free_drive(&['D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M'], &used_drives) {
            if tuning.multidisc_mounts.len() > 1 {
                let mut line = format!("IMGMOUNT {}", cd_drv);
                for dpath in &tuning.multidisc_mounts {
                    let norm_d = normalize_host_path(dpath);
                    line.push_str(&format!(" \"{}\"", norm_d.display()));
                }
                line.push_str(" -t iso\n");
                s.push_str(&line);
                used_drives.push(cd_drv);
            } else if let Some(ref cd_img) = tuning.multidisc_mounts.first().cloned().or_else(|| tuning.cdrom_mount.clone()) {
                let norm_cd = normalize_host_path(cd_img);
                if norm_cd.is_dir() {
                    s.push_str(&format!("MOUNT {} \"{}\" -t cdrom\n", cd_drv, norm_cd.display()));
                } else {
                    s.push_str(&format!("IMGMOUNT {} \"{}\" -t iso\n", cd_drv, norm_cd.display()));
                }
                used_drives.push(cd_drv);
            }
        }
    }
    if let Some(ext_dir) = tuning.sibling_extender_dirs.first() {
        if let Some(ext_drv) = pick_free_drive(&['X', 'W', 'V', 'U'], &used_drives) {
            let norm_ext = normalize_host_path(ext_dir);
            s.push_str(&format!("MOUNT {} \"{}\"\n", ext_drv, norm_ext.display()));
            s.push_str(&format!("SET PATH=%PATH%;{}:\\\n", ext_drv));
            used_drives.push(ext_drv);
        }
    }
    let direct_drv = if dir_needs_direct_mount(cur_dir) {
        if let Some(ref gd) = tuning.direct_game_dir {
            let norm_gd = normalize_host_path(gd);
            if let Some(drv) = pick_free_drive(&['G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T'], &used_drives) {
                s.push_str(&format!("MOUNT {} \"{}\"\n", drv, norm_gd.display()));
                used_drives.push(drv);
                Some(drv)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    for (drv, host_path) in &tuning.extra_subst_mounts {
        if !used_drives.contains(drv) {
            let norm_s = normalize_host_path(host_path);
            s.push_str(&format!("MOUNT {} \"{}\"\n", drv, norm_s.display()));
            used_drives.push(*drv);
        }
    }
    if used_drives.contains(&'C') {
        s.push_str("IF NOT EXIST C:\\TEMP MD C:\\TEMP\n");
    }
    let blaster_t = match tuning.sb_type.as_str() {
        "sb1" => 1,
        "sbpro1" => 2,
        "sb2" => 3,
        "sbpro2" => 4,
        _ => 6,
    };
    if blaster_t >= 6 {
        s.push_str(&format!(
            "SET BLASTER=A{:X} I{} D{} H{} P330 T6\n",
            tuning.sb_base, tuning.sb_irq, tuning.sb_dma, tuning.sb_hdma
        ));
    } else {
        s.push_str(&format!(
            "SET BLASTER=A{:X} I{} D{} P330 T{}\n",
            tuning.sb_base, tuning.sb_irq, tuning.sb_dma, blaster_t
        ));
    }
    if tuning.gus {
        s.push_str(&format!(
            "SET ULTRASND=240,{},{},{},{}\n",
            tuning.gus_dma, tuning.gus_dma, tuning.gus_irq, tuning.gus_irq
        ));
    }
    for (k, v) in env_vars {
        if k.eq_ignore_ascii_case("PATH") {
            let vt = v.trim();
            if !vt.is_empty() && !vt.eq_ignore_ascii_case("Z:\\") {
                s.push_str(&format!("SET PATH=%PATH%;{}\n", vt));
            }
            continue;
        }
        if !k.eq_ignore_ascii_case("COMSPEC") && !k.eq_ignore_ascii_case("BLASTER") && !k.eq_ignore_ascii_case("PROMPT") && !k.eq_ignore_ascii_case("DOSVER") {
            s.push_str(&format!("SET {}={}\n", k, v));
        }
    }
    if let Some(dd) = direct_drv {
        s.push_str(&format!("{}:\n", dd));
    } else {
        s.push_str(&format!("{}:\n", cur_drive));
        if !cur_dir.trim().is_empty() {
            s.push_str(&format!("CD \\{}\n", cur_dir.replace('/', "\\")));
        }
    }
    if let Some(ref bf) = tuning.boot_floppy_img {
        let norm_bf = normalize_host_path(bf);
        s.push_str(&format!("BOOT \"{}\" -l a\n", norm_bf.display()));
    } else if !prog_cmd.trim().is_empty() {
        if tuning.loadfix {
            s.push_str(&format!("LOADFIX -64 {}\n", prog_cmd));
        } else {
            s.push_str(prog_cmd);
            s.push('\n');
        }
        if !stay_in_shell {
            s.push_str("IF ERRORLEVEL 1 PAUSE\nEXIT\n");
        }
    }
    s
}

/// Launches the specified DOS program in the detected/auto-installed Beast protected-mode runtime.
#[allow(clippy::too_many_arguments)]
pub fn launch_in_beast_engine(
    cfg: &DosConfig,
    plan: &DosResourcePlan,
    vfs: &DosVfs,
    prog_cmd: &str,
    fullscreen_now: bool,
    allow_download: bool,
    joy_connected: bool,
    env_vars: &BTreeMap<String, String>,
    compat_override: &str,
    stay_in_shell: bool,
) -> Result<String, String> {
    let runtime = match find_beast_runtime(cfg) {
        Some(p) => p,
        None if allow_download => install_beast_engine_windows()?,
        None => {
            return Err(
                "Beast runtime (DOSBox-Staging x64) not installed yet. Run 'BEAST SETUP' or enable engine.auto_download.".to_string(),
            );
        }
    };

    let mut mounts: Vec<(char, PathBuf, Option<PathBuf>)> = Vec::new();
    let mut disk_images: Vec<(char, PathBuf, String)> = Vec::new();
    for (&drv, m) in &vfs.mounts {
        match m {
            DosMount::HostDir(p) => mounts.push((drv, normalize_host_path(p), None)),
            DosMount::ZptArchive(z) => {
                let (staged, cow) = stage_zpt_for_beast(&z.archive_path, z.cow_dir.as_deref())?;
                mounts.push((drv, staged, cow));
            }
            DosMount::DiskImage { path, drive_type } => {
                disk_images.push((drv, normalize_host_path(path), drive_type.clone()));
            }
            DosMount::InternalRom(_) => {}
        }
    }

    let cur_dir = vfs.cur_dirs.get(&vfs.cur_drive).map(|s| s.as_str()).unwrap_or("");
    let game_host_dir = vfs.resolve_host_path("");
    let mut tuning = detect_game_compat_and_audio(game_host_dir.as_deref(), prog_cmd, cfg, plan, compat_override);
    if vfs.loadfix_kb > 0 {
        tuning.loadfix = true;
    }

    let rt_low = runtime.to_string_lossy().to_ascii_lowercase();
    let is_staging = rt_low.contains("staging") || runtime.parent().map(|p| p.join("resources").is_dir()).unwrap_or(false);

    let sess_dir = user_appdata_root().join("session");
    fs::create_dir_all(&sess_dir).map_err(|e| format!("mkdir {}: {}", sess_dir.display(), e))?;
    let mapper_path = sess_dir.join("hyperdos_beast.map");
    let use_mapper = joy_connected && cfg.joypad_enabled && cfg.joypad_auto_map;
    if use_mapper {
        fs::write(&mapper_path, generate_beast_mapper(cfg))
            .map_err(|e| format!("write {}: {}", mapper_path.display(), e))?;
    }
    let custom_shader = if is_staging {
        stage_hyperdos_glsl_for_runtime(&runtime, &sess_dir, cfg, &tuning.machine)?
    } else {
        None
    };
    let conf_text = generate_beast_conf_with_shader(
        cfg,
        &tuning,
        &mounts,
        &disk_images,
        env_vars,
        vfs.cur_drive,
        cur_dir,
        prog_cmd,
        fullscreen_now,
        if use_mapper { Some(&mapper_path) } else { None },
        is_staging,
        stay_in_shell,
        custom_shader.as_deref(),
    );
    let conf_path = sess_dir.join("hyperdos_beast.conf");
    fs::write(&conf_path, conf_text).map_err(|e| format!("write {}: {}", conf_path.display(), e))?;

    let log_path = sess_dir.join("dosbox_last.log");
    let mut cmd = Command::new(&runtime);
    cmd.current_dir(&sess_dir);
    cmd.stdin(Stdio::null());
    if let Ok(log_out) = fs::File::create(&log_path) {
        let log_err = log_out.try_clone().map(Stdio::from).unwrap_or_else(|_| Stdio::null());
        cmd.stdout(Stdio::from(log_out));
        cmd.stderr(log_err);
    } else {
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    if is_staging {
        cmd.arg("-noprimaryconf");
    }
    cmd.arg("-conf").arg(&conf_path);
    cmd.spawn().map_err(|e| format!("launch {}: {}", runtime.display(), e))?;

    Ok(format!(
        "Beast Engine [{}] launched '{}' via {} (SB16 A{:X} I{} D{}, {} MB, Voodoo={}, FS={})",
        tuning.profile_name,
        if prog_cmd.is_empty() { "DOS-SHELL" } else { prog_cmd },
        runtime.file_name().and_then(|s| s.to_str()).unwrap_or("dosbox"),
        tuning.sb_base,
        tuning.sb_irq,
        tuning.sb_dma,
        tuning.memsize_mb,
        tuning.voodoo,
        cfg.fullscreen || fullscreen_now
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dos_cfg::solve_dos_resources_sat;

    #[test]
    fn beast_classifier_config_and_mapper_cover_doom_and_zpt_cow() {
        let com_p = classify_dos_executable(&[0xB4, 0x4C, 0xCD, 0x21], "HELLO.COM");
        assert_eq!(com_p.mode, DosExecMode::RealModeCom);
        assert!(!com_p.needs_beast);

        let mut doom_mz = vec![0u8; 256];
        doom_mz[0] = b'M';
        doom_mz[1] = b'Z';
        doom_mz[0x3C] = 0x80;
        doom_mz[0x80] = b'L';
        doom_mz[0x81] = b'E';
        doom_mz[0xA0..0xA7].copy_from_slice(b"DOS/4GW");
        let doom_p = classify_dos_executable(&doom_mz, "DOOM.EXE");
        assert_eq!(doom_p.mode, DosExecMode::ProtectedMode32);
        assert!(doom_p.needs_beast);

        let mut glide_mz = vec![0u8; 160];
        glide_mz[0] = b'M';
        glide_mz[1] = b'Z';
        glide_mz[0x48..0x4F].copy_from_slice(b"GLIDE2X");
        let glide_p = classify_dos_executable(&glide_mz, "GAME3DFX.EXE");
        assert_eq!(glide_p.mode, DosExecMode::Glide3dfx);
        assert!(glide_p.needs_beast);

        // Verify DOOM DEFAULT.CFG auto-syncs IRQ 7 cleanly and generates zero-deprecation Staging v0.83 conf
        let dir = std::env::temp_dir().join(format!("stackc_beast_doom_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("DEFAULT.CFG"), "snd_sbport\t\t544\nsnd_sbirq\t\t7\nsnd_sbdma\t\t1\n").expect("cfg");

        let cfg = DosConfig::default();
        let plan = solve_dos_resources_sat(&cfg);
        let tuning = detect_game_compat_and_audio(Some(&dir), "DOOM.EXE", &cfg, &plan, "auto");
        assert_eq!(tuning.sb_base, 0x220);
        assert_eq!(tuning.sb_irq, 7);
        assert_eq!(tuning.sb_dma, 1);
        assert_eq!(tuning.memsize_mb, 31);
        assert!(!tuning.voodoo);

        let mounts = vec![(
            'D',
            PathBuf::from(r"C:\Games\DOOM_STAGED"),
            Some(PathBuf::from(r"C:\Games\DOOM.zpt.cow")),
        )];
        let mut env_vars = BTreeMap::new();
        env_vars.insert("PATH".to_string(), "Z:\\".to_string());
        let conf = generate_beast_conf(
            &cfg,
            &tuning,
            &mounts,
            &[],
            &env_vars,
            'D',
            "",
            "DOOM.EXE",
            true,
            None,
            true,
            false,
        );
        assert!(conf.contains("core = dynamic"));
        assert!(!conf.contains("SET PATH=Z:\\"));
        assert!(conf.contains("fullscreen_mode = standard"));
        assert!(conf.contains("window_size = 1280x960"));
        assert!(conf.contains("viewport = fit"));
        assert!(conf.contains("integer_scaling = off"));
        assert!(conf.contains("shader = crt-auto"));
        assert!(conf.contains("cpu_cycles_protected = max"));
        assert!(!conf.contains("fullresolution ="));
        assert!(!conf.contains("glshader ="));
        assert!(!conf.contains("mapperfile ="));
        assert!(conf.contains("memsize = 31"));
        assert!(conf.contains("-t overlay"));
        assert!(conf.contains("SET BLASTER=A220 I7 D1"));
        assert!(conf.contains("DOOM.EXE"));

        let mapper = generate_beast_mapper(&cfg);
        assert!(!mapper.starts_with('#'));
        assert!(mapper.contains("stick_0 button 0"));
        assert!(mapper.contains("key_1 \"key 1\""));
        assert!(mapper.contains("key_esc \"key esc\""));

        assert!(conf.contains("pcspeaker = impulse"));
        assert!(!conf.contains("pcspeaker = true"));
        assert!(!conf.contains("MOUNT Y"));
        assert!(!conf.contains("cputype = 286"));
        assert!(!conf.contains("cputype = 8086_prefetch"));
        assert!(!conf.contains("cputype = 486_slow"));

        let xt = detect_game_compat_and_audio(None, "HITCHHIK.EXE", &cfg, &plan, "xt80s");
        assert_eq!(xt.memsize_mb, 1);
        assert_eq!(xt.machine, "cga");
        assert!(xt.loadfix);
        let xt_conf = generate_beast_conf(&cfg, &xt, &mounts, &[], &env_vars, 'C', "", "HITCHHIK.EXE", false, None, true, false);
        assert!(xt_conf.contains("cputype = auto"));

        // Spaced folder + directory CD-ROM mount check
        let cd_dir = dir.join("GAME.CD");
        let space_dir = dir.join("battle chess");
        fs::create_dir_all(&cd_dir).expect("mkdir cd");
        fs::create_dir_all(&space_dir).expect("mkdir space");
        let mut space_tuning = detect_game_compat_and_audio(Some(&space_dir), "CHESS.EXE", &cfg, &plan, "keen");
        space_tuning.cdrom_mount = Some(cd_dir.clone());
        let space_conf = generate_beast_conf(&cfg, &space_tuning, &[('C', dir.clone(), None)], &[], &env_vars, 'C', "battle chess", "CHESS.EXE", false, None, true, false);
        assert!(space_conf.contains("machine = svga_s3"));
        assert!(space_conf.contains(" -t cdrom"));
        assert!(space_conf.contains("MOUNT G \""));
        assert!(!space_conf.contains("CD \\battle chess"));

        let u7 = detect_game_compat_and_audio(None, "U7.EXE", &cfg, &plan, "ultima7");
        assert!(!u7.ems);
        assert!(u7.xms);

        let mut comp_cfg = cfg.clone();
        comp_cfg.cga_composite = true;
        let comp_conf = generate_beast_conf_with_shader(
            &comp_cfg,
            &xt,
            &mounts,
            &[],
            &env_vars,
            'C',
            "",
            "HITCHHIK.EXE",
            false,
            None,
            true,
            false,
            Some("crt/hyperdos_crt_hyperfocal"),
        );
        assert!(comp_conf.contains("shader = crt/hyperdos_crt_hyperfocal"));
        assert!(comp_conf.contains("composite = on"));

        let mt32_t = detect_game_compat_and_audio(None, "GAME.EXE", &cfg, &plan, "486_mt32");
        assert_eq!(mt32_t.midi_device, "mt32");
        let vgaonly_t = detect_game_compat_and_audio(None, "KEEN4.EXE", &cfg, &plan, "386_vgaonly_split");
        assert!(vgaonly_t.preserve_vgaonly);
        let vconf = generate_beast_conf_with_shader(&cfg, &vgaonly_t, &mounts, &[], &env_vars, 'C', "", "KEEN4.EXE", false, None, true, false, None);
        assert!(vconf.contains("machine = vgaonly"));

        // Verify Blood/HMI/Miles audio sync, SUBST E: HEAVEN, GUS/SB IRQ separation, SET BLASTER T4, & no false Voodoo on Screamer
        let _ = fs::remove_file(dir.join("DEFAULT.CFG"));
        fs::write(dir.join("BLOOD.CFG"), "BlasterAddress = 0x220\nBlasterInterrupt = 5\nBlasterDma8 = 3\nBlasterDma16 = 5\n").expect("blood cfg");
        let b_tune = detect_game_compat_and_audio(Some(&dir), "BLOOD", &cfg, &plan, "auto");
        assert_eq!(b_tune.sb_dma, 3);
        assert_ne!(b_tune.gus_irq, b_tune.sb_irq);

        let scr_tune = detect_game_compat_and_audio(None, "STARTH.EXE", &cfg, &plan, "screamer");
        assert!(!scr_tune.voodoo);

        let h_sub = dir.join("HEAVEN");
        fs::create_dir_all(&h_sub).expect("heaven sub");
        fs::write(dir.join("HEAVEN.BAT"), "@ECHO OFF\nSUBST E: HEAVEN\nCD HEAVEN\nHEAVEN\n").expect("heaven bat");
        let mut h_tune = detect_game_compat_and_audio(Some(&dir), "HEAVEN.BAT", &cfg, &plan, "auto");
        h_tune.sb_type = "sbpro2".into();
        assert_eq!(h_tune.extra_subst_mounts.len(), 1);
        let h_conf = generate_beast_conf(&cfg, &h_tune, &[('C', dir.clone(), None)], &[], &env_vars, 'C', "", "HEAVEN.BAT", false, None, true, false);
        assert!(h_conf.contains("MOUNT E \""));
        assert!(h_conf.contains("P330 T4\n"));
        assert!(h_conf.contains("IF NOT EXIST C:\\TEMP MD C:\\TEMP"));
        let _ = fs::remove_dir_all(&dir);
    }
}
