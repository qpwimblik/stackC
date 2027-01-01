//! HyperUnreal v3.0.0 — Leaf Compatibility Module (`fan_out = 0`, `cycles = 0`).
//!
//! Provides:
//! - Multi-source UE5 discovery (`LauncherInstalled.dat`, `HKCU` GitHub source builds, `HKLM`, drives)
//! - `.uproject` parser & UE 5.0–5.5+ feature version gating (`UeVersionCaps`)
//! - `vswhere.exe` Visual Studio / MSVC toolset & Windows SDK detector
//! - Non-destructive sibling-preserving `BuildConfiguration.xml` merger
//! - Section-aware INI merger (zero duplicate `[Section]` headers)
//! - Turnkey `RunUAT.bat` BuildCookRun shipping pipeline script (`export-uat`)
//! - Zen / Local DDC SSD relocation tuner (`zen-tune`)
//! - Git / Git LFS / Perforce VCS hygiene & pre-cook packaging auditor (`audit-vcs`)
//!
//! Zero external crates, zero hardcoded user paths, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

pub const HYPER_UNREAL_VERSION: &str = "4.1.0";
pub const UBT_MARKER: &str = "<!-- hyper_unreal managed -->";

/// Writes text to `path`, emitting a clear Perforce/VCS-friendly error if the file is read-only.
pub fn write_text_checked(path: &Path, content: &str) -> Result<(), String> {
    if path.is_file() {
        if let Ok(meta) = fs::metadata(path) {
            if meta.permissions().readonly() {
                return Err(format!(
                    "File is read-only (check out in Perforce/VCS or clear read-only attribute): {}",
                    path.display()
                ));
            }
        }
    }
    fs::write(path, content).map_err(|e| format!("write {}: {e}", path.display()))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UeEngineEntry {
    pub id: String,
    pub source: String,
    pub path: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UeVersionCaps {
    pub major: u32,
    pub minor: u32,
    pub supports_tsr_resurrection: bool,
    pub supports_pso_precaching: bool,
    pub supports_pso_proxy_delay: bool,
    pub supports_cpp20_default: bool,
    pub supports_zen_local: bool,
    pub supports_tsr_update_quality: bool,
    pub supports_uba: bool,
    pub supports_quantized_mip_bias: bool,
    pub supports_view_mip_bias: bool,
}

impl UeVersionCaps {
    pub fn from_version(major: u32, minor: u32) -> Self {
        Self {
            major,
            minor,
            supports_tsr_resurrection: major > 5 || (major == 5 && minor >= 3),
            supports_pso_precaching: major > 5 || (major == 5 && minor >= 2),
            supports_pso_proxy_delay: major > 5 || (major == 5 && minor >= 3),
            supports_cpp20_default: major > 5 || (major == 5 && minor >= 3),
            supports_zen_local: major > 5 || (major == 5 && minor >= 4),
            supports_tsr_update_quality: major > 5 || (major == 5 && minor >= 4),
            supports_uba: major > 5 || (major == 5 && minor >= 5),
            supports_quantized_mip_bias: major > 5 || (major == 5 && minor >= 6),
            supports_view_mip_bias: major > 5 || (major == 5 && minor >= 1),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct UProjectInfo {
    pub path: PathBuf,
    pub name: String,
    pub engine_association: String,
    pub version_caps: Option<UeVersionCaps>,
    pub matched_engine: Option<PathBuf>,
    pub plugins: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct VsToolchainInfo {
    pub vs_found: bool,
    pub vs_version: String,
    pub vs_path: String,
    pub msvc_toolset_version: String,
    pub win_sdk_version: String,
}

fn run_quiet(bin: &str, args: &[&str]) -> Option<String> {
    crate::deep_hw::run_quiet_stdout(bin, args)
}

fn extract_json_str_after(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)?;
    let after = &s[pos + key.len()..];
    let colon = after.find(':')?;
    let q1 = after[colon + 1..].find('"')?;
    let rest = &after[colon + 1 + q1 + 1..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '/' => out.push('/'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

/// Parses Epic Games Launcher `LauncherInstalled.dat` JSON entries regardless of key order.
pub fn parse_launcher_installed_dat(json: &str) -> Vec<UeEngineEntry> {
    let json = json.strip_prefix('\u{feff}').unwrap_or(json);
    let mut out = Vec::new();
    let bytes = json.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 1usize;
            let mut in_str = false;
            i += 1;
            while i < bytes.len() && depth > 0 {
                if in_str {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        in_str = false;
                    }
                } else if bytes[i] == b'"' {
                    in_str = true;
                } else if bytes[i] == b'{' {
                    depth += 1;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            let obj = &json[start..i];
            // Only inspect leaf installation objects (skip outer wrapper containing nested objects).
            if depth != 0 || obj.len() < 2 {
                break;
            }
            if obj[1..obj.len() - 1].contains('{') {
                i = start + 1;
                continue;
            }
            if let Some(loc) = extract_json_str_after(obj, "\"InstallLocation\"") {
                let app = extract_json_str_after(obj, "\"AppName\"").unwrap_or_default();
                if app.starts_with("UE_5.")
                    || app.starts_with("UE_6.")
                    || app.starts_with("UE_4.27")
                    || loc.contains("UE_5.")
                    || loc.contains("UE_6.")
                {
                    let id = app.strip_prefix("UE_").unwrap_or(&app).to_string();
                    out.push(UeEngineEntry {
                        id: if id.is_empty() { "UE5".to_string() } else { id },
                        source: "EpicLauncher".to_string(),
                        path: PathBuf::from(loc),
                    });
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Discovers UE5 engines across Epic Launcher manifest, HKCU GitHub source builds, HKLM, and drives.
pub fn discover_all_ue_engines() -> Vec<UeEngineEntry> {
    let mut out: Vec<UeEngineEntry> = Vec::new();
    let mut push_unique = |e: UeEngineEntry| {
        if !out.iter().any(|x| x.path.to_string_lossy().eq_ignore_ascii_case(&e.path.to_string_lossy())) {
            out.push(e);
        }
    };

    let prog_data = std::env::var("ProgramData")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| r"C:\ProgramData".to_string());
    let manifest = Path::new(&prog_data)
        .join("Epic")
        .join("UnrealEngineLauncher")
        .join("LauncherInstalled.dat");
    if let Ok(txt) = fs::read_to_string(&manifest) {
        for e in parse_launcher_installed_dat(&txt) {
            if e.path.join("Engine").is_dir() {
                push_unique(e);
            }
        }
    }

    #[cfg(windows)]
    {
        if let Some(reg_out) = run_quiet("reg", &["query", r"HKCU\SOFTWARE\Epic Games\Unreal Engine\Builds"]) {
            for line in reg_out.lines() {
                let t = line.trim();
                if let Some((left, right)) = t.split_once("REG_SZ") {
                    let id = left.trim().to_string();
                    let p = PathBuf::from(right.trim());
                    if p.join("Engine").is_dir() {
                        push_unique(UeEngineEntry {
                            id,
                            source: "SourceBuild(HKCU)".to_string(),
                            path: p,
                        });
                    }
                }
            }
        }
        if let Some(reg_out) = run_quiet("reg", &["query", r"HKLM\SOFTWARE\EpicGames\Unreal Engine", "/s"]) {
            for line in reg_out.lines() {
                let t = line.trim();
                if t.contains("InstalledDirectory") && t.contains("REG_SZ") {
                    if let Some(val) = t.split("REG_SZ").nth(1) {
                        let p = PathBuf::from(val.trim());
                        if p.join("Engine").is_dir() {
                            let id = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "UE5".to_string());
                            push_unique(UeEngineEntry {
                                id,
                                source: "Registry(HKLM)".to_string(),
                                path: p,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut scan_roots: Vec<PathBuf> = vec![PathBuf::from(r"C:\Program Files\Epic Games")];
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            scan_roots.push(PathBuf::from(local).join("Programs").join("Epic Games"));
        }
    }
    for drv in fixed_drive_letters() {
        let root_a = PathBuf::from(format!("{drv}:\\Epic Games"));
        if root_a.is_dir() {
            scan_roots.push(root_a);
        }
        let root_b = PathBuf::from(format!("{drv}:\\Program Files\\Epic Games"));
        if root_b.is_dir() {
            scan_roots.push(root_b);
        }
    }
    for env_key in ["UE_ROOT", "UNREAL_ENGINE_ROOT"] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.join("Engine").is_dir() {
                    let id = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| env_key.to_string());
                    push_unique(UeEngineEntry {
                        id,
                        source: format!("Env({env_key})"),
                        path: p,
                    });
                }
            }
        }
    }

    for root in scan_roots {
        if let Ok(rd) = fs::read_dir(&root) {
            for ent in rd.flatten() {
                let nm = ent.file_name().to_string_lossy().to_string();
                if nm.starts_with("UE_5.") || nm.starts_with("UE_6.") || nm.starts_with("UE_4.27") {
                    let p = ent.path();
                    if p.join("Engine").is_dir() {
                        push_unique(UeEngineEntry {
                            id: nm.strip_prefix("UE_").unwrap_or(&nm).to_string(),
                            source: "FolderScan".to_string(),
                            path: p,
                        });
                    }
                }
            }
        }
    }
    out
}

fn fixed_drive_letters() -> Vec<char> {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalDrives() -> u32;
            fn GetDriveTypeW(root: *const u16) -> u32;
        }
        const DRIVE_FIXED: u32 = 3;
        let mut out = Vec::new();
        // SAFETY: Win32 GetLogicalDrives & GetDriveTypeW take null-terminated UTF-16 drive roots.
        let mask = unsafe { GetLogicalDrives() };
        for i in 0..26u32 {
            if (mask & (1u32 << i)) != 0 {
                let letter = (b'A' + i as u8) as char;
                if letter < 'C' {
                    continue;
                }
                let root: [u16; 4] = [letter as u16, b':' as u16, b'\\' as u16, 0];
                let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
                if kind == DRIVE_FIXED {
                    out.push(letter);
                }
            }
        }
        out
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

fn extract_json_u32_after(s: &str, key: &str) -> Option<u32> {
    let pos = s.find(key)?;
    let after = &s[pos + key.len()..];
    let colon = after.find(':')?;
    let val = after[colon + 1..].trim_start();
    let end = val.find(|c: char| !c.is_ascii_digit()).unwrap_or(val.len());
    if end == 0 {
        return None;
    }
    val[..end].parse::<u32>().ok()
}

pub fn extract_json_array_slice<'a>(txt: &'a str, key: &str) -> Option<&'a str> {
    let pos = txt.find(key)?;
    let after = &txt[pos + key.len()..];
    let br_rel = after.find('[')?;
    let arr = &after[br_rel..];
    let bytes = arr.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
        } else if bytes[i] == b'"' {
            in_str = true;
        } else if bytes[i] == b'[' {
            depth += 1;
        } else if bytes[i] == b']' {
            depth -= 1;
            if depth == 0 {
                return Some(&arr[..=i]);
            }
        }
        i += 1;
    }
    None
}

fn read_engine_build_version_caps(engine_dir: &Path) -> Option<UeVersionCaps> {
    let bv = engine_dir.join("Engine").join("Build").join("Build.version");
    let raw = fs::read_to_string(bv).ok()?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let maj = extract_json_u32_after(clean, "\"MajorVersion\"")?;
    let min = extract_json_u32_after(clean, "\"MinorVersion\"")?;
    Some(UeVersionCaps::from_version(maj, min))
}

pub fn parse_engine_version(assoc: &str) -> Option<(u32, u32)> {
    let trimmed = assoc.trim().strip_prefix("UE_").unwrap_or(assoc.trim());
    let mut parts = trimmed.split('.');
    let maj = parts.next()?.parse::<u32>().ok()?;
    let min = parts.next()?.parse::<u32>().ok()?;
    Some((maj, min))
}

/// Finds and parses the first `*.uproject` in `project_dir` (deterministic, symlink-safe).
pub fn parse_uproject_in_dir(project_dir: &Path) -> Option<UProjectInfo> {
    let rd = fs::read_dir(project_dir).ok()?;
    let mut uproj_list: Vec<PathBuf> = rd
        .flatten()
        .filter_map(|ent| {
            let ft = ent.file_type().ok()?;
            if ft.is_symlink() || !ft.is_file() {
                return None;
            }
            let p = ent.path();
            if p.extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("uproject"))
                .unwrap_or(false)
            {
                Some(p)
            } else {
                None
            }
        })
        .collect();
    uproj_list.sort();
    let path = uproj_list.into_iter().next()?;
    let raw_txt = fs::read_to_string(&path).ok()?;
    let txt = raw_txt.strip_prefix('\u{feff}').unwrap_or(&raw_txt);
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "Project".to_string());
    let engine_association = extract_json_str_after(txt, "\"EngineAssociation\"").unwrap_or_default();
    let mut version_caps = parse_engine_version(&engine_association)
        .map(|(mj, mn)| UeVersionCaps::from_version(mj, mn));

    let engines = discover_all_ue_engines();
    let norm_assoc = engine_association
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}');
    let assoc_no_prefix = norm_assoc
        .strip_prefix("UE_")
        .or_else(|| norm_assoc.strip_prefix("ue_"))
        .unwrap_or(norm_assoc);
    let matched_engine = engines
        .iter()
        .find(|e| {
            let eid = e.id.trim().trim_start_matches('{').trim_end_matches('}');
            let eid_no_prefix = eid
                .strip_prefix("UE_")
                .or_else(|| eid.strip_prefix("ue_"))
                .unwrap_or(eid);
            eid.eq_ignore_ascii_case(norm_assoc)
                || eid_no_prefix.eq_ignore_ascii_case(assoc_no_prefix)
        })
        .map(|e| e.path.clone());
    if version_caps.is_none() {
        if let Some(ref eng_path) = matched_engine {
            version_caps = read_engine_build_version_caps(eng_path);
        }
    }

    let mut plugins = Vec::new();
    if let Some(arr) = extract_json_array_slice(txt, "\"Plugins\"") {
        let mut rest = arr;
        while let Some(np) = rest.find("\"Name\"") {
            let chunk = &rest[np..];
            if let Some(nm) = extract_json_str_after(chunk, "\"Name\"") {
                plugins.push(nm);
            }
            rest = &chunk[6..];
        }
    }
    Some(UProjectInfo {
        path,
        name,
        engine_association,
        version_caps,
        matched_engine,
        plugins,
    })
}

fn parse_dotted_version_tuple(s: &str) -> (u32, u32, u32, u32) {
    let mut parts = s.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

/// Probes Visual Studio 2022/Preview MSVC toolset via `vswhere.exe` and highest Windows 10/11 SDK.
pub fn probe_vs_and_sdk() -> VsToolchainInfo {
    let mut info = VsToolchainInfo::default();
    #[cfg(windows)]
    {
        let pf_x86 = std::env::var("ProgramFiles(x86)")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| r"C:\Program Files (x86)".to_string());
        let vswhere_cands = [
            PathBuf::from(&pf_x86).join(r"Microsoft Visual Studio\Installer\vswhere.exe"),
            PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\Installer\vswhere.exe"),
        ];
        if let Some(vswhere) = vswhere_cands.iter().find(|p| p.is_file()) {
            let vs_s = vswhere.to_string_lossy();
            let base_args = [
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            ];
            let pre_args = [
                "-latest",
                "-prerelease",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            ];
            let mut query_set = base_args.as_slice();
            let mut found_path = run_quiet(
                &vs_s,
                &[query_set[0], query_set[1], query_set[2], query_set[3], query_set[4], "-property", "installationPath"],
            )
            .filter(|s| !s.is_empty());
            if found_path.is_none() {
                query_set = pre_args.as_slice();
                found_path = run_quiet(
                    &vs_s,
                    &[query_set[0], query_set[1], query_set[2], query_set[3], query_set[4], query_set[5], "-property", "installationPath"],
                )
                .filter(|s| !s.is_empty());
            }
            if let Some(p) = found_path {
                info.vs_found = true;
                info.vs_path = p;
                let mut v_args = query_set.to_vec();
                v_args.push("-property");
                v_args.push("catalog_productDisplayVersion");
                if let Some(v) = run_quiet(&vs_s, &v_args) {
                    info.vs_version = v;
                }
            }
        }
        if !info.vs_path.is_empty() {
            let msvc_root = Path::new(&info.vs_path).join("VC").join("Tools").join("MSVC");
            if let Ok(rd) = fs::read_dir(&msvc_root) {
                let mut toolsets: Vec<String> = rd
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        if p.join("bin").join("Hostx64").join("x64").join("cl.exe").is_file() {
                            Some(e.file_name().to_string_lossy().to_string())
                        } else {
                            None
                        }
                    })
                    .collect();
                toolsets.sort_by_key(|v| parse_dotted_version_tuple(v));
                if let Some(best) = toolsets.pop() {
                    info.msvc_toolset_version = best;
                }
            }
        }
        let mut kits_roots: Vec<PathBuf> = vec![PathBuf::from(&pf_x86).join(r"Windows Kits\10")];
        if !kits_roots[0].join("Include").is_dir() {
            if let Some(reg_out) = run_quiet(
                "reg",
                &["query", r"HKLM\SOFTWARE\Microsoft\Windows Kits\Installed Roots", "/v", "KitsRoot10"],
            ) {
                for line in reg_out.lines() {
                    if let Some((_, val)) = line.split_once("REG_SZ") {
                        let kr = PathBuf::from(val.trim());
                        if kr.join("Include").is_dir() {
                            kits_roots.insert(0, kr);
                            break;
                        }
                    }
                }
            }
        }
        for kr in kits_roots {
            let kits_inc = kr.join("Include");
            if let Ok(rd) = fs::read_dir(&kits_inc) {
                let mut vers: Vec<String> = rd
                    .flatten()
                    .filter_map(|e| {
                        let s = e.file_name().to_string_lossy().to_string();
                        if s.starts_with("10.0.") && e.path().is_dir() {
                            Some(s)
                        } else {
                            None
                        }
                    })
                    .collect();
                vers.sort_by_key(|v| parse_dotted_version_tuple(v));
                if let Some(best) = vers.pop() {
                    info.win_sdk_version = best;
                    break;
                }
            }
        }
    }
    info
}

fn extract_xml_children_excluding(xml: &str, outer_tag: &str, exclude: &[&str]) -> String {
    let clean = xml.strip_prefix('\u{feff}').unwrap_or(xml);
    let open_pat = format!("<{outer_tag}");
    let Some(cfg_start) = clean.find(&open_pat) else {
        return String::new();
    };
    let Some(open_end) = clean[cfg_start..].find('>') else {
        return String::new();
    };
    let inner_start = cfg_start + open_end + 1;
    let close_outer = format!("</{outer_tag}>");
    let Some(cfg_end_rel) = clean[inner_start..].rfind(&close_outer) else {
        return String::new();
    };
    let inner = &clean[inner_start..inner_start + cfg_end_rel];
    let bytes = inner.as_bytes();
    let mut preserved = String::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(lt_rel) = inner[i..].find('<') else {
            break;
        };
        let lt = i + lt_rel;
        if inner[lt..].starts_with("<!--") {
            if let Some(ce) = inner[lt + 4..].find("-->") {
                i = lt + 4 + ce + 3;
                continue;
            }
            break;
        }
        if inner[lt..].starts_with("</") || inner[lt..].starts_with("<?") {
            if let Some(gt) = inner[lt..].find('>') {
                i = lt + gt + 1;
                continue;
            }
            break;
        }
        let name_start = lt + 1;
        let mut name_end = name_start;
        while name_end < bytes.len()
            && (bytes[name_end].is_ascii_alphanumeric()
                || bytes[name_end] == b'_'
                || bytes[name_end] == b'-'
                || bytes[name_end] == b'.'
                || bytes[name_end] == b':')
        {
            name_end += 1;
        }
        let tag = &inner[name_start..name_end];
        if tag.is_empty() {
            i = lt + 1;
            continue;
        }
        let Some(gt_rel) = inner[name_end..].find('>') else {
            break;
        };
        let gt = name_end + gt_rel;
        let self_closing = gt > lt && bytes[gt - 1] == b'/';
        let block_end = if self_closing {
            gt + 1
        } else {
            let close_pat = format!("</{tag}>");
            if let Some(ce_rel) = inner[gt + 1..].find(&close_pat) {
                gt + 1 + ce_rel + close_pat.len()
            } else {
                gt + 1
            }
        };
        if !exclude.iter().any(|m| m.eq_ignore_ascii_case(tag)) {
            let indent = if outer_tag == "Configuration" { "  " } else { "    " };
            let _ = writeln!(preserved, "{indent}{}", inner[lt..block_end].trim());
        }
        i = block_end;
    }
    preserved
}

/// Non-destructively merges HyperUnreal UBT XML while preserving ALL user `<WindowsPlatform>`,
/// `<Horde>`, `<XGE>`, `<FASTBuild>`, `<RemoteToolChain>`, `<AndroidPlatform>`, and unmanaged
/// `<BuildConfiguration>` children.
///
/// Only emits schema-valid UE 5.0–5.7+ UBT tags:
/// - `<ParallelExecutor>` (`MaxProcessorCount`, `MemoryPerActionBytes`)
/// - `<BuildConfiguration>` (`MaxParallelActions`, `bUseUnityBuild`, `bUseAdaptiveUnityBuild`,
///   `bUsePCHFiles`, `bUseSharedPCHs`, optional `bAllowUBAExecutor`/`bAllowUBALocalExecutor`)
/// - Optional `<UnrealBuildAccelerator>` (`bStoreObjFilesCompressed`) when `enable_uba` is true.
pub fn merge_ubt_xml_preserving_siblings(
    existing: &str,
    jobs: usize,
    mem_per_action_bytes: u64,
    enable_uba: bool,
) -> String {
    let top_exclude: Vec<&str> =
        vec!["ParallelExecutor", "BuildConfiguration", "UnrealBuildAccelerator"];
    let preserved_top = extract_xml_children_excluding(existing, "Configuration", &top_exclude);

    let bc_exclude: Vec<&str> = vec![
        "MaxParallelActions",
        "bUseUnityBuild",
        "bUseAdaptiveUnityBuild",
        "bAdaptiveUnityBuild",
        "bUsePCHFiles",
        "bUseSharedPCHs",
        "bAllowLTCG",
        "bAllowUBAExecutor",
        "bAllowUBALocalExecutor",
    ];
    let preserved_bc = extract_xml_children_excluding(existing, "BuildConfiguration", &bc_exclude);

    let uba_bc = if enable_uba {
        "    <bAllowUBAExecutor>true</bAllowUBAExecutor>\n    <bAllowUBALocalExecutor>true</bAllowUBALocalExecutor>\n"
    } else {
        ""
    };
    let uba_block = if enable_uba {
        "  <UnrealBuildAccelerator>\n    <bStoreObjFilesCompressed>true</bStoreObjFilesCompressed>\n  </UnrealBuildAccelerator>\n"
    } else {
        ""
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\" ?>\n\
         {UBT_MARKER}\n\
         <Configuration xmlns=\"https://www.unrealengine.com/BuildConfiguration\">\n\
           <ParallelExecutor>\n\
             <MaxProcessorCount>{jobs}</MaxProcessorCount>\n\
             <MemoryPerActionBytes>{mem_per_action_bytes}</MemoryPerActionBytes>\n\
           </ParallelExecutor>\n\
           <BuildConfiguration>\n\
             <MaxParallelActions>{jobs}</MaxParallelActions>\n\
             <bUseUnityBuild>true</bUseUnityBuild>\n\
             <bUseAdaptiveUnityBuild>true</bUseAdaptiveUnityBuild>\n\
             <bUsePCHFiles>true</bUsePCHFiles>\n\
             <bUseSharedPCHs>true</bUseSharedPCHs>\n\
         {uba_bc}\
         {preserved_bc}\
           </BuildConfiguration>\n\
         {uba_block}\
         {preserved_top}\
         </Configuration>\n"
    )
}

/// Strips a managed INI block delimited by `; >>> hyper_unreal {tag} >>>` / `; <<< hyper_unreal {tag} <<<`
/// (and legacy `; >>> hyper_unreal managed >>>` / `; <<< hyper_unreal managed <<<`).
pub fn strip_managed_ini_block(src: &str, tag: &str) -> String {
    let begin = format!("; >>> hyper_unreal {tag} >>>");
    let end = format!("; <<< hyper_unreal {tag} <<<");
    let mut out = Vec::new();
    let mut in_blk = false;
    let norm = src.replace("\r\n", "\n");
    for raw in norm.lines() {
        let t = raw.trim();
        if t == begin || t == "; >>> hyper_unreal managed >>>" {
            in_blk = true;
            continue;
        }
        if t == end || t == "; <<< hyper_unreal managed <<<" {
            in_blk = false;
            continue;
        }
        if !in_blk {
            out.push(raw);
        }
    }
    while out.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
        out.pop();
    }
    if out.is_empty() {
        String::new()
    } else {
        let mut s = out.join("\n");
        s.push('\n');
        s
    }
}

/// Copies `path` to `<path>.pre_hyper_unreal.bak` once, skipping files already created/managed by HyperUnreal.
pub fn backup_ini_once(path: &Path) -> Result<bool, String> {
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", path.display()));
    if !path.is_file() || bak.exists() {
        return Ok(false);
    }
    if let Ok(txt) = fs::read_to_string(path) {
        if txt.contains("; >>> hyper_unreal ") {
            return Ok(false);
        }
    }
    fs::copy(path, &bak).map_err(|e| format!("backup {}: {e}", bak.display()))?;
    Ok(true)
}

/// Returns `true` if `txt` contains a non-commented INI line matching `key = ...` (case-insensitive).
pub fn ini_has_key(txt: &str, key: &str) -> bool {
    txt.lines().any(|raw| {
        let t = raw.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('#') {
            return false;
        }
        t.split_once('=')
            .map(|(lhs, _)| lhs.trim().eq_ignore_ascii_case(key))
            .unwrap_or(false)
    })
}

/// Returns `true` if `section_header` contains a non-commented INI line matching `key = ...` (case-insensitive).
pub fn ini_has_key_in_section(txt: &str, section_header: &str, key: &str) -> bool {
    let mut in_sec = false;
    for raw in txt.strip_prefix('\u{feff}').unwrap_or(txt).lines() {
        let t = raw.trim();
        if t.starts_with('[') && t.ends_with(']') {
            in_sec = t.eq_ignore_ascii_case(section_header);
            continue;
        }
        if !in_sec || t.is_empty() || t.starts_with(';') || t.starts_with('#') {
            continue;
        }
        if let Some((lhs, _)) = t.split_once('=') {
            if lhs.trim().eq_ignore_ascii_case(key) {
                return true;
            }
        }
    }
    false
}

/// Section-aware INI merger: inserts managed block at the END of an existing `[Section]` header
/// so HyperUnreal settings win UE5's last-key-wins precedence with zero duplicate `[Section]` headers.
pub fn merge_ini_section_managed(
    existing: &str,
    section_header: &str,
    tag: &str,
    kv_lines: &[String],
) -> String {
    let begin = format!("; >>> hyper_unreal {tag} >>>");
    let end = format!("; <<< hyper_unreal {tag} <<<");
    let clean = existing.strip_prefix('\u{feff}').unwrap_or(existing);
    let stripped = strip_managed_ini_block(clean, tag);
    let mut lines: Vec<String> = stripped.lines().map(|s| s.to_string()).collect();
    while lines.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
        lines.pop();
    }

    let mut block = Vec::with_capacity(kv_lines.len() + 2);
    block.push(begin);
    block.extend(kv_lines.iter().cloned());
    block.push(end);

    if let Some(pos) = lines
        .iter()
        .position(|l| l.trim().eq_ignore_ascii_case(section_header))
    {
        let next_sec = lines[pos + 1..]
            .iter()
            .position(|l| {
                let t = l.trim();
                t.starts_with('[') && t.ends_with(']')
            })
            .map(|rel| pos + 1 + rel)
            .unwrap_or(lines.len());
        let mut ins_pos = next_sec;
        while ins_pos > pos + 1 && lines[ins_pos - 1].trim().is_empty() {
            ins_pos -= 1;
        }
        if next_sec < lines.len() && ins_pos == next_sec {
            block.push(String::new());
        }
        for (ins, b) in (ins_pos..).zip(block) {
            lines.insert(ins, b);
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    } else {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(section_header.to_string());
        lines.extend(block);
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}

/// Exports turnkey `RunUAT.bat BuildCookRun` Shipping script (`package_ue5_shipping.ps1`).
pub fn export_uat_shipping_script(project_dir: &Path, gold: bool) -> Result<String, String> {
    fs::create_dir_all(project_dir).map_err(|e| format!("create dir: {e}"))?;
    let uproj = parse_uproject_in_dir(project_dir);
    let default_proj = uproj
        .as_ref()
        .map(|u| u.path.to_string_lossy().replace('\'', "''"))
        .unwrap_or_else(|| "MyGame.uproject".to_string());
    let default_eng = uproj
        .and_then(|u| u.matched_engine)
        .map(|p| p.to_string_lossy().replace('\'', "''"))
        .unwrap_or_default();
    let pack_flag = if gold { "--max" } else { "" };
    let out_path = project_dir.join("package_ue5_shipping.ps1");
    let script = format!(
        "# HyperUnreal v{HYPER_UNREAL_VERSION} — Turnkey UE5 RunUAT.bat Shipping Packager\n\
         param(\n\
             [string]$EngineDir = '{default_eng}',\n\
             [string]$UProjectPath = '{default_proj}',\n\
             [string]$ArchiveDir = ''\n\
         )\n\
         $ErrorActionPreference = 'Stop'\n\
         if (-not $ArchiveDir) {{\n\
             $parent = Split-Path -Parent $UProjectPath\n\
             if (-not $parent) {{ $parent = (Get-Location).Path }}\n\
             $ArchiveDir = Join-Path $parent 'PackagedShipping'\n\
         }}\n\
         if (-not $EngineDir -or -not (Test-Path $EngineDir)) {{ throw 'Pass -EngineDir pointing to your UE5 installation.' }}\n\
         $uat = Join-Path $EngineDir 'Engine\\Build\\BatchFiles\\RunUAT.bat'\n\
         if (-not (Test-Path $uat)) {{ throw \"RunUAT.bat not found at $uat\" }}\n\
         Write-Host '[1/3] Running BuildCookRun (IoStore + Oodle + NoDebugInfo)...' -ForegroundColor Cyan\n\
         & $uat BuildCookRun \"-project=$UProjectPath\" -noP4 -platform=Win64 -clientconfig=Shipping -serverconfig=Shipping -build -cook -stage -pak -iostore -compressed -prereqs -nodebuginfo -archive \"-archivedirectory=$ArchiveDir\" -utf8output\n\
         if ($LASTEXITCODE -ne 0) {{ throw \"RunUAT failed ($LASTEXITCODE)\" }}\n\
         Write-Host '[2/3] Running HyperUnreal Package Audit...' -ForegroundColor Cyan\n\
         if (Get-Command hyper_unreal.exe -ErrorAction SilentlyContinue) {{\n\
             & hyper_unreal.exe audit-pkg $ArchiveDir\n\
             Write-Host '[3/3] Optional PTZ2 release archive command:' -ForegroundColor Green\n\
             Write-Host \"  hyper_unreal pack-ptz `\"$ArchiveDir`\" release.ptz {pack_flag}\"\n\
         }}\n"
    );
    write_text_checked(&out_path, &script)?;
    Ok(out_path.to_string_lossy().to_string())
}

/// Configures Local DDC / Zen Storage Server path relocation cleanly in `Config/DefaultEngine.ini`.
/// Writes `[Zen.AutoLaunch]` (UE 5.4–5.7+ `ZenLocal`), `[DerivedDataBackendGraph]` (source builds),
/// AND `[InstalledDerivedDataBackendGraph]` (Epic Launcher installed builds).
pub fn apply_zen_ddc_config(project_dir: &Path, ddc_dir: &Path) -> Result<String, String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config: {e}"))?;
    let ini_path = cfg_dir.join("DefaultEngine.ini");
    let _ = backup_ini_once(&ini_path)?;
    let existing = if ini_path.is_file() {
        fs::read_to_string(&ini_path).unwrap_or_default()
    } else {
        String::new()
    };
    let clean_path = ddc_dir
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    let zen_data = if clean_path.contains(' ') {
        format!("DataPath=\"{clean_path}/Zen\"")
    } else {
        format!("DataPath={clean_path}/Zen")
    };
    let zen_kvs = vec![zen_data];
    let m1 = merge_ini_section_managed(&existing, "[Zen.AutoLaunch]", "zen", &zen_kvs);
    let kvs = vec![
        format!("Local=(Type=FileSystem, ReadOnly=false, Clean=false, Flush=false, PurgeTransient=true, DeleteUnused=true, UnusedFileAge=34, FoldersToClean=-1, Path=\"{clean_path}\")"),
    ];
    let m2 = merge_ini_section_managed(&m1, "[DerivedDataBackendGraph]", "ddc", &kvs);
    let out = merge_ini_section_managed(&m2, "[InstalledDerivedDataBackendGraph]", "ddc_inst", &kvs);
    write_text_checked(&ini_path, &out)?;
    Ok(ini_path.to_string_lossy().to_string())
}

#[derive(Clone, Debug, Default)]
pub struct VcsPrecookAudit {
    pub root: String,
    pub findings: Vec<String>,
    pub templates_written: Vec<String>,
}

const UE_GITIGNORE_TEMPLATE: &str = "\
# HyperUnreal UE5 .gitignore
Binaries/
DerivedDataCache/
Intermediate/
Saved/
Build/
.vs/
.idea/
*.VC.db
*.opensdf
*.sdf
*.sln
*.suo
*.pdb
*.pre_hyper_unreal.bak
";

const UE_GITATTRIBUTES_TEMPLATE: &str = "\
# HyperUnreal UE5 Git LFS .gitattributes
*.uasset filter=lfs diff=lfs merge=lfs -text
*.umap filter=lfs diff=lfs merge=lfs -text
*.fbx filter=lfs diff=lfs merge=lfs -text
*.wav filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
*.tga filter=lfs diff=lfs merge=lfs -text
*.exr filter=lfs diff=lfs merge=lfs -text
*.ucas filter=lfs diff=lfs merge=lfs -text
*.utoc filter=lfs diff=lfs merge=lfs -text
";

pub fn audit_vcs_and_precook(project_dir: &Path, init_templates: bool) -> Result<VcsPrecookAudit, String> {
    if !project_dir.is_dir() {
        return Err(format!("Directory not found: {}", project_dir.display()));
    }
    let mut rep = VcsPrecookAudit {
        root: project_dir.to_string_lossy().to_string(),
        ..Default::default()
    };

    let gi = project_dir.join(".gitignore");
    if gi.is_file() {
        let txt = fs::read_to_string(&gi).unwrap_or_default();
        for req in ["Intermediate", "Saved", "DerivedDataCache", "*.pdb", "pre_hyper_unreal.bak"] {
            if !txt.contains(req) {
                rep.findings.push(format!("[VCS] .gitignore missing rule for `{req}`"));
            }
        }
    } else if init_templates {
        fs::write(&gi, UE_GITIGNORE_TEMPLATE).map_err(|e| format!("write .gitignore: {e}"))?;
        rep.templates_written.push(".gitignore".to_string());
    } else {
        rep.findings.push("[VCS] Missing .gitignore (run with --init to create UE5 template)".to_string());
    }

    let ga = project_dir.join(".gitattributes");
    if ga.is_file() {
        let txt = fs::read_to_string(&ga).unwrap_or_default();
        if !txt.contains("filter=lfs") {
            rep.findings.push("[VCS] .gitattributes present but missing Git LFS rules for UE5 binary assets".to_string());
        }
    } else if init_templates {
        fs::write(&ga, UE_GITATTRIBUTES_TEMPLATE).map_err(|e| format!("write .gitattributes: {e}"))?;
        rep.templates_written.push(".gitattributes".to_string());
    } else {
        rep.findings.push("[VCS] Missing .gitattributes Git LFS config (run with --init)".to_string());
    }

    let game_ini = project_dir.join("Config").join("DefaultGame.ini");
    if game_ini.is_file() {
        let low = fs::read_to_string(&game_ini).unwrap_or_default().to_ascii_lowercase();
        if low.contains("bcookall=true") {
            rep.findings.push("[PRECOOK] bCookAll=True wastes cook time & shipping size — switch to False".to_string());
        }
        if low.contains("buseiostore=false") {
            rep.findings.push("[PRECOOK] bUseIoStore=False disables compact UE5 IoStore (.ucas/.utoc)".to_string());
        }
        if low.contains("bincludedebugfiles=true") {
            rep.findings.push("[PRECOOK] bIncludeDebugFiles=True ships .pdb files inside your game!".to_string());
        }
    }
    Ok(rep)
}

pub fn format_vcs_precook(r: &VcsPrecookAudit) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(s, "=== HyperUnreal v{HYPER_UNREAL_VERSION} VCS & Pre-Cook Hygiene Audit ===");
    let _ = writeln!(s, "Root: {} | findings={} | templates_written={}", r.root, r.findings.len(), r.templates_written.len());
    for t in &r.templates_written {
        let _ = writeln!(s, "  [CREATED] {t}");
    }
    for f in &r.findings {
        let _ = writeln!(s, "  {f}");
    }
    if r.findings.is_empty() {
        let _ = writeln!(s, "  [OK] VCS & Pre-Cook hygiene looks clean.");
    }
    s
}

#[cfg(all(test, windows))]
pub(crate) fn find_sdk_dxc_exe() -> Option<PathBuf> {
    let pf_x86 = std::env::var("ProgramFiles(x86)")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| r"C:\Program Files (x86)".to_string());
    let mut roots = vec![PathBuf::from(&pf_x86).join(r"Windows Kits\10\bin")];
    if !roots[0].is_dir() {
        if let Some(reg_out) = run_quiet(
            "reg",
            &["query", r"HKLM\SOFTWARE\Microsoft\Windows Kits\Installed Roots", "/v", "KitsRoot10"],
        ) {
            for line in reg_out.lines() {
                if let Some((_, val)) = line.split_once("REG_SZ") {
                    let kr = PathBuf::from(val.trim()).join("bin");
                    if kr.is_dir() {
                        roots.insert(0, kr);
                        break;
                    }
                }
            }
        }
    }
    for root in roots {
        if let Ok(rd) = fs::read_dir(&root) {
            let mut cands: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("x64").join("dxc.exe"))
                .filter(|p| p.is_file())
                .collect();
            cands.sort();
            if let Some(best) = cands.pop() {
                return Some(best);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launcher_manifest_and_ubt_sibling_preservation_work() {
        let json = r#"{"InstallationList":[{"InstallLocation":"D:\\Games\\UE_5.4","AppName":"UE_5.4"}]}"#;
        let list = parse_launcher_installed_dat(json);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "5.4");

        let existing = "<Configuration><Horde><Server>https://horde.local</Server></Horde><WindowsPlatform><CompilerVersion>14.38.33130</CompilerVersion></WindowsPlatform><ParallelExecutor><MaxProcessorCount>2</MaxProcessorCount></ParallelExecutor><BuildConfiguration><bAllowXGE>false</bAllowXGE></BuildConfiguration></Configuration>";
        let merged = merge_ubt_xml_preserving_siblings(existing, 12, 1_610_612_736, true);
        assert!(merged.contains("<Horde><Server>https://horde.local</Server></Horde>"));
        assert!(merged.contains("<WindowsPlatform><CompilerVersion>14.38.33130</CompilerVersion></WindowsPlatform>"));
        assert!(merged.contains("<bAllowXGE>false</bAllowXGE>"));
        assert!(merged.contains("<MaxProcessorCount>12</MaxProcessorCount>"));
        assert!(merged.contains("<bUseAdaptiveUnityBuild>true</bUseAdaptiveUnityBuild>"));
        assert!(merged.contains("<bAllowUBAExecutor>true</bAllowUBAExecutor>"));
        assert!(merged.contains("<UnrealBuildAccelerator>"));
        assert!(!merged.contains("<bUseLLD>"));
        assert!(!merged.contains("<bAllowLTCG>"));
    }

    #[test]
    fn ini_section_merge_zen_uat_and_vcs_work() {
        let existing = "[/Script/Engine.RendererSettings]\nr.Lumen=1\n";
        let m1 = merge_ini_section_managed(
            existing,
            "[/Script/Engine.RendererSettings]",
            "tsr",
            &["r.AntiAliasingMethod=4".to_string()],
        );
        assert_eq!(m1.matches("[/Script/Engine.RendererSettings]").count(), 1);
        assert!(m1.contains("r.Lumen=1"));
        assert!(m1.contains("r.AntiAliasingMethod=4"));
        let m2 = merge_ini_section_managed(
            &m1,
            "[/Script/Engine.RendererSettings]",
            "tsr",
            &["r.AntiAliasingMethod=4".to_string()],
        );
        assert_eq!(m1, m2);

        let dir = std::env::temp_dir().join(format!("hu_compat_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("Config")).expect("mkdir");
        fs::write(dir.join("Demo.uproject"), r#"{"EngineAssociation":"5.4","Plugins":[]}"#).expect("uproj");
        fs::write(dir.join("Config/DefaultGame.ini"), "bcookall=true\nbIncludeDebugFiles=True\n").expect("gi");

        let zen_ini = apply_zen_ddc_config(&dir, Path::new(r"D:\UE_DDC")).expect("zen");
        let zen_txt = fs::read_to_string(&zen_ini).expect("read zen ini");
        assert!(zen_txt.contains("[Zen.AutoLaunch]"));
        assert!(zen_txt.contains("DataPath=D:/UE_DDC/Zen"));
        assert!(zen_txt.contains("[DerivedDataBackendGraph]"));
        assert!(zen_txt.contains("[InstalledDerivedDataBackendGraph]"));
        assert!(zen_txt.contains("Path=\"D:/UE_DDC\""));
        let uat = export_uat_shipping_script(&dir, true).expect("uat");
        assert!(Path::new(&uat).is_file());
        let vcs = audit_vcs_and_precook(&dir, true).expect("vcs");
        assert_eq!(vcs.templates_written.len(), 2);
        assert!(vcs.findings.iter().any(|f| f.contains("bCookAll=True")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn launcher_key_order_xml_arbitrary_siblings_and_ini_bom_case() {
        // AppName appearing BEFORE InstallLocation must still parse.
        let json = "\u{feff}{\"InstallationList\":[{\"AppName\":\"UE_5.5\",\"InstallLocation\":\"E:\\\\UE_5.5\"}]}";
        let list = parse_launcher_installed_dat(json);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "5.5");
        assert!(list[0].path.to_string_lossy().contains("UE_5.5"));

        // Arbitrary studio/platform sibling blocks must be preserved.
        let xml = "\u{feff}<Configuration><RemoteToolChain><Server>mac01</Server></RemoteToolChain><AndroidPlatform><SDK>34</SDK></AndroidPlatform><ParallelExecutor><MaxProcessorCount>2</MaxProcessorCount></ParallelExecutor></Configuration>";
        let merged = merge_ubt_xml_preserving_siblings(xml, 10, 1_610_612_736, false);
        assert!(merged.contains("<RemoteToolChain><Server>mac01</Server></RemoteToolChain>"));
        assert!(merged.contains("<AndroidPlatform><SDK>34</SDK></AndroidPlatform>"));
        assert!(merged.contains("<MaxProcessorCount>10</MaxProcessorCount>"));

        // BOM + lowercase INI section must merge without duplicate header.
        let ini = "\u{feff}[/script/engine.renderersettings]\nr.Lumen=1\n";
        let out = merge_ini_section_managed(
            ini,
            "[/Script/Engine.RendererSettings]",
            "tsr",
            &["r.AntiAliasingMethod=4".to_string()],
        );
        assert_eq!(
            out.to_ascii_lowercase()
                .matches("[/script/engine.renderersettings]")
                .count(),
            1,
            "must not emit duplicate section:\n{out}"
        );
        assert!(out.contains("r.Lumen=1"));
        assert!(out.contains("r.AntiAliasingMethod=4"));
    }

    #[test]
    fn uproject_plugins_scope_and_build_version_caps_and_spaced_ddc_work() {
        let dir = std::env::temp_dir().join(format!("hu_compat_edge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("FakeEngine/Engine/Build")).expect("mkdir eng");
        fs::write(
            dir.join("FakeEngine/Engine/Build/Build.version"),
            "{\"MajorVersion\": 5, \"MinorVersion\": 5, \"PatchVersion\": 2}\n",
        )
        .expect("bv");
        let caps = read_engine_build_version_caps(&dir.join("FakeEngine")).expect("caps");
        assert_eq!((caps.major, caps.minor), (5, 5));
        assert!(caps.supports_uba);
        assert!(caps.supports_view_mip_bias);
        assert!(!caps.supports_quantized_mip_bias);

        // Modules appearing AFTER Plugins must NOT be parsed as plugins.
        fs::write(
            dir.join("Edge.uproject"),
            "{\n  \"EngineAssociation\": \"5.5\",\n  \"Plugins\": [{\"Name\": \"Niagara\", \"Enabled\": true}],\n  \"Modules\": [{\"Name\": \"MyGameModule\", \"Type\": \"Runtime\"}]\n}\n",
        )
        .expect("uproj");
        let up = parse_uproject_in_dir(&dir).expect("parse uproj");
        assert_eq!(up.plugins, vec!["Niagara".to_string()]);

        // Spaced DDC path must be quoted and written for both source and installed graphs.
        let ini = apply_zen_ddc_config(&dir, Path::new(r"D:\My Games\UE DDC\")).expect("zen spaced");
        let txt = fs::read_to_string(&ini).expect("read ini");
        assert!(txt.contains("Path=\"D:/My Games/UE DDC\""));
        assert!(txt.contains("DataPath=\"D:/My Games/UE DDC/Zen\""));
        assert!(txt.contains("[InstalledDerivedDataBackendGraph]"));
        assert!(txt.contains("[DerivedDataBackendGraph]"));
        assert!(txt.contains("[Zen.AutoLaunch]"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ini_end_of_section_precedence_section_scoped_keys_and_uba_toggle_off() {
        let existing = "[/Script/Engine.RendererSettings]\nr.ScreenPercentage = 100\n\n[OtherSection]\nr.TSR.Resurrection=0\n";
        assert!(ini_has_key_in_section(
            existing,
            "[/Script/Engine.RendererSettings]",
            "r.ScreenPercentage"
        ));
        assert!(!ini_has_key_in_section(
            existing,
            "[/Script/Engine.RendererSettings]",
            "r.TSR.Resurrection"
        ));
        assert!(ini_has_key_in_section(
            existing,
            "[OtherSection]",
            "r.TSR.Resurrection"
        ));
        let merged = merge_ini_section_managed(
            existing,
            "[/Script/Engine.RendererSettings]",
            "tsr",
            &["r.ScreenPercentage=67".to_string()],
        );
        let p_user = merged.find("r.ScreenPercentage = 100").expect("user key");
        let p_hu = merged.find("r.ScreenPercentage=67").expect("hu key");
        let p_other = merged.find("[OtherSection]").expect("other sec");
        assert!(p_user < p_hu && p_hu < p_other, "HU must win last-key-wins inside section:\n{merged}");
        assert_eq!(
            merged.matches("[/Script/Engine.RendererSettings]").count(),
            1
        );

        let xml_on = merge_ubt_xml_preserving_siblings("<Configuration/>", 8, 1_073_741_824, true);
        assert!(xml_on.contains("<bAllowUBAExecutor>true</bAllowUBAExecutor>"));
        assert!(xml_on.contains("<UnrealBuildAccelerator>"));
        let xml_off = merge_ubt_xml_preserving_siblings(&xml_on, 8, 1_073_741_824, false);
        assert!(!xml_off.contains("<bAllowUBAExecutor>"));
        assert!(!xml_off.contains("<bAllowUBALocalExecutor>"));
        assert!(!xml_off.contains("<UnrealBuildAccelerator>"));
    }
}
