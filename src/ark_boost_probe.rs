//! ArkBoost v2.13.0 — Hardware, Storefront, Storage, Cache & Log Probing.
//!
//! `fan_out = 4`: `crate::ark_boost_types`, `crate::deep_hw`, `crate::hyper_unreal_core`, `crate::wukong_boost_hw`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ark_boost_types::*;
use crate::deep_hw::{detect_cpu_topology, query_total_ram_mb};
use crate::hyper_unreal_core::probe_ue_display_and_best_gpu;
pub use crate::wukong_boost_hw::{
    clear_windows_dx_flip_vrr_prefs, clear_windows_high_perf_gpu_pref,
    enumerate_dxgi_adapters, enumerate_dxgi_adapters_and_displays, enumerate_dxgi_displays,
    has_windows_dx_flip_vrr_prefs, has_windows_high_perf_gpu_pref, is_intel_arc_rebar_warning,
    is_virtual_display_adapter, known_local_app_data_dir, load_dx_syms,
    probe_live_battery_state, probe_wb_system_env, query_live_vram_pressure,
    read_steam_registry_path, run_d3d11_gpu_microbench, set_windows_dx_flip_vrr_prefs,
    set_windows_high_perf_gpu_pref, FnCreateDxgiFactory1, FnD3d11CreateDevice, FnD3dCompile,
};

/// Scans `Saved/SavedArksLocal` (both flat `*.ark` and ASA `<Map>_WP/<Map>_WP.ark` subdirs)
/// for the most recently modified `*.ark` save file and returns its stem.
pub fn detect_active_ark_map_hint(cfg_dir: &Path, game_root: Option<&Path>) -> Option<String> {
    let saved = resolve_ark_saved_dir(cfg_dir, game_root)?;
    let local_arks = saved.join("SavedArksLocal");
    let rd = fs::read_dir(&local_arks).ok()?;
    let mut best: Option<(std::time::SystemTime, String)> = None;
    let mut check_ark = |p: &Path, meta: &fs::Metadata| {
        let is_ark = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("ark"))
            .unwrap_or(false);
        if !is_ark || !meta.is_file() {
            return;
        }
        let stem = match p.file_stem().and_then(|s| s.to_str()) {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => return,
        };
        let mtime = meta.modified().ok().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        if best.as_ref().map(|(bt, _)| mtime > *bt).unwrap_or(true) {
            best = Some((mtime, stem));
        }
    };
    let mut subdirs_seen = 0usize;
    for entry in rd.flatten().take(128) {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_file() {
            if let Ok(m) = entry.metadata() {
                check_ark(&p, &m);
            }
        } else if ft.is_dir() && subdirs_seen < 64 {
            subdirs_seen += 1;
            if let Ok(sub_rd) = fs::read_dir(&p) {
                for sub_ent in sub_rd.flatten().take(64) {
                    let Ok(sft) = sub_ent.file_type() else { continue };
                    if sft.is_symlink() || !sft.is_file() {
                        continue;
                    }
                    if let Ok(sm) = sub_ent.metadata() {
                        check_ark(&sub_ent.path(), &sm);
                    }
                }
            }
        }
    }
    best.map(|(_, s)| s)
}


/// Reads and parses `GameUserSettings.ini` (UTF-16 LE/BE or UTF-8 BOM safe, symlink-safe).
pub fn load_ark_ingame_prefs(config_dir: &Path) -> ArkIngamePrefs {
    let p = config_dir.join("GameUserSettings.ini");
    let Ok(meta) = fs::symlink_metadata(&p) else {
        return ArkIngamePrefs::default();
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 8 * 1024 * 1024 {
        return ArkIngamePrefs::default();
    }
    let Ok(bytes) = fs::read(&p) else {
        return ArkIngamePrefs::default();
    };
    let text = if bytes.starts_with(&[0xFF, 0xFE]) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(&bytes[3..]).into_owned()
    } else if bytes.len() >= 4 && bytes.len() % 2 == 0 {
        let zeros_odd = bytes.iter().skip(1).step_by(2).take(64).filter(|&&b| b == 0).count();
        let checked = bytes.len().div_ceil(2).min(64);
        if zeros_odd * 4 >= checked * 3 {
            let u16s: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&u16s)
        } else {
            String::from_utf8_lossy(&bytes).into_owned()
        }
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    parse_ark_ingame_prefs(&text)
}


/// Reads only the leading 144 bytes of a `.utoc` file (symlink-safe) and parses its header.
pub fn inspect_ue5_utoc_file(path: &Path) -> Option<ArkUtocHeaderInfo> {
    use std::io::Read as _;
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let mut buf = [0u8; 144];
    let mut filled = 0usize;
    while filled < 84 {
        match f.read(&mut buf[filled..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => filled += n,
        }
    }
    parse_ue5_utoc_header(&buf[..filled])
}

pub(crate) fn dir_size_bytes_bounded(dir: &Path, depth: usize, files_seen: &mut usize, cap: usize) -> u64 {
    let mut budget = cap.saturating_sub(*files_seen);
    let (bytes, cnt) = crate::deep_hw::dir_size_bytes_bounded(dir, depth, 6, &mut budget);
    *files_seen = files_seen.saturating_add(cnt);
    bytes
}

fn json_depth1_key_is_false(obj_lo: &str, key: &str) -> bool {
    let bytes = obj_lo.as_bytes();
    let kbytes = key.as_bytes();
    let mut d = 0i32;
    let mut in_s = false;
    let mut esc = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if esc { esc = false; i += 1; continue; }
        if in_s {
            if b == b'\\' { esc = true; }
            else if b == b'"' { in_s = false; }
            i += 1;
            continue;
        }
        match b {
            b'{' => d += 1,
            b'}' => d -= 1,
            b'"' => {
                if d == 1 && bytes[i..].starts_with(kbytes) {
                    let after_k = i + kbytes.len();
                    if let Some(cpos) = obj_lo[after_k..].find(':') {
                        if obj_lo[after_k..after_k + cpos].bytes().all(|w| w.is_ascii_whitespace()) {
                            let val = obj_lo[after_k + cpos + 1..].trim_start();
                            if let Some(rest) = val.strip_prefix("false") {
                                let next = rest.as_bytes().first().copied();
                                if next.is_none_or(|c| c.is_ascii_whitespace() || c == b',' || c == b'}' || c == b']') {
                                    return true;
                                }
                            }
                        }
                    }
                }
                in_s = true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn json_extract_digit_id(obj: &str, obj_lo: &str, key: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = obj_lo[from..].find(key) {
        let pos = from + rel + key.len();
        if let Some(cpos) = obj_lo[pos..].find(':') {
            let between = &obj_lo[pos..pos + cpos];
            if between.bytes().all(|b| b.is_ascii_whitespace()) {
                let val = obj[pos + cpos + 1..].trim_start();
                let val = val.strip_prefix('"').unwrap_or(val);
                let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !digits.is_empty() && digits.len() <= 16 {
                    return Some(digits);
                }
            }
        }
        from = pos;
    }
    None
}

fn parse_curseforge_library_active_ids(text: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut in_str = false;
        let mut escaped = false;
        let mut start = None;
        for (i, &b) in bytes[pos..].iter().enumerate() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_str {
                if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            if b == b'"' {
                in_str = true;
            } else if b == b'{' {
                start = Some(pos + i);
                break;
            }
        }
        let Some(start) = start else { break };
        let mut depth = 0i32;
        let mut end = start;
        in_str = false;
        escaped = false;
        for (off, &b) in bytes[start..].iter().enumerate() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_str {
                if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = start + off + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        if end <= start {
            break;
        }
        let obj = &text[start..end];
        let obj_lo = obj.to_ascii_lowercase();
        let (has_top_level_array, has_top_level_id) = {
            let bytes = obj_lo.as_bytes();
            let mut d = 0i32;
            let mut in_s = false;
            let mut esc = false;
            let mut found_arr = false;
            let mut found_id = false;
            let mut i = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                if esc { esc = false; i += 1; continue; }
                if in_s {
                    if b == b'\\' { esc = true; }
                    else if b == b'"' { in_s = false; }
                    i += 1;
                    continue;
                }
                match b {
                    b'"' => {
                        if d == 1
                            && (bytes[i..].starts_with(b"\"modid\"")
                                || bytes[i..].starts_with(b"\"projectid\"")
                                || bytes[i..].starts_with(b"\"id\""))
                        {
                            found_id = true;
                        }
                        in_s = true;
                    }
                    b'{' => d += 1,
                    b'}' => d -= 1,
                    b'[' if d == 1 => { found_arr = true; }
                    _ => {}
                }
                i += 1;
            }
            (found_arr, found_id)
        };
        let is_wrapper = has_top_level_array && !has_top_level_id;
        if is_wrapper {
            pos = start + 1;
            continue;
        }
        let inactive = json_depth1_key_is_false(&obj_lo, "\"isactive\"")
            || json_depth1_key_is_false(&obj_lo, "\"enabled\"");
        if !inactive {
            let found = json_extract_digit_id(obj, &obj_lo, "\"modid\"")
                .or_else(|| json_extract_digit_id(obj, &obj_lo, "\"projectid\""))
                .or_else(|| json_extract_digit_id(obj, &obj_lo, "\"id\""));
            if let Some(digits) = found {
                if !ids.contains(&digits) {
                    ids.push(digits);
                }
            }
        }
        // Skip past the entire mod object (including nested author/installedFile sub-objects).
        pos = end;
        if ids.len() >= 256 {
            break;
        }
    }
    ids
}

/// Discovers ASA CurseForge mod directories under `Mods/83374`, prioritizing active IDs from `library.json`.
/// Supports both Steam/Win64 and Xbox/Game Pass WinGDK layouts.
/// Returns `(ordered_mod_dirs, active_mod_ids, total_bytes)`.
pub fn discover_ark_curseforge_mod_dirs(game_root: &Path) -> (Vec<PathBuf>, Vec<String>, u64) {
    let win64_mods = game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\Mods\\83374");
    let wingdk_mods = game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\Mods\\83374");
    let fallback_root = game_root.join("ShooterGame\\Mods\\83374");
    let (mods_root, lib_json) = if win64_mods.is_dir() {
        (
            win64_mods,
            game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374\\library.json"),
        )
    } else if wingdk_mods.is_dir() {
        (
            wingdk_mods,
            game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374\\library.json"),
        )
    } else if fallback_root.is_dir() {
        let j64 = game_root.join("ShooterGame\\Binaries\\Win64\\ShooterGame\\ModsUserData\\83374\\library.json");
        let jgdk = game_root.join("ShooterGame\\Binaries\\WinGDK\\ShooterGame\\ModsUserData\\83374\\library.json");
        (fallback_root, if jgdk.is_file() && !j64.is_file() { jgdk } else { j64 })
    } else {
        return (Vec::new(), Vec::new(), 0);
    };
    let active_ids = fs::symlink_metadata(&lib_json)
        .ok()
        .filter(|m| !m.file_type().is_symlink() && m.is_file() && m.len() <= 4 * 1024 * 1024)
        .and_then(|_| fs::read_to_string(&lib_json).ok())
        .map(|s| parse_curseforge_library_active_ids(&s))
        .unwrap_or_default();

    let mut dirs: Vec<(bool, PathBuf)> = Vec::new();
    let mut files_seen = 0usize;
    let mut total_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(&mods_root) {
        for ent in rd.flatten().take(256) {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let p = ent.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let is_active = active_ids.is_empty()
                || active_ids.iter().any(|id| {
                    name == id || name.strip_prefix(id.as_str()).is_some_and(|rest| rest.starts_with('_'))
                });
            if is_active {
                total_bytes = total_bytes.saturating_add(dir_size_bytes_bounded(&p, 0, &mut files_seen, 4_096));
            }
            dirs.push((is_active, p));
        }
    }
    dirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let ordered = dirs.into_iter().map(|(_, p)| p).collect();
    (ordered, active_ids, total_bytes)
}


/// Read-only tail scan (up to 512 KiB) of `Saved/Logs/ShooterGame.log` for mod-load / shader / GPU-hang stalls.
pub fn inspect_ark_shooter_log(saved_dir: &Path) -> ArkLogLoadDiagnostic {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let log_path = saved_dir.join("Logs").join("ShooterGame.log");
    let Ok(meta) = fs::symlink_metadata(&log_path) else {
        return ArkLogLoadDiagnostic::default();
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return ArkLogLoadDiagnostic::default();
    }
    let Ok(mut f) = fs::File::open(&log_path) else {
        return ArkLogLoadDiagnostic::default();
    };
    let cap = 512 * 1024u64;
    let start = meta.len().saturating_sub(cap);
    if start > 0 && f.seek(SeekFrom::Start(start)).is_err() {
        return ArkLogLoadDiagnostic::default();
    }
    let mut buf = Vec::new();
    let _ = f.take(cap).read_to_end(&mut buf);
    let slice = if start > 0 {
        buf.iter().position(|&b| b == b'\n').map(|i| &buf[i + 1..]).unwrap_or(&buf)
    } else {
        &buf
    };
    let txt = String::from_utf8_lossy(slice);

    let mut shader_lines = 0usize;
    let mut gpu_hang_lines = 0usize;
    let mut physics_warn_count = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    for line in txt.lines() {
        let lo = line.to_ascii_lowercase();
        if lo.contains("pso") || lo.contains("shader") || lo.contains("compiling") {
            shader_lines += 1;
        }
        if (lo.contains("logchaos") || lo.contains("logphysics") || lo.contains("chaoscloth"))
            && (lo.contains("warning") || lo.contains("error") || lo.contains("nan") || lo.contains("substep"))
        {
            physics_warn_count += 1;
        }
        if lo.contains("d3d device being lost")
            || lo.contains("gpu crashed")
            || lo.contains("dxgi_error_device_hung")
            || lo.contains("dxgi_error_device_removed")
        {
            gpu_hang_lines += 1;
        }
        let is_mod_warn = (lo.contains("curseforge") || lo.contains("mod ") || lo.contains("modid"))
            && (lo.contains("timeout") || lo.contains("failed") || lo.contains("hang")
                || lo.contains("error") || lo.contains("warning") || lo.contains("slow"));
        if is_mod_warn && warnings.len() < 6 {
            let trimmed = line.trim();
            let snippet = if trimmed.len() > 140 {
                let mut e = 140;
                while e > 0 && !trimmed.is_char_boundary(e) {
                    e -= 1;
                }
                format!("{}...", &trimmed[..e])
            } else {
                trimmed.to_string()
            };
            if !warnings.contains(&snippet) {
                warnings.push(snippet);
            }
        }
    }
    let slowest_hint = if gpu_hang_lines > 0 {
        format!("{gpu_hang_lines} D3D device-lost/GPU-hang lines detected — tightening VRAM headroom")
    } else if let Some(first) = warnings.first() {
        first.clone()
    } else if shader_lines > 50 {
        format!("{shader_lines} shader/PSO lines in log tail — warm caches before launch")
    } else {
        "No mod-load stalls detected in log tail".to_string()
    };
    ArkLogLoadDiagnostic {
        log_found: true,
        mod_load_warnings: warnings,
        shader_compile_lines: shader_lines,
        gpu_hang_lines,
        physics_warn_count,
        slowest_hint,
    }
}

pub(crate) fn probe_utoc_metadata(paks_dir: Option<&Path>) -> (u32, usize) {
    let Some(paks) = paks_dir else { return (0, 0) };
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = fs::read_dir(paks) {
        for ent in rd
            .flatten()
            .filter(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x.eq_ignore_ascii_case("utoc"))
                    == Some(true)
            })
            .take(256)
        {
            paths.push(ent.path());
        }
    }
    let is_global = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.eq_ignore_ascii_case("global.utoc"))
            .unwrap_or(false)
    };
    paths.sort_by(|a, b| is_global(b).cmp(&is_global(a)).then_with(|| a.cmp(b)));
    let mut block_kb = 0u32;
    let mut comp_count = 0usize;
    for p in paths.into_iter().take(32) {
        if let Some(info) = inspect_ue5_utoc_file(&p) {
            if block_kb == 0
                && info.compression_block_size.is_power_of_two()
                && (4096..=16 * 1024 * 1024).contains(&info.compression_block_size)
            {
                block_kb = info.compression_block_size / 1024;
            }
            if info.is_compressed {
                comp_count += 1;
            }
        }
    }
    (block_kb, comp_count)
}

pub(crate) fn probe_saved_cache_mb(config_dir: &Path, game_root: Option<&Path>) -> f64 {
    let Some(saved) = resolve_ark_saved_dir(config_dir, game_root) else {
        return 0.0;
    };
    let cache_dir = saved.join("Cache");
    if !cache_dir.is_dir() {
        return 0.0;
    }
    let mut seen = 0usize;
    let bytes = dir_size_bytes_bounded(&cache_dir, 0, &mut seen, 2_048);
    bytes as f64 / (1024.0 * 1024.0)
}

/// Scans `Saved/SavedArksLocal` and `Saved/SavedArks` (flat `*.ark` and ASA `<Map>_WP/<Map>_WP.ark` subdirs)
/// for the largest active `.ark` save size in MB.
pub fn probe_active_ark_save_mb(config_dir: &Path, game_root: Option<&Path>) -> f64 {
    let Some(saved) = resolve_ark_saved_dir(config_dir, game_root) else {
        return 0.0;
    };
    let mut max_bytes = 0u64;
    for sub in ["SavedArksLocal", "SavedArks"] {
        let dir = saved.join(sub);
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut subdirs_seen = 0usize;
        for ent in rd.flatten().take(256) {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_file() {
                if p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("ark"))
                    == Some(true)
                {
                    if let Ok(m) = ent.metadata() {
                        if m.is_file() && m.len() > max_bytes {
                            max_bytes = m.len();
                        }
                    }
                }
            } else if ft.is_dir() && subdirs_seen < 64 {
                subdirs_seen += 1;
                if let Ok(sub_rd) = fs::read_dir(&p) {
                    for sub_ent in sub_rd.flatten().take(64) {
                        let Ok(sft) = sub_ent.file_type() else { continue };
                        if sft.is_symlink() || !sft.is_file() {
                            continue;
                        }
                        if sub_ent
                            .path()
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("ark"))
                            == Some(true)
                        {
                            if let Ok(sm) = sub_ent.metadata() {
                                if sm.is_file() && sm.len() > max_bytes {
                                    max_bytes = sm.len();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    max_bytes as f64 / (1024.0 * 1024.0)
}

/// Probes drive storage class (NVMe / SATA SSD / HDD) and free GB without elevation.
pub fn probe_ark_storage_info(target_path: &Path) -> (ArkStorageKind, f64) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::ptr::null_mut;

        #[repr(C)]
        struct StoragePropertyQuery {
            property_id: u32,
            query_type: u32,
            additional: [u8; 4],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(
                dir: *const u16,
                free_avail: *mut u64,
                total_bytes: *mut u64,
                total_free: *mut u64,
            ) -> i32;
            fn GetVolumePathNameW(
                file_name: *const u16,
                vol_path: *mut u16,
                buf_len: u32,
            ) -> i32;
            fn GetVolumeNameForVolumeMountPointW(
                mount_point: *const u16,
                vol_name: *mut u16,
                buf_len: u32,
            ) -> i32;
            fn CreateFileW(
                name: *const u16,
                access: u32,
                share: u32,
                sec: *mut c_void,
                disp: u32,
                flags: u32,
                tmpl: *mut c_void,
            ) -> *mut c_void;
            fn DeviceIoControl(
                dev: *mut c_void,
                code: u32,
                in_buf: *const c_void,
                in_sz: u32,
                out_buf: *mut c_void,
                out_sz: u32,
                ret: *mut u32,
                ovl: *mut c_void,
            ) -> i32;
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        const OPEN_EXISTING: u32 = 3;
        const INVALID_HANDLE: isize = -1;

        let to_w = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let resolved_buf;
        let path_s = if target_path.is_relative() {
            resolved_buf = std::env::current_dir()
                .map(|c| c.join(target_path))
                .unwrap_or_else(|_| target_path.to_path_buf());
            resolved_buf.to_string_lossy()
        } else {
            target_path.to_string_lossy()
        };
        let norm_s = path_s.as_ref();
        let is_unc_ext = norm_s
            .as_bytes()
            .get(..8)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"\\\\?\\UNC\\"));
        let is_unc = is_unc_ext || (norm_s.starts_with("\\\\") && !norm_s.starts_with("\\\\?\\"));
        if is_unc {
            // Avoid 15–21s SMB timeouts on offline NAS/VPN shares.
            return (ArkStorageKind::Unknown, 0.0);
        }
        let stripped = norm_s.strip_prefix("\\\\?\\").unwrap_or(norm_s);
        let bytes = stripped.as_bytes();
        let Some(drive_letter) = (if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            Some((bytes[0] as char).to_ascii_uppercase())
        } else {
            None
        }) else {
            return (ArkStorageKind::Unknown, 0.0);
        };
        let root_str = format!("{drive_letter}:\\");
        let query_dir = {
            let mut cur = target_path.to_path_buf();
            if cur.is_relative() {
                if let Ok(cwd) = std::env::current_dir() {
                    cur = cwd.join(cur);
                }
            }
            let mut found = None;
            loop {
                if cur.is_dir() {
                    found = Some(cur.to_string_lossy().into_owned());
                    break;
                }
                if !cur.pop() {
                    break;
                }
            }
            found.unwrap_or_else(|| root_str.clone())
        };
        let query_w = to_w(&query_dir);
        let (mut free_avail, mut total_b, mut total_free) = (0u64, 0u64, 0u64);
        // SAFETY: valid null-terminated UTF-16 directory path (or drive root fallback) and output u64 pointers.
        let free_gb = unsafe {
            if GetDiskFreeSpaceExW(query_w.as_ptr(), &mut free_avail, &mut total_b, &mut total_free) != 0 {
                free_avail as f64 / (1024.0 * 1024.0 * 1024.0)
            } else {
                let root_w = to_w(&root_str);
                if GetDiskFreeSpaceExW(root_w.as_ptr(), &mut free_avail, &mut total_b, &mut total_free) != 0 {
                    free_avail as f64 / (1024.0 * 1024.0 * 1024.0)
                } else {
                    0.0
                }
            }
        };

        let vol_str = {
            let mut mp_buf = [0u16; 1024];
            let mut vn_buf = [0u16; 64];
            // SAFETY: null-terminated UTF-16 directory path and fixed stack output buffers.
            let resolved = unsafe {
                if GetVolumePathNameW(query_w.as_ptr(), mp_buf.as_mut_ptr(), mp_buf.len() as u32) != 0
                    && GetVolumeNameForVolumeMountPointW(
                        mp_buf.as_ptr(),
                        vn_buf.as_mut_ptr(),
                        vn_buf.len() as u32,
                    ) != 0
                {
                    let len = vn_buf.iter().position(|&c| c == 0).unwrap_or(vn_buf.len());
                    let s = String::from_utf16_lossy(&vn_buf[..len]);
                    let trimmed = s.trim_end_matches('\\');
                    if trimmed.starts_with("\\\\?\\Volume{") {
                        Some(trimmed.to_string())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            resolved.unwrap_or_else(|| format!("\\\\.\\{drive_letter}:"))
        };
        let vol_w = to_w(&vol_str);
        let mut kind = ArkStorageKind::Unknown;
        // SAFETY: zero desired access works unprivileged on volume device handles; always closed.
        unsafe {
            let h = CreateFileW(
                vol_w.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null_mut(),
                OPEN_EXISTING,
                0,
                null_mut(),
            );
            if !h.is_null() && h as isize != INVALID_HANDLE {
                let mut ret = 0u32;
                let q_ad = StoragePropertyQuery { property_id: 1, query_type: 0, additional: [0; 4] };
                let mut ad_buf = [0u8; 64];
                if DeviceIoControl(
                    h,
                    IOCTL_STORAGE_QUERY_PROPERTY,
                    (&q_ad as *const StoragePropertyQuery).cast(),
                    std::mem::size_of::<StoragePropertyQuery>() as u32,
                    ad_buf.as_mut_ptr().cast(),
                    ad_buf.len() as u32,
                    &mut ret,
                    null_mut(),
                ) != 0
                    && ret >= 25
                    && ad_buf[24] == 17
                {
                    kind = ArkStorageKind::NvmeSsd;
                } else if ret >= 25 && (ad_buf[24] == 12 || ad_buf[24] == 13) {
                    // BusTypeSd / BusTypeMmc (handheld microSD): conservative sequential treatment
                    kind = ArkStorageKind::Hdd;
                } else {
                    let q_sp = StoragePropertyQuery { property_id: 7, query_type: 0, additional: [0; 4] };
                    let mut sp_buf = [0u8; 16];
                    ret = 0;
                    if DeviceIoControl(
                        h,
                        IOCTL_STORAGE_QUERY_PROPERTY,
                        (&q_sp as *const StoragePropertyQuery).cast(),
                        std::mem::size_of::<StoragePropertyQuery>() as u32,
                        sp_buf.as_mut_ptr().cast(),
                        sp_buf.len() as u32,
                        &mut ret,
                        null_mut(),
                    ) != 0
                        && ret >= 9
                    {
                        kind = if sp_buf[8] != 0 {
                            ArkStorageKind::Hdd
                        } else {
                            ArkStorageKind::SataSsd
                        };
                    }
                }
                let _ = CloseHandle(h);
            }
        }
        (kind, free_gb)
    }
    #[cfg(not(windows))]
    {
        let _ = target_path;
        (ArkStorageKind::Unknown, 0.0)
    }
}


/// Checks once if NVIDIA Optical Flow hardware silicon driver (`nvofapi64.dll`) is available.
pub fn probe_nvof_dll_present() -> bool {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryExA(lpLibFileName: *const u8, hFile: *mut std::ffi::c_void, dwFlags: u32) -> isize;
            fn FreeLibrary(hModule: isize) -> i32;
        }
        const LOAD_LIBRARY_AS_DATAFILE: u32 = 0x0000_0002;
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        static HAS_NVOF: OnceLock<bool> = OnceLock::new();
        *HAS_NVOF.get_or_init(|| {
            // SAFETY: checks System32 DLL existence without executing DllMain or searching CWD.
            unsafe {
                let h = LoadLibraryExA(
                    c"nvofapi64.dll".as_ptr().cast(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_AS_DATAFILE,
                );
                if h != 0 {
                    let _ = FreeLibrary(h);
                    true
                } else {
                    false
                }
            }
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}


pub fn default_ark_boost_data_dir() -> PathBuf {
    if let Some(local) = known_local_app_data_dir() {
        return local.join("ArkBoost");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("ArkBoost");
    }
    std::env::temp_dir().join("ArkBoost")
}

fn atomic_write_data_file(file_name: &str, body: &str) -> Result<PathBuf, String> {
    let dir = default_ark_boost_data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let p = dir.join(file_name);
    static CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!("{file_name}.tmp.{}.{seq}", std::process::id()));
    {
        use std::io::Write as _;
        let mut f = fs::File::create(&tmp).map_err(|e| format!("create {file_name} tmp: {e}"))?;
        f.write_all(body.as_bytes()).map_err(|e| format!("write {file_name} tmp: {e}"))?;
        f.sync_all().map_err(|e| format!("sync {file_name} tmp: {e}"))?;
    }
    if let Ok(meta) = fs::symlink_metadata(&p) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&tmp);
            return Err(format!("refusing to overwrite symlink {file_name}"));
        }
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = fs::set_permissions(&p, perms);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let wsrc: Vec<u16> = tmp.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let wdst: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut last_err = None;
        for attempt in 0..4 {
            // SAFETY: null-terminated UTF-16 staging & destination paths; atomic replace.
            let ok = unsafe {
                MoveFileExW(
                    wsrc.as_ptr(),
                    wdst.as_ptr(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
                )
            };
            if ok != 0 {
                return Ok(p);
            }
            last_err = Some(std::io::Error::last_os_error());
            if attempt < 3 {
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
        }
        let _ = fs::remove_file(&tmp);
        Err(format!(
            "write {file_name}: {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        ))
    }
    #[cfg(not(windows))]
    {
        fs::rename(&tmp, &p).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("write {file_name}: {e}")
        })?;
        Ok(p)
    }
}

fn sanitize_cache_key(s: &str) -> String {
    s.trim()
        .chars()
        .map(|c| match c {
            '|' | '\r' | '\n' => ' ',
            _ => c,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn finite_clamp_f32(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { fallback }
}

fn read_cache_file_safe(path: &Path) -> Option<String> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 1024 * 1024 {
        return None;
    }
    fs::read_to_string(path).ok()
}

/// Saves Roofline calibration (`v=2` multi-GPU format) preserving other GPUs and any cached thermal `throttle_ratio`.
pub fn save_ark_roofline_cache(gpu_name: &str, tflops: f32, bw_gbs: f32) -> Result<PathBuf, String> {
    let tr = load_ark_roofline_cache_full(gpu_name).map(|c| c.2).unwrap_or(1.0);
    save_ark_roofline_cache_full(gpu_name, tflops, bw_gbs, tr)
}

/// Saves Roofline calibration including optional sustained thermal `throttle_ratio` (`v=2`, 4th field).
pub fn save_ark_roofline_cache_full(
    gpu_name: &str,
    tflops: f32,
    bw_gbs: f32,
    throttle_ratio: f32,
) -> Result<PathBuf, String> {
    let gpu = sanitize_cache_key(gpu_name);
    if gpu.is_empty() || !tflops.is_finite() || tflops <= 0.05 || !bw_gbs.is_finite() || bw_gbs <= 5.0 {
        return Err("invalid roofline cache input".to_string());
    }
    let tr = finite_clamp_f32(throttle_ratio, 0.50, 1.00, 1.00);
    let p = default_ark_boost_data_dir().join("roofline_cache.txt");
    let mut entries: Vec<(String, f32, f32, f32)> = Vec::new();
    if let Some(txt) = read_cache_file_safe(&p) {
        if txt.lines().next().map(|l| l.trim() == "v=2").unwrap_or(false) {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("entry=") {
                    let mut it = rest.split('|');
                    if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                        let gc = sanitize_cache_key(g);
                        let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                        let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                        let etr = it
                            .next()
                            .and_then(|s| s.parse::<f32>().ok())
                            .map(|v| finite_clamp_f32(v, 0.50, 1.00, 1.0))
                            .unwrap_or(1.0);
                        if !gc.is_empty()
                            && !gc.eq_ignore_ascii_case(&gpu)
                            && tf.is_finite()
                            && bw.is_finite()
                            && tf > 0.05
                            && bw > 5.0
                        {
                            entries.push((gc, tf, bw, etr));
                        }
                    }
                }
            }
        }
    }
    entries.insert(0, (gpu, tflops, bw_gbs, tr));
    entries.truncate(16);
    let mut body = String::from("v=2\n");
    for (g, tf, bw, etr) in entries {
        let _ = writeln!(body, "entry={g}|{tf:.3}|{bw:.2}|{etr:.3}");
    }
    atomic_write_data_file("roofline_cache.txt", &body)
}

/// Persists measured unbuffered physical drive telemetry (`storage_bench_cache.txt`, `v=1`).
pub fn save_ark_storage_bench_cache(
    drive_key: &str,
    phys_seq_mb_s: f64,
    phys_rand_mb_s: f64,
    rec_qd: usize,
    rec_io_kb: u32,
) -> Result<PathBuf, String> {
    let key = sanitize_cache_key(drive_key).to_ascii_uppercase();
    if key.is_empty()
        || !phys_seq_mb_s.is_finite()
        || phys_seq_mb_s <= 0.0
        || !phys_rand_mb_s.is_finite()
        || phys_rand_mb_s < 0.0
    {
        return Err("invalid storage bench cache input".to_string());
    }
    let p = default_ark_boost_data_dir().join("storage_bench_cache.txt");
    let mut entries: Vec<(String, f64, f64, usize, u32)> = Vec::new();
    if let Some(txt) = read_cache_file_safe(&p) {
        if txt.lines().next().map(|l| l.trim() == "v=1").unwrap_or(false) {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("disk=") {
                    let mut it = rest.split('|');
                    if let (Some(d), Some(s_s), Some(r_s), Some(q_s), Some(k_s)) =
                        (it.next(), it.next(), it.next(), it.next(), it.next())
                    {
                        let dc = sanitize_cache_key(d).to_ascii_uppercase();
                        if !dc.is_empty() && !dc.eq_ignore_ascii_case(&key) {
                            if let (Ok(sv), Ok(rv), Ok(qv), Ok(kv)) = (
                                s_s.parse::<f64>(),
                                r_s.parse::<f64>(),
                                q_s.parse::<usize>(),
                                k_s.parse::<u32>(),
                            ) {
                                if sv.is_finite() && rv.is_finite() && sv > 0.0 && rv >= 0.0 {
                                    entries.push((dc, sv, rv, qv.clamp(1, 12), kv.clamp(64, 1024)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    entries.insert(0, (key, phys_seq_mb_s, phys_rand_mb_s, rec_qd.clamp(1, 12), rec_io_kb.clamp(64, 1024)));
    entries.truncate(16);
    let mut body = String::from("v=1\n");
    for (d, sv, rv, qv, kv) in entries {
        let _ = writeln!(body, "disk={d}|{sv:.2}|{rv:.2}|{qv}|{kv}");
    }
    atomic_write_data_file("storage_bench_cache.txt", &body)
}

/// Loads cached physical storage telemetry for `drive_key` (e.g., `"C:"`).
pub fn load_ark_storage_bench_cache(drive_key: &str) -> Option<(f64, f64, usize, u32)> {
    let key = sanitize_cache_key(drive_key).to_ascii_uppercase();
    if key.is_empty() {
        return None;
    }
    let p = default_ark_boost_data_dir().join("storage_bench_cache.txt");
    let txt = read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    if lines.next().map(|l| l.trim() == "v=1") != Some(true) {
        return None;
    }
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("disk=") {
            let mut it = rest.split('|');
            if let (Some(d), Some(s_s), Some(r_s), Some(q_s), Some(k_s)) =
                (it.next(), it.next(), it.next(), it.next(), it.next())
            {
                if d.trim().eq_ignore_ascii_case(&key) {
                    let sv = s_s.parse::<f64>().ok()?;
                    let rv = r_s.parse::<f64>().ok()?;
                    let qv = q_s.parse::<usize>().ok()?;
                    let kv = k_s.parse::<u32>().ok()?;
                    if sv.is_finite() && rv.is_finite() && sv > 0.0 && rv >= 0.0 {
                        return Some((sv, rv, qv.clamp(1, 12), kv.clamp(64, 1024)));
                    }
                }
            }
        }
    }
    None
}

/// Persists closed-loop session calibration (`session_calib_cache.txt`, `v=2`) keyed by GPU name.
pub fn save_ark_session_calib(calib: &ArkSessionCalib) -> Result<PathBuf, String> {
    let gpu = sanitize_cache_key(&calib.gpu_name);
    if gpu.is_empty() {
        return Err("empty gpu_name".to_string());
    }
    let p = default_ark_boost_data_dir().join("session_calib_cache.txt");
    let mut entries: Vec<ArkSessionCalib> = Vec::new();
    if let Some(txt) = read_cache_file_safe(&p) {
        let ver = txt.lines().next().map(str::trim).unwrap_or("");
        if ver == "v=1" || ver == "v=2" {
            for line in txt.lines().skip(1) {
                if let Some(rest) = line.trim().strip_prefix("gpu=") {
                    let mut it = rest.split('|');
                    if let (Some(g), Some(vp), Some(sp), Some(mr), Some(ss), Some(gh)) =
                        (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
                    {
                        let gc = sanitize_cache_key(g);
                        if !gc.is_empty() && !gc.eq_ignore_ascii_case(&gpu) {
                            let avg_fps = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 1_000.0, 0.0)).unwrap_or(0.0);
                            let p01_low_fps = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 1_000.0, 0.0)).unwrap_or(0.0);
                            let gpu_util_pct = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 100.0, 0.0)).unwrap_or(0.0);
                            let fps_calib_factor = it
                                .next()
                                .and_then(|s| s.parse::<f32>().ok())
                                .map(|v| finite_clamp_f32(v, 0.60, 1.35, 1.0))
                                .unwrap_or(1.0);
                            entries.push(ArkSessionCalib {
                                gpu_name: gc,
                                peak_vram_pct: vp.parse::<f32>().map(|v| finite_clamp_f32(v, 0.0, 200.0, 0.0)).unwrap_or(0.0),
                                spill_events: sp.parse::<u32>().unwrap_or(0),
                                min_avail_ram_mb: mr.parse::<u64>().unwrap_or(0),
                                log_shader_stalls: ss.parse::<u32>().unwrap_or(0),
                                log_gpu_hangs: gh.parse::<u32>().unwrap_or(0),
                                avg_fps,
                                p01_low_fps,
                                gpu_util_pct,
                                fps_calib_factor,
                            });
                        }
                    }
                }
            }
        }
    }
    entries.insert(
        0,
        ArkSessionCalib {
            gpu_name: gpu,
            peak_vram_pct: finite_clamp_f32(calib.peak_vram_pct, 0.0, 200.0, 0.0),
            spill_events: calib.spill_events,
            min_avail_ram_mb: calib.min_avail_ram_mb,
            log_shader_stalls: calib.log_shader_stalls,
            log_gpu_hangs: calib.log_gpu_hangs,
            avg_fps: finite_clamp_f32(calib.avg_fps, 0.0, 1_000.0, 0.0),
            p01_low_fps: finite_clamp_f32(calib.p01_low_fps, 0.0, 1_000.0, 0.0),
            gpu_util_pct: finite_clamp_f32(calib.gpu_util_pct, 0.0, 100.0, 0.0),
            fps_calib_factor: finite_clamp_f32(calib.fps_calib_factor, 0.60, 1.35, 1.0),
        },
    );
    entries.truncate(16);
    let mut body = String::from("v=2\n");
    for e in entries {
        let _ = writeln!(
            body,
            "gpu={}|{:.1}|{}|{}|{}|{}|{:.1}|{:.1}|{:.1}|{:.3}",
            e.gpu_name,
            e.peak_vram_pct,
            e.spill_events,
            e.min_avail_ram_mb,
            e.log_shader_stalls,
            e.log_gpu_hangs,
            e.avg_fps,
            e.p01_low_fps,
            e.gpu_util_pct,
            e.fps_calib_factor
        );
    }
    atomic_write_data_file("session_calib_cache.txt", &body)
}

/// Loads closed-loop session calibration (`v=1` or `v=2`) for `gpu_name` if present.
pub fn load_ark_session_calib(gpu_name: &str) -> Option<ArkSessionCalib> {
    let key = sanitize_cache_key(gpu_name);
    if key.is_empty() {
        return None;
    }
    let p = default_ark_boost_data_dir().join("session_calib_cache.txt");
    let txt = read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    let ver = lines.next().map(str::trim).unwrap_or("");
    if ver != "v=1" && ver != "v=2" {
        return None;
    }
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("gpu=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(vp), Some(sp), Some(mr), Some(ss), Some(gh)) =
                (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
            {
                if g.trim().eq_ignore_ascii_case(&key) {
                    let avg_fps = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 1_000.0, 0.0)).unwrap_or(0.0);
                    let p01_low_fps = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 1_000.0, 0.0)).unwrap_or(0.0);
                    let gpu_util_pct = it.next().and_then(|s| s.parse::<f32>().ok()).map(|v| finite_clamp_f32(v, 0.0, 100.0, 0.0)).unwrap_or(0.0);
                    let fps_calib_factor = it
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .map(|v| finite_clamp_f32(v, 0.60, 1.35, 1.0))
                        .unwrap_or(1.0);
                    return Some(ArkSessionCalib {
                        gpu_name: sanitize_cache_key(g),
                        peak_vram_pct: vp.parse::<f32>().map(|v| finite_clamp_f32(v, 0.0, 200.0, 0.0)).unwrap_or(0.0),
                        spill_events: sp.parse::<u32>().unwrap_or(0),
                        min_avail_ram_mb: mr.parse::<u64>().unwrap_or(0),
                        log_shader_stalls: ss.parse::<u32>().unwrap_or(0),
                        log_gpu_hangs: gh.parse::<u32>().unwrap_or(0),
                        avg_fps,
                        p01_low_fps,
                        gpu_util_pct,
                        fps_calib_factor,
                    });
                }
            }
        }
    }
    None
}

/// Loads cached `v=2` Roofline calibration (`tflops, bw_gbs`) for the exact GPU name if present.
pub fn load_ark_roofline_cache(gpu_name: &str) -> Option<(f32, f32)> {
    load_ark_roofline_cache_full(gpu_name).map(|(tf, bw, _)| (tf, bw))
}

/// Loads cached `v=2` Roofline calibration (`tflops, bw_gbs, throttle_ratio`); 3-field entries default to `1.0`.
pub fn load_ark_roofline_cache_full(gpu_name: &str) -> Option<(f32, f32, f32)> {
    let key = sanitize_cache_key(gpu_name);
    if key.is_empty() {
        return None;
    }
    let p = default_ark_boost_data_dir().join("roofline_cache.txt");
    let txt = read_cache_file_safe(&p)?;
    let mut lines = txt.lines();
    if lines.next().map(|l| l.trim() == "v=2") != Some(true) {
        return None;
    }
    for line in lines {
        if let Some(rest) = line.trim().strip_prefix("entry=") {
            let mut it = rest.split('|');
            if let (Some(g), Some(tf_s), Some(bw_s)) = (it.next(), it.next(), it.next()) {
                if g.trim().eq_ignore_ascii_case(&key) {
                    let tf = tf_s.parse::<f32>().unwrap_or(0.0);
                    let bw = bw_s.parse::<f32>().unwrap_or(0.0);
                    let tr = it
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .map(|v| finite_clamp_f32(v, 0.50, 1.00, 1.0))
                        .unwrap_or(1.0);
                    if tf.is_finite() && bw.is_finite() && tf > 0.05 && bw > 5.0 {
                        return Some((tf, bw, tr));
                    }
                }
            }
        }
    }
    None
}


pub(crate) fn fixed_drive_roots() -> Vec<PathBuf> {
    crate::deep_hw::fixed_drive_roots()
        .into_iter()
        .filter(|r| !r.starts_with("A:") && !r.starts_with("B:"))
        .map(PathBuf::from)
        .collect()
}

fn check_ark_install(root: &Path, storefront: &'static str, launch_uri: &str, wingdk: bool) -> Option<WbStorefrontInstall> {
    let exe_rel = if wingdk {
        "ShooterGame\\Binaries\\WinGDK\\ArkAscended.exe"
    } else {
        "ShooterGame\\Binaries\\Win64\\ArkAscended.exe"
    };
    let exe = root.join(exe_rel);
    if !exe.is_file() && !root.join("ShooterGame\\Content\\Paks").is_dir() {
        return None;
    }
    let paks = root.join("ShooterGame\\Content\\Paks");
    Some(WbStorefrontInstall {
        storefront,
        root: root.to_path_buf(),
        exe: exe.is_file().then_some(exe),
        paks_dir: paks.is_dir().then_some(paks),
        launch_uri: launch_uri.to_string(),
    })
}

pub(crate) fn parse_steam_library_folders(vdf: &str) -> Vec<PathBuf> {
    let mut libs = Vec::new();
    for line in vdf.lines() {
        let tr = line.trim();
        let tl = tr.to_ascii_lowercase();
        if tl.starts_with("\"path\"") || tl.starts_with("\"baseinstallfolder_") {
            let parts: Vec<&str> = tr.split('"').collect();
            // Expected layout: ["", "path", "\t\t", "D:\\SteamLibrary", ""]
            if let Some(raw) = parts.get(3) {
                let path = raw.replace("\\\\", "\\");
                if !path.is_empty() {
                    libs.push(PathBuf::from(path));
                }
            }
        }
    }
    libs
}

fn check_steam_lib_ark(lib_root: &Path) -> Option<WbStorefrontInstall> {
    let game = lib_root.join("steamapps\\common\\ARK Survival Ascended");
    check_ark_install(
        &game,
        "Steam",
        &format!("steam://rungameid/{ASA_STEAM_APP_ID}"),
        false,
    )
}

/// Resolves the UE 5.5 `ShooterGame\Saved` directory safely from `config_dir` or `game_root`.
/// Never walks above an unrelated flat `--config-dir` (e.g., `C:\MyCfg` will NOT return `C:\`).
pub fn resolve_ark_saved_dir(config_dir: &Path, game_root: Option<&Path>) -> Option<PathBuf> {
    if let (Some(cfg_par), Some(saved_par)) = (config_dir.parent(), config_dir.parent().and_then(|p| p.parent())) {
        let cfg_name = cfg_par.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let saved_name = saved_par.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if cfg_name.eq_ignore_ascii_case("Config") && saved_name.eq_ignore_ascii_case("Saved") {
            return Some(saved_par.to_path_buf());
        }
    }
    if let Some(gr) = game_root {
        let saved = gr.join("ShooterGame\\Saved");
        if saved.is_dir() {
            return Some(saved);
        }
    }
    None
}

pub(crate) fn select_wingdk_config_dir_from_entries(
    pkg_dirs: &[PathBuf],
    allow_uninitialized_pkg: bool,
) -> Option<PathBuf> {
    let mut existing_asa: Option<PathBuf> = None;
    let mut existing_other: Option<PathBuf> = None;
    let mut uninit_asa: Option<PathBuf> = None;
    let mut uninit_other: Option<PathBuf> = None;
    for pkg in pkg_dirs {
        let name = pkg
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        // Exclude ARK: Survival Evolved (UWP/UE4) package family.
        if !name.contains("studiowildcard") || name.contains("4558480580bb9") {
            continue;
        }
        let cfg = pkg.join("LocalCache\\Local\\ShooterGame\\Saved\\Config\\WinGDK");
        let is_asa = name.contains("ascended");
        if cfg.is_dir() {
            if is_asa && existing_asa.is_none() {
                existing_asa = Some(cfg);
            } else if !is_asa && existing_other.is_none() {
                existing_other = Some(cfg);
            }
        } else if is_asa && uninit_asa.is_none() {
            uninit_asa = Some(cfg);
        } else if !is_asa && uninit_other.is_none() {
            uninit_other = Some(cfg);
        }
    }
    existing_asa
        .or(existing_other)
        .or_else(|| if allow_uninitialized_pkg { uninit_asa.or(uninit_other) } else { None })
}

fn discover_wingdk_config_dir(allow_uninitialized_pkg: bool) -> Option<PathBuf> {
    let local = known_local_app_data_dir()?;
    let pkgs = local.join("Packages");
    let rd = fs::read_dir(pkgs).ok()?;
    let pkg_dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    select_wingdk_config_dir_from_entries(&pkg_dirs, allow_uninitialized_pkg)
}

#[cfg(test)]
pub(crate) fn pick_best_ark_install(
    candidates: Vec<(WbStorefrontInstall, PathBuf)>,
) -> Option<(WbStorefrontInstall, PathBuf)> {
    let mut first_partial = None;
    for cand in candidates {
        if cand.0.exe.is_some() {
            return Some(cand);
        }
        if first_partial.is_none() {
            first_partial = Some(cand);
        }
    }
    first_partial
}

pub fn discover_ark_storefront() -> Option<(WbStorefrontInstall, PathBuf)> {
    let mut partial_fallback: Option<(WbStorefrontInstall, PathBuf)> = None;
    let mut consider = |f: WbStorefrontInstall, cfg: PathBuf| -> Option<(WbStorefrontInstall, PathBuf)> {
        if f.exe.is_some() {
            Some((f, cfg))
        } else {
            if partial_fallback.is_none() {
                partial_fallback = Some((f, cfg));
            }
            None
        }
    };
    // 1. Steam via registry + libraryfolders.vdf
    if let Some(steam_root) = read_steam_registry_path() {
        if let Some(f) = check_steam_lib_ark(&steam_root) {
            let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
            if let Some(hit) = consider(f, cfg) {
                return Some(hit);
            }
        }
        let vdf_path = steam_root.join("steamapps\\libraryfolders.vdf");
        if let Ok(vdf) = fs::read_to_string(vdf_path) {
            for lib in parse_steam_library_folders(&vdf) {
                if let Some(f) = check_steam_lib_ark(&lib) {
                    let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
                    if let Some(hit) = consider(f, cfg) {
                        return Some(hit);
                    }
                }
            }
        }
    }
    // 2. Fixed-drive Steam / Standalone / XboxGames scan
    for drv in fixed_drive_roots() {
        for lib in [
            drv.join("SteamLibrary"),
            drv.join("Program Files (x86)\\Steam"),
            drv.join("Program Files\\Steam"),
        ] {
            if let Some(f) = check_steam_lib_ark(&lib) {
                let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
        if let Some(f) = check_ark_install(&drv.join("Games\\ARK Survival Ascended"), "Standalone", "", false) {
            let cfg = f.root.join("ShooterGame\\Saved\\Config\\Windows");
            if let Some(hit) = consider(f, cfg) {
                return Some(hit);
            }
        }
        for xrel in [
            "XboxGames\\ARK-Survival Ascended\\Content",
            "XboxGames\\ARK - Survival Ascended\\Content",
            "XboxGames\\ARK Survival Ascended\\Content",
        ] {
            if let Some(f) = check_ark_install(&drv.join(xrel), "Xbox/Game Pass (WinGDK)", "", true) {
                let fallback_cfg = f.root.join("ShooterGame\\Saved\\Config\\WinGDK");
                let cfg = if fallback_cfg.is_dir() {
                    fallback_cfg
                } else {
                    discover_wingdk_config_dir(false)
                        .or_else(|| discover_wingdk_config_dir(true))
                        .unwrap_or(fallback_cfg)
                };
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
    }
    // Check %USERPROFILE%\XboxGames for per-user Store/Game Pass installs
    if let Some(home) = std::env::var_os("USERPROFILE") {
        let hp = PathBuf::from(home);
        for xrel in [
            "XboxGames\\ARK-Survival Ascended\\Content",
            "XboxGames\\ARK - Survival Ascended\\Content",
            "XboxGames\\ARK Survival Ascended\\Content",
        ] {
            if let Some(f) = check_ark_install(&hp.join(xrel), "Xbox/Game Pass (WinGDK)", "", true) {
                let fallback_cfg = f.root.join("ShooterGame\\Saved\\Config\\WinGDK");
                let cfg = if fallback_cfg.is_dir() {
                    fallback_cfg
                } else {
                    discover_wingdk_config_dir(false)
                        .or_else(|| discover_wingdk_config_dir(true))
                        .unwrap_or(fallback_cfg)
                };
                if let Some(hit) = consider(f, cfg) {
                    return Some(hit);
                }
            }
        }
    }
    if partial_fallback.is_some() {
        return partial_fallback;
    }
    // 3. Fallback: WinGDK config dir present without readable XboxGames binary folder
    if let Some(cfg) = discover_wingdk_config_dir(false) {
        let dummy = WbStorefrontInstall {
            storefront: "Xbox/Game Pass (WinGDK)",
            root: cfg.clone(),
            exe: None,
            paks_dir: None,
            launch_uri: String::new(),
        };
        return Some((dummy, cfg));
    }
    None
}

pub fn discover_ark_shader_cache_dirs(vendor: GpuVendor, game_root: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(gr) = game_root {
        let saved = gr.join("ShooterGame\\Saved");
        if saved.is_dir() {
            out.push(saved);
        }
    }
    if let Some(l) = known_local_app_data_dir() {
        let local_low = l.parent().map(|p| p.join("LocalLow"));
        out.push(l.join("ShooterGame\\Saved"));
        match vendor {
            GpuVendor::Nvidia => {
                out.push(l.join("NVIDIA\\DXCache"));
                out.push(l.join("NVIDIA\\GLCache"));
                out.push(l.join("NVIDIA Corporation\\NV_Cache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("NVIDIA\\PerDriverVersion\\DXCache"));
                }
            }
            GpuVendor::Amd => {
                out.push(l.join("AMD\\DxCache"));
                out.push(l.join("AMD\\DxcCache"));
                out.push(l.join("AMD\\VkCache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("AMD\\DxCache"));
                }
            }
            GpuVendor::Intel => {
                out.push(l.join("Intel\\ShaderCache"));
                out.push(l.join("Intel\\D3DSCache"));
                if let Some(ll) = &local_low {
                    out.push(ll.join("Intel\\ShaderCache"));
                }
            }
            GpuVendor::Other => {}
        }
        out.push(l.join("D3DSCache"));
    }
    let mut seen = std::collections::HashSet::new();
    out.into_iter()
        .filter(|p| p.is_dir() && seen.insert(p.to_string_lossy().to_ascii_lowercase()))
        .collect()
}

pub(crate) fn normalize_ark_game_root(raw: &Path) -> PathBuf {
    let name_lc = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    let lc = name_lc(raw);
    let par_lc = raw.parent().map(name_lc).unwrap_or_default();
    if lc == "arkascended.exe" {
        if let Some(root) = raw
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            return root.to_path_buf();
        }
    } else if lc == "gamelaunchhelper.exe" {
        if let Some(par) = raw.parent() {
            return par.to_path_buf();
        }
    } else if (lc == "win64" || lc == "wingdk") && par_lc == "binaries" {
        if let Some(root) = raw.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            return root.to_path_buf();
        }
    } else if (lc == "windows" || lc == "wingdk") && par_lc == "config" {
        if let Some(root) = raw
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            return root.to_path_buf();
        }
    } else if lc == "saved" && par_lc == "shootergame" {
        if let Some(root) = raw.parent().and_then(|p| p.parent()) {
            return root.to_path_buf();
        }
    } else if lc == "shootergame" {
        if let Some(root) = raw.parent() {
            return root.to_path_buf();
        }
    } else if raw.join("Content\\ShooterGame").is_dir() && !raw.join("ShooterGame").is_dir() {
        return raw.join("Content");
    }
    raw.to_path_buf()
}

pub(crate) fn merge_shooter_log_into_calib(
    calib: &mut Option<ArkSessionCalib>,
    gpu_name: &str,
    cfg_dir: &Path,
    game_root: Option<&Path>,
) {
    let Some(saved_dir) = resolve_ark_saved_dir(cfg_dir, game_root) else {
        return;
    };
    let log_diag = inspect_ark_shooter_log(&saved_dir);
    if log_diag.gpu_hang_lines > 0 || log_diag.shader_compile_lines >= 50 {
        let entry = calib.get_or_insert_with(|| ArkSessionCalib {
            gpu_name: gpu_name.to_string(),
            ..ArkSessionCalib::default()
        });
        entry.log_gpu_hangs = entry.log_gpu_hangs.max(log_diag.gpu_hang_lines as u32);
        entry.log_shader_stalls = entry.log_shader_stalls.max(log_diag.shader_compile_lines as u32);
    }
}

/// Extracts a normalized drive key (e.g. `"C:"` or `"\\srv\share"`) handling `\\?\`, `\\?\UNC\`, and relative paths.
pub fn ark_drive_key(path: &Path) -> String {
    let abs = if path.is_relative() {
        std::env::current_dir()
            .map(|c| c.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    let s = abs.to_string_lossy();
    if s.len() >= 8 && s.as_bytes()[..8].eq_ignore_ascii_case(br"\\?\UNC\") {
        return format!(r"\\{}", s[8..].split('\\').take(2).collect::<Vec<_>>().join("\\"));
    }
    if let Some(rest) = s.strip_prefix(r"\\") {
        if !rest.starts_with('?') && !rest.starts_with('.') {
            return format!(r"\\{}", rest.split('\\').take(2).collect::<Vec<_>>().join("\\"));
        }
    }
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    stripped.chars().take(2).collect()
}

pub fn apply_ark_host_overrides(
    audit: &mut ArkHostAudit,
    game_dir: Option<&Path>,
    config_dir: Option<&Path>,
) {
    if let Some(gd_raw) = game_dir {
        let gd = normalize_ark_game_root(gd_raw);
        audit.game_root = Some(gd.clone());
        audit.game_exe = None;
        audit.paks_dir = None;
        audit.launch_uri.clear();
        let win64 = gd.join("ShooterGame\\Binaries\\Win64\\ArkAscended.exe");
        let wingdk = gd.join("ShooterGame\\Binaries\\WinGDK\\ArkAscended.exe");
        if win64.is_file() {
            audit.game_exe = Some(win64);
            audit.storefront = "Custom (Steam/Win64)";
            if gd.to_string_lossy().replace('/', "\\").to_ascii_lowercase().contains("steamapps\\common") {
                audit.launch_uri = format!("steam://rungameid/{ASA_STEAM_APP_ID}");
            }
            if config_dir.is_none() {
                let c = gd.join("ShooterGame\\Saved\\Config\\Windows");
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        } else if wingdk.is_file() {
            audit.game_exe = Some(wingdk);
            audit.storefront = "Custom (WinGDK)";
            if config_dir.is_none() {
                let c = discover_wingdk_config_dir(true)
                    .unwrap_or_else(|| gd.join("ShooterGame\\Saved\\Config\\WinGDK"));
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        } else {
            audit.storefront = "Custom";
            if config_dir.is_none() {
                let c = gd.join("ShooterGame\\Saved\\Config\\Windows");
                audit.config_dir_exists = c.is_dir();
                audit.config_dir = c;
            }
        }
        let paks = gd.join("ShooterGame\\Content\\Paks");
        if paks.is_dir() {
            audit.paks_dir = Some(paks);
        }
        audit.high_perf_gpu_pref_set = audit
            .game_exe
            .as_ref()
            .map(|e| has_windows_high_perf_gpu_pref(e))
            .unwrap_or(false);
        audit.dx_flip_vrr_pref_set = audit
            .game_exe
            .as_ref()
            .map(|e| has_windows_dx_flip_vrr_prefs(e))
            .unwrap_or(false);
    }
    if let Some(cd) = config_dir {
        if game_dir.is_none() {
            audit.game_root = None;
            audit.game_exe = None;
            audit.paks_dir = None;
            audit.launch_uri.clear();
            audit.storefront = "Custom Config";
            audit.high_perf_gpu_pref_set = false;
            audit.dx_flip_vrr_pref_set = false;
        }
        audit.config_dir = cd.to_path_buf();
        audit.config_dir_exists = cd.is_dir();
    }
    if game_dir.is_some() || config_dir.is_some() {
        let probe_p = audit.game_root.as_deref().unwrap_or(&audit.config_dir);
        let (sk, free_gb) = probe_ark_storage_info(probe_p);
        audit.storage_kind = sk;
        audit.storage_free_gb = free_gb;
        audit.storage_qd = sk.recommended_qd();
        let drv_key = ark_drive_key(probe_p);
        if let Some((seq_s, rnd_s, rec_qd, rec_kb)) = load_ark_storage_bench_cache(&drv_key) {
            audit.measured_disk_seq_mb_s = Some(seq_s);
            audit.measured_disk_rand_mb_s = Some(rnd_s);
            audit.measured_io_buf_kb = Some(rec_kb);
            audit.storage_qd = rec_qd.clamp(1, 12);
        } else {
            audit.measured_disk_seq_mb_s = None;
            audit.measured_disk_rand_mb_s = None;
            audit.measured_io_buf_kb = None;
        }
    }
    if game_dir.is_some() {
        audit.shader_cache_dirs =
            discover_ark_shader_cache_dirs(audit.gpu_vendor, audit.game_root.as_deref());
    }
    if game_dir.is_some() || config_dir.is_some() {
        let (utoc_blk, utoc_comp) = probe_utoc_metadata(audit.paks_dir.as_deref());
        audit.utoc_block_kb = utoc_blk;
        audit.utoc_compressed_count = utoc_comp;
        if let Some(gr) = audit.game_root.as_deref() {
            let (cf_dirs, _, cf_bytes) = discover_ark_curseforge_mod_dirs(gr);
            audit.curseforge_mod_count = cf_dirs.len();
            audit.curseforge_mods_gb = cf_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        } else {
            audit.curseforge_mod_count = 0;
            audit.curseforge_mods_gb = 0.0;
        }
        audit.active_save_mb = probe_active_ark_save_mb(&audit.config_dir, audit.game_root.as_deref());
        audit.saved_cache_mb = probe_saved_cache_mb(&audit.config_dir, audit.game_root.as_deref());
        audit.session_calib = load_ark_session_calib(&audit.gpu_name);
        merge_shooter_log_into_calib(
            &mut audit.session_calib,
            &audit.gpu_name,
            &audit.config_dir,
            audit.game_root.as_deref(),
        );
    }
}

pub fn probe_ark_host() -> ArkHostAudit {
    probe_ark_host_with_options(None, None, false)
}

pub(crate) fn select_preferred_gpu_index(gpus: &[WbGpuAdapterInfo]) -> Option<usize> {
    gpus.iter()
        .enumerate()
        .max_by_key(|(_, g)| {
            let tf = estimate_ark_gpu_tflops(
                &g.name,
                g.vendor,
                g.dedicated_vram_mb,
                g.shared_ram_mb,
                g.is_integrated,
            )
            .max(0.0);
            // Don't let a tiny legacy discrete card (<=2.0 TF, e.g. GT 1030/MX150) beat a >=4.0 TF APU.
            let tier_pref = if !g.is_integrated && tf > 2.0 {
                2u8
            } else if g.is_integrated && tf >= 4.0 {
                1u8
            } else if !g.is_integrated {
                1u8
            } else {
                0u8
            };
            (
                tier_pref,
                (tf * 10.0) as u32,
                g.dedicated_vram_mb,
                g.live_budget_mb,
            )
        })
        .map(|(i, _)| i)
}

pub fn probe_ark_host_with_options(
    gpu_idx: Option<u32>,
    disp_idx: Option<u32>,
    run_bench: bool,
) -> ArkHostAudit {
    let (all_gpus, all_displays) = enumerate_dxgi_adapters_and_displays();
    let disp_fb = if all_gpus.is_empty() || all_displays.is_empty() {
        Some(probe_ue_display_and_best_gpu())
    } else {
        None
    };

    let (sel_gpu, gpu_name, vendor, vram_mb, shared_mb, is_uma, live_budget, live_usage, rebar_warn) =
        if let Some(ad) = gpu_idx
            .and_then(|ix| all_gpus.iter().find(|g| g.index == ix))
            .or_else(|| select_preferred_gpu_index(&all_gpus).and_then(|i| all_gpus.get(i)))
        {
            (
                ad.index,
                ad.name.clone(),
                ad.vendor,
                ad.dedicated_vram_mb,
                ad.shared_ram_mb,
                ad.is_integrated,
                ad.live_budget_mb,
                ad.live_usage_mb,
                (ad.vendor == GpuVendor::Intel && !ad.is_integrated && !ad.rebar_likely)
                    || is_intel_arc_rebar_warning(&ad.name, ad.vendor, ad.dedicated_vram_mb, ad.live_budget_mb),
            )
        } else if let Some(fb) = &disp_fb {
            let v = GpuVendor::from_vendor_id(fb.vendor_id);
            let uma = fb.is_integrated || fb.dedicated_vram_mb <= 1024 || is_known_uma_adapter_name(&fb.adapter_name);
            (
                0,
                fb.adapter_name.clone(),
                v,
                fb.dedicated_vram_mb,
                fb.shared_ram_mb,
                uma,
                0,
                0,
                false,
            )
        } else {
            (0, "Unknown GPU".to_string(), GpuVendor::Other, 0, 0, true, 0, 0, false)
        };

    let (sel_disp, dw, dh, dhz, hdr) = if let Some(d) = disp_idx
        .and_then(|ix| all_displays.iter().find(|o| o.index == ix))
        .or_else(|| all_displays.iter().find(|o| o.is_primary))
        .or_else(|| all_displays.first())
    {
        (d.index, d.width.max(800), d.height.max(600), d.exact_hz.clamp(24.0, 540.0), d.hdr10_active)
    } else if let Some(fb) = &disp_fb {
        (
            0,
            fb.display_width.max(800),
            fb.display_height.max(600),
            fb.exact_hz.clamp(24.0, 540.0),
            fb.hdr10_active,
        )
    } else {
        (0, 1920, 1080, 60.0, false)
    };

    let est_tflops = estimate_ark_gpu_tflops(&gpu_name, vendor, vram_mb, shared_mb, is_uma);
    let cached_rf = load_ark_roofline_cache_full(&gpu_name);
    let (measured_tflops, measured_bw_gbs, thermal_throttle_ratio) = if run_bench {
        let br = run_d3d11_gpu_microbench(sel_gpu);
        if br.ok {
            let tr = cached_rf.map(|c| c.2).unwrap_or(1.0);
            let _ = save_ark_roofline_cache_full(&gpu_name, br.sustained_tflops, br.sustained_bw_gbs, tr);
            (Some(br.sustained_tflops), Some(br.sustained_bw_gbs), (tr < 0.999).then_some(tr))
        } else {
            (
                cached_rf.map(|c| c.0),
                cached_rf.map(|c| c.1),
                cached_rf.and_then(|c| (c.2 < 0.999).then_some(c.2)),
            )
        }
    } else {
        (
            cached_rf.map(|c| c.0),
            cached_rf.map(|c| c.1),
            cached_rf.and_then(|c| (c.2 < 0.999).then_some(c.2)),
        )
    };
    let eff_tflops = measured_tflops.unwrap_or(est_tflops);
    let est_bw = measured_bw_gbs.unwrap_or_else(|| estimate_ark_gpu_bw_gbs(eff_tflops, vram_mb, is_uma));
    let roofline_class = classify_ark_roofline(eff_tflops, est_bw);
    let tier = classify_ark_gpu_tier(eff_tflops, vram_mb, shared_mb, is_uma);
    let async_compute_safe = supports_safe_async_compute(&gpu_name, vendor, tier);
    let ram_mb = query_total_ram_mb();
    let sys_env = probe_wb_system_env();
    // ASA uses heavy Nanite + asset streaming commit; warn on <=16 GB RAM only when pagefile or free commit is tight.
    let pagefile_risk = ram_mb > 0
        && ram_mb <= 16_500
        && (sys_env.pagefile_mb < 12_288
            || (sys_env.commit_free_mb > 0 && sys_env.commit_free_mb < 10_240));

    let (sf_name, uri, game_root, game_exe, paks_dir, cfg_dir) = match discover_ark_storefront() {
        Some((f, c)) => {
            let root_opt = if f.exe.is_some() || f.paks_dir.is_some() || f.root != c {
                Some(f.root)
            } else {
                None
            };
            (f.storefront, f.launch_uri, root_opt, f.exe, f.paks_dir, c)
        }
        None => {
            let steam_base = read_steam_registry_path()
                .unwrap_or_else(|| PathBuf::from("C:\\Program Files (x86)\\Steam"));
            let fallback = steam_base
                .join("steamapps\\common\\ARK Survival Ascended\\ShooterGame\\Saved\\Config\\Windows");
            ("Not Found", String::new(), None, None, None, fallback)
        }
    };
    let hp_pref = game_exe.as_ref().map(|e| has_windows_high_perf_gpu_pref(e)).unwrap_or(false);
    let dx_flip_pref = game_exe.as_ref().map(|e| has_windows_dx_flip_vrr_prefs(e)).unwrap_or(false);
    let shader_cache_dirs = discover_ark_shader_cache_dirs(vendor, game_root.as_deref());
    let secondary = all_gpus
        .iter()
        .filter(|g| g.index != sel_gpu && !is_virtual_display_adapter(&g.name, g.vendor_id, 0))
        .max_by_key(|g| {
            let tf = estimate_ark_gpu_tflops(
                &g.name,
                g.vendor,
                g.dedicated_vram_mb,
                g.shared_ram_mb,
                g.is_integrated,
            );
            ((tf.max(0.0) * 10.0) as u32, g.dedicated_vram_mb, g.live_budget_mb)
        });
    let secondary_gpu_idx = secondary.map(|g| g.index);
    let secondary_gpu_name = secondary.map(|g| g.name.clone());
    let nvof_silicon_available =
        gpu_supports_nvof_silicon(vendor, &gpu_name, probe_nvof_dll_present());

    let probe_p = game_root.as_deref().unwrap_or(&cfg_dir);
    let (storage_kind, storage_free_gb) = probe_ark_storage_info(probe_p);
    let drv_key = ark_drive_key(probe_p);
    let (measured_disk_seq_mb_s, measured_disk_rand_mb_s, measured_io_buf_kb, storage_qd) =
        if let Some((seq_s, rnd_s, rec_qd, rec_kb)) = load_ark_storage_bench_cache(&drv_key) {
            (Some(seq_s), Some(rnd_s), Some(rec_kb), rec_qd.clamp(1, 12))
        } else {
            (None, None, None, storage_kind.recommended_qd())
        };
    let mut session_calib = load_ark_session_calib(&gpu_name);
    if cfg_dir.is_dir() || game_root.is_some() {
        merge_shooter_log_into_calib(
            &mut session_calib,
            &gpu_name,
            &cfg_dir,
            game_root.as_deref(),
        );
    }
    let (utoc_block_kb, utoc_compressed_count) = probe_utoc_metadata(paks_dir.as_deref());
    let (curseforge_mod_count, curseforge_mods_gb) = match game_root.as_deref() {
        Some(gr) => {
            let (dirs, _, bytes) = discover_ark_curseforge_mod_dirs(gr);
            (dirs.len(), bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        }
        None => (0, 0.0),
    };
    let active_save_mb = probe_active_ark_save_mb(&cfg_dir, game_root.as_deref());
    let saved_cache_mb = probe_saved_cache_mb(&cfg_dir, game_root.as_deref());
    let topology = detect_cpu_topology();
    let logical_cores = (topology.p_core_threads + topology.e_core_threads)
        .max(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)) as u32;
    ArkHostAudit {
        gpu_name,
        gpu_vendor: vendor,
        vram_mb,
        shared_ram_mb: shared_mb,
        is_integrated: is_uma,
        est_tflops,
        measured_tflops,
        measured_bw_gbs,
        thermal_throttle_ratio,
        roofline_class,
        live_vram_budget_mb: live_budget,
        live_vram_usage_mb: live_usage,
        rebar_warning: rebar_warn,
        all_gpus,
        selected_gpu_idx: sel_gpu,
        secondary_gpu_idx,
        secondary_gpu_name,
        nvof_silicon_available,
        all_displays,
        selected_display_idx: sel_disp,
        tier,
        async_compute_safe,
        display_w: dw,
        display_h: dh,
        display_hz: dhz,
        hdr10_active: hdr,
        ram_mb,
        pagefile_risk,
        logical_cores,
        topology,
        sys_env,
        config_dir_exists: cfg_dir.is_dir(),
        config_dir: cfg_dir,
        storefront: sf_name,
        launch_uri: uri,
        game_root,
        game_exe,
        paks_dir,
        high_perf_gpu_pref_set: hp_pref,
        dx_flip_vrr_pref_set: dx_flip_pref,
        shader_cache_dirs,
        storage_kind,
        storage_free_gb,
        storage_qd,
        measured_disk_seq_mb_s,
        measured_disk_rand_mb_s,
        measured_io_buf_kb,
        session_calib,
        utoc_block_kb,
        utoc_compressed_count,
        curseforge_mod_count,
        curseforge_mods_gb,
        active_save_mb,
        saved_cache_mb,
    }
}

/// Runs a live hardware-timestamped D3D11 SM5.0 compute + bandwidth Roofline benchmark.
pub fn run_ark_roofline_bench(adapter_idx: u32) -> ArkRooflineBench {
    let br: WbGpuBenchResult = run_d3d11_gpu_microbench(adapter_idx);
    if !br.ok {
        return ArkRooflineBench {
            adapter_index: adapter_idx,
            adapter_name: br.adapter_name,
            ok: false,
            elapsed_ms: br.elapsed_ms,
            note: br.note,
            ..ArkRooflineBench::default()
        };
    }
    let cache_path = save_ark_roofline_cache(&br.adapter_name, br.sustained_tflops, br.sustained_bw_gbs)
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let cls = classify_ark_roofline(br.sustained_tflops, br.sustained_bw_gbs);
    ArkRooflineBench {
        adapter_index: br.adapter_index,
        adapter_name: br.adapter_name,
        tflops_median: br.sustained_tflops,
        bw_gbs_median: br.sustained_bw_gbs,
        throttle_ratio: 1.0,
        roofline_class: cls,
        elapsed_ms: br.elapsed_ms,
        ok: true,
        cache_path,
        note: br.note,
    }
}

/// Runs a cold + warm back-to-back D3D11 SM5.0 microbenchmark to measure thermal throttle ratio.
pub fn run_ark_roofline_bench_sustained(adapter_idx: u32) -> ArkRooflineBench {
    let cold: WbGpuBenchResult = run_d3d11_gpu_microbench(adapter_idx);
    if !cold.ok {
        return ArkRooflineBench {
            adapter_index: adapter_idx,
            adapter_name: cold.adapter_name,
            ok: false,
            elapsed_ms: cold.elapsed_ms,
            note: cold.note,
            ..ArkRooflineBench::default()
        };
    }
    let warm: WbGpuBenchResult = run_d3d11_gpu_microbench(adapter_idx);
    let (sust_tf, sust_bw, tr, total_ms, note) = if warm.ok {
        let ratio = (warm.sustained_tflops / cold.sustained_tflops.max(0.05)).clamp(0.50, 1.00);
        let eff_tf = warm.sustained_tflops.min(cold.sustained_tflops);
        let eff_bw = warm.sustained_bw_gbs.min(cold.sustained_bw_gbs);
        let n = format!(
            "cold {:.2} TF -> warm {:.2} TF (throttle={:.2}x)",
            cold.sustained_tflops, warm.sustained_tflops, ratio
        );
        (eff_tf, eff_bw, ratio, cold.elapsed_ms + warm.elapsed_ms, n)
    } else {
        (cold.sustained_tflops, cold.sustained_bw_gbs, 1.0, cold.elapsed_ms, cold.note.clone())
    };
    let cache_path = save_ark_roofline_cache_full(&cold.adapter_name, sust_tf, sust_bw, tr)
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let cls = classify_ark_roofline(sust_tf, sust_bw);
    ArkRooflineBench {
        adapter_index: cold.adapter_index,
        adapter_name: cold.adapter_name,
        tflops_median: sust_tf,
        bw_gbs_median: sust_bw,
        throttle_ratio: tr,
        roofline_class: cls,
        elapsed_ms: total_ms,
        ok: true,
        cache_path,
        note,
    }
}

#[cfg(test)]
mod tests {
    use super::parse_curseforge_library_active_ids;

    #[test]
    fn curseforge_library_active_ids_handles_nested_arrays() {
        let sample = r#"{"data":[{"modId":111,"isActive":true,"tags":["a","b"]},{"modId":222,"isActive":false,"tags":["c"]},{"modId":333,"enabled":true,"files":[{"id":999}]},{"projectId":444,"enabled":true,"files":[{"enabled":false,"id":888}]},{"projectId":555,"enabled":false}]}"#;
        let ids = parse_curseforge_library_active_ids(sample);
        assert_eq!(ids, vec!["111".to_string(), "333".to_string(), "444".to_string()]);
    }
}

