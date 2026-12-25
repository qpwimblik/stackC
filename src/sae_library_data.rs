//! Pure-Rust SAE/SAI Library catalog, pagination, JSON field helpers, and doc-loader state
//! extracted from `src/sae_library_ui.rs` (an_out = 5, cycles = 0).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex};

use crate::deep_io::{CODEBASE_GUIDE_FILE, SOTA_RESEARCH_LOG_FILE, WEEKLY_UPDATE_FILE};
use crate::sae;
use crate::sae_updater::load_deleted_app_slugs;

/// Shared lock-free state bridge between the Auto-Updater tray/worker thread and the Library UI.
#[derive(Clone)]
pub struct UpdaterUiBridge {
    pub paused: Arc<AtomicBool>,
    pub sync_now: Arc<AtomicBool>,
    pub state_code: Arc<AtomicU64>,
    pub tooltip_text: Arc<Mutex<String>>,
}

impl UpdaterUiBridge {
    pub fn standalone() -> Self {
        Self {
            paused: Arc::new(AtomicBool::new(false)),
            sync_now: Arc::new(AtomicBool::new(false)),
            state_code: Arc::new(AtomicU64::new(0)),
            tooltip_text: Arc::new(Mutex::new("Offline Auto-Updater Ready".to_string())),
        }
    }
}

#[derive(Clone, Debug)]
pub struct InstalledApp {
    pub path: String,
    pub name: String,
    pub version: String,
    pub kind: String,
    pub icon_bmp: Option<PathBuf>,
}

pub const APP_CAT_ALL: u8 = 0;
pub const APP_CAT_GAMES: u8 = 1;
pub const APP_CAT_DEMOS: u8 = 2;
pub const APP_CAT_APPS: u8 = 3;

pub fn classify_app_category(app: &InstalledApp) -> u8 {
    let kind_lc = app.kind.trim().to_ascii_lowercase();
    let stem_lc = Path::new(&app.path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if kind_lc == "game"
        || matches!(
            stem_lc.as_str(),
            "bark_manor"
                | "clover_glen"
                | "solis_drift"
                | "tracer_2035"
                | "tracer_2036"
                | "whisker_isle"
                | "zen_hoverkart"
        )
    {
        APP_CAT_GAMES
    } else if kind_lc == "demo" || kind_lc == "studio" {
        APP_CAT_DEMOS
    } else {
        APP_CAT_APPS
    }
}

pub fn category_badge_info(cat: u8) -> (&'static str, [i32; 3]) {
    match cat {
        APP_CAT_GAMES => ("GAME", [16, 185, 129]),
        APP_CAT_DEMOS => ("DEMO", [139, 92, 246]),
        _ => ("APP", [71, 85, 105]),
    }
}

pub fn filtered_app_indices(apps: &[InstalledApp], cat: u8) -> Vec<usize> {
    apps.iter()
        .enumerate()
        .filter(|(_, a)| cat == APP_CAT_ALL || classify_app_category(a) == cat)
        .map(|(i, _)| i)
        .collect()
}

pub fn category_counts(apps: &[InstalledApp]) -> [usize; 4] {
    let mut counts = [apps.len(), 0, 0, 0];
    for a in apps {
        let c = classify_app_category(a) as usize;
        if c < 4 {
            counts[c] += 1;
        }
    }
    counts
}

pub fn prettify_app_name(raw_name: &str) -> String {
    let tr = raw_name.trim();
    if !tr.contains('_') || tr.contains(' ') {
        return tr.to_string();
    }
    let mut out = String::new();
    for part in tr.split('_').filter(|p| !p.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        let up = part.to_ascii_uppercase();
        if matches!(
            up.as_str(),
            "HF" | "3D" | "SAE" | "AI" | "PBR" | "RW210" | "SXP" | "KLM" | "PNT" | "BNK" | "BS9"
        ) {
            out.push_str(&up);
        } else {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.push_str(&chars.as_str().to_ascii_lowercase());
            }
        }
    }
    if out.is_empty() {
        tr.to_string()
    } else {
        out
    }
}

pub fn sae_lib_fingerprint(lib_dir: &Path) -> u64 {
    let mut entries: Vec<(String, u64, u64)> = fs::read_dir(lib_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            if !name.to_ascii_lowercase().ends_with(".sae") {
                return None;
            }
            let md = e.metadata().ok()?;
            let mtime = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            Some((name.to_ascii_lowercase(), md.len(), mtime))
        })
        .collect();
    entries.sort();
    let mut h: u64 = 0xcbf29ce484222325;
    let feed = |state: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *state ^= b as u64;
            *state = state.wrapping_mul(0x100000001b3);
        }
    };
    for (nm, len, mt) in entries {
        feed(&mut h, nm.as_bytes());
        feed(&mut h, &len.to_le_bytes());
        feed(&mut h, &mt.to_le_bytes());
    }
    let del_len = load_deleted_app_slugs(lib_dir).len() as u64;
    feed(&mut h, &del_len.to_le_bytes());
    h
}

#[derive(Clone, Debug)]
pub(crate) struct HitBox {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) w: i32,
    pub(crate) h: i32,
    pub(crate) act: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct WeeklyState {
    pub(crate) path: String,
    pub(crate) raw: String,
    pub(crate) stamp: String,
    pub(crate) headline: String,
    pub(crate) wrapped: String,
    pub(crate) unread: bool,
    pub(crate) scroll: usize,
    pub(crate) wrap_cols: usize,
}

impl Default for WeeklyState {
    fn default() -> Self {
        Self {
            path: String::new(),
            raw: String::new(),
            stamp: "No weekly update message yet (run sc_top_runs_deep_calc).".to_string(),
            headline: "Run sc_top_runs_deep_calc to generate DEEP_CALC_WEEKLY_UPDATE.txt."
                .to_string(),
            wrapped: String::new(),
            unread: false,
            scroll: 0,
            wrap_cols: 76,
        }
    }
}

pub fn json_str_field(json: &str, key: &str) -> String {
    let pat = format!("\"{}\":\"", key);
    let Some(pos) = json.find(&pat) else {
        return String::new();
    };
    let rest = &json[pos + pat.len()..];
    let bytes = rest.as_bytes();
    let mut out = String::new();
    let mut i = 0usize;
    let mut seg = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i > seg {
                out.push_str(&rest[seg..i]);
            }
            if i + 1 < bytes.len() {
                match bytes[i + 1] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b't' => out.push_str("  "),
                    b'r' => {}
                    c => out.push(c as char),
                }
                i += 2;
            } else {
                i += 1;
            }
            seg = i;
        } else if bytes[i] == b'"' {
            if i > seg {
                out.push_str(&rest[seg..i]);
            }
            break;
        } else {
            i += 1;
        }
    }
    out
}

pub fn json_tok_field(json: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    let Some(pos) = json.find(&pat) else {
        return String::new();
    };
    let rest = json[pos + pat.len()..].trim_start();
    if rest.starts_with('"') {
        return json_str_field(json, key);
    }
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c == ']' || c.is_ascii_whitespace())
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

pub fn strip_sae_ext(name: &str) -> &str {
    name.strip_suffix(".sae")
        .or_else(|| name.strip_suffix(".SAE"))
        .unwrap_or(name)
}

pub fn calc_per_page(height: i32) -> usize {
    (((height - 210) / 58).clamp(3, 12)) as usize
}

pub fn calc_total_pages(count: usize, per_page: usize) -> usize {
    count.max(1).div_ceil(per_page.max(1))
}

pub(crate) fn wrap_single_line(line: &str, cols: usize) -> Vec<String> {
    if line.chars().count() <= cols || cols < 24 {
        return vec![line.to_string()];
    }
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < chars.len() {
        if chars.len() - pos <= cols {
            out.push(chars[pos..].iter().collect());
            break;
        }
        let end = pos + cols;
        let mut split_at = None;
        for k in (pos + 16..=end).rev() {
            if chars[k] == ' ' {
                split_at = Some(k);
                break;
            }
        }
        if let Some(sp) = split_at {
            out.push(chars[pos..sp].iter().collect());
            pos = sp + 1;
        } else {
            out.push(chars[pos..end].iter().collect());
            pos = end;
        }
    }
    out
}

pub fn wrap_text_lines(raw: &str, cols: usize) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut out = Vec::new();
    for line in raw.lines() {
        out.extend(wrap_single_line(line, cols));
    }
    out.join("\n")
}

pub(crate) fn resolve_doc_path(lib_dir: &Path, workspace: &Path, file_name: &str) -> Option<PathBuf> {
    let c1 = lib_dir.join(file_name);
    if c1.is_file() {
        return Some(c1);
    }
    let c2 = workspace.join(file_name);
    if c2.is_file() {
        return Some(c2);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(par) = exe.parent() {
            let c3 = par.join(file_name);
            if c3.is_file() {
                return Some(c3);
            }
            if let Some(pp) = par.parent().and_then(|d| d.parent()) {
                let c4 = pp.join(file_name);
                if c4.is_file() {
                    return Some(c4);
                }
            }
        }
    }
    let cwd_file = PathBuf::from(file_name);
    if cwd_file.is_file() {
        return Some(cwd_file);
    }
    None
}

pub(crate) fn doc_seen_marker_path(lib_dir: &Path, marker_name: &str) -> PathBuf {
    let base = PathBuf::from(sae::sc_sae_base_exs_dir(&lib_dir.to_string_lossy()));
    if base.is_dir() {
        base.join(marker_name)
    } else {
        lib_dir.join(format!(".{}", marker_name))
    }
}

pub(crate) fn load_doc_state(
    lib_dir: &Path,
    workspace: &Path,
    file_name: &str,
    marker_name: &str,
    stamp_prefix: &str,
    empty_stamp: &str,
    empty_hl: &str,
    wrap_cols: usize,
) -> WeeklyState {
    let Some(path) = resolve_doc_path(lib_dir, workspace, file_name) else {
        return WeeklyState {
            stamp: empty_stamp.to_string(),
            headline: empty_hl.to_string(),
            wrap_cols,
            ..WeeklyState::default()
        };
    };
    let Ok(bytes) = fs::read(&path) else {
        return WeeklyState {
            stamp: empty_stamp.to_string(),
            headline: empty_hl.to_string(),
            wrap_cols,
            ..WeeklyState::default()
        };
    };
    let raw = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
    let mut stamp = String::new();
    let mut headline = String::new();
    for line in raw.lines() {
        let tr = line.trim();
        if stamp.is_empty() && tr.starts_with(stamp_prefix) {
            stamp = tr.to_string();
        } else if headline.is_empty() && (tr.starts_with("HEADLINE:") || tr.starts_with("GUIDANCE|")) {
            let cut = if tr.starts_with("HEADLINE:") { "HEADLINE:".len() } else { "GUIDANCE|".len() };
            headline = tr[cut..].trim().to_string();
        }
        if !stamp.is_empty() && !headline.is_empty() {
            break;
        }
    }
    if stamp.is_empty() {
        stamp = format!("{} Ready", file_name);
    }
    if headline.is_empty() {
        headline = "Latest plain-text report is ready to read.".to_string();
    }
    let seen = fs::read_to_string(doc_seen_marker_path(lib_dir, marker_name))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    WeeklyState {
        path: path.to_string_lossy().into_owned(),
        wrapped: wrap_text_lines(&raw, wrap_cols),
        raw,
        unread: seen != stamp,
        stamp,
        headline,
        scroll: 0,
        wrap_cols,
    }
}

pub(crate) fn load_weekly_state(lib_dir: &Path, workspace: &Path, wrap_cols: usize) -> WeeklyState {
    load_doc_state(
        lib_dir,
        workspace,
        WEEKLY_UPDATE_FILE,
        "sae_fe_weekly_seen.txt",
        "WEEKLY UPDATE",
        "No weekly update message yet (run sc_top_runs_deep_calc).",
        "Run sc_top_runs_deep_calc to generate DEEP_CALC_WEEKLY_UPDATE.txt.",
        wrap_cols,
    )
}

pub(crate) fn load_guide_state(lib_dir: &Path, workspace: &Path, wrap_cols: usize) -> WeeklyState {
    load_doc_state(
        lib_dir,
        workspace,
        CODEBASE_GUIDE_FILE,
        "sae_fe_guide_seen.txt",
        "CODEBASE GUIDE",
        "No codebase guide yet (run sc_top_runs_deep_calc --codebase-guide).",
        "Run sc_top_runs_deep_calc --codebase-guide to generate DEEP_CALC_CODEBASE_GUIDE.txt.",
        wrap_cols,
    )
}

pub(crate) fn load_sota_state(lib_dir: &Path, workspace: &Path, wrap_cols: usize) -> WeeklyState {
    load_doc_state(
        lib_dir,
        workspace,
        SOTA_RESEARCH_LOG_FILE,
        "sae_fe_sota_seen.txt",
        "SOTA1|",
        "Daily SOTA AI research log pending.",
        "Daily free arXiv + OpenAlex SOTA research comparison log.",
        wrap_cols,
    )
}

pub(crate) fn has_numeric_file_prefix(fname: &str) -> bool {
    let bytes = fname.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > 0 && i < bytes.len() && bytes[i] == b'_'
}

pub fn collect_installed_apps(lib_dir: &Path, ico_prefix: &Path) -> Vec<InstalledApp> {
    let scan = sae::sc_sae_lib_scan(&lib_dir.to_string_lossy());
    if scan.is_empty() {
        return Vec::new();
    }
    let mut apps: Vec<InstalledApp> = Vec::new();
    let mut seen_sha: HashMap<String, usize> = HashMap::new();
    for (idx, line) in scan.lines().take(64).enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let insp = sae::sc_sae_inspect(line);
        if json_tok_field(&insp, "valid") != "true" {
            continue;
        }
        let fname = Path::new(line)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(line);
        let mut name = json_str_field(&insp, "name");
        if name.is_empty() {
            name = strip_sae_ext(fname).to_string();
        }
        name = prettify_app_name(&name);
        let version = json_str_field(&insp, "version");
        let kind = json_str_field(&insp, "kind");
        let sha = json_str_field(&insp, "sha256");

        if !sha.is_empty() {
            if let Some(&prev_idx) = seen_sha.get(&sha) {
                let prev_fname = Path::new(&apps[prev_idx].path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                if has_numeric_file_prefix(prev_fname) && !has_numeric_file_prefix(fname) {
                    let ico_path = PathBuf::from(format!("{}_{}.bmp", ico_prefix.display(), idx));
                    let icon_bmp =
                        if sae::sc_sae_extract_icon(line, &ico_path.to_string_lossy()) == 1 {
                            Some(ico_path)
                        } else {
                            None
                        };
                    apps[prev_idx] = InstalledApp {
                        path: line.to_string(),
                        name,
                        version,
                        kind,
                        icon_bmp,
                    };
                }
                continue;
            }
        }

        let ico_path = PathBuf::from(format!("{}_{}.bmp", ico_prefix.display(), idx));
        let icon_bmp = if sae::sc_sae_extract_icon(line, &ico_path.to_string_lossy()) == 1 {
            Some(ico_path)
        } else {
            None
        };
        if !sha.is_empty() {
            seen_sha.insert(sha, apps.len());
        }
        apps.push(InstalledApp {
            path: line.to_string(),
            name,
            version,
            kind,
            icon_bmp,
        });
    }
    apps.sort_by(|a, b| {
        (
            classify_app_category(a),
            a.name.to_ascii_lowercase(),
            a.path.to_ascii_lowercase(),
        )
            .cmp(&(
                classify_app_category(b),
                b.name.to_ascii_lowercase(),
                b.path.to_ascii_lowercase(),
            ))
    });
    apps
}

pub fn resolve_runner_exe(lib_dir: &Path) -> Option<PathBuf> {
    let base = PathBuf::from(sae::sc_sae_base_exs_dir(&lib_dir.to_string_lossy()))
        .join("sae_runner.exe");
    if base.is_file() {
        return Some(base);
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let sibling = dir.join("sae_runner.exe");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let local = PathBuf::from("sae_runner.exe");
    if local.is_file() {
        return Some(local);
    }
    None
}

pub fn find_medium_summary(lib_dir: &Path, sae_path: &str) -> String {
    let fname = Path::new(sae_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let stem = strip_sae_ext(fname);
    let med = lib_dir.join("medium").join(stem);
    if !med.is_dir() {
        return "Package Mode: Self-contained single .SAE file".to_string();
    }
    let mut names: Vec<String> = fs::read_dir(&med)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .collect();
    names.sort();
    if names.is_empty() {
        format!("Media Folder: empty ({})", stem)
    } else {
        format!("Media Files: {}", names.join(", "))
    }
}

pub(crate) fn cleanup_icon_caches(prefix: &Path, main_icon: &Path) {
    for i in 0..64usize {
        let p = PathBuf::from(format!("{}_{}.bmp", prefix.display(), i));
        if p.exists() {
            let _ = fs::remove_file(&p);
        }
    }
    if main_icon.exists() {
        let _ = fs::remove_file(main_icon);
    }
}

